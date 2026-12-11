"""Planning agent maths: PSO site selection and ACO inspection routes.

SITE SELECTION (PSO)
  Choose K urban cells for tree planting (the budget). Planting at cell i is expected to cool it by
  cool_i degrees (from the driver model, for a chosen NDVI increase) and its neighbours by a
  fraction of that (cooling spreads; default 35 % within 1.5 cells, 0 beyond).
  A cell's cooling is the MAX it gets from any chosen site (no double counting), so sites placed
  next to each other add little: the optimiser has to spread them where people and heat are.
      benefit(S) = sum_j  weight_j * max_{i in S} cool_i * decay(d_ij)
      weight_j   = residents_j * heat rank_j   (people exposed to heat)
  PSO: each particle holds a priority value per candidate cell; the K highest are the chosen sites.
  Baselines for validation: top-K planting score, greedy on the same objective, random choice.

ROUTE (ACO)
  Visit every chosen site once and come back to the start (a closed tour), straight-line distance.
  Ant colony optimisation, compared with the nearest-neighbour route.
  Distances are straight lines, not roads.
"""
import numpy as np
import pandas as pd

from . import analysis, spatial


# ---------------------------------------------------------------- benefit model
def cooling_per_site(df: pd.DataFrame, driver_model: dict | None, ndvi_gain: float = 0.1,
                     fallback_c_per_ndvi: float = -4.0) -> tuple:
    """Expected local cooling (°C, >= 0) at each cell if its NDVI rises by `ndvi_gain`.

    Uses the better driver model when available; otherwise a conservative fallback slope.
    Returns (Series of cooling, description of the source).
    """
    if driver_model and driver_model.get("ok") and "ndvi" in driver_model["predictors"]:
        P = driver_model["predictors"]
        which = driver_model["best"]
        m = driver_model["full_models"][which]
        old = df[P].astype(float)
        new = old.copy()
        new["ndvi"] = (new["ndvi"] + ndvi_gain).clip(upper=1.0)
        dT = m.predict(new.to_numpy()) - m.predict(old.to_numpy())
        src = (f"{'gradient-boosting' if which == 'gbm' else 'straight-line'} driver model "
               f"(R² {driver_model['cv'][which]['r2']:.2f} on unseen areas)")
    else:
        dT = np.full(len(df), fallback_c_per_ndvi * ndvi_gain)
        src = f"fallback assumption of {fallback_c_per_ndvi:+.1f} °C per +1.0 NDVI (no driver model)"
    cool = pd.Series(np.clip(-np.asarray(dT, float), 0, None), index=df.index)   # warming -> 0
    return cool, src


class SiteProblem:
    """Pre-computed matrices so each evaluation is a fast NumPy max/sum."""

    def __init__(self, df: pd.DataFrame, cool: pd.Series, n_candidates: int = 200,
                 spill: float = 0.35, spill_cells: float = 1.5, candidate_col: str = "planting_score"):
        d = df.copy()
        urban = d["is_urban"].astype(bool) if "is_urban" in d else pd.Series(True, index=d.index)
        ok = urban & d["temperature_c"].notna()
        if "ndvi" in d:
            ok &= ~(d["ndvi"] < 0)
        self.cells = d[ok]
        pop = self.cells["population"].fillna(0) if "population" in self.cells else pd.Series(1.0, index=self.cells.index)
        heat_col = "heat_anomaly_c" if "heat_anomaly_c" in self.cells else "temperature_c"
        self.weight = (pop * analysis.pct_rank(self.cells[heat_col])).to_numpy(float)
        order = (self.cells[candidate_col] if candidate_col in self.cells else pop).sort_values(ascending=False)
        self.cand = order.index[:min(n_candidates, len(order))]
        xy_all = spatial.to_xy_m(d["lat"], d["lon"])
        pos = pd.Series(range(len(d)), index=d.index)
        xy_c = xy_all[pos[self.cells.index].to_numpy()]
        xy_k = xy_all[pos[self.cand].to_numpy()]
        self.spacing = spatial.cell_spacing_m(xy_c)
        dist = np.sqrt(((xy_k[:, None, :] - xy_c[None, :, :]) ** 2).sum(-1))
        decay = np.where(dist < self.spacing * 0.5, 1.0, np.where(dist <= self.spacing * spill_cells, spill, 0.0))
        self.C = cool.reindex(self.cand).fillna(0).to_numpy()[:, None] * decay   # cand x cells
        self.WC = self.C * self.weight[None, :]

    def benefit(self, sel_idx) -> float:
        if len(sel_idx) == 0:
            return 0.0
        return float(self.WC[np.asarray(sel_idx)].max(axis=0).sum())

    def cooling_field(self, sel_idx) -> pd.Series:
        """Expected cooling (°C) in every eligible cell given the chosen sites."""
        if len(sel_idx) == 0:
            return pd.Series(0.0, index=self.cells.index)
        return pd.Series(self.C[np.asarray(sel_idx)].max(axis=0), index=self.cells.index)


def select_top_score(p: SiteProblem, k: int):
    return list(range(min(k, len(p.cand))))            # candidates are already sorted by score


def select_greedy(p: SiteProblem, k: int):
    chosen, best = [], np.zeros(p.WC.shape[1])
    for _ in range(min(k, len(p.cand))):
        gains = np.maximum(p.WC, best[None, :]).sum(axis=1) - best.sum()
        gains[chosen] = -1
        i = int(np.argmax(gains))
        chosen.append(i)
        best = np.maximum(best, p.WC[i])
    return chosen


def select_random(p: SiteProblem, k: int, trials: int = 50, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    k = min(k, len(p.cand))
    return float(np.mean([p.benefit(rng.choice(len(p.cand), k, replace=False)) for _ in range(trials)]))


def select_pso(p: SiteProblem, k: int, particles: int = 40, iters: int = 250, seed: int = 0,
               w: float = 0.72, c1: float = 1.49, c2: float = 1.49, start_from=None) -> dict:
    """Priority-encoded PSO. Returns {'sites', 'benefit', 'history'}.

    start_from: optional list of candidate positions given to one particle as its starting point
    (e.g. the greedy answer, making a "greedy + PSO" hybrid). Without it the swarm starts random,
    apart from one particle on the top-score choice.
    """
    n = len(p.cand)
    k = min(k, n)
    rng = np.random.default_rng(seed)
    X = rng.random((particles, n))
    if particles > 2:                          # one particle starts from the top-score choice
        X[0] = 0.0
        X[0, select_top_score(p, k)] = 1.0
    if start_from is not None and particles > 3:
        X[1] = 0.0
        X[1, list(start_from)] = 1.0
    V = rng.normal(0, 0.1, (particles, n))
    decode = lambda x: np.argsort(-x)[:k]
    fit = np.array([p.benefit(decode(x)) for x in X])
    pbest, pfit = X.copy(), fit.copy()
    g = int(np.argmax(fit))
    gbest, gfit = X[g].copy(), fit[g]
    hist = [gfit]
    for _ in range(iters):
        r1, r2 = rng.random((particles, n)), rng.random((particles, n))
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        V = np.clip(V, -0.5, 0.5)
        X = np.clip(X + V, 0, 1)
        fit = np.array([p.benefit(decode(x)) for x in X])
        better = fit > pfit
        pbest[better], pfit[better] = X[better], fit[better]
        if pfit.max() > gfit:
            g = int(np.argmax(pfit))
            gbest, gfit = pbest[g].copy(), pfit[g]
        hist.append(gfit)
    return {"sites": list(decode(gbest)), "benefit": float(gfit), "history": hist}


def plan_sites(df: pd.DataFrame, driver_model: dict | None, k: int = 20, ndvi_gain: float = 0.1,
               n_candidates: int = 200, seed: int = 0) -> dict:
    cool, src = cooling_per_site(df, driver_model, ndvi_gain)
    p = SiteProblem(df, cool, n_candidates)
    if len(p.cand) == 0:
        return {"ok": False, "reason": "No eligible urban cells."}
    k = min(k, len(p.cand))
    greedy = select_greedy(p, k)
    pso = select_pso(p, k, seed=seed)                          # pure PSO
    hybrid = select_pso(p, k, seed=seed + 1, start_from=greedy)   # PSO refining the greedy answer
    top = select_top_score(p, k)
    methods = {"PSO + greedy start": p.benefit(hybrid["sites"]), "PSO": p.benefit(pso["sites"]),
               "Greedy": p.benefit(greedy), "Top planting score": p.benefit(top),
               "Random (average of 50)": select_random(p, k, seed=seed)}
    # On a tie the simpler method is credited (greedy first), so PSO is never credited for nothing.
    picks = {"Greedy": greedy, "PSO + greedy start": hybrid["sites"], "PSO": pso["sites"]}
    best_name = max(picks, key=lambda m: methods[m])
    chosen = picks[best_name]
    field = p.cooling_field(chosen)
    sites = df.loc[p.cand[chosen]].copy()
    sites["expected_local_cooling_c"] = cool.reindex(sites.index).round(2)
    return {"ok": True, "k": k, "ndvi_gain": ndvi_gain, "cooling_source": src, "methods": methods,
            "used": best_name, "pso_history": pso["history"], "hybrid_history": hybrid["history"], "sites": sites,
            "cooling_field": field, "problem": p,
            "people_benefit_unit": "resident-°C weighted by heat rank"}


# ---------------------------------------------------------------- route (ACO)
def haversine_matrix(lat, lon) -> np.ndarray:
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    return 2 * spatial.EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def tour_length(D, tour) -> float:
    return float(sum(D[tour[i], tour[(i + 1) % len(tour)]] for i in range(len(tour))))


def route_nearest_neighbour(D, start: int = 0) -> list:
    n = len(D)
    tour, left = [start], set(range(n)) - {start}
    while left:
        nxt = min(left, key=lambda j: D[tour[-1], j])
        tour.append(nxt)
        left.remove(nxt)
    return tour


def route_aco(D, start: int = 0, ants: int = 30, iters: int = 150, alpha: float = 1.0, beta: float = 3.0,
              rho: float = 0.3, q: float = 1.0, seed: int = 0) -> dict:
    """Ant colony optimisation for a closed tour that starts and ends at `start`."""
    n = len(D)
    if n <= 3:
        t = list(range(n))
        return {"tour": t, "length": tour_length(D, t), "history": []}
    rng = np.random.default_rng(seed)
    eta = 1.0 / (D + np.eye(n) * 1e9 + 1e-9)
    nn = route_nearest_neighbour(D, start)
    tau = np.full((n, n), 1.0 / (n * tour_length(D, nn)))
    best, best_len, hist = nn, tour_length(D, nn), []
    for _ in range(iters):
        tours = []
        for _a in range(ants):
            tour, visited = [start], np.zeros(n, bool)
            visited[start] = True
            for _s in range(n - 1):
                i = tour[-1]
                w = (tau[i] ** alpha) * (eta[i] ** beta)
                w[visited] = 0
                j = int(rng.choice(n, p=w / w.sum()))
                tour.append(j)
                visited[j] = True
            tours.append((tour, tour_length(D, tour)))
        tau *= (1 - rho)
        for tour, L in tours:
            for a in range(n):
                i, j = tour[a], tour[(a + 1) % n]
                tau[i, j] += q / L
                tau[j, i] += q / L
            if L < best_len:
                best, best_len = tour, L
        # elitist reinforcement of the best tour so far
        for a in range(n):
            i, j = best[a], best[(a + 1) % n]
            tau[i, j] += q / best_len
            tau[j, i] += q / best_len
        hist.append(best_len)
    return {"tour": best, "length": best_len, "history": hist}


def plan_route(sites: pd.DataFrame, start_lat: float | None = None, start_lon: float | None = None,
               seed: int = 0) -> dict:
    """Closed inspection tour through all sites; optional start point (e.g. a depot)."""
    pts = sites[["lat", "lon"]].copy()
    pts["name"] = ["Site " + str(int(c)) for c in sites["cell_id"]]
    if start_lat is not None and start_lon is not None:
        pts = pd.concat([pd.DataFrame({"lat": [start_lat], "lon": [start_lon], "name": ["Start"]}), pts],
                        ignore_index=True)
    else:
        pts = pts.reset_index(drop=True)
    D = haversine_matrix(pts["lat"], pts["lon"])
    nn = route_nearest_neighbour(D, 0)
    aco = route_aco(D, 0, seed=seed)
    order = pts.iloc[aco["tour"]].reset_index(drop=True)
    order.insert(0, "stop", range(1, len(order) + 1))
    legs = [D[aco["tour"][i], aco["tour"][(i + 1) % len(aco["tour"])]] for i in range(len(aco["tour"]))]
    order["leg_to_next_km"] = np.round(np.array(legs) / 1000, 2)
    return {"ok": True, "stops": order, "aco_km": aco["length"] / 1000,
            "nearest_neighbour_km": tour_length(D, nn) / 1000, "history_km": [h / 1000 for h in aco["history"]]}


def route_gpx(stops: pd.DataFrame, name: str = "UrbanLens inspection route") -> str:
    pts = "".join(f'<rtept lat="{r.lat:.6f}" lon="{r.lon:.6f}"><name>{r.stop}. {r.name}</name></rtept>'
                  for r in stops.itertuples())
    first = stops.iloc[0]
    pts += f'<rtept lat="{first.lat:.6f}" lon="{first.lon:.6f}"><name>Back to start</name></rtept>'
    return ('<?xml version="1.0" encoding="UTF-8"?><gpx version="1.1" creator="UrbanLens" '
            f'xmlns="http://www.topografix.com/GPX/1/1"><rte><name>{name}</name>{pts}</rte></gpx>')


def apply_plan(df: pd.DataFrame, plan: dict) -> tuple:
    """Before/after: subtract the expected cooling field from today's temperature.

    Returns (df with temperature_after_c and cooling_c, metrics dict). 'Hot' cells = urban cells at or
    above the median temperature of today's hot-spot clusters (or the urban 90th percentile if
    there are none); the same cut-off is used before and after.
    """
    out = df.copy()
    cool = plan["cooling_field"].reindex(out.index).fillna(0.0)
    out["cooling_c"] = cool
    out["temperature_after_c"] = out["temperature_c"] - cool
    urban = out["is_urban"].astype(bool) if "is_urban" in out else pd.Series(True, index=out.index)
    t0, t1 = out["temperature_c"], out["temperature_after_c"]
    if "is_hotspot" in out and out["is_hotspot"].any():
        cut = float(t0[out["is_hotspot"].astype(bool)].median())
    else:
        cut = float(t0[urban].quantile(0.9))
    h0, h1 = (t0 >= cut) & urban, (t1 >= cut) & urban
    pop = out["population"].fillna(0) if "population" in out else pd.Series(0.0, index=out.index)
    return out, {"mean_before": float(t0[urban].mean()), "mean_after": float(t1[urban].mean()),
                 "max_cooling": float(cool.max()), "cells_cooled": int((cool > 0.005).sum()),
                 "hot_cut_c": cut, "hot_before": int(h0.sum()), "hot_after": int(h1.sum()),
                 "pop_before": float(pop[h0].sum()), "pop_after": float(pop[h1].sum())}
