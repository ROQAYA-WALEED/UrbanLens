from .base import BaseAgent, AgentResult
from .. import model as dm


class DriverModelAgent(BaseAgent):
    name, role = "DriverModelAgent", "Explains temperature with a spatially cross-validated model"
    requires = ["TemperatureAgent"]

    def run(self, bundle, results):
        df = results["TemperatureAgent"].findings["hot_df"]
        urb = df[df["is_urban"]] if df["is_urban"].sum() >= dm.MIN_ROWS else df
        scope = "urban cells" if len(urb) < len(df) else "all cells"
        m = dm.fit_driver_model(urb, groups=urb["block_id"])
        if not m["ok"]:
            return AgentResult(self.name, "skipped", m["reason"])
        cv = m["cv"]
        ev = [f"spatial CV ({m['folds']} folds, {m['n_blocks']} blocks, {scope}): "
              f"gradient boosting R²={cv['gbm']['r2']:.2f}, MAE={cv['gbm']['mae']:.2f} °C; "
              f"straight line R²={cv['linear']['r2']:.2f}, MAE={cv['linear']['mae']:.2f} °C"]
        ev += [f"{r['driver']}: shuffling it raises error by {r['mae_increase_c']:.2f} °C"
               for r in m["importance"]]
        warns = []
        if cv[m["best"]]["r2"] < 0.3:
            warns.append(f"Model explains little of the temperature pattern on unseen areas "
                         f"(R²={cv[m['best']]['r2']:.2f}). Important drivers are missing; "
                         "re-export with albedo, building height and water distance.")
        return AgentResult(self.name, "ok",
                           f"Best model on unseen areas: {'gradient boosting' if m['best'] == 'gbm' else 'straight line'} "
                           f"(R²={cv[m['best']]['r2']:.2f}). Top driver: {m['importance'][0]['driver']}.",
                           {**m, "scope": scope}, ev, warns)
