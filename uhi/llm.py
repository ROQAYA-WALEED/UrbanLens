"""OPTIONAL Groq integration (OpenAI-compatible API). The project works fully without it.

The LLM only rewrites the finished report into smoother prose. It never computes anything.
A guard then checks that the LLM did not introduce numbers that are absent from the original report.
"""
import json
import os
import re
import urllib.request

URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"     # model names change; check console.groq.com/docs/models
from decimal import Decimal, InvalidOperation
NUM = re.compile(
    r"(?<![\w.])[-−–—‑‐‒﹣－+]?"
    r"(?:\d{1,3}(?:[,\u00A0\u202F ]\d{3})+|\d+)"
    r"(?:\.\d+)?"
)
SYSTEM = """
You are a careful scientific editor.

Your task is ONLY to improve the language, clarity, and structure
of the supplied urban-heat investigation report.

STRICT RULES:

1. Preserve every original fact, statistic, number, unit,
   scientific conclusion, recommendation, and caveat.

2. NEVER reverse the meaning or direction of a recommendation.
   For example, if the original says to prioritize the most
   populated hotspots, you MUST NOT say the fewest populated hotspots.

3. Do not change comparisons, rankings, increases, decreases,
   positive or negative signs, or before-and-after relationships.

4. Do not add, remove, estimate, or recalculate any numbers.

5. Do not introduce new locations, causes, findings, or explanations.

6. Preserve the distinction between correlation and causation.
   Never claim that an association proves a cause.

7. Preserve all hypothetical scenario warnings.
   Never present hypothetical results as measurements or forecasts.

8. Clearly state that the temperature metric is satellite-derived
   land-surface temperature, not air temperature.

9. If the source contains simulated data, clearly identify it
   as simulated at the beginning.

10. If you cannot preserve a statement accurately, keep its original
    wording instead of rewriting it.

Output a well-structured Markdown report.
"""

def get_api_key() -> str:
    return os.getenv("GROQ_API_KEY", "")


def extract_numbers(text: str) -> set:
    numbers = set()

    for match in NUM.findall(text):
        normalized = match

        # Normalize different minus characters
        for sign in "−–—‑‐‒﹣－":
            normalized = normalized.replace(sign, "-")

        # Remove thousands separators
        normalized = re.sub(r"[, \u00A0\u202F]", "", normalized)

        try:
            numbers.add(Decimal(normalized))
        except InvalidOperation:
            continue

    return numbers


def unsupported_numbers(original: str, generated: str) -> list:
    allowed = extract_numbers(original)
    generated_numbers = extract_numbers(generated)

    return sorted(
        str(x) for x in generated_numbers - allowed
    )


def _post(payload: dict, api_key: str, timeout: int) -> dict:
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {api_key}",
                                          "User-Agent": "uhi-mas/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def polish_report(report_md: str, api_key: str, model: str = DEFAULT_MODEL, post=None, timeout: int = 30) -> dict:
    """Returns {'ok', 'text', 'unsupported_numbers', 'error'}. Never raises; never includes the key."""
    if not api_key:
        return {"ok": False, "text": "", "unsupported_numbers": [], "error": "No API key provided."}
    payload = {"model": model, "temperature": 0.2,
               "messages": [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": report_md}]}
    try:
        data = (post or _post)(payload, api_key, timeout)
        text = data["choices"][0]["message"]["content"]
    except Exception as exc:  # noqa: BLE001 - network/API problems must not crash the app
        msg = str(exc).replace(api_key, "***")
        return {"ok": False, "text": "", "unsupported_numbers": [], "error": f"LLM call failed: {msg}"}
    return {"ok": True, "text": text, "unsupported_numbers": unsupported_numbers(report_md, text), "error": ""}
