"""Work out which vehicle a question is about, and prefer manuals for that vehicle.

Soft matching, not a hard filter: manuals for the right make/model get a score
bonus (and the closest year gets the biggest one), but a manual for a nearby
year still ranks if it is the best we have. When the exact year isn't in the
corpus the caller gets a notice to show the user.
"""
import json
import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

CATALOG = Path(__file__).resolve().parent.parent / "data" / "catalog.json"

# (make, model) as written in catalog.json -> phrases that mean it in a question.
# Longest phrase wins, so "v8 vantage" is taken before "vantage".
ALIASES: dict[tuple[str, str], list[str]] = {
    ("Mercedes-AMG", "GT Black Series"): ["gt black series", "amg gt black series", "black series"],
    ("Mercedes-AMG", "GT 4-Door"): ["gt 4-door", "gt 4 door", "gt four-door", "gt 43", "4-door coupe"],
    ("Mercedes-AMG", "GT"): ["amg gt", "mercedes gt", "mercedes-amg gt", "gt c", "gt r", "gt s"],
    ("Mercedes-AMG", "S-Class"): ["s-class", "s class", "s63", "s 63"],
    ("Aston Martin", "V8 Vantage"): ["v8 vantage"],
    ("Aston Martin", "Vantage"): ["vantage"],
    ("Aston Martin", "Vanquish"): ["vanquish"],
    ("Genesis", "G80"): ["g80"],
    ("Genesis", "G90"): ["g90"],
    ("Porsche", "911 GT3 RS"): ["gt3 rs", "gt3rs"],
    ("Porsche", "911 Turbo / GT3 RS"): ["911 turbo", "turbo s"],
    ("Porsche", "911"): ["911", "porsche 992", "porsche 991"],
}
MAKE_WORDS = {"mercedes": "Mercedes-AMG", "amg": "Mercedes-AMG", "aston": "Aston Martin",
              "porsche": "Porsche", "genesis": "Genesis"}
YEAR = re.compile(r"\b((?:19|20)\d{2})\b")


@dataclass(frozen=True)
class RerankWeights:
    make: float = 0.05
    model: float = 0.10
    year_exact: float = 0.10
    year_per_step: float = 0.02   # penalty per year of distance when model matches...
    year_max_penalty: float = 0.10  # capped here
    pool_k: int = 20              # candidates fetched per search (global + vehicle-filtered)


@cache
def corpus_years() -> dict[tuple[str, str], list[int]]:
    """(make, model) -> sorted manual years actually in the corpus."""
    out: dict[tuple[str, str], set[int]] = {}
    for meta in json.loads(CATALOG.read_text()).values():
        out.setdefault((meta["make"], meta["model"]), set()).add(meta["year"])
    return {k: sorted(v) for k, v in out.items()}


def parse_vehicle(question: str) -> dict:
    """Best-effort {make, model, year} from free text. Missing parts are None."""
    q = question.lower()
    year = None
    if m := YEAR.search(q):
        year = int(m.group(1))

    known = set(corpus_years())
    phrases = sorted(((p, key) for key, ps in ALIASES.items() if key in known for p in ps),
                     key=lambda x: -len(x[0]))
    make = model = None
    for phrase, (mk, md) in phrases:
        pat = r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])"
        if re.search(pat, q):
            make, model = mk, md
            break
    if make is None:  # make only ("my Porsche", "Aston Martin")
        for w, mk in MAKE_WORDS.items():
            if re.search(r"(?<![a-z])" + w, q):
                make = mk
                break
    return {"make": make, "model": model, "year": year}


def rerank(hits: list[dict], vehicle: dict, w: RerankWeights = RerankWeights()) -> list[dict]:
    """Re-order candidates by similarity plus a bonus for matching the vehicle."""
    if not (vehicle.get("make") or vehicle.get("model")):
        return hits
    out = []
    for h in hits:
        bonus = 0.0
        make_ok = vehicle.get("make") == h.get("make")
        model_ok = make_ok and vehicle.get("model") == h.get("model")
        if make_ok:
            bonus += w.make
        if model_ok:
            bonus += w.model
            if vehicle.get("year") and h.get("year"):
                d = abs(vehicle["year"] - h["year"])
                bonus += w.year_exact if d == 0 else -min(w.year_per_step * d, w.year_max_penalty)
        out.append({**h, "adj_score": round(h["score"] + bonus, 4)})
    return sorted(out, key=lambda h: -h["adj_score"])


def year_notice(vehicle: dict, hits: list[dict]) -> dict | None:
    """Tell the user when the manuals used are not for their exact year/vehicle."""
    year, make, model = vehicle.get("year"), vehicle.get("make"), vehicle.get("model")
    if not (year and model):
        return None
    same = [h for h in hits if h.get("make") == make and h.get("model") == model]
    label = f"{year} {make} {model}"
    if not same:
        years = corpus_years().get((make, model))
        return {"kind": "no_matching_manual", "matched_years": [],
                "text": f"None of the passages found are from a {label} manual"
                        + (f" (I have {', '.join(map(str, years))})." if years else ".")
                        + " Treat this answer as unreliable and check an official source."}
    matched = sorted({h["year"] for h in same})
    if year in matched:
        return None
    nearest = min(matched, key=lambda y: (abs(y - year), y))
    return {"kind": "year_mismatch", "matched_years": matched, "nearest_year": nearest,
            "text": f"I don't have a {year} manual for the {make} {model}; this answer comes from the "
                    f"{', '.join(map(str, matched))} manual. Details can differ between years, so please "
                    f"confirm with your dealer or an official source."}
