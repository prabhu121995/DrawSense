"""4D-inspired TOTO sets: numbers taken from the Singapore 4D draws of the last 30 days.

A third source next to the Validated model and the Full-history model. It does not use or change them.

How the numbers are found (the method from the client's Gemini notes and the Axis & Mirror charts):

1. Take every 4D draw of the 30 days before the TOTO draw (about 13 draws): all 23 numbers each (1st, 2nd,
   3rd, 10 starter, 10 consolation).
2. Split every 4D number into its front and back pairs: 8064 -> 80, 64.
3. Each pair counts as itself, as its axis number (0<->5, 1<->6, 2<->7, 3<->8, 4<->9: 64 -> 19) and as its
   mirror number (reversed: 64 -> 46). Only results in 1-49 are kept.
4. Every hit adds a weight: pair itself 1.0, axis or mirror 0.5; 1st/2nd/3rd prize x2; the newest 4D draw
   x1.0, falling evenly with age to x0.7 for a draw 30 days older.
5. Numbers are ranked by total weight (ties: smaller number first). The top 18 are the pool; sets are
   ranks 1-6, 7-12 and 13-18.

Every result also comes with a walk-forward backtest on the saved history: for each past TOTO draw the
sets are rebuilt from the 4D draws of the 30 days before it and compared with what random numbers would score.
"""
from __future__ import annotations

from math import comb

import pandas as pd

from .db import FOURD_COLS, read_fourd_csv
from .metrics import axis, mirror

DAYS = 30     # 4D draws of the last 30 days are used
N_FOURD = 3   # fewest 4D draws needed in that window
POOL = 18
SET_SIZE = 6
RECENCY = (1.0, 0.7)  # weight of the newest 4D draw, and of one DAYS older (linear in between)
TOP_PRIZES = {"first", "second", "third"}
TOP_WEIGHT = 2.0
VARIANT_WEIGHT = {"pair": 1.0, "axis": 0.5, "mirror": 0.5}
SOURCE = "fourd"
LABEL = "4D-inspired"


def _dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="mixed", errors="coerce")


def load_fourd(csv_path=None) -> pd.DataFrame:
    """4D draws, oldest first, with a parsed ``when`` column."""
    f = read_fourd_csv(csv_path)
    f = f.assign(when=_dates(f["draw_date"])).dropna(subset=["when"])
    return f.drop_duplicates("when", keep="last").sort_values("when").reset_index(drop=True)


def score_numbers(fourd_rows: pd.DataFrame) -> dict[int, float]:
    """Weight of every TOTO number 1-49 found in these 4D draws (rows oldest first)."""
    scores = {n: 0.0 for n in range(1, 50)}
    when = _dates(fourd_rows["when"] if "when" in fourd_rows else fourd_rows["draw_date"])
    age = ((when.max() - when).dt.days / DAYS).clip(0, 1).fillna(0).tolist()
    for a, r in zip(age, fourd_rows.itertuples(index=False)):
        rec = RECENCY[0] + (RECENCY[1] - RECENCY[0]) * a
        for c in FOURD_COLS:
            v = str(getattr(r, c, "") or "").strip()
            if len(v) != 4 or not v.isdigit():
                continue
            add_value(scores, v, rec * (TOP_WEIGHT if c in TOP_PRIZES else 1.0))
    return scores


def add_value(scores: dict[int, float], v: str, w: float = 1.0) -> None:
    """Add one 4-digit number: its front and back pairs, each as itself, its axis and its mirror."""
    for p in (v[:2], v[2:]):
        for kind, q in (("pair", p), ("axis", axis(p)), ("mirror", mirror(p))):
            n = int(q)
            if 1 <= n <= 49:
                scores[n] += w * VARIANT_WEIGHT[kind]


def parse_values(text: str) -> tuple[list[str], list[str]]:
    """Numbers typed as ``817, 230`` -> (["0817", "0230"], bad tokens). Up to 4 digits, padded like 4D."""
    good, bad = [], []
    for t in text.replace(";", ",").replace(" ", ",").split(","):
        t = t.strip()
        if not t:
            continue
        (good if t.isdigit() and len(t) <= 4 else bad).append(t.zfill(4) if t.isdigit() and len(t) <= 4 else t)
    return good, bad


def score_values(values: list[str]) -> dict[int, float]:
    """Weight of every TOTO number 1-49 from numbers the user typed in (all weighted the same)."""
    scores = {n: 0.0 for n in range(1, 50)}
    for v in values:
        add_value(scores, v)
    return scores


def rank(scores: dict[int, float]) -> list[int]:
    return sorted(scores, key=lambda n: (-scores[n], n))


def build_sets(order: list[int], pool: int = POOL) -> list[list[int]]:
    return [sorted(order[i:i + SET_SIZE]) for i in range(0, pool, SET_SIZE)]


def window_before(fourd: pd.DataFrame, when, days: int = DAYS) -> pd.DataFrame:
    """The 4D draws of the ``days`` days strictly before ``when`` (or up to the latest 4D draw when None)."""
    if when is None:
        f = fourd
        start = f["when"].max() - pd.Timedelta(days=days - 1) if len(f) else None
    else:
        f = fourd[fourd["when"] < pd.Timestamp(when)]
        start = pd.Timestamp(when) - pd.Timedelta(days=days)
    return f if start is None else f[f["when"] >= start]


def p_at_least(k: int, pool: int, drawn: int = 6, total: int = 49) -> float:
    """Chance that ``pool`` random numbers contain at least ``k`` of the ``drawn`` winning numbers."""
    return sum(comb(drawn, j) * comb(total - drawn, pool - j) for j in range(k, min(drawn, pool) + 1)) / comb(total, pool)


def backtest(draws: pd.DataFrame, fourd: pd.DataFrame) -> dict:
    """Walk-forward check over every TOTO draw that has at least ``N_FOURD`` 4D draws in the 30 days before it."""
    rows = []
    d = draws.assign(when=_dates(draws["draw_date"]))
    for r in d.itertuples(index=False):
        win = window_before(fourd, r.when)
        if len(win) < N_FOURD:
            continue
        order = rank(score_numbers(win))
        won = {int(getattr(r, f"n{k}")) for k in range(1, 7)}
        sets = build_sets(order)
        rows.append({"draw_date": r.when.date().isoformat(), "winning": sorted(won),
                     **{f"set{i + 1}_hits": len(won & set(s)) for i, s in enumerate(sets)},
                     "pool_hits": len(won & set(order[:POOL]))})
    df = pd.DataFrame(rows)
    if df.empty:
        return {"n_draws": 0, "table": df}
    exp_set, exp_pool = SET_SIZE * 6 / 49, POOL * 6 / 49
    return {
        "n_draws": len(df),
        "set1_hits_avg": float(df["set1_hits"].mean()), "set_hits_expected": exp_set,
        "set1_3plus": float((df["set1_hits"] >= 3).mean()), "set_3plus_expected": p_at_least(3, SET_SIZE),
        "pool_hits_avg": float(df["pool_hits"].mean()), "pool_hits_expected": exp_pool,
        "pool_3plus": float((df["pool_hits"] >= 3).mean()), "pool_3plus_expected": p_at_least(3, POOL),
        "table": df,
    }


def predict(draws: pd.DataFrame, fourd: pd.DataFrame | None = None) -> dict:
    """4D-inspired sets for the next TOTO draw, plus the walk-forward backtest."""
    fourd = load_fourd() if fourd is None else fourd
    win = window_before(fourd, None)
    if len(win) < N_FOURD:
        return {"ok": False, "reason": f"Needs {N_FOURD} 4D draws in the last {DAYS} days; found {len(win)}."}
    scores = score_numbers(win)
    order = rank(scores)
    sets = [{"rank": i + 1, "source": SOURCE, "numbers": s,
             "odd": sum(n % 2 for n in s), "even": sum(1 - n % 2 for n in s), "sum": sum(s)}
            for i, s in enumerate(build_sets(order))]
    return {
        "ok": True, "label": LABEL,
        "based_on_4d": [{"draw_date": r.when.date().isoformat(), "draw_number": r.draw_number,
                         "first": r.first, "second": r.second, "third": r.third} for r in win.itertuples()],
        "sets": sets,
        "pool": [{"rank": i + 1, "number": n, "weight": round(scores[n], 2)} for i, n in enumerate(order[:POOL])],
        "scores": scores,
        "backtest": backtest(draws, fourd),
    }
