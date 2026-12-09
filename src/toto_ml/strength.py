"""Strong numbers: the 3 strongest numbers inside every set of the final result.

Every TOTO number 1-49 gets a strength from four signals. Each signal is turned into a 0-1 rank among the 49
numbers (1 = best), so they can be added fairly:

    strength = 0.40 own + 0.30 agree + 0.20 recent + 0.10 link

* own     - the strength from the set's own source: its 4D weight for 4D-inspired sets, its model rank
            for history-model sets.
* agree   - 1 when the number is in both the 4D pool of 18 and the model's set numbers, else 0. Used only for the
            combined ``top``; the TOTO and 4D strong numbers are each picked on their own source (agree = 0).
* recent  - how often it was drawn in the last 20 TOTO draws (ties: drawn more recently).
* link    - 1 when it is the axis or mirror of a number in the last TOTO draw, else 0.

In each set the 3 numbers with the highest strength are marked strong (ties: smaller number first).
"""
from __future__ import annotations

import pandas as pd

from .fourd_inspired import N_FOURD, _dates, build_sets, rank, score_numbers, score_values, window_before
from .metrics import axis, mirror
from .prediction.predict import number_history_stats

N_STRONG = 3
N_GREEN = 2  # of each game's 3 strong numbers, the 2 strongest blink green
WEIGHTS = {"own": 0.40, "agree": 0.30, "recent": 0.20, "link": 0.10}
WINDOW = 20
NUMBERS = range(1, 50)


def pct_rank(values: dict[int, float]) -> dict[int, float]:
    """0-1 rank of every number (1 = highest value; equal values share the average rank)."""
    s = pd.Series(values, dtype=float).reindex(list(NUMBERS), fill_value=0.0)
    r = s.rank(method="average")
    return ((r - 1) / (len(s) - 1)).to_dict()


def linked_numbers(last_numbers) -> set[int]:
    """Axis and mirror numbers (1-49) of the numbers in the last TOTO draw."""
    out = set()
    for n in last_numbers:
        d = f"{int(n):02d}"
        out |= {int(x) for x in (axis(d), mirror(d)) if 1 <= int(x) <= 49}
    return out


def shared_signals(draws: pd.DataFrame, fourd_pool: set[int], model_numbers: set[int],
                   window: int = WINDOW) -> pd.DataFrame:
    """The signals that do not depend on the set's source. ``draws`` oldest first."""
    h = number_history_stats(draws, window).set_index("number")
    gap = h["draws_since_last"].fillna(len(draws)).astype(float)
    recent = pct_rank({n: h.loc[n, "recent_count"] - gap[n] / (10 * len(draws) + 1) for n in NUMBERS})
    link = linked_numbers([draws.iloc[-1][f"n{k}"] for k in range(1, 7)])
    both = fourd_pool & model_numbers if model_numbers else set()
    return pd.DataFrame({"number": list(NUMBERS),
                         "agree": [float(n in both) for n in NUMBERS],
                         "recent": [recent[n] for n in NUMBERS],
                         "recent_count": [int(h.loc[n, "recent_count"]) for n in NUMBERS],
                         "link": [float(n in link) for n in NUMBERS]}).set_index("number")


def strength(own: dict[int, float], shared: pd.DataFrame) -> dict[int, float]:
    o = pct_rank(own)
    w = WEIGHTS
    return {n: w["own"] * o[n] + w["agree"] * shared.loc[n, "agree"] + w["recent"] * shared.loc[n, "recent"]
            + w["link"] * shared.loc[n, "link"] for n in NUMBERS}


def pick_strong(numbers, st: dict[int, float], k: int = N_STRONG) -> list[int]:
    return sorted(sorted((int(n) for n in numbers), key=lambda n: (-st[n], n))[:k])


def reason(n: int, shared: pd.DataFrame, own_text: str) -> str:
    parts = [own_text]
    if shared.loc[n, "agree"]:
        parts.append("in both 4D and model")
    parts.append(f"drawn {shared.loc[n, 'recent_count']} of last {WINDOW}")
    if shared.loc[n, "link"]:
        parts.append("axis/mirror of last draw")
    return " · ".join(parts)


def mark_final(draws: pd.DataFrame, fourd_result: dict | None, model_sets: list[list[int]] | None,
               model_ranks: dict[int, int] | None) -> dict:
    """Strong numbers for the 4D-inspired sets and the history-model sets shown in the final result.

    ``fourd_result`` is ``fourd_inspired.predict`` output; ``model_ranks`` maps number -> model rank (1 = best).
    ``best`` (3 numbers) puts numbers ★ in both a TOTO set and a 4D set first, then the strongest other ★
    numbers; ``best_agree`` counts how many of them are ★ in both.
    Returns ``{"fourd": [...], "model": [...], "top": [...], "best": [...], "top_model": [...], "top_fourd": [...],
    "tips": {(source, n): text}, "strength": {(source, n): value}}``.
    """
    fourd_ok = bool(fourd_result and fourd_result.get("ok"))
    fourd_w = {int(n): float(v) for n, v in fourd_result["scores"].items()} if fourd_ok else {}
    fourd_pool = {int(p["number"]) for p in fourd_result["pool"]} if fourd_ok else set()
    model_numbers = {int(n) for s in (model_sets or []) for n in s}
    shared = shared_signals(draws, fourd_pool, model_numbers)
    alone = shared.assign(agree=0.0)  # each source on its own: no bonus for numbers the other source also picks
    out = {"fourd": [], "model": [], "tips": {}, "strength": {}}
    both: dict[int, float] = {}
    if fourd_ok:
        st4 = strength(fourd_w, alone)
        out["fourd"] = [pick_strong(s["numbers"], st4) for s in fourd_result["sets"]]
        st4_both = strength(fourd_w, shared)
        for s in fourd_result["sets"]:
            for n in s["numbers"]:
                out["tips"][("fourd", n)] = reason(n, shared, f"4D weight {fourd_w.get(n, 0):.2f}")
                out["strength"][("fourd", n)] = st4[n]
                both[n] = max(both.get(n, 0.0), st4_both[n])
    if model_sets and model_ranks:
        own_m = {n: -model_ranks.get(n, 50) for n in NUMBERS}
        stm = strength(own_m, alone)
        out["model"] = [pick_strong(s, stm) for s in model_sets]
        stm_both = strength(own_m, shared)
        for s in model_sets:
            for n in s:
                out["tips"][("model", int(n))] = reason(int(n), shared, f"model rank {model_ranks.get(int(n), '-')}")
                out["strength"][("model", int(n))] = stm[int(n)]
                both[int(n)] = max(both.get(int(n), 0.0), stm_both[int(n)])
    out["top"] = sorted(both, key=lambda n: (-both[n], n))[:N_STRONG]  # combined view, agreement counts
    # best picks (always 3 when possible): first the numbers ★ in a TOTO set AND a 4D set, then numbers ★ in
    # either one, then any number in the sets; strongest first (combined strength) inside each group
    starred = [{n for s in out[src] for n in s} for src in ("model", "fourd")]
    in_both = starred[0] & starred[1]
    groups = (in_both, (starred[0] | starred[1]) - in_both, set(both) - starred[0] - starred[1])
    out["best"] = [n for g in groups for n in sorted(g, key=lambda n: (-both[n], n))][:N_STRONG]
    out["best_agree"] = len(in_both & set(out["best"]))  # how many of the best are ★ in both sources
    for src in ("model", "fourd"):  # strongest 3 of each source on its own (TOTO model sets / 4D-inspired sets)
        own = {n: v for (s, n), v in out["strength"].items() if s == src}
        out[f"top_{src}"] = sorted(own, key=lambda n: (-own[n], n))[:N_STRONG]
        out[f"green_{src}"] = out[f"top_{src}"][:N_GREEN]  # the strongest 2 of the 3 gold: green blink
    return out


def my_numbers(draws: pd.DataFrame, values: list[str]) -> dict:
    """6 + 1 TOTO numbers from numbers the user typed in, worked out like the 4D-inspired sets.

    ``values`` are 4-digit strings (``fourd_inspired.parse_values``). The 6 heaviest numbers are the set and the
    7th is the additional; equal weights (also numbers not found at all) go to the stronger TOTO number. Of the
    6, the 2 strongest are ``green`` and the next one ``gold``.
    """
    w = score_values(values)
    shared = shared_signals(draws, set(), set())
    st = strength(w, shared)
    order = sorted(NUMBERS, key=lambda n: (-w[n], -st[n], n))
    six = sorted(order[:6])
    strong = sorted(six, key=lambda n: (-st[n], n))[:N_STRONG]
    return {"numbers": six, "additional": order[6], "green": strong[:N_GREEN], "gold": strong[N_GREEN:],
            "strong": strong, "from_input": sum(1 for n in order[:7] if w[n] > 0),
            "weights": w, "strength": st,
            "tips": {n: reason(n, shared, f"weight {w[n]:.2f}") for n in order[:7]}}


def backtest(draws: pd.DataFrame, fourd: pd.DataFrame, window: int = WINDOW) -> dict:
    """Walk-forward check of the strong 3 in each 4D-inspired set, using only what was known before each draw.

    The model's past rankings are not stored, so ``agree`` is left out here (0 for every number).
    """
    d = draws.assign(when=_dates(draws["draw_date"])).reset_index(drop=True)
    rows = []
    for i in range(1, len(d)):
        r = d.iloc[i]
        win = window_before(fourd, r["when"])
        if len(win) < N_FOURD:
            continue
        past = d.iloc[:i]
        scores = score_numbers(win)
        sets = build_sets(rank(scores))
        shared = shared_signals(past, set(), set(), window)
        st = strength(scores, shared)
        won = {int(r[f"n{k}"]) for k in range(1, 7)}
        strong = [pick_strong(s, st) for s in sets]
        rows.append({"draw_date": r["when"].date().isoformat(),
                     **{f"set{j + 1}_strong_hits": len(won & set(s)) for j, s in enumerate(strong)}})
    df = pd.DataFrame(rows)
    if df.empty:
        return {"n_draws": 0, "table": df}
    cols = [c for c in df.columns if c.endswith("_strong_hits")]
    return {"n_draws": len(df), "strong_hits_avg": float(df[cols].mean().mean()),
            "strong_hits_expected": N_STRONG * 6 / 49, "table": df}


__all__ = ["mark_final", "my_numbers", "backtest", "pick_strong", "strength", "shared_signals", "linked_numbers"]
