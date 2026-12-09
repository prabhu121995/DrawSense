"""Strong numbers: 3 per set, agreement and Axis & Mirror links count, no look-ahead in the backtest."""
import pandas as pd

from toto_ml import strength
from tests.test_fourd_inspired import fourd_frame


def toto_draws(rows):
    return pd.DataFrame([{"draw_number": i + 1, "draw_date": d, **{f"n{k + 1}": n for k, n in enumerate(nums)},
                          "additional": 49} for i, (d, nums) in enumerate(rows)])


def test_linked_numbers_axis_and_mirror_in_range():
    assert strength.linked_numbers([14]) == {41}      # mirror 41; axis 69 out of range
    assert strength.linked_numbers([5]) == set()      # 05 -> axis 50, mirror 50: both out of range
    assert strength.linked_numbers([10]) == {1}       # mirror 01; axis 65 out of range
    assert strength.linked_numbers([3, 27]) == {30}   # 03 -> mirror 30; 27 -> 72 both ways: out of range


def test_three_strong_per_set_and_agreement_wins():
    draws = toto_draws([("2026-11-01", [1, 2, 3, 4, 5, 6]), ("2026-11-05", [7, 8, 9, 10, 11, 13])])
    fourd = {"ok": True, "scores": {n: float(50 - n) for n in range(1, 50)},
             "pool": [{"number": n} for n in range(1, 19)],
             "sets": [{"numbers": [1, 2, 3, 4, 5, 6]}, {"numbers": [20, 21, 22, 23, 24, 25]}]}
    model_sets = [[30, 31, 32, 33, 34, 6]]
    ranks = {n: n for n in range(1, 50)}
    m = strength.mark_final(draws, fourd, model_sets, ranks)
    assert all(len(s) == 3 for s in m["fourd"] + m["model"])
    assert 6 in m["model"][0]                       # only number of the model set also in the 4D pool
    assert 6 in m["top"]


def test_best_pick_is_three_with_starred_in_both_first():
    draws = toto_draws([("2026-11-01", [1, 2, 3, 4, 5, 6]), ("2026-11-05", [7, 8, 9, 10, 11, 13])])
    fourd = {"ok": True, "scores": {n: float(50 - n) for n in range(1, 50)},
             "pool": [{"number": n} for n in range(1, 19)],
             "sets": [{"numbers": [1, 2, 3, 4, 5, 6]}, {"numbers": [20, 21, 22, 23, 24, 25]}]}
    ranks = {n: n for n in range(1, 50)}
    m = strength.mark_final(draws, fourd, [[1, 2, 3, 40, 41, 42]], ranks)
    both = {n for s in m["model"] for n in s} & {n for s in m["fourd"] for n in s}
    assert len(m["best"]) == 3 and m["best_agree"] == len(both & set(m["best"])) >= 1
    assert set(m["best"][:m["best_agree"]]) <= both                          # agreed numbers come first
    m = strength.mark_final(draws, fourd, [[40, 41, 42, 43, 44, 45]], ranks)  # no overlap
    starred = {n for s in m["model"] + m["fourd"] for n in s}
    assert m["best_agree"] == 0 and len(m["best"]) == 3 and set(m["best"]) <= starred


def test_backtest_uses_only_earlier_data():
    f = fourd_frame(["2026-11-01", "2026-11-04", "2026-11-07", "2026-11-11"],
                    [["0102"], ["0304"], ["0506"], ["4748"]])
    draws = toto_draws([("2026-11-02", [20, 21, 22, 23, 24, 25]), ("2026-11-09", [1, 2, 3, 4, 5, 6])])
    b = strength.backtest(draws, f)
    assert b["n_draws"] == 1                        # the first draw has no 3 earlier 4D draws
    assert abs(b["strong_hits_expected"] - 18 / 49) < 1e-9
