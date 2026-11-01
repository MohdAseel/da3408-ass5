"""Tests for decide() with synthetic numbers.  Run:  pytest partB"""
import copy
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eta_mlflow import decide  # noqa: E402

PROD = {"mae": 10.0, "mae_rush": 12.0, "mae_rain": 11.0, "p95_ms": 4.0}
GOOD = {"mae": 9.0, "mae_rush": 11.0, "mae_rain": 10.0, "p95_ms": 5.0}


def cand(**changes):
    return {**GOOD, **changes}


def failing(result):
    return sorted(k for k, c in result["criteria"].items() if not c["pass"])


def test_clear_improvement_is_promoted():
    r = decide(PROD, GOOD)
    assert r["promote"] is True
    assert set(r["criteria"]) == {"mae_rel_gain", "p95_ms", "rush_slice_rel_regression",
                                  "rain_slice_rel_regression"}
    assert r["criteria"]["mae_rel_gain"]["value"] == pytest.approx(0.10)


def test_identical_models_are_not_promoted():
    r = decide(PROD, dict(PROD))
    assert r["promote"] is False
    assert failing(r) == ["mae_rel_gain"]


@pytest.mark.parametrize("cand_mae, promote", [
    (9.70, True),      # gain exactly 3 %  -> "at least" includes the boundary
    (9.69, True),      # 3.1 %, just inside
    (9.71, False),     # 2.9 %, just outside
])
def test_mae_gain_boundary(cand_mae, promote):
    assert decide(PROD, cand(mae=cand_mae))["promote"] is promote


@pytest.mark.parametrize("p95, promote", [(10.0, True), (9.99, True), (10.01, False)])
def test_latency_boundary(p95, promote):
    r = decide(PROD, cand(p95_ms=p95))
    assert r["promote"] is promote
    if not promote:
        assert failing(r) == ["p95_ms"]


@pytest.mark.parametrize("slice_key, crit", [("mae_rush", "rush_slice_rel_regression"),
                                             ("mae_rain", "rain_slice_rel_regression")])
@pytest.mark.parametrize("factor, promote", [(1.05, True), (1.049, True), (1.051, False)])
def test_slice_regression_boundary(slice_key, crit, factor, promote):
    # overall MAE improves a lot, but one slice gets worse than prod by `factor`
    r = decide(PROD, cand(**{slice_key: PROD[slice_key] * factor}))
    assert r["promote"] is promote
    if not promote:
        assert failing(r) == [crit]


def test_good_overall_but_bad_slice_is_blocked():
    r = decide(PROD, cand(mae=5.0, mae_rain=20.0))
    assert r["promote"] is False and failing(r) == ["rain_slice_rel_regression"]


def test_custom_thresholds_are_used():
    assert decide(PROD, GOOD)["promote"] is True
    assert decide(PROD, GOOD, min_rel_gain=0.60)["promote"] is False
    assert decide(PROD, cand(p95_ms=20), max_p95_ms=25)["promote"] is True
    assert decide(PROD, cand(mae_rush=13.0), max_slice_regression=0.10)["promote"] is True


def test_several_failures_are_all_reported():
    r = decide(PROD, {"mae": 11.0, "mae_rush": 20.0, "mae_rain": 20.0, "p95_ms": 50.0})
    assert r["promote"] is False
    assert failing(r) == ["mae_rel_gain", "p95_ms", "rain_slice_rel_regression",
                          "rush_slice_rel_regression"]


def test_nan_metric_fails_closed():
    assert decide(PROD, cand(mae=math.nan))["promote"] is False
    assert decide(PROD, cand(p95_ms=math.nan))["promote"] is False


def test_decide_is_pure():
    p, c = copy.deepcopy(PROD), copy.deepcopy(GOOD)
    first = decide(p, c)
    assert p == PROD and c == GOOD                 # inputs not mutated
    assert decide(p, c) == first                   # same inputs, same output
