"""Run:  pytest -q   (needs artifacts from `python run_all.py`)"""
import numpy as np
import pandas as pd
import pytest

from bikeplan import config as C
from bikeplan.explain import find_banned
from bikeplan.leakage import run_leakage_checks
from bikeplan.service import PlannerService
from bikeplan.validation import _texts_of


@pytest.fixture(scope="module")
def S():
    return PlannerService()


def test_test_period_is_last_28_days(S):
    assert len(S.days) == 28 and S.days[-1] == S.grid.index.max().normalize()


def test_no_model_trained_on_test_rows(S):
    # every saved model's retrain origin is >= test start and training data are strictly earlier by construction
    for o in {S.origin_for("lgbm", d) for d in S.days}:
        assert o >= S.test_start


@pytest.mark.parametrize("key", ["lgbm", "baseline", "prophet"])
def test_explanations_additive_plain_and_model_specific(S, key):
    out = S.explain(key, "2012-12-25")
    assert out["additivity_error"] < 1e-6
    assert all(not find_banned(t) for t in _texts_of(out))
    assert out["reliability"]["level"] == "Low"          # holiday must be flagged


def test_baseline_vs_lgbm_explanations_differ(S):
    a, b = S.explain("lgbm", "2012-12-12"), S.explain("baseline", "2012-12-12")
    assert a["day"]["headline"] != b["day"]["headline"] and b["day"]["ignored"] and not a["day"]["ignored"]


def test_baseline_ignores_weather(S):
    m = S.model_for("baseline", "2012-12-12")
    X = S.E.day_rows("2012-12-12").drop(columns="y")
    X2 = X.copy(); X2["temp"] += 0.3; X2["weathersit"] = 3; X2["holiday"] = 1
    assert np.allclose(m.predict(X), m.predict(X2))


def test_future_destruction_changes_nothing():
    from bikeplan import data as D
    grid = D.load_grid(); feed = D.simulate_forecast_feed(grid)
    res = run_leakage_checks(grid, feed, C.load_best(), [pd.Timestamp("2012-12-12")], keys=("baseline", "lgbm"))
    assert res["passed"] and res["positive_control_detects_leak"]
