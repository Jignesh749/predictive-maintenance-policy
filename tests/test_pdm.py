import numpy as np
import pandas as pd

from pdm.data import generate
from pdm.model import features, label, optimal_age_replacement, survival_baseline
from pdm.policy import predictive, simulate


def test_generator_has_failures_and_censoring():
    assets, tele = generate(80)
    assert 0 < assets.failed.mean() < 1
    assert (tele.groupby("asset_id").size() == assets.set_index("asset_id").life_days + 1).all()


def test_vibration_rises_before_failure():
    assets, tele = generate(80)
    f = features(tele)
    failed = assets[assets.failed == 1].asset_id
    early = f[f.asset_id.isin(failed) & (f.age_days == 30)].vibration_rms_ma7.mean()
    last = f[f.asset_id.isin(failed)].groupby("asset_id").tail(1).vibration_rms_ma7.mean()
    assert last > early * 1.5


def test_label_marks_only_final_horizon():
    assets = pd.DataFrame({"asset_id": ["A", "B"], "life_days": [100, 100], "failed": [1, 0]})
    t = pd.DataFrame({"asset_id": ["A"] * 101 + ["B"] * 101, "age_days": list(range(101)) * 2})
    y = label(t, assets)
    assert y[:101].sum() == 31 and y[101:].sum() == 0   # days 70..100 for the failed pump, none for censored


def test_censoring_matters():
    assets, _ = generate(200)
    s = survival_baseline(assets)
    assert s["weibull_mttf_days"] > s["naive_mean_of_failures_only"]   # ignoring censored pumps understates life


def test_policy_simulation_accounting():
    assets = pd.DataFrame({"asset_id": ["A", "B"], "life_days": [100, 200], "failed": [1, 1]})
    r = simulate(pd.Series({"A": 90.0, "B": np.nan}), assets, cp=1000, cf=10000)
    assert r["planned_repairs"] == 1 and r["failures"] == 1
    assert r["cost_per_pump_year"] == round(11000 / 290 * 365, 2)


def test_predictive_trigger_needs_persistence():
    t = pd.DataFrame({"asset_id": ["A"] * 5, "age_days": range(5)})
    assert predictive(t, np.array([0.9, 0.1, 0.9, 0.9, 0.1]), 0.5).loc["A"] == 3


def test_age_replacement_interval_is_finite():
    assets, _ = generate(150)
    T, rate = optimal_age_replacement(survival_baseline(assets)["weibull"], 4000, 30000)
    assert 30 < T < 1200 and rate > 0
