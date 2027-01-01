import numpy as np
import pandas as pd

from pdm.data import generate
from pdm.cli import robustness
from pdm.model import (evaluate_risk, expected_calibration_error, features, label, optimal_age_replacement,
                       survival_baseline, train_risk_model)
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


def test_ece_is_zero_for_perfect_calibration_and_large_when_overconfident():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = rng.uniform(0, 1, 20000) < p
    assert expected_calibration_error(y, p) < 0.02
    assert expected_calibration_error(y, np.clip(p * 2, 0, 1)) > 0.15


def _split(n=150):
    assets, tele = generate(n)
    t = features(tele)
    y = label(t, assets)
    ids = assets.asset_id.to_numpy()
    tr, te = t.asset_id.isin(ids[: int(0.7 * n)]), t.asset_id.isin(ids[int(0.7 * n):])
    return t, y, tr, te


def test_sampling_weights_calibrate_risk_scores():
    t, y, tr, te = _split()
    w = evaluate_risk(train_risk_model(t[tr], y[tr]), t[te], y[te])
    u = evaluate_risk(train_risk_model(t[tr], y[tr], reweight=False), t[te], y[te])
    # snapshot sampling inflates scores; weights bring the mean prediction back to the base rate
    assert u["mean_predicted"] > 1.3 * u["base_rate"]
    assert abs(w["mean_predicted"] - w["base_rate"]) < abs(u["mean_predicted"] - u["base_rate"])
    assert w["brier"] < u["brier"]


def test_robustness_reports_every_split():
    assets, tele = generate(120)
    t = features(tele)
    r = robustness(assets, t, label(t, assets), 4000, 30000, repeats=2)
    assert r["repeats"] == 2 and len(r["per_split"]) == 2
    s = r["summary"]["predictive_saving"]
    assert s["min"] <= s["mean"] <= s["max"] < 1


def test_repair_lead_time_turns_late_alerts_into_failures():
    assets = pd.DataFrame({"asset_id": ["A", "B"], "life_days": [100, 200], "failed": [1, 1]})
    trig = pd.Series({"A": 90.0, "B": 150.0})
    same_day = simulate(trig, assets, cp=1, cf=10)
    delayed = simulate(trig, assets, cp=1, cf=10, lead_days=20)   # A's repair lands on day 110, after it failed
    assert (same_day["failures"], same_day["planned_repairs"]) == (0, 2)
    assert (delayed["failures"], delayed["planned_repairs"]) == (1, 1)
    # cost per pump-year: A runs to failure (100 d, cost 10), B repaired on day 170 (cost 1)
    assert delayed["cost_per_pump_year"] == round(11 / 270 * 365, 2)


def test_lead_time_sweep_runs_and_reports_each_lead():
    from pdm.cli import lead_time_sweep
    assets, tele = generate(120)
    t = features(tele)
    y = label(t, assets)
    rows = lead_time_sweep(assets, t, y, cp=4000, cf=30000, leads=[0, 30])
    assert [r["lead_days"] for r in rows] == [0, 30]
    assert all(0 <= r["failures"] <= assets.failed.sum() for r in rows)
