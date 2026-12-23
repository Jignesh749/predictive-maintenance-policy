"""Features, survival baseline and a near-term failure-risk model."""
from __future__ import annotations

from math import gamma

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter, WeibullFitter
from scipy.integrate import quad
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

HORIZON = 30  # predict failure within the next month (time to order parts and book a crew)
SIGNALS = ["vibration_rms", "bearing_temp_c", "discharge_bar"]


def features(tele: pd.DataFrame) -> pd.DataFrame:
    t = tele.sort_values(["asset_id", "age_days"]).copy()
    g = t.groupby("asset_id")
    for s in SIGNALS:
        t[f"{s}_ma7"] = g[s].transform(lambda x: x.rolling(7, min_periods=1).mean())
        t[f"{s}_ma30"] = g[s].transform(lambda x: x.rolling(30, min_periods=1).mean())
        t[f"{s}_slope30"] = (t[f"{s}_ma7"] - g[f"{s}_ma7"].shift(30)).fillna(0) / 30
    t["vib_over_baseline"] = t["vibration_rms_ma7"] - g["vibration_rms"].transform(lambda x: x.iloc[:30].mean())
    t["load_ma30"] = g["load"].transform(lambda x: x.rolling(30, min_periods=1).mean())
    return t


def label(t: pd.DataFrame, assets: pd.DataFrame) -> pd.Series:
    a = assets.set_index("asset_id")
    life, failed = t["asset_id"].map(a["life_days"]), t["asset_id"].map(a["failed"])
    return ((failed == 1) & (life - t["age_days"] <= HORIZON)).astype(int)


def feature_cols(t: pd.DataFrame) -> list[str]:
    sig = [c for c in t.columns if c.startswith(tuple(SIGNALS)) and c.endswith(("_ma7", "_ma30", "_slope30"))]
    return ["age_days", "load", "load_ma30", "vib_over_baseline"] + sig


SNAPSHOT_EVERY = 7


def train_risk_model(t: pd.DataFrame, y: pd.Series, seed: int = 0, reweight: bool = True):
    """Gradient-boosted 30-day failure risk.

    Training uses weekly snapshots of healthy days but every pre-failure day, which keeps
    it fast and reduces autocorrelation. That sampling over-represents failures about 7x,
    so without correction the model reports inflated probabilities. ``reweight`` gives
    each sampled healthy day a weight of 1 / sampling rate, so the scores are calibrated
    30-day probabilities a planner can read at face value."""
    cols = feature_cols(t)
    m = (t["age_days"] % SNAPSHOT_EVERY == 0) | (y == 1)
    w = np.where(y[m] == 1, 1.0, float(SNAPSHOT_EVERY)) if reweight else None
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=seed)
    clf.fit(t.loc[m, cols], y[m], sample_weight=w)
    return clf


def expected_calibration_error(y, p, bins: int = 10) -> float:
    """Mean |observed rate - mean prediction| over equal-count bins, weighted by bin size."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), bins, labels=False)
    g = df.groupby("bin").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((g["n"] * (g["y"] - g["p"]).abs()).sum() / g["n"].sum())


def evaluate_risk(clf, t: pd.DataFrame, y: pd.Series) -> dict:
    p = clf.predict_proba(t[feature_cols(t)])[:, 1]
    return {"auc": round(roc_auc_score(y, p), 4), "avg_precision": round(average_precision_score(y, p), 4),
            "base_rate": round(float(y.mean()), 4), "mean_predicted": round(float(p.mean()), 4),
            "brier": round(brier_score_loss(y, p), 4), "ece": round(expected_calibration_error(y, p), 4)}


def survival_baseline(assets: pd.DataFrame) -> dict:
    """Weibull fit with right-censoring — the reliability-engineering view of the fleet."""
    wf = WeibullFitter().fit(assets["life_days"].clip(lower=1), assets["failed"])
    km = KaplanMeierFitter().fit(assets["life_days"], assets["failed"])
    naive_mean = assets.loc[assets.failed == 1, "life_days"].mean()
    return {"weibull": wf, "km_median_days": float(km.median_survival_time_), "weibull_shape": float(wf.rho_),
            "weibull_scale": float(wf.lambda_), "weibull_mttf_days": float(wf.lambda_ * gamma(1 + 1 / wf.rho_)),
            "naive_mean_of_failures_only": float(naive_mean)}


def optimal_age_replacement(wf, cost_planned: float, cost_failure: float) -> tuple[int, float]:
    """Classic age-replacement policy: replace at age T or at failure, minimising
    long-run cost per day = (Cp R(T) + Cf (1 - R(T))) / ∫0^T R(t) dt."""
    R = lambda x: float(wf.survival_function_at_times(x).iloc[0])
    best = (None, np.inf)
    for T in range(30, 1200, 10):
        rate = (cost_planned * R(T) + cost_failure * (1 - R(T))) / quad(R, 0, T, limit=100)[0]
        if rate < best[1]:
            best = (T, rate)
    return best
