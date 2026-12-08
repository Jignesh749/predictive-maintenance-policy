"""Train on part of the fleet, then compare run-to-failure, fixed-interval and predictive maintenance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import generate
from .model import (HORIZON, evaluate_risk, feature_cols, features, label, optimal_age_replacement,
                    survival_baseline, train_risk_model)
from .policy import fixed_interval, predictive, run_to_failure, simulate


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", type=int, default=500)
    ap.add_argument("--cost-planned", type=float, default=4_000, help="planned bearing/seal job, CAD")
    ap.add_argument("--cost-failure", type=float, default=30_000, help="unplanned failure incl. downtime, CAD")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)
    cp, cf = a.cost_planned, a.cost_failure

    assets, tele = generate(a.assets)
    rng = np.random.default_rng(1)
    ids = assets["asset_id"].to_numpy().copy()
    rng.shuffle(ids)
    tr_ids, va_ids, te_ids = np.split(ids, [int(0.6 * len(ids)), int(0.75 * len(ids))])

    t = features(tele)
    y = label(t, assets)
    tr, va, te = (t["asset_id"].isin(s) for s in (tr_ids, va_ids, te_ids))
    clf = train_risk_model(t[tr], y[tr])
    risk = evaluate_risk(clf, t[te], y[te])

    surv = survival_baseline(assets[assets.asset_id.isin(tr_ids)])
    T_opt, _ = optimal_age_replacement(surv["weibull"], cp, cf)

    # choose the alert threshold on validation pumps by expected cost
    pv = clf.predict_proba(t.loc[va, feature_cols(t)])[:, 1]
    va_assets = assets[assets.asset_id.isin(va_ids)]
    grid = {th: simulate(predictive(t[va], pv, th), va_assets, cp, cf)["cost_per_pump_year"] for th in np.round(np.concatenate([np.arange(0.01, 0.1, 0.01), np.arange(0.1, 0.8, 0.05)]), 2)}
    th = float(min(grid, key=grid.get))

    te_assets = assets[assets.asset_id.isin(te_ids)]
    pt = clf.predict_proba(t.loc[te, feature_cols(t)])[:, 1]
    results = {
        "run_to_failure": simulate(run_to_failure(te_assets), te_assets, cp, cf),
        f"fixed_interval_{T_opt}d (Weibull-optimal)": simulate(fixed_interval(te_assets, T_opt), te_assets, cp, cf),
        f"predictive (p>={th:.2f} for 2 days)": simulate(predictive(t[te], pt, th), te_assets, cp, cf),
    }
    base = results["run_to_failure"]["cost_per_pump_year"]
    for r in results.values():
        r["saving_vs_run_to_failure"] = f"{1 - r['cost_per_pump_year'] / base:.0%}"

    report = {
        "fleet": {"pumps": len(assets), "failed_in_window": int(assets.failed.sum()), "censored": int((assets.failed == 0).sum())},
        "survival": {k: round(v, 1) for k, v in surv.items() if k != "weibull"},
        f"risk_model_{HORIZON}d_holdout": risk,
        "policies_on_holdout_pumps": results,
    }
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    latest = t[te].groupby("asset_id").tail(1)
    latest.assign(fail_risk_30d=clf.predict_proba(latest[feature_cols(t)])[:, 1]).sort_values("fail_risk_30d", ascending=False) \
        [["asset_id", "age_days", "vibration_rms_ma7", "bearing_temp_c_ma7", "fail_risk_30d"]].round(3).to_csv(out / "work_order_priority.csv", index=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
