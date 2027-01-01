"""Train on part of the fleet, then compare run-to-failure, fixed-interval and predictive maintenance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import generate
from .model import (HORIZON, evaluate_risk, feature_cols, features, label, optimal_age_replacement,
                    survival_baseline, train_risk_model)
from .policy import fixed_interval, predictive, run_to_failure, simulate


THRESHOLDS = np.round(np.concatenate([[0.0005, 0.001, 0.002, 0.005], np.arange(0.01, 0.1, 0.01), np.arange(0.1, 0.8, 0.05)]), 3)


def run(assets, t, y, cp: float, cf: float, split_seed: int = 1, reweight: bool = True, lead_days: int = 0) -> dict:
    """One train / validation / test split by pump: fit, tune the alert threshold on
    validation pumps by cost, and score every strategy on the held-out pumps.

    ``lead_days`` is the delay from a predictive alert to the repair. The threshold is
    tuned with the same delay, so a longer lead time makes the policy alert earlier.
    The fixed interval is booked in advance and is not delayed."""
    rng = np.random.default_rng(split_seed)
    ids = assets["asset_id"].to_numpy().copy()
    rng.shuffle(ids)
    tr_ids, va_ids, te_ids = np.split(ids, [int(0.6 * len(ids)), int(0.75 * len(ids))])
    tr, va, te = (t["asset_id"].isin(s) for s in (tr_ids, va_ids, te_ids))
    clf = train_risk_model(t[tr], y[tr], reweight=reweight)
    risk = evaluate_risk(clf, t[te], y[te])

    surv = survival_baseline(assets[assets.asset_id.isin(tr_ids)])
    T_opt, _ = optimal_age_replacement(surv["weibull"], cp, cf)

    # choose the alert threshold on validation pumps by expected cost
    pv = clf.predict_proba(t.loc[va, feature_cols(t)])[:, 1]
    va_assets = assets[assets.asset_id.isin(va_ids)]
    grid = {th: simulate(predictive(t[va], pv, th), va_assets, cp, cf, lead_days)["cost_per_pump_year"] for th in THRESHOLDS}
    th = float(min(grid, key=grid.get))

    te_assets = assets[assets.asset_id.isin(te_ids)]
    pt = clf.predict_proba(t.loc[te, feature_cols(t)])[:, 1]
    results = {
        "run_to_failure": simulate(run_to_failure(te_assets), te_assets, cp, cf),
        f"fixed_interval_{T_opt}d (Weibull-optimal)": simulate(fixed_interval(te_assets, T_opt), te_assets, cp, cf),
        f"predictive (p>={th:g} for 2 days)": simulate(predictive(t[te], pt, th), te_assets, cp, cf, lead_days),
    }
    base = results["run_to_failure"]["cost_per_pump_year"]
    for r in results.values():
        r["saving_vs_run_to_failure"] = f"{1 - r['cost_per_pump_year'] / base:.0%}"
    return {"clf": clf, "te": te, "surv": surv, "risk": risk, "results": results, "threshold": th, "T_opt": T_opt}


def robustness(assets, t, y, cp: float, cf: float, repeats: int) -> dict:
    """Re-run the whole pipeline on `repeats` different pump splits. One held-out set of
    125 pumps is small, so a single headline saving can be luck."""
    rows = []
    for seed in range(1, repeats + 1):
        r = run(assets, t, y, cp, cf, split_seed=seed)
        rtf, fixed, pred = r["results"].values()
        rows.append({"split_seed": seed, "auc": r["risk"]["auc"], "brier": r["risk"]["brier"], "threshold": r["threshold"],
                     "fixed_interval_days": r["T_opt"],
                     "fixed_saving": 1 - fixed["cost_per_pump_year"] / rtf["cost_per_pump_year"],
                     "predictive_saving": 1 - pred["cost_per_pump_year"] / rtf["cost_per_pump_year"],
                     "predictive_extra_saving_vs_fixed": 1 - pred["cost_per_pump_year"] / fixed["cost_per_pump_year"],
                     "predictive_failures": pred["failures"]})
    df = pd.DataFrame(rows)
    summary = {c: {"mean": round(float(df[c].mean()), 4), "min": round(float(df[c].min()), 4), "max": round(float(df[c].max()), 4)}
               for c in df.columns if c != "split_seed"}
    return {"repeats": repeats, "summary": summary, "per_split": df.round(4).to_dict(orient="records")}


def lead_time_sweep(assets, t, y, cp: float, cf: float, leads: list[int], split_seed: int = 1) -> list[dict]:
    """Predictive policy when the repair happens `lead` days after the alert.
    The headline assumes a same-day repair; real plants need days to weeks."""
    rows = []
    for lead in leads:
        r = run(assets, t, y, cp, cf, split_seed=split_seed, lead_days=lead)
        rtf, fixed, pred = r["results"].values()
        rows.append({"lead_days": lead, "threshold": r["threshold"], "failures": pred["failures"],
                     "planned_repairs": pred["planned_repairs"], "cost_per_pump_year": pred["cost_per_pump_year"],
                     "saving_vs_run_to_failure": round(1 - pred["cost_per_pump_year"] / rtf["cost_per_pump_year"], 4),
                     "saving_vs_fixed_interval": round(1 - pred["cost_per_pump_year"] / fixed["cost_per_pump_year"], 4),
                     "median_days_of_life_left_at_repair": pred["median_days_of_life_left_at_repair"]})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets", type=int, default=500)
    ap.add_argument("--cost-planned", type=float, default=4_000, help="planned bearing/seal job, CAD")
    ap.add_argument("--cost-failure", type=float, default=30_000, help="unplanned failure incl. downtime, CAD")
    ap.add_argument("--repeats", type=int, default=10, help="pump splits for the robustness check (0 to skip)")
    ap.add_argument("--lead-days", type=int, default=0, help="days from a predictive alert to the repair")
    ap.add_argument("--lead-sweep", default="0,7,14,30,45,60", help="comma-separated lead times to compare ('' to skip)")
    ap.add_argument("--out", default="reports")
    a = ap.parse_args(argv)
    cp, cf = a.cost_planned, a.cost_failure

    assets, tele = generate(a.assets)
    t = features(tele)
    y = label(t, assets)
    main_run = run(assets, t, y, cp, cf, split_seed=1, lead_days=a.lead_days)
    unweighted = run(assets, t, y, cp, cf, split_seed=1, reweight=False)["risk"]
    clf, te, surv = main_run["clf"], main_run["te"], main_run["surv"]

    report = {
        "fleet": {"pumps": len(assets), "failed_in_window": int(assets.failed.sum()), "censored": int((assets.failed == 0).sum())},
        "survival": {k: round(v, 1) for k, v in surv.items() if k != "weibull"},
        f"risk_model_{HORIZON}d_holdout": main_run["risk"],
        f"risk_model_{HORIZON}d_holdout_without_sampling_weights": unweighted,
        "policies_on_holdout_pumps": main_run["results"],
    }
    if a.lead_sweep:
        report["predictive_vs_repair_lead_time"] = lead_time_sweep(assets, t, y, cp, cf, [int(x) for x in a.lead_sweep.split(",")])
    if a.repeats:
        report["robustness_across_splits"] = robustness(assets, t, y, cp, cf, a.repeats)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    latest = t[te].groupby("asset_id").tail(1)
    latest.assign(fail_risk_30d=clf.predict_proba(latest[feature_cols(t)])[:, 1]).sort_values("fail_risk_30d", ascending=False) \
        [["asset_id", "age_days", "vibration_rms_ma7", "bearing_temp_c_ma7", "fail_risk_30d"]].round(3).to_csv(out / "work_order_priority.csv", index=False)
    printable = {k: v for k, v in report.items() if k != "robustness_across_splits"}
    if a.repeats:
        printable["robustness_across_splits"] = report["robustness_across_splits"]["summary"]
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
