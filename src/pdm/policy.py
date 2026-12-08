"""Compare maintenance strategies on held-out pumps using renewal-reward cost per pump-year.

Each pump life is replayed day by day. A policy may intervene (planned repair,
cost Cp) before the pump fails; otherwise the failure costs Cf (emergency
repair, lost production, possible secondary damage)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate(trigger_day: pd.Series, assets: pd.DataFrame, cp: float, cf: float) -> dict:
    """trigger_day: first age at which the policy would intervene (NaN = never)."""
    a = assets.set_index("asset_id").join(trigger_day.rename("trigger"))
    planned = a["trigger"].notna() & (a["trigger"] < a["life_days"])
    failures = (~planned) & (a["failed"] == 1)
    days = np.where(planned, a["trigger"], a["life_days"]).sum()
    cost = planned.sum() * cp + failures.sum() * cf
    wasted_life = (a.loc[planned & (a.failed == 1), "life_days"] - a.loc[planned & (a.failed == 1), "trigger"]).median()
    return {"failures": int(failures.sum()), "planned_repairs": int(planned.sum()),
            "cost_per_pump_year": round(cost / days * 365, 2),
            "median_days_of_life_left_at_repair": None if np.isnan(wasted_life) else float(wasted_life)}


def run_to_failure(assets):
    return pd.Series(np.nan, index=assets["asset_id"])


def fixed_interval(assets, T: int):
    return pd.Series(float(T), index=assets["asset_id"])


def predictive(t: pd.DataFrame, proba: np.ndarray, threshold: float, persistence: int = 2):
    """Intervene on the first day risk has exceeded the threshold `persistence` days in a row
    (filters single noisy readings that would otherwise trigger an unnecessary crew dispatch)."""
    x = t[["asset_id", "age_days"]].assign(hit=(proba >= threshold).astype(int))
    x["run"] = x.groupby("asset_id")["hit"].transform(lambda h: h.rolling(persistence, min_periods=persistence).sum())
    first = x[x["run"] >= persistence].groupby("asset_id")["age_days"].min()
    return first.reindex(t["asset_id"].unique())
