"""Synthetic fleet of centrifugal pumps with daily telemetry.

Each pump has a hidden wear rate. Bearing wear grows non-linearly with age and
load; vibration and temperature respond to wear with sensor noise. A pump fails
when wear crosses a random tolerance. The observation window ends on a fixed
date, so some pumps are still running (right-censored), as in real CMMS data."""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate(n_assets: int = 500, horizon_days: int = 900, seed: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    tele, assets = [], []
    for a in range(n_assets):
        site = rng.choice(["Hamilton", "Sarnia", "Sudbury"])
        model = rng.choice(["P-200", "P-350"], p=[0.6, 0.4])
        rate = rng.lognormal(np.log(1.0 if model == "P-200" else 1.3), 0.6)  # install quality varies a lot
        tolerance = rng.normal(100, 12)
        start = int(rng.integers(0, 400))          # staggered installs
        days = np.arange(horizon_days - start)
        load = np.clip(0.7 + 0.15 * np.sin(days / 58 + rng.uniform(0, 6)) + rng.normal(0, 0.05, len(days)), 0.3, 1.1)
        wear = np.cumsum(rate * 0.09 * (1 + days / 220) * load ** 2 / 0.5)
        failed_idx = np.flatnonzero(wear >= tolerance)
        end = int(failed_idx[0]) if len(failed_idx) else len(days) - 1
        event = int(len(failed_idx) > 0)
        d = days[: end + 1]
        w = wear[: end + 1]
        vib = 2.0 + 0.045 * w + 0.00025 * w ** 2 + rng.normal(0, 0.35, len(d))          # mm/s RMS
        temp = 55 + 12 * load[: end + 1] + 0.08 * w + rng.normal(0, 1.5, len(d))        # °C bearing temp
        pressure = 6.0 - 0.006 * w + rng.normal(0, 0.15, len(d))                        # bar discharge
        tele.append(pd.DataFrame({"asset_id": f"PMP-{a:04d}", "age_days": d, "load": load[: end + 1].round(3),
                                  "vibration_rms": vib.round(3), "bearing_temp_c": temp.round(2), "discharge_bar": pressure.round(3)}))
        assets.append({"asset_id": f"PMP-{a:04d}", "site": site, "model": model, "life_days": end, "failed": event})
    return pd.DataFrame(assets), pd.concat(tele, ignore_index=True)
