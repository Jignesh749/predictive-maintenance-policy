# Predictive Maintenance: From Sensor Data to a Cost-Optimal Policy

Predicts which industrial pumps will fail in the next 30 days from vibration, temperature and pressure telemetry. Then it answers the question plant managers actually ask: **does acting on the model save money compared with what we do today?**

## The problem

An unplanned pump failure at a refinery, mine or water plant costs far more than a planned repair: emergency labour, lost production, secondary damage. Plants usually either run equipment to failure or service it on a fixed calendar, which throws away healthy life. Many predictive-maintenance demos stop at "AUC = 0.96". This one carries the model through to a **maintenance decision and a dollar figure**, and uses proper survival analysis because most real equipment data is right-censored.

## What's inside

| Module | Purpose |
|---|---|
| `data.py` | 500 pumps across three Ontario sites with daily telemetry; hidden wear rate varies with model, install quality and load; failure when wear passes a random tolerance; observation window ends on a fixed date (18% still running = censored) |
| `model.py` | Rolling 7/30-day means and 30-day slopes of each sensor, vibration rise over each pump's own baseline; **Weibull and Kaplan–Meier survival fits with censoring**; classic **age-replacement optimisation**; gradient-boosted 30-day failure-risk model |
| `policy.py` | Replays held-out pump lives day by day under each strategy (renewal-reward cost per pump-year). Predictive alerts need two consecutive days above threshold to avoid dispatching a crew on one noisy reading |
| `cli.py` | Train / validation / test split **by pump**. The alert threshold is tuned on validation pumps by cost, not by F1 |

## Results (125 held-out pumps; planned repair $4,000, unplanned failure $30,000)

| Strategy | Failures | Planned repairs | Cost per pump-year | Saving |
|---|---|---|---|---|
| Run to failure | 103 | 0 | $19,052 | – |
| Fixed interval, every 240 days (Weibull-optimal) | 8 | 117 | $8,765 | 54% |
| **Predictive (30-day risk ≥ 0.03 for 2 days)** | **1** | 110 | **$3,603** | **81%** |

- Risk model on held-out pumps: ROC-AUC 0.967, average precision 0.63 (base rate 5.4%).
- The fixed schedule repairs pumps with a median 207 days of life left; predictive repairs leave ~100 days, so it wastes less healthy life *and* prevents more failures.
- **Why censoring matters:** averaging only the pumps that failed gives a 440-day life; the censoring-aware Weibull fit gives a 504-day mean time to failure. Ignoring still-running pumps would understate life by 13% and set the calendar too aggressively.
- The low alert threshold is deliberate. With failures costing 7.5× a planned job, the cost-optimal policy acts on modest risk. Change `--cost-failure` and the threshold re-tunes itself.

`reports/work_order_priority.csv` ranks the fleet by current 30-day failure risk for the maintenance planner.

## Run it

```bash
pip install -e ".[dev]"
predictive-maintenance-policy --assets 500 --cost-planned 4000 --cost-failure 30000
pytest -q
```

## Taking it to a real plant

Telemetry from a historian (OSIsoft PI, Ignition) or IoT hub maps straight onto the `asset_id, age_days, sensors…` schema. Failure dates and censoring come from the CMMS (SAP PM, Maximo) work-order history. The cost inputs are the conversation to have with the reliability engineer.

## Tech

Python · pandas · lifelines (Weibull, Kaplan–Meier) · SciPy · scikit-learn HistGradientBoosting · pytest · GitHub Actions
