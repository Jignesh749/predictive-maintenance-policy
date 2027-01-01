# Changelog

## 2027-01-01
- Policy simulation models repair lead time (`--lead-days`): a pump that fails between the alert and the planned repair costs the full failure cost. The alert threshold is tuned with the same delay.
- New `--lead-sweep` (0–60 days) in the report and README: no extra failures up to 7 days, first failures at 14 days, and predictive still 46% cheaper than the fixed calendar at a 60-day lead time.
- Alert-threshold grid extended down to 0.05% (long lead times hit the old 0.2% floor). Headline and ten-split results unchanged.

## 2026-12-23
- Risk model is now trained with inverse-sampling weights on the weekly healthy-day snapshots, so its scores are calibrated 30-day probabilities: mean prediction 9.0% → 5.5% (actual 5.4%), Brier 0.042 → 0.030, ECE 0.039 → 0.008, AUC unchanged.
- Hold-out report adds Brier score, expected calibration error and mean predicted risk, plus the unweighted model for comparison.
- Alert-threshold grid extended below 1% (the cost-optimal threshold hit the old grid's floor once scores were calibrated).
- New `--repeats` robustness check: the full pipeline on 10 pump splits. Predictive saving 80.7% on average (79.3–82.3%).
