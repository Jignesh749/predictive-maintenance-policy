# Changelog

## 2026-12-23
- Risk model is now trained with inverse-sampling weights on the weekly healthy-day snapshots, so its scores are calibrated 30-day probabilities: mean prediction 9.0% → 5.5% (actual 5.4%), Brier 0.042 → 0.030, ECE 0.039 → 0.008, AUC unchanged.
- Hold-out report adds Brier score, expected calibration error and mean predicted risk, plus the unweighted model for comparison.
- Alert-threshold grid extended below 1% (the cost-optimal threshold hit the old grid's floor once scores were calibrated).
- New `--repeats` robustness check: the full pipeline on 10 more pump splits. Predictive saving 80.7% on average (79.3–82.3%).
