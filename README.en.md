# Jeju Air Engine Predictive Maintenance AI PoC

[한국어](README.md) · [![verify-metrics](https://github.com/leebomin/jejuairline/actions/workflows/verify.yml/badge.svg)](https://github.com/leebomin/jejuairline/actions/workflows/verify.yml)

A proof of concept for predictive maintenance. It **predicts an engine's remaining useful life (RUL) as a probability distribution** from sensor data, combines it with a **maintenance diagnosis model** trained on real flight records, and decides *when to maintain* on cost and risk.

| | |
|---|---|
| Program | Future Tomorrow Work Experience (Project-Based Program), Aero AI track, with the Institute for Aerospace Industry-Academia Collaboration (IAIAC) and Jeju Air |
| Period / team | June to July 2026 (8 weeks), team of 4 (team lead) |
| Award | Bronze prize, Aero AI track competition (July 2026) |
| Data | NASA N-CMAPSS turbofan simulation (34 engines), NGAFID real-flight maintenance data (20,207 flights) |
| Methods | 1D-CNN ensemble, discrete-time survival model, conformal prediction, newsvendor maintenance decision, Bayesian likelihood-ratio fusion |
| Stack | Python, PyTorch, scikit-learn, Google Colab (GPU) |

## My role

As team lead I wrote the final report and organized this repository, and I owned the early model search and validation for model 1. A baseline per-flight-class ensemble and CNN-LSTM tested the hypothesis that weighting short-haul (LCC) data improves accuracy, and it appeared to give a 15 to 20% gain. The gain was larger than expected, so I re-audited the evaluation and found leakage: the scaler and feature selection were fit on data that included the test folds. After the fix the effect disappeared, and the hypothesis was rejected ([v1.1 to v1.2 records](archive/v1.1-v1.2_leakage_fix/)). This is why the final version is judged on calibration and decisions rather than point-prediction accuracy.

## Key results

| Model | Metric | Result |
|---|---|---|
| Model 1 (RUL) | Empirical coverage of the 90% interval | **0.902** |
| Model 1 (RUL) | Rate of recommended replacement later than actual failure (target 0.10 or less) | **0.025** (per-engine calibration) / 0.119 (fleet calibration) |
| Model 1 (RUL) | In-service failures in policy simulation | **0 of 34** (conservative operating point, threshold 5 cycles; economic operating point 1, mean-prediction policy at best 1) |
| Model 2 (diagnosis) | Accuracy / AUC | **0.762 / 0.849** (initial binary model 0.74 / 0.76) |
| Fusion | Likelihood ratio of a model 2 alert (LR+ / LR-) | 2.21 / 0.154 |

All numbers are evaluated on engines or maintenance-event groups held out from training. Model 2 is split by maintenance event so that flights of the same event never appear in both training and evaluation, which is stricter than the per-flight split of the original benchmark.

Run `python verify_metrics.py` (numpy only, no GPU or raw data) to recompute these numbers from the saved predictions.

## System

Two independent models are trained on different data. Both output in the same probabilistic language (distributions, survival curves) and are combined only at the decision layer, mirroring the ISO 13374 (OSA-CBM) layers.

```mermaid
flowchart LR
    A["N-CMAPSS simulation<br/>34 turbofan engines"] --> M1["Model 1: probabilistic RUL<br/>1D-CNN ensemble + conformal calibration"]
    B["NGAFID real flights<br/>Cessna 172, 20,207 flights"] --> M2["Model 2: time-to-maintenance<br/>Inception 1D-CNN survival model"]
    M1 -- "RUL distribution, 90% interval" --> F["Decision layer<br/>L1 alert gating<br/>L2 Bayesian update"]
    M2 -- "maintenance alert, likelihood ratio" --> F
    F --> D["Maintenance recommendation<br/>replacement time, risk level"]
```

- **Model 1** normalizes by operating condition to isolate degradation, then a multitask 1D-CNN ensemble outputs a discrete RUL distribution. Conformal calibration on held-out engines sets the 90% interval, and the newsvendor critical quantile (failure : early replacement cost 9 : 1) gives the replacement time.
- **Model 2** reframes "is this the flight before maintenance?" as a survival model that outputs the probability of maintenance within 0 to 4 days. Accuracy and AUC both improved, and alert sensitivity and specificity are passed to model 1 as likelihood ratios.
- **Fusion**: L1 uses the conservative operating point when model 2 alerts and the economic one otherwise. L2 updates the degradation probability by the likelihood ratio (prior 20% to 36% on alert, 4% without). L3, a joint model, needs same-engine flight and maintenance records, so only its design direction is documented.

Design, results and references are in the [technical report](final/technical_report.md) (Korean).

## Repository

```
final/      final version (v3): notebooks, metrics, predictions, UI mockups, technical report
archive/    development history (v1.0 to v2)
experiments/  post-submission experiments (model 2 recalibration)
verify_metrics.py   recompute headline numbers from saved predictions
```

Notebooks target a Google Colab GPU runtime. Model 1 needs the N-CMAPSS `DS01-005`, `DS02-006` and `DS03-012` h5 files from the NASA Prognostics Data Repository; model 2 downloads NGAFID automatically.

## Limitations

- Model 1 is trained on simulation data with only 34 engines; systematic bias on some engines (3 LPT units) is not removed by calibration alone.
- Model 2 uses small-aircraft (Cessna 172) data; sensitivity and specificity must be re-estimated before use on turbofans.
- No shared records exist for the same engine across both datasets, so gating with real model 2 alerts is unvalidated. Model 2's specificity of 0.59 means frequent false alarms, so gating may stay close to the conservative point.
- Model 2 underestimates short-horizon maintenance probability (2-day: predicted 0.339, observed 0.404). A post-submission cross-fold recalibration on the saved predictions brings it to 0.407 ([experiment](experiments/model2_recalibration/), Korean).
- Model 1 caps RUL labels at 50 cycles, so its RMSE is not comparable with v1 results capped at 125.

Code is under the [MIT License](LICENSE). N-CMAPSS and NGAFID follow their providers' terms.
