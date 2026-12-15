# Prediction versus sensor-update errors on sport-supported data

## Main findings

- **split_augmentation**, contact-supported: vertical-velocity disagreement increases on **40.6%** of updates; mean change in absolute error is **-1.398e-05 m/s per update**. RMSE changes from 0.033052 to 0.032711 m/s.
- **upstream_batch**, contact-supported: vertical-velocity disagreement increases on **84.1%** of updates; mean change in absolute error is **+3.936e-04 m/s per update**. RMSE changes from 0.029192 to 0.028631 m/s.

Fewer error-increasing corrections do not automatically imply lower total RMSE: a minority of larger beneficial corrections can dominate RMSE. Per-run results also vary. Small stance corrections do not necessarily remove height offsets accumulated during missing-contact periods. This experiment does **not** establish height convergence.

## What is compared

For every unique lowstate packet after filter initialization:

1. Propagate the previous corrected state with the IMU and actual elapsed time.
2. Save the predicted base position, world velocity, attitude, estimated biases and two invariant covariance diagonals.
3. Apply the complete contact/kinematic update and save the corrected state.
4. Compare **both** snapshots with the **same** nearest valid sport-state sample, within 12 ms. Do not interpolate across missing sport telemetry. Exclude initialization because state construction is not an IMU prediction.

Filtering processes all lowstate packets continuously, including periods without sport support. Only supported prediction/correction pairs are analyzed here. Sport never initializes or updates the filter. The reference matcher may use a slightly later sample for offline evaluation; it does not feed that sample into the estimator.

This is the full combined kinematic update, not a separate comparison after each foot. The workaround performs its internal contact additions separately, but the saved posterior is after all of them. Logged quaternion initializes attitude only; it is not subsequently applied as an orientation measurement.

Height error is base z minus sport body_height without removing an offset. XYZ position uses **one shared translation offset** per segment, set from the first matched prediction and never refitted for the posterior. Full attitude includes yaw; tilt is separately reported. Sport velocity is treated as world-frame. No onboard covariance or bias estimate is available, so the reference is another estimator, not ground truth.

| Variant | Runs | All replay updates | Sport-supported pairs | Distinct reference samples | Per-run p95 timestamp mismatch (ms) |
|---|---:|---:|---:|---:|---:|
| split_augmentation | 13 | 708813 | 454298 | 269910 | 1.494–1.628 |
| upstream_batch | 13 | 708813 | 454298 | 269910 | 1.494–1.628 |

## Pooled paired errors: all supported updates

RMSEs are sample-weighted across runs. Each row's prediction and correction use identical support. **Δabs error = |post error| − |prediction error|**: negative means a correction moved closer to the sport estimate. Changes within 1e-10 in the metric's units count as unchanged. Multiple updates can share one reference sample; these are not independent observations.

| Variant | Metric | Prediction RMSE | Post-update RMSE | Mean Δabs error | Improved / worsened / unchanged |
|---|---|---:|---:|---:|---:|
| split_augmentation | Full attitude (deg) | 39.535312 | 39.535324 | +3.051e-05 | 56.2% / 43.3% / 0.4% |
| split_augmentation | Height (m) | 6.555160 | 6.555056 | -3.302e-05 | 45.7% / 53.9% / 0.4% |
| split_augmentation | Aligned XYZ position (m) | 7.248417 | 7.248326 | -4.151e-05 | 54.1% / 45.4% / 0.4% |
| split_augmentation | Tilt (deg) | 1.352194 | 1.352208 | +3.199e-05 | 52.5% / 47.1% / 0.4% |
| split_augmentation | XYZ velocity (m/s) | 0.130234 | 0.130085 | -4.461e-05 | 62.6% / 36.9% / 0.4% |
| split_augmentation | Vertical velocity (m/s) | 0.097622 | 0.097508 | -1.392e-05 | 59.2% / 40.4% / 0.4% |
| upstream_batch | Full attitude (deg) | 39.812751 | 39.812828 | +1.492e-04 | 48.5% / 51.1% / 0.4% |
| upstream_batch | Height (m) | 7.089226 | 7.089044 | -5.345e-05 | 37.2% / 62.4% / 0.4% |
| upstream_batch | Aligned XYZ position (m) | 7.558637 | 7.558440 | -8.861e-05 | 41.7% / 57.8% / 0.4% |
| upstream_batch | Tilt (deg) | 1.394314 | 1.394351 | +1.035e-05 | 54.9% / 44.7% / 0.4% |
| upstream_batch | XYZ velocity (m/s) | 0.189531 | 0.189316 | +2.702e-04 | 18.1% / 81.4% / 0.4% |
| upstream_batch | Vertical velocity (m/s) | 0.135739 | 0.135620 | +3.919e-04 | 15.8% / 83.8% / 0.4% |

## Excluding the first five seconds after initialization

Five seconds is a reporting cutoff, **not a claim that the EKF has converged**. Startup 0–2 s and 2–5 s results are also exported to the CSVs.

| Variant | Metric | Prediction RMSE | Post-update RMSE | Mean Δabs error | Improved / worsened / unchanged |
|---|---|---:|---:|---:|---:|
| split_augmentation | Full attitude (deg) | 40.529180 | 40.529192 | +8.046e-06 | 56.5% / 43.0% / 0.5% |
| split_augmentation | Height (m) | 6.802522 | 6.802415 | -3.561e-05 | 46.3% / 53.2% / 0.5% |
| split_augmentation | Aligned XYZ position (m) | 7.521941 | 7.521846 | -4.500e-05 | 54.5% / 45.0% / 0.5% |
| split_augmentation | Tilt (deg) | 1.336974 | 1.336955 | -1.545e-05 | 52.7% / 46.8% / 0.5% |
| split_augmentation | XYZ velocity (m/s) | 0.134874 | 0.134719 | -4.894e-05 | 64.3% / 35.2% / 0.5% |
| split_augmentation | Vertical velocity (m/s) | 0.100978 | 0.100859 | -1.640e-05 | 60.9% / 38.6% / 0.5% |
| upstream_batch | Full attitude (deg) | 40.820140 | 40.820224 | +1.360e-04 | 47.7% / 51.8% / 0.5% |
| upstream_batch | Height (m) | 7.356742 | 7.356553 | -5.958e-05 | 40.0% / 59.5% / 0.5% |
| upstream_batch | Aligned XYZ position (m) | 7.843867 | 7.843662 | -9.596e-05 | 44.2% / 55.4% / 0.5% |
| upstream_batch | Tilt (deg) | 1.382448 | 1.382455 | -3.283e-05 | 54.8% / 44.7% / 0.5% |
| upstream_batch | XYZ velocity (m/s) | 0.196609 | 0.196382 | +2.564e-04 | 19.1% / 80.5% / 0.5% |
| upstream_batch | Vertical velocity (m/s) | 0.140788 | 0.140659 | +3.804e-04 | 16.6% / 82.9% / 0.5% |

## Per-run results: split-contact augmentation workaround

| Run | Height RMSE pred → post (m) | vz RMSE pred → post (m/s) | Mean Δabs vz (m/s) | vz improved / worsened / unchanged |
|---|---:|---:|---:|---:|
| 2026-12-06_01-21-04 | 4.702354 → 4.702356 | 0.037262 → 0.037261 | -1.576e-06 | 53.2% / 46.8% / 0.0% |
| 2026-12-06_01-24-12 | 0.014548 → 0.014549 | 0.036862 → 0.036870 | +8.023e-06 | 45.3% / 54.7% / 0.0% |
| 2026-12-06_01-31-42 | 17.858474 → 17.858191 | 0.122051 → 0.121879 | -3.197e-05 | 63.7% / 35.7% / 0.6% |
| 2026-12-07_07-27-32 | 0.196996 → 0.197000 | 0.033342 → 0.033337 | +3.474e-07 | 53.6% / 46.4% / 0.0% |
| 2026-12-07_07-31-43 | 1.206939 → 1.206812 | 0.058257 → 0.058217 | -6.659e-06 | 58.1% / 39.9% / 1.9% |
| 2026-12-07_07-32-58 | 0.028265 → 0.028266 | 0.035126 → 0.035127 | +2.701e-07 | 52.9% / 47.1% / 0.0% |
| 2026-12-07_07-34-24 | 0.643616 → 0.642944 | 0.182259 → 0.182026 | -6.713e-05 | 68.3% / 29.2% / 2.5% |
| 2026-12-07_07-35-50 | 0.211774 → 0.211775 | 0.027379 → 0.027361 | -9.954e-06 | 63.0% / 37.0% / 0.0% |
| 2026-12-07_08-05-28 | 0.419779 → 0.419427 | 0.322458 → 0.322078 | -8.194e-05 | 44.4% / 53.4% / 2.3% |
| 2026-12-07_08-07-21 | 0.259665 → 0.259673 | 0.035425 → 0.035386 | -2.612e-05 | 70.2% / 29.8% / 0.0% |
| 2026-12-08_06-34-11 | 0.009756 → 0.009754 | 0.019751 → 0.019800 | +1.187e-05 | 56.8% / 43.2% / 0.0% |
| 2026-12-08_06-35-48 | 0.013953 → 0.013953 | 0.016537 → 0.016535 | +4.547e-07 | 58.6% / 41.4% / 0.0% |
| 2026-12-08_06-51-39 | 0.027760 → 0.027760 | 0.018586 → 0.018575 | -2.370e-06 | 66.8% / 33.2% / 0.0% |

## Contact-supported versus no-contact updates

These groups are classified from lowstate foot forces, not from sport. They include all startup ages and only sport-supported update pairs. No-contact updates provide a control: there should be no physical-state correction without an active kinematic measurement.

| Variant | Metric | Prediction RMSE | Post-update RMSE | Mean Δabs error | Improved / worsened / unchanged |
|---|---|---:|---:|---:|---:|
| split_augmentation / contact | Height (m) | 6.455303 | 6.455197 | -3.317e-05 | 45.9% / 54.1% / 0.0% |
| split_augmentation / contact | Vertical velocity (m/s) | 0.033052 | 0.032711 | -1.398e-05 | 59.4% / 40.6% / 0.0% |
| split_augmentation / no_contact | Height (m) | 18.465386 | 18.465386 | +0.000e+00 | 0.0% / 0.0% / 100.0% |
| split_augmentation / no_contact | Vertical velocity (m/s) | 1.394599 | 1.394599 | +0.000e+00 | 0.0% / 0.0% / 100.0% |
| upstream_batch / contact | Height (m) | 6.958972 | 6.958786 | -5.368e-05 | 37.3% / 62.7% / 0.0% |
| upstream_batch / contact | Vertical velocity (m/s) | 0.029192 | 0.028631 | +3.936e-04 | 15.9% / 84.1% / 0.0% |
| upstream_batch / no_contact | Height (m) | 21.678838 | 21.678838 | +0.000e+00 | 0.0% / 0.0% / 100.0% |
| upstream_batch / no_contact | Vertical velocity (m/s) | 2.012261 | 2.012261 | +0.000e+00 | 0.0% / 0.0% / 100.0% |

## Interpretation limits

- A smaller posterior error shows that this particular update moved toward the onboard estimate. It does not establish convergence, physical accuracy, or agreement with an independent measurement.
- Prediction and correction are only one approximately 2 ms step apart; their RMSEs can be almost identical even when corrections repeatedly help. Conversely, mostly beneficial corrections do not guarantee that accumulated state error decreases over a long period.
- Reference timestamp mismatch and unknown transport delay can exceed the effect of an individual update, especially during motion. Improved/worsened percentages are numerical comparisons, not statistical significance or a calibrated sensor-resolution test; inspect the absolute change magnitudes as well.
- Contact loss removes kinematic constraints. With no active contacts, a correction should leave the physical state unchanged. Contact classification and transitions are exported for separating these cases from supported stance updates.
- Large persistent height error is not removed by realigning each snapshot. No floor reset, clipping, sport-driven bias calibration, or other post-hoc correction is applied.
- This experiment inherits the timing, geometry, contact-threshold, noise-unit and covariance-frame assumptions documented in [the original comparison report](INEKF_REPORT.md). Both the upstream batch behavior and the separate contact-augmentation workaround are retained.

## Outputs

- `figures/inekf_updates/{upstream_batch,split_augmentation}/*_updates.csv.gz`: every supported update pair, raw states, shared reference, match timing, signed/component and norm errors, contact mask, bias estimates, invariant covariance diagonals and changes in absolute error.
- `*_update_errors.png`: scatter plots of prediction/posterior errors and their paired changes, with no lines bridging sport gaps.
- `update_summary.csv`: per-run, metric, startup period and contact-group statistics.
- `audit.json`: input exclusions, complete replay parameters, update/reference counts, timing support and shared position offsets.
- `pooled_summary.csv` and `all_runs_summary.csv`: aggregate and combined per-run metrics. Contact groups include any contact, no contact, and contact transitions.
