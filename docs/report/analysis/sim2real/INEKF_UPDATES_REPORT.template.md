# Prediction versus sensor-update errors on sport-supported data

## Main findings

{{FINDINGS}}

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

{{SUPPORT_TABLE}}

## Pooled paired errors: all supported updates

RMSEs are sample-weighted across runs. Each row's prediction and correction use identical support. **Δabs error = |post error| − |prediction error|**: negative means a correction moved closer to the sport estimate. Changes within 1e-10 in the metric's units count as unchanged. Multiple updates can share one reference sample; these are not independent observations.

{{ALL_TABLE}}

## Excluding the first five seconds after initialization

Five seconds is a reporting cutoff, **not a claim that the EKF has converged**. Startup 0–2 s and 2–5 s results are also exported to the CSVs.

{{AFTER5_TABLE}}

## Per-run results: split-contact augmentation workaround

{{RUN_TABLE}}

## Contact-supported versus no-contact updates

These groups are classified from lowstate foot forces, not from sport. They include all startup ages and only sport-supported update pairs. No-contact updates provide a control: there should be no physical-state correction without an active kinematic measurement.

{{CONTACT_TABLE}}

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
