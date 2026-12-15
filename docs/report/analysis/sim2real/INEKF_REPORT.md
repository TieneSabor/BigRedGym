# Lowstate-only INRIA InEKF comparison

## Scope and reference validity

Replayed all 13 extracted deployment runs continuously, using only IMU, joint angles/velocities and foot forces. Sport state never initializes or corrects the filter. ZIP archives are excluded because they duplicate extracted runs. The onboard estimate is a reference, not independent ground truth. No onboard covariance or bias estimate is logged.

The loader builds the existing BigRedGym Go2 URDF without meshes, ROS, or unitree_description. Unitree FR/FL/RR/RL motor and force groups are reordered to URDF FL/FR/RL/RR. WXYZ quaternion initializes orientation; later orientation is propagated by the filter, not forced to the logged quaternion.

Sport rows with any nonfinite core height, position, velocity, or attitude are excluded. Some such messages contain placeholder zero velocities alongside NaN pose; these must not be interpreted as stationary measurements. All-zero sport foot arrays are marked unavailable, not geometry mismatches. References are nearest-matched within 12 ms to approximately 100 Hz saved states; filtering uses every unique lowstate tick. No interpolation spans telemetry gaps. Repeated references can match one saved state, so sample counts are not independent observations.

## Initialization and transients

Initialization waits for a causal approximately 0.5 s lowstate-only stationary screen: four forces >=20, gyro norm <0.2 rad/s, each joint speed <0.3 rad/s, stable acceleration, and no >50 ms gaps. This does not prove zero slip/translation. Initial velocity and IMU biases are zero. Position is inferred from average foot-center height above a flat floor with 22 mm foot radius; XY is set to zero, sensor yaw retained. Initial invariant covariance is explicitly I15, matching the native default; it is not recovered from the onboard filter.

Metrics are separated into 0–2 s, 2–5 s and >=5 s. Five seconds is an analysis cutoff, **not evidence of convergence**. Missing onboard covariance prevents matching initialization or a joint NEES consistency test. Exported covariance diagonals belong to the invariant IMU error state, not directly to ordinary base-position uncertainty.

Median per-run RMSEs by analysis period (the pre-contact-loss subset ends at the first all-feet-off classification lasting at least 0.1 s, not necessarily physical takeoff):

| Variant | Period | Height (m) | vz (m/s) | Tilt (deg) |
|---|---|---:|---:|---:|
| split_augmentation | after_5s | 0.2152 | 0.0357 | 1.3449 |
| split_augmentation | after_5s_before_contact_loss | 0.0147 | 0.0315 | 1.1354 |
| split_augmentation | startup_0_2s | 0.0146 | 0.0309 | 1.3818 |
| split_augmentation | startup_2_5s | 0.0146 | 0.0326 | 1.2698 |
| upstream_batch | after_5s | 0.2573 | 0.0216 | 1.2122 |
| upstream_batch | after_5s_before_contact_loss | 0.0144 | 0.0188 | 1.1400 |
| upstream_batch | startup_0_2s | 0.0142 | 0.0188 | 1.3660 |
| upstream_batch | startup_2_5s | 0.0141 | 0.0184 | 1.2978 |

## Reproduced upstream covariance bug

Pinned INRIA invariant-ekf revision `6047ef98b8984ad041ce10849b351df17de4dfe8`, `src/InEKF.cpp::correctKinematics`, computes `dimPTheta` before its new-contact loop. After each added foot the state grows, but this index is stale. Simultaneously adding four feet turns the initially unit bias covariance diagonals into zeros. With the default tiny bias random walks, bias learning becomes extremely slow.

The baseline preserves this batch behavior. The separately labeled workaround corrects/removes existing contacts as a batch, then augments new contacts one at a time using the unchanged native library. A regression test with stationary 9.50 m/s² specific force verifies the baseline fails to learn the -0.31 m/s² bias over 5 s, while the workaround learns it to within 0.01 m/s². No upstream/native source was modified.

## Differences against onboard state

Below: >=5 s after initialization, including later motion and sport return after missing intervals. Height is **absolute base-z minus sport body_height** (different definitions may create a fixed offset). Velocity assumes sport velocity is world-frame; the body-frame alternative is exported as a sensitivity check, not adopted by selecting the smaller error.

### Upstream batch baseline

| Run | Height RMSE (m) | vz RMSE (m/s) | Tilt RMSE (deg) |
|---|---:|---:|---:|
| 2026-12-06_01-21-04 | 4.3421 | 0.0216 | 1.1093 |
| 2026-12-06_01-24-12 | 0.0141 | 0.0218 | 1.1123 |
| 2026-12-06_01-31-42 | 19.8209 | 0.2003 | 1.2122 |
| 2026-12-07_07-27-32 | 0.2573 | 0.0193 | 1.2021 |
| 2026-12-07_07-31-43 | 3.2750 | 0.2342 | 1.3969 |
| 2026-12-07_07-32-58 | 0.0302 | 0.0213 | 1.1021 |
| 2026-12-07_07-34-24 | 1.9391 | 0.3755 | 1.2040 |
| 2026-12-07_07-35-50 | 0.1852 | 0.0155 | 1.1658 |
| 2026-12-07_08-05-28 | 0.3938 | 0.3144 | 1.4931 |
| 2026-12-07_08-07-21 | 0.3083 | 0.0241 | 1.2673 |
| 2026-12-08_06-34-11 | 0.0076 | 0.0188 | 2.0181 |
| 2026-12-08_06-35-48 | 0.0133 | 0.0086 | 1.6730 |
| 2026-12-08_06-51-39 | 0.0501 | 0.0135 | 1.8288 |

### Split-contact augmentation workaround

| Run | Height RMSE (m) | vz RMSE (m/s) | Tilt RMSE (deg) |
|---|---:|---:|---:|
| 2026-12-06_01-21-04 | 4.8482 | 0.0372 | 1.0745 |
| 2026-12-06_01-24-12 | 0.0145 | 0.0371 | 1.1285 |
| 2026-12-06_01-31-42 | 18.2871 | 0.1248 | 0.8702 |
| 2026-12-07_07-27-32 | 0.2052 | 0.0333 | 1.3449 |
| 2026-12-07_07-31-43 | 1.2680 | 0.0599 | 2.1910 |
| 2026-12-07_07-32-58 | 0.0296 | 0.0351 | 0.8416 |
| 2026-12-07_07-34-24 | 0.6835 | 0.1936 | 2.1313 |
| 2026-12-07_07-35-50 | 0.2152 | 0.0274 | 0.7004 |
| 2026-12-07_08-05-28 | 0.4452 | 0.3418 | 1.7441 |
| 2026-12-07_08-07-21 | 0.2911 | 0.0357 | 1.5067 |
| 2026-12-08_06-34-11 | 0.0087 | 0.0203 | 1.2976 |
| 2026-12-08_06-35-48 | 0.0139 | 0.0166 | 1.5899 |
| 2026-12-08_06-51-39 | 0.0284 | 0.0187 | 1.4372 |

### Pooled sample-weighted RMSE (>=5 s)

- **upstream_batch** (250880 matched samples): height 7.3683 m; aligned XYZ position 7.8559 m; vz 0.1410 m/s; XYZ velocity 0.1961 m/s; attitude 40.820°; tilt 1.384°.

- **split_augmentation** (250880 matched samples): height 6.8134 m; aligned XYZ position 7.5342 m; vz 0.1012 m/s; XYZ velocity 0.1344 m/s; attitude 40.530°; tilt 1.339°.


Position comparisons subtract one translation offset per initialized segment, never refit scale/rotation or continuously realign. Raw base z versus body_height is not aligned. Full attitude includes yaw, which is not globally observable from inertial/contact odometry; tilt is reported separately. Each run has its own sample count; pooled scores weight long/denser runs more heavily.

## Input/parameter mismatches and remaining failure modes

- **Contact detection:** raw force >=20 is inherited from the ROS node, not calibrated per foot. No hysteresis, slip rejection or landing-impact rejection is used. Long all-feet-off classifications remove all kinematic constraints; they are not proof of actual flight. New contacts establish new world foot positions, so landing does not re-anchor height to the floor. Large accumulated height offsets may remain.

- **Velocity correction API:** this fork skips a kinematic velocity observation when its vector is exactly zero. The existing ROS node passes zero; its contact_velocity_noise therefore does not provide an explicit zero-world-foot-velocity correction. Stance information here comes from tracked foot positions across time.

- **Noise units:** scalar NoiseParams setters square their arguments (standard deviations), despite the ROS descriptions saying covariance. Joint covariance is multiplied directly by 0.001, equivalent to about 0.0316 rad joint standard deviation, not 0.001 rad. These inherited settings are not fitted sensor uncertainties.

- **Covariance frame:** the ROS node forms J Jᵀ in foot-local axes but passes it with IMU-frame positions. This adapter rotates J into IMU axes before forming covariance; both reported variants use this correction. Thus baseline means the upstream contact-augmentation behavior, not an exact ROS-node reproduction.

- **IMU bias/scale:** the earlier stationary audit found world-z specific-force offsets of roughly -0.34 to -0.19 m/s² across trigger anchors. A body-frame additive bias filter is not equivalent to a constant world-z correction, particularly when attitude changes; scale error is not estimated. Bias convergence is affected by contact quality, observability and the upstream augmentation bug.

- **Timing:** host monotonic callback time is used by default, not the ROS node's fixed 0.002 s. Tick is treated as milliseconds; duplicate ticks are dropped and tick reversal or >50 ms host/sensor gaps force stationary reinitialization. `--clock tick` permits a sensor-clock sensitivity run, but firmware/transport delays between sport and lowstate are not identified by nearest matching.

- **Geometry:** base/IMU/foot FK matches INRIA's model, but the physical robot is not measured here. The existing node uses 25 mm foot thickness versus this URDF's 22 mm sphere radius (3 mm offset). Compliance, foot deformation, joint zero offsets and slipping remain unmodeled. IMU-to-base position and angular lever-arm velocity are explicitly transformed.

- **Reference semantics:** sport body_height and world position_z differ, and its velocity need not equal a numerical derivative of body_height. Missing field/frame/covariance metadata prevents treating either estimate as truth. Reference body-frame velocity sensitivity is provided; mostly stationary data alone cannot establish the correct frame.


## Outputs and conclusion

- `figures/inekf/`: batch baseline state/matched CSVs, per-run plots, audit and startup-separated scores.

- `figures/inekf_split_contacts/`: same outputs with the augmentation workaround. Gray shading marks the first 5 s after initialization.

- `figures/inekf_method_comparison.csv`: run/stage RMSEs, including a pre-first-sustained-contact-loss subset.

- `figures/inekf_run_diagnostics.csv`: contact loss, biases, extreme heights and velocity-frame sensitivity.

- `figures/inekf_trigger_aligned.png`: workaround trigger-aligned height, -5 to +5 s for each event, retaining neighboring triggers and independent vertical scales.


**Do not interpret these outputs as validated jump heights.** Successful stationary estimation or startup bias convergence does not guarantee height observability through flight, slipping or long contact loss. Jump-time sport-state gaps still preclude direct airborne validation; independent ground/video tracking is needed.
