# Trigger-aligned inertial height estimates

## Lowstate-only INRIA InEKF (isolated environment)

See [INEKF_REPORT.md](INEKF_REPORT.md) for comparisons with onboard state,
startup transients, contact-augmentation bug, and input/parameter caveats.
All additional source, lockfile, environment, native build and outputs live here;
the repository's root environment and dependency files are unchanged.

From this directory (`docs/report/analysis/sim2real/`):

```bash
uv sync --frozen --python 3.11
uv run --frozen python scripts/build_inekf.py
uv run --frozen python -m pytest tests -q
uv run --frozen python scripts/replay_inekf.py
uv run --frozen python scripts/replay_inekf.py \
  --config configs/split_contacts.json --output figures/inekf_split_contacts
uv run --frozen python scripts/report_inekf.py
```

Requirements: Linux x86_64, working C++ compiler, Git/network for the pinned
INRIA source checkout, and Python 3.11 (uv can supply Python). Python and native
wheel dependencies are locked in `uv.lock`; CMake builds the INRIA extension
separately into the local `.venv`. Its source revision is pinned in
`scripts/build_inekf.py`, with build provenance in ignored
`thirdparty/build_manifest.json`. **Do not install the unrelated PyPI `inekf`.**
After recreating/synchronizing the environment, rerun the native builder if the
unmanaged extension has been removed. ROS, SDK bindings, model meshes and
`unitree_description` are not required: `scripts/go2_model.py` loads the existing
BigRedGym URDF directly using Pinocchio.

Replay options: `--run EXACT_DIRECTORY_NAME`, `--logs`, `--output`, `--clock t`
(host monotonic, default) or `--clock tick` (sensor milliseconds), and JSON
`--config` overrides of `DEFAULTS` in `scripts/replay_inekf.py`.
`--compare-only` regenerates plots/metrics from saved states with unchanged
parameters; it does not rerun the estimator. Use separate output directories
for different configurations/clocks. `scripts/report_inekf.py` additionally
uses the existing `figures/event_summary.csv` for trigger-aligned plots; run the
inertial-height script below first when starting without generated figures.

No onboard covariance is logged. The InEKF uses explicit initial covariance
and zero velocity/bias after a lowstate-only stationary screen; the first five
seconds are shown separately, not presumed converged. The corrected-contact
variant restores bias learning in a reproduced native regression, but neither
variant is validated as airborne height ground truth.

## Prediction versus correction at every sport-supported update

From this directory, after the native build above:

```bash
uv run --frozen python scripts/diagnose_inekf_updates.py
uv run --frozen python scripts/report_inekf_updates.py
```

The first command replays both variants continuously and snapshots every actual
update, before and after the complete contact/kinematic correction. Only pairs
with a valid nearest sport reference within 12 ms are exported; both snapshots
use the same reference and one shared position alignment. Initialization is not
counted as a prediction. Use `--run`, `--variant`, `--clock`, `--logs`, or
`--output` for focused replays. This does not change the existing replay outputs.

See [INEKF_UPDATES_REPORT.md](INEKF_UPDATES_REPORT.md) and
`figures/inekf_updates/` for paired state/error CSVs, plots, startup/contact-group
statistics and reference support audits. Negative changes in absolute error
mean the sensor update moved closer to the onboard estimate, not necessarily
closer to ground truth.

## Accelerometer-only integration

Run from `BigRedGym/`:

```bash
.venv/bin/python docs/report/analysis/sim2real/scripts/estimate_jump_height.py
```

Defaults: recursively inspect extracted `deployment_logs/**/control.csv`, plot
from **−5 to +5 seconds** relative to every observed trigger, and write to
`figures/`. ZIP archives are not processed: the December 8 archive duplicates
the extracted recordings. Runs without triggers are recorded in `log_audit.json`.
Use `--logs`, `--output`, `--before`, `--after`, and `--max-gap` to override defaults.

## Method

1. Read `obs_time_since_trigger_0` and undo its observation scaling using
   `meta.json` (1.0 in these recordings). Detect negative-to-nonnegative edges
   in `CUSTOM_CTRL`; a substantial positive timer restart also identifies a
   retrigger if its reset row was dropped. An already-active timer at the start
   of available data is not counted as an observed trigger. Align at
   `control.t − elapsed_timer`. Never infer triggers from acceleration peaks.
2. Select the last finite `sportmodestate.body_height` at or before each trigger.
   Initialize vertical velocity with the same sample's `velocity_z`. This is a
   world vertical velocity estimate, not necessarily the derivative of reported
   body height: mixing the signals is an explicit initialization assumption.
3. Normalize the Unitree **WXYZ** quaternion and apply its body-to-world rotation
   to `lowstate.imu_accel_{x,y,z}`. The deployment code uses the inverse rotation
   to project world gravity into the body, confirming this direction. Stationary
   rotated vertical specific force is positive and near gravity in these logs.
4. Compute `a_world_z = rotated_specific_force_z − 9.80665` m/s². Integrate twice
   with trapezoidal integration and actual monotonic timestamp intervals,
   enforcing the initial height and velocity at the anchor. Backward integration
   from the anchor fills the pre-trigger window when the anchor is inside it.
5. Show gravity-only integration and a separate **bias-corrected** estimate.
   Estimate a constant world-z offset from median specific force in the one
   second preceding the anchor. Apply it only when that interval spans at least
   0.8 s and 100 valid samples, gyro-norm 95th percentile is below 0.2 rad/s,
   vertical-force standard deviation is below 0.2 m/s², and anchor speed is
   below 0.05 m/s. This is a stationary screen, not proof of zero translation.
   Initial velocity is still the logged value, not forcibly zeroed.

Repeated triggers reuse an unchanged anchor when no fresh height exists. They
do **not** reset height or velocity to create plausible-looking jumps. Neighboring
triggers are marked on per-run and per-event plots; a −5/+5 window can include
other jumps. No landing constraints, clipping, smoothing, or post-hoc detrending
are applied. The correction is calibrated before the anchor, not after a jump.

Malformed numeric IMU rows are excluded, NUL bytes are removed in memory only,
and counts are saved in `log_audit.json`. Duplicate timestamps keep the last
sample. Decreasing timestamps fail rather than silently reordering clock resets.
No integration crosses an IMU gap larger than 0.05 s. Original logs are untouched.

## Outputs and interpretation

- `figures/all_events_estimated_height.png`: all events, independent y scales.
- `figures/all_logs_estimated_height.png`: aligned overlays, corrected and raw.
- `figures/*_estimated_height.png`: per-run overlays.
- `figures/*_eventNN.csv`: time-aligned estimated heights, velocities, acceleration.
- `figures/event_summary.csv`: trigger/anchor times, anchor age, bias and coverage.
- `figures/log_audit.json`: all runs, event counts and input corruption counts.

The available recordings yield **19 events across 9 of 13 runs**. All anchors
pass the stationary screen; estimated vertical offsets are roughly −0.34 to
−0.19 m/s². Anchor ages range from **1.29 to 22.84 s**. The final trigger in
`2026-12-08_06-34-11` has continuous data only through **+3.94 s** before an IMU gap.

**These curves are dead-reckoning diagnostics, not validated physical heights.**
Even the corrected estimates drift metres below ground in some runs, especially
with old anchors and accumulated motion. Tiny remaining acceleration/attitude
errors integrate into large height errors. The IMU also measures acceleration
at its mounting location, not exactly at the body origin; rotational lever-arm
effects are not corrected here. Do not report absolute peak jump heights from
these plots without independent validation or additional motion constraints.
## Rollover recovery replay

From this directory, after generating `figures/inekf_updates/`:

```sh
uv run --frozen python scripts/replay_rollover_recovery.py
```

The replay resets after at least 100 ms past 90° tilt once the robot is within
35° of upright, passes the lowstate stationary four-contact initialization
screen, and has at least 100 ms of renewed valid sport coverage. Sport gaps over
50 ms restart the stream check. The decision uses no sport sample from the
future, and no sport height, attitude, or velocity initializes or corrects the
EKF. A reset starts a new filter segment with lowstate attitude and
kinematic height, zero velocity and biases, and the configured initial covariance.

`figures/rollover_reset/reset_windows.csv` lists the time from the end of
inversion until reset (or the end of recording if no reset occurred). Those
windows are shaded in the plots and scored separately in `height_rmse.csv`.
The comparison uses the closest independently predicted/corrected EKF tick per
sport sample, on common samples for both replays. No height errors are evaluated
in sport gaps; covered sample counts are in `coverage.csv`. The uninterrupted
replay comes from the original host-clock `figures/inekf_updates/` exports.
## Fixed accelerometer bias ablation

After generating `figures/event_summary.csv` with `estimate_jump_height.py`, run
`uv run --frozen python scripts/compare_fixed_bias.py` (or pass `--run RUN_ID`).
Both arms use split-contact augmentation and the same rollover reset gate.
The fixed arm sets the accelerometer-bias initial covariance and process noise
to zero, so contact updates cannot learn a body-frame accelerometer bias.
It applies the previous estimator's fixed world-Z offset as a constant term in
world acceleration (`-9.80665 - offset`), using the InEKF attitude rather than
the logged quaternion for propagation. This also changes the gravity term in
the native covariance linearization. Each offset first applies to an IMU
interval starting at or after its calibration anchor, and is held until a new
calibration becomes available. Before the first anchor, the fixed arm uses
nominal gravity and no offset. This is an offline ablation with saved anchor
selection, not a demonstration of online stationary detection.

`figures/fixed_bias/height_rmse.csv` compares prior and posterior height errors
on identical ticks, once per real sport sample, with rollover-wait samples
reported separately. `deployment_minima.csv` reports estimated minima from
each trigger until the next valid sport sample (or the end of the log).
Repeated triggers can share a sport gap. These minima are not ground truth.

Run `uv run --frozen python scripts/compare_zero_offset.py` to isolate the
offset during the longest interval without detected contacts after each of
triggers 2 and 3 in `2026-12-07_07-31-43`. The script verifies at every EKF
update that contact corrections leave height and vertical velocity unchanged.
It branches analytically from the same last-contact state, removes only the
constant world-vertical offset, and stops before the next contact update.
Outputs are in `figures/zero_offset/`; this compares predicted mean states,
not covariance or ground-truth height.

## Flight-only height replay

Run `uv run --frozen python scripts/replay_flight_height.py` after generating
`figures/event_summary.csv`. The offline detector searches the first second
after each trigger for a continuous bout of at least 35 ms with all four
foot forces below 20 and a near-zero specific-force signature (median vector
norm and absolute median world-Z component both below 3 m/s², excluding the
edges). Observed takeoff and landing are required. Threshold crossings are
proxies, not independently measured flight boundaries.

The replay resets on host or sensor-tick gaps over 50 ms. The flight detector
still rejects candidate bouts with packet gaps over 20 ms.

Replay uses the split-contact EKF and fixed world-Z calibration before takeoff,
then carries the same state forward with IMU propagation only. Solid orange
shows flight; dashed orange in the gray post-landing window shows diagnostic
IMU drift, without foot corrections or sport fusion. It is not included in the
flight summary, and the trace stops if lowstate continuity is lost. The filter
discards that state and starts a fresh segment when upright, stationary four-foot
stance and at least 100 ms of renewed valid sport coverage permit a reset. In
the default replay, sport gates the reset but does not seed the filter.
A subsequent flight during the wait still has no valid takeoff state. See
`figures/flight_height/event_summary.csv` and the run plots. No flight-height
ground truth is available.

For sport-state bootstrapping, add `--sport-init`. On initial construction and
each reset, use the latest valid sport sample at or before the current lowstate
packet (at most 12 ms old); otherwise defer initialization. The same stationary
and post-landing recovery gates still apply. Sport seeds roll/pitch/yaw,
world X/Y, `body_height` for Z, and XYZ velocity (assumed world-frame).
The base-to-IMU lever arm is accounted for in both position and velocity.
Biases and covariance retain their configured initialization because sport logs
contain neither. Sport is not fused after initialization; the flight segment
is still IMU-only. Outputs are separate in `figures/flight_height_sport_init/`,
with seed timestamps and sample ages in `initializations.csv`.
## Stable pre-trigger windows

Run `uv run --frozen python scripts/find_stable_pretrigger.py` to write
`figures/stable_pretrigger.csv`. For each trigger, it finds the latest sampled
window covering at least two seconds entirely within the preceding five
seconds, or reports `no_stable_window`. Every packet must show all four foot
forces at least 20 (logged units), gyro norm below 0.2 rad/s, all joint speeds
below 0.3 rad/s, and tilt within 35° of upright. Each foot's 5th–95th percentile
force span must be at most 10, and each accelerometer axis must have standard
deviation at most 0.2 m/s². Host or sensor-tick gaps over 50 ms are rejected.
This is a diagnostic and does not change the EKF replay.
### Four-foot restart experiment

After replaying, run `uv run --frozen python scripts/plot_flight_height_overlay.py`
for the −0.5 to +1 s overlay of all detected flights and logged policy height
commands. Thick segments mark the detected flight associated with each trigger.

Run `uv run --frozen python scripts/replay_flight_height.py --four-foot-restart`
to generate `figures/flight_height_four_foot/` without changing either baseline.
At startup and after a zero-contact interval or data gap, the first packet
with all four forces at least 20 creates a new state using the logged
orientation and forward kinematics from joint angles.
Height places the mean foot center one foot radius above a flat floor. Initial
velocity uses joint rates and gyro to fit four stationary feet. Each restart
uses a fresh covariance and local horizontal origin. Sport pose and velocity
are plotted for comparison, not used to seed or gate the state. The replay
retains the same offline pre-trigger vertical acceleration calibration.

Once initialized, the EKF uses whichever feet are loaded, including one- to
three-foot stance. It switches to IMU-only only when all feet unload. Partial
contact on landing resumes corrections with new foot anchors; the next
four-foot stance resets the state. Ordinary steps that never reach zero contact
do not trigger a reset. The separate flight detector distinguishes flight-like
intervals (solid orange) from other zero-contact intervals (dashed orange).
There is no force debounce, so a brief all-off reading can arm a reset, and
slipping or uneven ground can make a new seed inaccurate.
