"""Lowstate-only INRIA InEKF replay; sport telemetry is held-out reference."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pinocchio as pin
from inekf import InEKF, Kinematics, NoiseParams, RobotState

from estimate_jump_height import ACCEL, GRAVITY, GYRO, QUAT, ROOT, read_log
from go2_model import FORCE_ORDER, URDF, Go2Model


Q = [f"motor{i}_q" for i in range(12)]
DQ = [f"motor{i}_dq" for i in range(12)]
FORCES = [f"foot_force_{i}" for i in range(4)]
AXES = "xyz"
DEFAULTS = {
    "gravity": 9.81,
    "contact_threshold": 20.0,
    "foot_radius": 0.022,
    "gyroscope_noise": 0.01,
    "accelerometer_noise": 0.1,
    "gyroscope_bias_noise": 0.00001,
    "accelerometer_bias_noise": 0.0001,
    "contact_noise": 0.001,
    "joint_position_covariance_scale": 0.001,
    "contact_velocity_covariance": 0.001,
    "initial_covariance_diagonal": 1.0,
    "max_gap_s": 0.05,
    "match_tolerance_s": 0.012,
    "startup_s": 5.0,
    "split_contact_augmentation": False,
}


def make_filter(rotation, position, cfg, fixed_accel_bias=False, velocity=None):
    state = RobotState()
    state.setRotation(rotation)
    state.setPosition(position)
    state.setVelocity(np.zeros(3) if velocity is None else velocity)
    state.setGyroscopeBias(np.zeros(3))
    state.setAccelerometerBias(np.zeros(3))
    covariance = np.eye(15) * cfg["initial_covariance_diagonal"]
    if fixed_accel_bias:
        covariance[-3:, -3:] = 0
    state.setP(covariance)
    noise = NoiseParams()
    for method, key in [
        ("setGyroscopeNoise", "gyroscope_noise"),
        ("setAccelerometerNoise", "accelerometer_noise"),
        ("setGyroscopeBiasNoise", "gyroscope_bias_noise"),
        ("setAccelerometerBiasNoise", "accelerometer_bias_noise"),
        ("setContactNoise", "contact_noise"),
    ]:
        value = (
            0.0 if fixed_accel_bias and key == "accelerometer_bias_noise" else cfg[key]
        )
        getattr(noise, method)(value)
    estimator = InEKF(state, noise)
    estimator.setGravity(np.array([0.0, 0.0, -cfg["gravity"]]))
    return estimator


def stationary_starts(frame, cfg):
    """Causal half-second sensor-only screen, not an assumption of long rest."""
    good = frame[FORCES].min(axis=1) >= cfg["contact_threshold"]
    good &= np.linalg.norm(frame[GYRO], axis=1) < 0.2
    good &= frame[DQ].abs().max(axis=1) < 0.3
    # Reject dynamic acceleration and acquisition gaps within the interval.
    good &= frame.t.diff().fillna(0) <= cfg["max_gap_s"]
    sensor_dt = frame.tick.diff() / 1000
    good &= sensor_dt.isna() | ((sensor_dt > 0) & (sensor_dt <= cfg["max_gap_s"]))
    indexed = pd.Series(
        good.to_numpy().astype(float), index=pd.to_timedelta(frame.t, unit="s")
    )
    rolling = indexed.rolling("500ms", min_periods=150)
    result = (rolling.min() == 1).to_numpy()
    acceleration = pd.DataFrame(frame[ACCEL].to_numpy(), index=indexed.index)
    result &= (
        acceleration.rolling("500ms", min_periods=150).std().max(axis=1) < 0.3
    ).to_numpy()
    # A rolling window at the beginning can contain less than half a second.
    result &= frame.t.to_numpy() - frame.t.iloc[0] >= 0.49
    return result


def correct_contacts(estimator, measurements, contacts, split=False):
    """Optional workaround for stale dimPTheta during multi-contact augmentation."""
    estimator.setContacts([(j, bool(contact)) for j, contact in enumerate(contacts)])
    if not split:
        estimator.correctKinematics(measurements)
        return
    known = estimator.getEstimatedContactPositions().todict()
    new = {j for j, contact in enumerate(contacts) if contact and j not in known}
    # Correct/remove old contacts in one batch, then augment new feet separately.
    existing = [
        measurement for j, measurement in enumerate(measurements) if j not in new
    ]
    if existing:
        estimator.correctKinematics(existing)
    for j in sorted(new):
        estimator.correctKinematics([measurements[j]])


def state_record(estimator, model, imu, t, segment, age_s, contacts):
    """Copy scalar state values; native getState() returns an internal reference."""
    state = estimator.getState()
    rotation = state.getRotation()
    position = state.getPosition() + rotation @ model.imuMbase.translation
    omega = imu[:3] - state.getGyroscopeBias()
    velocity = state.getVelocity() + rotation @ np.cross(
        omega, model.imuMbase.translation
    )
    record = {
        "t": t,
        "segment": segment,
        "age_s": age_s,
        "contacts": int(contacts.sum()),
    }
    for prefix, vector in [
        ("position", position),
        ("velocity", velocity),
        ("gyro_bias", state.getGyroscopeBias()),
        ("accel_bias", state.getAccelerometerBias()),
        ("rpy", pin.rpy.matrixToRpy(rotation)),
    ]:
        record.update({f"{prefix}_{axis}": float(v) for axis, v in zip(AXES, vector)})
    record["invariant_position_z_variance"] = float(state.getP()[8, 8])
    record["invariant_velocity_z_variance"] = float(state.getP()[5, 5])
    return record


def clean_packets(frame):
    """Apply the common validity and duplicate-tick rules for offline replay."""
    columns = ["t", "tick"] + QUAT + GYRO + ACCEL + Q + DQ + FORCES
    values = frame[columns].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(values).all(axis=1)
    valid &= np.linalg.norm(values[QUAT], axis=1) > 0.5
    clean = values.loc[valid].reset_index(drop=True)
    duplicate_tick = clean.tick.diff() == 0
    return clean.loc[~duplicate_tick].reset_index(drop=True), valid, duplicate_tick


def replay(
    frame,
    cfg,
    model,
    clock="t",
    observer=None,
    recovery=None,
    fixed_world_z_offsets=None,
    phase_gate=None,
    initializer=None,
    four_foot_restart=False,
):
    """Replay every packet; optional observer sees prediction and correction.

    observer(stage, estimator, t, segment, age_s, imu, contacts) is called
    synchronously before/after the complete kinematic update, never at initial
    state construction. The observer must copy values before native mutation.
    fixed_world_z_offsets contains (available time, old world-z offset) pairs.
    When enabled, learned body accelerometer bias is locked at zero; before the
    first calibration is available the world-z offset is zero.
    phase_gate may return "flight" or "waiting" to propagate without contact
    updates. Leaving "waiting" discards that diagnostic state and reinitializes.
    initializer(t, imu) may return (rotation, position, velocity, source_t),
    or None to defer construction until a fresh initialization is available.
    four_foot_restart seeds from forward kinematics at the first four-foot
    stance and again after zero contact. Any loaded foot can provide updates.
    """
    if four_foot_restart and any(
        x is not None for x in (recovery, phase_gate, initializer)
    ):
        raise ValueError("Four-foot restart cannot be combined with other reset gates")
    clean, valid, duplicate_tick = clean_packets(frame)
    ready = None if four_foot_restart else stationary_starts(clean, cfg)
    times = clean.t.to_numpy()
    ticks = clean.tick.to_numpy()
    quats = clean[QUAT].to_numpy()
    imus = clean[GYRO + ACCEL].to_numpy()
    qs, dqs = clean[Q].to_numpy(), clean[DQ].to_numpy()
    forces = clean[FORCES].to_numpy()[:, FORCE_ORDER]
    records, resets = [], []
    estimator = None
    segment = -1
    started = 0.0
    fixed = fixed_world_z_offsets is not None
    schedule = iter(sorted(fixed_world_z_offsets)) if fixed else iter(())
    next_bias = next(schedule, None)
    offset = 0.0
    previous_phase = "ekf"
    restart_pending = True
    for i, t in enumerate(times):
        dt = times[i] - times[i - 1] if i else 0.0
        tick_dt = (ticks[i] - ticks[i - 1]) / 1000 if i else 0.0
        if i and (dt > cfg["max_gap_s"] or tick_dt <= 0 or tick_dt > cfg["max_gap_s"]):
            estimator = None
            resets.append(
                {"t": float(t), "host_dt": float(dt), "tick_dt": float(tick_dt)}
            )
        contacts = forces[i] >= cfg["contact_threshold"]
        recovered = recovery is not None and recovery(t, quats[i], ready[i])
        if four_foot_restart:
            phase = "ekf" if contacts.any() else "waiting"
            if phase == "waiting":
                restart_pending = True
            elif restart_pending and contacts.all():
                estimator = None
        else:
            phase = phase_gate(t, quats[i], ready[i]) if phase_gate else "ekf"
            if phase != "waiting" and (recovered or previous_phase == "waiting"):
                estimator = None
        returning_from_coast = previous_phase == "waiting" and phase == "ekf"
        phase_changed = phase != previous_phase
        previous_phase = phase
        imu_only = phase in ("flight", "waiting")
        can_start = contacts.all() if four_foot_restart else ready[i]
        if estimator is None and (not can_start or imu_only):
            continue
        positions, covariances, base_feet = model.kinematics(qs[i], dqs[i])
        initializing = estimator is None
        if initializing:
            if initializer is None:
                rotation, position = model.initial_pose(
                    quats[i], base_feet, cfg["foot_radius"]
                )
                velocity, source_t = None, np.nan
                if four_foot_restart:
                    velocity = model.stance_velocity(rotation, imus[i, :3], positions)
            else:
                seed = initializer(t, imus[i])
                if seed is None:
                    continue
                rotation, position, velocity, source_t = seed
            estimator = make_filter(
                rotation, position, cfg, fixed_accel_bias=fixed, velocity=velocity
            )
            started = t
            segment += 1
            restart_pending = False
        else:
            if fixed:
                while next_bias is not None and next_bias[0] <= times[i - 1]:
                    _, offset = next_bias
                    next_bias = next(schedule, None)
                # A constant world-z correction is equivalent to modifying the
                # world gravity term, not the sensor-frame accelerometer bias.
                estimator.setGravity(np.array([0.0, 0.0, -GRAVITY - offset]))
            estimator.propagate(imus[i - 1], tick_dt if clock == "tick" else dt)
        if observer is not None and not initializing:
            observer(
                "prediction", estimator, t, segment, t - started, imus[i], contacts
            )
        if not imu_only:
            measurements = [
                Kinematics(
                    j,
                    positions[j],
                    cfg["joint_position_covariance_scale"] * covariances[j],
                    np.zeros(3),
                    cfg["contact_velocity_covariance"] * np.eye(3),
                )
                for j in range(4)
            ]
            if four_foot_restart and returning_from_coast and not initializing:
                # Drop pre-flight anchors before accepting the new touchdowns.
                correct_contacts(estimator, measurements, np.zeros(4, dtype=bool))
            correct_contacts(
                estimator, measurements, contacts, cfg["split_contact_augmentation"]
            )
            if observer is not None and not initializing:
                observer(
                    "correction", estimator, t, segment, t - started, imus[i], contacts
                )
        state = estimator.getState()
        if not np.isfinite(state.getX()).all() or not np.isfinite(state.getP()).all():
            raise ValueError(f"Nonfinite filter state at {t}")
        # Export ~100 Hz; filtering still processes every unique sensor packet.
        full_rate = phase == "flight" or (four_foot_restart and imu_only)
        if not initializing and not phase_changed and not full_rate and i % 5:
            continue
        record = state_record(
            estimator, model, imus[i], t, segment, t - started, contacts
        )
        if phase_gate is not None or four_foot_restart:
            record["phase"] = phase
        if initializer is not None:
            record["initial_sport_t"] = source_t
        for leg in range(4):
            for axis, value in zip(AXES, base_feet[leg]):
                record[f"foot{leg}_{axis}"] = float(value)
        records.append(record)
    if not records and initializer is None and not four_foot_restart:
        raise ValueError("No stationary four-contact initialization interval")
    states = pd.DataFrame(records)
    if states.empty:
        states = pd.DataFrame(
            columns=["t", "position_z", "segment", "phase", "initial_sport_t"]
        )
    return states, {
        "invalid_rows": int((~valid).sum()),
        "duplicate_ticks": int(duplicate_tick.sum()),
        "valid_input_rows": len(clean),
        "segments": segment + 1,
        "resets": resets,
        "host_dt_quantiles_s": dict(
            zip(
                ["p01", "p50", "p99"],
                np.quantile(np.diff(times), [0.01, 0.5, 0.99]).tolist(),
            )
        ),
        "tick_dt_quantiles_s": dict(
            zip(
                ["p01", "p50", "p99"],
                np.quantile(np.diff(ticks) / 1000, [0.01, 0.5, 0.99]).tolist(),
            )
        ),
    }


def compare(estimated, sport, cfg):
    reference = sport.copy()
    for column in reference.columns.difference(["state"]):
        reference[column] = pd.to_numeric(reference[column], errors="coerce")
    # Some sport messages contain NaN attitude/position with zero velocities.
    # Do not turn those placeholders into evidence that the robot was stationary.
    required = ["body_height", "imu_rpy_r", "imu_rpy_p", "imu_rpy_y"]
    required += [f"{kind}_{a}" for kind in ("position", "velocity") for a in AXES]
    reference = reference[np.isfinite(reference[required]).all(axis=1)].copy()
    reference = reference.rename(columns={"t": "reference_t"})
    joined = pd.merge_asof(
        reference,
        estimated.rename(columns={"t": "estimate_t"}),
        left_on="reference_t",
        right_on="estimate_t",
        direction="nearest",
        tolerance=cfg["match_tolerance_s"],
        suffixes=("_ref", "_ekf"),
    ).dropna(subset=["estimate_t"])
    joined["match_dt_s"] = joined.estimate_t - joined.reference_t
    if joined.empty:
        return joined
    # Translation is a gauge: align position once per independently initialized segment.
    for axis in AXES:
        error = joined[f"position_{axis}_ekf"] - joined[f"position_{axis}_ref"]
        joined[f"position_{axis}_aligned_error"] = error - error.groupby(
            joined.segment
        ).transform("first")
        joined[f"velocity_{axis}_error"] = (
            joined[f"velocity_{axis}_ekf"] - joined[f"velocity_{axis}_ref"]
        )
    joined["position_vector_aligned_error"] = np.linalg.norm(
        joined[[f"position_{a}_aligned_error" for a in AXES]], axis=1
    )
    joined["body_height_error"] = joined.position_z_ekf - joined.body_height
    angle, tilt, body_velocity_error, body_vertical_error, foot_error = (
        [],
        [],
        [],
        [],
        [],
    )
    for _, row in joined.iterrows():
        ref_rotation = pin.rpy.rpyToMatrix(
            np.array([row.imu_rpy_r, row.imu_rpy_p, row.imu_rpy_y])
        )
        ekf_rotation = pin.rpy.rpyToMatrix(np.array([row.rpy_x, row.rpy_y, row.rpy_z]))
        angle.append(
            np.linalg.norm(pin.log3(ref_rotation.T @ ekf_rotation)) * 180 / np.pi
        )
        tilt.append(
            np.degrees(
                np.arccos(np.clip(np.dot(ref_rotation[2], ekf_rotation[2]), -1, 1))
            )
        )
        ref_velocity = np.array([row[f"velocity_{a}_ref"] for a in AXES])
        ekf_velocity = np.array([row[f"velocity_{a}_ekf"] for a in AXES])
        body_velocity_error.append(
            np.linalg.norm(ekf_velocity - ref_rotation @ ref_velocity)
        )
        body_vertical_error.append(ekf_velocity[2] - (ref_rotation @ ref_velocity)[2])
        # Sport foot arrays use Unitree FR/FL/RR/RL; loader uses FL/FR/RL/RR.
        ref_feet = np.array(
            [row[f"foot_position_body_{j}"] for j in range(12)]
        ).reshape(4, 3)[FORCE_ORDER]
        ekf_feet = np.array([[row[f"foot{leg}_{a}"] for a in AXES] for leg in range(4)])
        foot_error.append(
            np.sqrt(np.mean((ref_feet - ekf_feet) ** 2))
            if np.isfinite(ref_feet).all() and np.any(ref_feet != 0)
            else np.nan
        )
    joined["attitude_error_deg"] = angle
    joined["tilt_error_deg"] = tilt
    joined["velocity_error_if_ref_body_frame"] = body_velocity_error
    joined["velocity_z_error_if_ref_body_frame"] = body_vertical_error
    joined["foot_coordinate_rmse_m"] = foot_error
    joined["velocity_vector_error"] = np.linalg.norm(
        joined[[f"velocity_{a}_error" for a in AXES]], axis=1
    )
    return joined


def metrics(run, joined):
    result = []
    for label, mask in [
        ("startup_0_2s", joined.age_s < 2),
        ("startup_2_5s", (joined.age_s >= 2) & (joined.age_s < 5)),
        ("after_5s", joined.age_s >= 5),
        ("all", joined.age_s >= 0),
    ]:
        part = joined[mask]
        if part.empty:
            continue
        record = {"run": run, "period": label, "samples": len(part)}
        for key in [
            "body_height_error",
            "position_z_aligned_error",
            "position_vector_aligned_error",
            "velocity_z_error",
            "velocity_vector_error",
            "attitude_error_deg",
            "foot_coordinate_rmse_m",
            "tilt_error_deg",
            "velocity_error_if_ref_body_frame",
            "velocity_z_error_if_ref_body_frame",
        ]:
            v = part[key].to_numpy()
            v = v[np.isfinite(v)]
            record[f"{key}_rmse"] = float(np.sqrt(np.mean(v**2))) if len(v) else None
            record[f"{key}_mean"] = float(np.mean(v)) if len(v) else None
        result.append(record)
    return result


def plot(run, estimated, joined, output):
    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
    origin = estimated.t.iloc[0]
    for _, part in estimated.groupby("segment"):
        time = part.t - origin
        axes[0].plot(time, part.position_z, color="C0", linewidth=0.7)
        axes[1].plot(time, part.velocity_z, color="C0", linewidth=0.7)
        for axis in AXES:
            axes[3].plot(time, part[f"accel_bias_{axis}"], linewidth=0.7, label=axis)
    if not joined.empty:
        # Scatter never draws a connecting line through missing sport telemetry.
        time = joined.reference_t - origin
        axes[0].scatter(
            time, joined.body_height, s=2, color="C1", label="Sport body_height"
        )
        axes[1].scatter(
            time, joined.velocity_z_ref, s=2, color="C1", label="Sport velocity_z"
        )
        axes[2].scatter(
            time, joined.attitude_error_deg, s=2, color="C2", label="Full attitude"
        )
        axes[2].scatter(time, joined.tilt_error_deg, s=2, color="C3", label="Tilt only")
    axes[0].plot([], [], color="C0", label="Lowstate-only InEKF base z")
    for ax, ylabel in zip(
        axes,
        ["Height (m)", "World vz (m/s)", "Attitude diff (deg)", "Accel bias (m/s²)"],
    ):
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    axes[0].legend()
    axes[1].legend()
    axes[2].legend()
    axes[3].legend()
    for _, part in estimated.groupby("segment"):
        for ax in axes:
            start = part.t.iloc[0] - origin
            ax.axvspan(start, start + 5, color="gray", alpha=0.12)
    axes[-1].set_xlabel("Seconds since first filter initialization")
    fig.suptitle(f"{run}: INRIA InEKF vs onboard estimate (not ground truth)")
    fig.tight_layout()
    fig.savefig(output / f"{run}_comparison.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--logs", type=Path, default=ROOT / "deployment_logs")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "figures/inekf",
    )
    parser.add_argument("--run", help="Optional exact run-directory name")
    parser.add_argument("--clock", choices=["t", "tick"], default="t")
    parser.add_argument(
        "--config", type=Path, help="JSON overrides of the documented defaults"
    )
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Recompute comparisons from existing replay state CSVs",
    )
    args = parser.parse_args()
    cfg = dict(DEFAULTS)
    if args.config:
        overrides = json.loads(args.config.read_text())
        if overrides.keys() - cfg.keys():
            raise ValueError("Unknown configuration keys")
        cfg.update(overrides)
    args.output.mkdir(parents=True, exist_ok=True)
    model = Go2Model()
    audit = {
        "parameters": cfg,
        "clock": args.clock,
        "urdf_sha256": hashlib.sha256(URDF.read_bytes()).hexdigest(),
        "inekf_revision": "6047ef98b8984ad041ce10849b351df17de4dfe8",
        "onboard_covariance_available": False,
        "runs": {},
    }
    summaries = []
    for low_path in sorted(args.logs.rglob("lowstate.csv")):
        run = low_path.parent.name
        if args.run and run != args.run:
            continue
        state_path = args.output / f"{run}_state.csv"
        if args.compare_only:
            previous = json.loads((args.output / "audit.json").read_text())
            if {**DEFAULTS, **previous["parameters"]} != cfg or previous[
                "clock"
            ] != args.clock:
                raise ValueError("Cached replay parameters/clock differ")
            estimated = pd.read_csv(state_path)
            estimated = estimated.rename(
                columns={
                    "position_z_variance": "invariant_position_z_variance",
                    "velocity_z_variance": "invariant_velocity_z_variance",
                }
            )
            estimated.to_csv(state_path, index=False)
            replay_audit = previous["runs"][run].copy()
            low_audit = replay_audit.pop("lowstate")
            replay_audit.pop("sport", None)
        else:
            low, low_audit = read_log(low_path)
            estimated, replay_audit = replay(low, cfg, model, args.clock)
            estimated.to_csv(state_path, index=False)
        sport_path = low_path.with_name("sportmodestate.csv")
        joined = pd.DataFrame()
        sport_audit = {}
        if sport_path.exists():
            sport, sport_audit = read_log(sport_path)
            sport_audit["total_rows"] = len(sport)
            core = ["body_height", "imu_rpy_r", "imu_rpy_p", "imu_rpy_y"]
            core += [f"{kind}_{a}" for kind in ("position", "velocity") for a in AXES]
            numeric = sport[core].apply(pd.to_numeric, errors="coerce")
            sport_audit["invalid_core_rows"] = int(
                (~np.isfinite(numeric).all(axis=1)).sum()
            )
            feet = sport[[f"foot_position_body_{j}" for j in range(12)]].apply(
                pd.to_numeric, errors="coerce"
            )
            sport_audit["zero_foot_array_rows"] = int((feet == 0).all(axis=1).sum())
            joined = compare(estimated, sport, cfg)
            joined.to_csv(args.output / f"{run}_matched.csv", index=False)
            if not joined.empty:
                summaries.extend(metrics(run, joined))
        audit["runs"][run] = {
            "lowstate": low_audit,
            "sport": sport_audit,
            **replay_audit,
            "matched_samples": len(joined),
        }
        plot(run, estimated, joined, args.output)
        print(
            f"{run}: {len(estimated)} states, {len(joined)} reference matches",
            flush=True,
        )
    pd.DataFrame(summaries).to_csv(args.output / "comparison_summary.csv", index=False)
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
