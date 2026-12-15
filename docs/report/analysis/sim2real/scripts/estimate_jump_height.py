"""Trigger-aligned inertial height estimates; no landing constraints or detrending."""

import argparse
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[5]
OUTPUT = Path(__file__).resolve().parents[1] / "figures"
GRAVITY = 9.80665
QUAT = [f"imu_quat_{axis}" for axis in "wxyz"]
ACCEL = [f"imu_accel_{axis}" for axis in "xyz"]
GYRO = [f"imu_gyro_{axis}" for axis in "xyz"]


def read_log(path):
    """Remove corrupt NUL bytes in memory only; expose corruption in the audit."""
    data = path.read_bytes()
    frame = pd.read_csv(io.BytesIO(data.replace(b"\0", b"")))
    frame["t"] = pd.to_numeric(frame["t"], errors="coerce")
    invalid_times = int((~np.isfinite(frame["t"])).sum())
    frame = frame[np.isfinite(frame["t"])].copy()
    # Never silently reorder a clock reset into a seemingly continuous recording.
    if (np.diff(frame["t"]) < 0).any():
        raise ValueError(f"Nonmonotonic timestamps in {path}")
    return frame.drop_duplicates("t", keep="last"), {
        "nul_bytes": data.count(b"\0"),
        "invalid_timestamps": invalid_times,
    }


def world_acceleration(quaternion, acceleration):
    """Rotate Unitree WXYZ body-frame specific force into world coordinates."""
    quaternion = np.asarray(quaternion, dtype=float)
    norms = np.linalg.norm(quaternion, axis=1)
    if not np.isfinite(quaternion).all() or np.any(norms < 0.5):
        raise ValueError("Invalid IMU quaternion")
    q = quaternion / norms[:, None]
    vector = q[:, 1:]
    return acceleration + 2 * np.cross(
        vector, np.cross(vector, acceleration) + q[:, :1] * acceleration
    )


def cumulative_trapezoid(values, times):
    return np.r_[0.0, np.cumsum(np.diff(times) * (values[:-1] + values[1:]) / 2)]


def integrate_height(times, acceleration, anchor_time, height, velocity):
    """Integrate both directions from an anchor included in the time grid."""
    anchor = np.flatnonzero(times == anchor_time).item()
    integrated_velocity = cumulative_trapezoid(acceleration, times)
    velocities = integrated_velocity - integrated_velocity[anchor] + velocity
    heights = cumulative_trapezoid(velocities, times)
    return heights - heights[anchor] + height, velocities


def trigger_events(control, scale):
    """A reset/idle-to-active edge is an event, not every active timer row."""
    timer = pd.to_numeric(control["obs_time_since_trigger_0"], errors="coerce")
    timer = timer * scale
    events = []
    previous = None
    for index, value in timer.items():
        if not np.isfinite(value):
            previous = None
            continue
        # A timer restart also catches a reset row lost by the CSV queue.
        restart = previous is not None and value < previous - 0.05
        if value >= 0 and previous is not None and (previous < 0 or restart):
            row = control.loc[index]
            if row["state"] == "CUSTOM_CTRL":
                events.append(
                    {
                        "trigger_time": float(row["t"] - value),
                        "observed_timer": float(value),
                        "goal_height_observation": float(row["obs_goal_height_0"]),
                        "detection": "timer_restart" if restart else "idle_to_active",
                    }
                )
        previous = value
    return events


def prepare_imu(frame):
    columns = QUAT + ACCEL + GYRO
    values = frame[columns].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(values).all(axis=1)
    valid &= np.linalg.norm(values[QUAT], axis=1) > 0.5
    result = frame.loc[valid, ["t"]].copy()
    values = values.loc[valid]
    result["specific_force_z"] = world_acceleration(
        values[QUAT].to_numpy(), values[ACCEL].to_numpy()
    )[:, 2]
    result["gyro_norm"] = np.linalg.norm(values[GYRO], axis=1)
    return result, int((~valid).sum())


def estimate_event(imu, sport, event, before, after, max_gap):
    trigger = event["trigger_time"]
    anchors = sport[sport.t <= trigger].copy()
    for key in ("body_height", "velocity_z"):
        anchors[key] = pd.to_numeric(anchors[key], errors="coerce")
    anchors = anchors[np.isfinite(anchors[["body_height", "velocity_z"]]).all(axis=1)]
    if anchors.empty:
        raise ValueError("No preceding finite body_height/velocity_z anchor")
    anchor = anchors.iloc[-1]
    at = float(anchor.t)
    times = imu.t.to_numpy()
    if not times[0] <= at <= times[-1]:
        raise ValueError("Height anchor outside valid IMU coverage")
    # Select only the uninterrupted IMU segment containing the anchor.
    breaks = np.flatnonzero(np.diff(times) > max_gap)
    left, right = times[0], times[-1]
    for index in breaks:
        if times[index] < at < times[index + 1]:
            raise ValueError("Height anchor falls in an IMU gap")
        if times[index + 1] <= at:
            left = times[index + 1]
        elif times[index] >= at:
            right = times[index]
            break
    start = max(left, min(at, trigger - before))
    end = min(right, trigger + after)
    if end <= trigger or start >= trigger:
        raise ValueError("No continuous IMU coverage from anchor through trigger")
    grid = np.unique(np.r_[at, times[(times >= start) & (times <= end)]])
    az = np.interp(grid, times, imu.specific_force_z) - GRAVITY
    calibration = imu[(imu.t >= max(left, at - 1.0)) & (imu.t <= at)]
    # Conservative stationary screen; not a guarantee of zero translation.
    stationary = (
        len(calibration) >= 100
        and calibration.t.iloc[-1] - calibration.t.iloc[0] >= 0.8
        and calibration.gyro_norm.quantile(0.95) < 0.2
        and calibration.specific_force_z.std() < 0.2
        and abs(anchor.velocity_z) < 0.05
    )
    bias = (
        float(calibration.specific_force_z.median() - GRAVITY) if stationary else np.nan
    )
    h, v = integrate_height(grid, az, at, anchor.body_height, anchor.velocity_z)
    if stationary:
        corrected, corrected_v = integrate_height(
            grid, az - bias, at, anchor.body_height, anchor.velocity_z
        )
    else:
        corrected = corrected_v = np.full(len(grid), np.nan)
    samples = pd.DataFrame(
        {
            "relative_time_s": grid - trigger,
            "height_gravity_only_m": h,
            "height_bias_corrected_m": corrected,
            "velocity_gravity_only_m_s": v,
            "velocity_bias_corrected_m_s": corrected_v,
            "acceleration_world_z_m_s2": az,
        }
    )
    samples = samples[samples.relative_time_s >= -before]
    details = {
        **event,
        "anchor_time": at,
        "anchor_age_s": trigger - at,
        "anchor_body_height_m": float(anchor.body_height),
        "anchor_velocity_z_m_s": float(anchor.velocity_z),
        "stationary_calibration_passed": bool(stationary),
        "world_z_bias_m_s2": bias,
        "coverage_start_s": float(samples.relative_time_s.min()),
        "coverage_end_s": float(samples.relative_time_s.max()),
    }
    return samples, details


def plot_events(records, output, title, before, after, neighboring=False):
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    for number, (label, samples, details, neighbors) in enumerate(records):
        color = plt.get_cmap("tab20")(number % 20)
        for ax, key in zip(axes, ["height_bias_corrected_m", "height_gravity_only_m"]):
            ax.plot(samples.relative_time_s, samples[key], label=label, color=color)
        if neighboring:
            for other in neighbors:
                relative = other - details["trigger_time"]
                if -before <= relative <= after and abs(relative) > 1e-5:
                    for ax in axes:
                        ax.axvline(relative, color=color, alpha=0.25, linestyle=":")
    for ax, subtitle in zip(
        axes,
        ["Pre-anchor stationary bias corrected", "Gravity only (drift diagnostic)"],
    ):
        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set(title=subtitle, ylabel="Estimated height (m)", xlim=(-before, after))
        ax.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=6, ncol=3, loc="lower center")
    axes[-1].set_xlabel("Time relative to trigger (s)")
    fig.suptitle(title + "\nIMU dead reckoning — not measured jump height")
    fig.tight_layout(rect=(0, 0.03 + 0.018 * np.ceil(len(records) / 3), 1, 1))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_event_grid(records, output, before, after):
    """Independent y axes keep old-anchor drift from hiding shorter estimates."""
    rows = int(np.ceil(len(records) / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(18, 3 * rows), squeeze=False)
    for ax, (label, samples, details, neighbors) in zip(axes.flat, records):
        ax.plot(samples.relative_time_s, samples.height_bias_corrected_m)
        ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
        for other in neighbors:
            relative = other - details["trigger_time"]
            if -before <= relative <= after and abs(relative) > 1e-5:
                ax.axvline(relative, color="gray", linestyle=":", alpha=0.5)
        ax.set(
            title=f"{label}\nAnchor age: {details['anchor_age_s']:.2f} s",
            xlabel="Time from trigger (s)",
            ylabel="Estimated height (m)",
            xlim=(-before, after),
        )
        ax.grid(alpha=0.25)
    for ax in list(axes.flat)[len(records) :]:
        ax.set_visible(False)
    fig.suptitle(
        "Bias-corrected inertial estimates — independent y scales; drift retained\n"
        "Dotted lines: neighboring triggers. Not measured jump height."
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=ROOT / "deployment_logs")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--before", type=float, default=5.0)
    parser.add_argument("--after", type=float, default=5.0)
    parser.add_argument("--max-gap", type=float, default=0.05)
    args = parser.parse_args()
    if min(args.before, args.after, args.max_gap) <= 0:
        parser.error("Window durations and max-gap must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    records, summaries, audit = [], [], []
    for control_path in sorted(args.logs.rglob("control.csv")):
        directory = control_path.parent
        run = directory.name
        control, corruption = read_log(control_path)
        meta = json.loads(directory.joinpath("meta.json").read_text())
        scaling = (meta.get("policy_bundle") or {}).get("scaling", {})
        scale = float(scaling.get("time_since_trigger", 1.0))
        events = trigger_events(control, scale)
        entry = {
            "run": str(directory.relative_to(args.logs)),
            "events": len(events),
            "control": corruption,
        }
        audit.append(entry)
        if not events:
            continue
        low, entry["lowstate"] = read_log(directory / "lowstate.csv")
        sport, entry["sportmodestate"] = read_log(directory / "sportmodestate.csv")
        imu, entry["invalid_imu_rows"] = prepare_imu(low)
        per_run = []
        for number, event in enumerate(events, 1):
            label = f"{run} #{number}"
            try:
                samples, details = estimate_event(
                    imu, sport, event, args.before, args.after, args.max_gap
                )
            except ValueError as error:
                summaries.append({"run": run, "event": number, "error": str(error)})
                continue
            details.update(run=run, event=number)
            summaries.append(details)
            samples.to_csv(args.output / f"{run}_event{number:02d}.csv", index=False)
            record = (label, samples, details, [e["trigger_time"] for e in events])
            per_run.append(record)
            records.append(record)
        if per_run:
            plot_events(
                per_run,
                args.output / f"{run}_estimated_height.png",
                run + " (colored dotted lines: neighboring triggers)",
                args.before,
                args.after,
                neighboring=True,
            )
    pd.DataFrame(summaries).to_csv(args.output / "event_summary.csv", index=False)
    (args.output / "log_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if records:
        plot_event_grid(
            records,
            args.output / "all_events_estimated_height.png",
            args.before,
            args.after,
        )
        plot_events(
            records,
            args.output / "all_logs_estimated_height.png",
            f"All deployment logs: {len(records)} trigger-aligned estimates",
            args.before,
            args.after,
        )
    print(f"Estimated {len(records)} events from {len(audit)} runs: {args.output}")


if __name__ == "__main__":
    main()
