"""Find the latest two-second stationary lowstate window before each jump."""

from pathlib import Path

import numpy as np
import pandas as pd

from estimate_jump_height import ACCEL, GYRO, QUAT, ROOT, read_log
from replay_inekf import DEFAULTS, DQ, FORCES, clean_packets

ANALYSIS = Path(__file__).resolve().parents[1]
WINDOW_S = 2.0
LOOKBACK_S = 5.0


def stable_windows(frame, trigger_times):
    """Search cleaned packets; return times and metrics, not an EKF input."""
    t = frame.t.to_numpy()
    tick = frame.tick.to_numpy()
    force = frame[FORCES].to_numpy()
    accel = frame[ACCEL].to_numpy()
    gyro = np.linalg.norm(frame[GYRO], axis=1)
    joint_speed = frame[DQ].abs().max(axis=1).to_numpy()
    wxyz = frame[QUAT].to_numpy()
    upright = 1 - 2 * np.sum(wxyz[:, 1:3] ** 2, axis=1) / np.sum(wxyz**2, axis=1)
    good = (
        (force.min(axis=1) >= DEFAULTS["contact_threshold"])
        & (gyro < 0.2)
        & (joint_speed < 0.3)
        & (upright >= np.cos(np.deg2rad(35)))
    )
    gap_s = DEFAULTS["max_gap_s"]
    host_dt = np.diff(t)
    tick_dt = np.diff(tick) / 1000
    broken = (host_dt <= 0) | (host_dt > gap_s) | (tick_dt <= 0) | (tick_dt > gap_s)
    bad_prefix = np.r_[0, np.cumsum(~good)]
    gap_prefix = np.r_[0, np.cumsum(broken)]
    starts = np.searchsorted(t, t - WINDOW_S, side="right") - 1
    cache = {}
    for trigger in trigger_times:
        row = {"status": "no_stable_window"}
        earliest = np.searchsorted(t, trigger - LOOKBACK_S)
        for end in range(np.searchsorted(t, trigger, side="left") - 1, -1, -1):
            start = starts[end]
            if start < earliest:
                break
            if bad_prefix[end + 1] != bad_prefix[start]:
                continue
            if gap_prefix[end] != gap_prefix[start]:
                continue
            if end not in cache:
                section = slice(start, end + 1)
                low, median, high = np.percentile(force[section], [5, 50, 95], axis=0)
                spread = high - low
                accel_std = accel[section].std(axis=0).max()
                cache[end] = (median, spread, accel_std)
            median, spread, accel_std = cache[end]
            if spread.max() > 10 or accel_std > 0.2:
                continue
            row = {
                "status": "found",
                "start_t": t[start],
                "end_t": t[end],
                "start_relative_s": t[start] - trigger,
                "end_relative_s": t[end] - trigger,
                "samples": end - start + 1,
                "max_accel_axis_std_m_s2": accel_std,
            }
            row.update({f"{name}_median": x for name, x in zip(FORCES, median)})
            row.update({f"{name}_p95_minus_p05": x for name, x in zip(FORCES, spread)})
            break
        yield row


def main():
    events = pd.read_csv(ANALYSIS / "figures/event_summary.csv")
    rows = []
    for run, group in events.groupby("run"):
        (path,) = (ROOT / "deployment_logs").rglob(f"{run}/lowstate.csv")
        clean, _, _ = clean_packets(read_log(path)[0])
        group = group.sort_values("trigger_time")
        for ev, result in zip(
            group.itertuples(), stable_windows(clean, group.trigger_time)
        ):
            rows.append(
                dict(run=run, event=ev.event, trigger_t=ev.trigger_time, **result)
            )
    output = ANALYSIS / "figures/stable_pretrigger.csv"
    pd.DataFrame(rows).to_csv(output, index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
