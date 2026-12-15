"""Compare lowstate inversion with height disagreement at logged sport samples."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from estimate_jump_height import QUAT, ROOT, read_log


ANALYSIS = ROOT / "docs/report/analysis/sim2real"
VARIANTS = ("upstream_batch", "split_augmentation")
MAX_GAP = 0.05


def intervals(t, mask):
    """Return inclusive sample bounds, never joining across telemetry gaps."""
    idx = np.flatnonzero(mask)
    cuts = np.flatnonzero((np.diff(idx) != 1) | (np.diff(t[idx]) > MAX_GAP)) + 1
    return [(t[g[0]], t[g[-1]]) for g in np.split(idx, cuts) if len(g)]


def gravity_z(quat):
    """Body-frame z component of a unit world-down vector, Unitree WXYZ."""
    return 2 * np.sum(quat[:, 1:3] ** 2, axis=1) / np.sum(quat**2, axis=1) - 1


def nearest(t, query):
    right = np.clip(np.searchsorted(t, query), 0, len(t) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(abs(query - t[left]) <= abs(query - t[right]), left, right)


def main():
    sources = ANALYSIS / "figures/inekf_updates"
    out = ANALYSIS / "figures/rollover_height"
    out.mkdir(exist_ok=True)
    all_intervals, all_summary = [], []
    for path in sorted((ROOT / "deployment_logs").rglob("lowstate.csv")):
        run = path.parent.name
        low, _ = read_log(path)
        low = low[["t", *QUAT]].apply(pd.to_numeric, errors="coerce").dropna()
        q = low[QUAT].to_numpy()
        valid = np.isfinite(low).all(axis=1) & (np.linalg.norm(q, axis=1) > 0.5)
        raw_t = low.loc[valid, "t"].to_numpy()
        t0 = raw_t[0]
        t, gz = raw_t - t0, gravity_z(q[valid])
        inverted = intervals(t, gz > 0)
        all_intervals.extend((run, "lowstate_inversion", a, b) for a, b in inverted)

        fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(11, 5))
        top.plot(t, gz, lw=0.7)
        top.axhline(0, color="k", lw=0.7)
        top.set_ylabel("Body gravity z / g")
        for a, b in inverted:
            top.axvspan(a, b, color="tab:red", alpha=0.2)
            bottom.axvspan(a, b, color="tab:red", alpha=0.2)

        has_event = bool(inverted)
        for variant in VARIANTS:
            f = pd.read_csv(sources / variant / f"{run}_updates.csv.gz")
            f = f.loc[f.match_dt_s.abs().groupby(f.reference_index).idxmin()]
            f = f.sort_values("reference_t")
            st = f.reference_t.to_numpy() - t0
            err = f.post_height_error.to_numpy()
            idx = nearest(t, st)
            paired = abs(t[idx] - st) <= 0.012
            up = paired & (gz[idx] > 0)
            bad = abs(err) > 1
            sport_up = -np.cos(f.ref_imu_rpy_r) * np.cos(f.ref_imu_rpy_p) > 0
            bad_intervals = intervals(st, bad)
            has_event |= bool(bad_intervals)
            for label, bounds in [
                ("large_error", bad_intervals),
                ("overlap", intervals(st, up & bad)),
                ("inverted_at_sport", intervals(st, up)),
            ]:
                all_intervals.extend(
                    (run, f"{variant}_{label}", a, b) for a, b in bounds
                )
            all_summary.append(
                {
                    "run": run,
                    "variant": variant,
                    "sport_samples": len(st),
                    "sport_with_quaternion": paired.sum(),
                    "inversion_samples": up.sum(),
                    "sport_attitude_inversion_samples": sport_up.sum(),
                    "attitude_sign_disagreement": (paired & (up != sport_up)).sum(),
                    "large_error_samples": bad.sum(),
                    "overlap_samples": (up & bad).sum(),
                    "first_inversion_s": inverted[0][0] if inverted else np.nan,
                    "first_large_error_s": st[bad][0] if bad.any() else np.nan,
                }
            )
            blocks = np.split(
                np.arange(len(st)), np.flatnonzero(np.diff(st) > 0.05) + 1
            )
            for i, block in enumerate(blocks):
                bottom.plot(
                    st[block],
                    err[block],
                    lw=0.8,
                    color={
                        "upstream_batch": "tab:blue",
                        "split_augmentation": "tab:orange",
                    }[variant],
                    label=variant if i == 0 else None,
                )

        for y in [-1, 1]:
            bottom.axhline(y, color="k", ls="--", lw=0.7)
        bottom.set_ylabel("EKF − sport height (m)")
        bottom.set_xlabel("Seconds since first valid lowstate attitude")
        bottom.legend()
        top.set_title(f"{run}: red shading = body gravity z > 0")
        fig.tight_layout()
        if has_event:
            fig.savefig(out / f"{run}.png", dpi=150)
        plt.close(fig)

    pd.DataFrame(all_summary).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(all_intervals, columns=["run", "kind", "start_s", "end_s"]).to_csv(
        out / "intervals.csv", index=False
    )


if __name__ == "__main__":
    main()
