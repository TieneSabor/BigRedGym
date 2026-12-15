"""Summarize saved baseline/workaround comparisons without rerunning filters."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
ERRORS = {
    "body_height_error": "Height RMSE (m)",
    "position_vector_aligned_error": "Aligned position RMSE (m)",
    "velocity_z_error": "vz RMSE (m/s)",
    "velocity_vector_error": "Velocity RMSE (m/s)",
    "attitude_error_deg": "Attitude RMSE (deg)",
    "tilt_error_deg": "Tilt RMSE (deg)",
}


def rmse(series):
    values = np.asarray(series, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values**2))) if len(values) else np.nan


def contact_loss_time(state):
    """First >=0.1 s all-feet-off interval; not automatically physical flight."""
    no_contact = state.contacts == 0
    group = no_contact.ne(no_contact.shift()).cumsum()
    for _, part in state[no_contact].groupby(group[no_contact]):
        if part.t.iloc[-1] - part.t.iloc[0] >= 0.1:
            return float(part.t.iloc[0])
    return np.inf


def collect(directory, variant):
    summary, diagnostics, pooled = [], [], []
    audit = json.loads((directory / "audit.json").read_text())
    for run, details in audit["runs"].items():
        state = pd.read_csv(directory / f"{run}_state.csv")
        matched = pd.read_csv(directory / f"{run}_matched.csv")
        if matched.empty:
            continue
        loss = contact_loss_time(state)
        stages = {
            "startup_0_2s": matched.age_s < 2,
            "startup_2_5s": (matched.age_s >= 2) & (matched.age_s < 5),
            "after_5s": matched.age_s >= 5,
            "after_5s_before_contact_loss": (matched.age_s >= 5)
            & (matched.reference_t < loss),
        }
        for stage, mask in stages.items():
            part = matched[mask]
            if not len(part):
                continue
            summary.append(
                {
                    "variant": variant,
                    "run": run,
                    "period": stage,
                    "samples": len(part),
                    **{name: rmse(part[name]) for name in ERRORS},
                }
            )
            if stage == "after_5s":
                pooled.append(part[list(ERRORS)].assign(run=run))
        diagnostics.append(
            {
                "variant": variant,
                "run": run,
                "matched_samples": len(matched),
                "invalid_reference_rows": details["sport"].get(
                    "invalid_core_rows", np.nan
                ),
                "body_height_mean_error_m": matched.body_height_error.mean(),
                "body_height_error_p95_abs_m": matched.body_height_error.abs().quantile(
                    0.95
                ),
                "min_estimated_z_m": state.position_z.min(),
                "max_estimated_z_m": state.position_z.max(),
                "no_contact_sample_fraction": (state.contacts == 0).mean(),
                "first_sustained_contact_loss_t": loss if np.isfinite(loss) else None,
                "final_accel_bias_z": state.accel_bias_z.iloc[-1],
                "velocity_rmse_world_reference": rmse(matched.velocity_vector_error),
                "velocity_rmse_body_reference": rmse(
                    matched.velocity_error_if_ref_body_frame
                ),
            }
        )
    return (
        pd.DataFrame(summary),
        pd.DataFrame(diagnostics),
        pd.concat(pooled, ignore_index=True),
    )


def table(summary):
    columns = ["body_height_error", "velocity_z_error", "tilt_error_deg"]
    lines = [
        "| Run | Height RMSE (m) | vz RMSE (m/s) | Tilt RMSE (deg) |",
        "|---|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        values = " | ".join(f"{row[key]:.4f}" for key in columns)
        lines.append(f"| {row.run} | {values} |")
    return "\n".join(lines)


def startup_table(summary):
    """Median run RMSE, rather than pooling unequal-length startup windows."""
    columns = ["body_height_error", "velocity_z_error", "tilt_error_deg"]
    grouped = summary.groupby(["variant", "period"])[columns].median()
    lines = [
        "| Variant | Period | Height (m) | vz (m/s) | Tilt (deg) |",
        "|---|---|---:|---:|---:|",
    ]
    for (variant, period), row in grouped.iterrows():
        values = " | ".join(f"{row[key]:.4f}" for key in columns)
        lines.append(f"| {variant} | {period} | {values} |")
    return "\n".join(lines)


def plot_triggers(directory, output):
    events = pd.read_csv(PROJECT / "figures/event_summary.csv")
    rows = int(np.ceil(len(events) / 3))
    fig, axes = plt.subplots(rows, 3, figsize=(15, 3 * rows), squeeze=False)
    cache = {}
    for ax, (_, event) in zip(axes.flat, events.iterrows()):
        run = event["run"]
        if run not in cache:
            cache[run] = pd.read_csv(directory / f"{run}_state.csv")
        state = cache[run]
        trigger = event.trigger_time
        window = state[(state.t >= trigger - 5) & (state.t <= trigger + 5)]
        for _, part in window.groupby("segment"):
            ax.plot(part.t - trigger, part.position_z, linewidth=1)
        neighbors = events[
            (events.run == run) & (abs(events.trigger_time - trigger) <= 5)
        ]
        for other in neighbors.trigger_time:
            ax.axvline(
                other - trigger,
                color="gray",
                linestyle=":" if other != trigger else "--",
                linewidth=0.7,
            )
        ax.set(
            title=f"{run}\nt={trigger:.2f}",
            xlabel="Time from trigger (s)",
            ylabel="Base z (m)",
            xlim=(-5, 5),
        )
        ax.grid(alpha=0.25)
    for ax in list(axes.flat)[len(events) :]:
        ax.set_visible(False)
    fig.suptitle(
        "Lowstate-only InEKF — split-contact workaround; independent y axes\n"
        "No onboard height available to validate jumps"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--baseline", type=Path, default=PROJECT / "figures/inekf")
    parser.add_argument(
        "--split", type=Path, default=PROJECT / "figures/inekf_split_contacts"
    )
    args = parser.parse_args()
    summaries, diagnostics, aggregates = [], [], []
    for variant, directory in [
        ("upstream_batch", args.baseline),
        ("split_augmentation", args.split),
    ]:
        summary, diagnostic, pooled = collect(directory, variant)
        summaries.append(summary)
        diagnostics.append(diagnostic)
        aggregates.append(
            {
                "variant": variant,
                "samples": len(pooled),
                **{key: rmse(pooled[key]) for key in ERRORS},
            }
        )
    summary = pd.concat(summaries, ignore_index=True)
    diagnostic = pd.concat(diagnostics, ignore_index=True)
    summary.to_csv(PROJECT / "figures/inekf_method_comparison.csv", index=False)
    diagnostic.to_csv(PROJECT / "figures/inekf_run_diagnostics.csv", index=False)
    baseline = summary[
        (summary.variant == "upstream_batch") & (summary.period == "after_5s")
    ]
    split = summary[
        (summary.variant == "split_augmentation") & (summary.period == "after_5s")
    ]
    scores = []
    for row in aggregates:
        scores.append(
            f"- **{row['variant']}** ({row['samples']} matched samples): "
            f"height {row['body_height_error']:.4f} m; "
            f"aligned XYZ position {row['position_vector_aligned_error']:.4f} m; "
            f"vz {row['velocity_z_error']:.4f} m/s; "
            f"XYZ velocity {row['velocity_vector_error']:.4f} m/s; "
            f"attitude {row['attitude_error_deg']:.3f}°; "
            f"tilt {row['tilt_error_deg']:.3f}°."
        )
    text = (PROJECT / "INEKF_REPORT.template.md").read_text()
    for placeholder, content in {
        "{{BASELINE_TABLE}}": table(baseline),
        "{{SPLIT_TABLE}}": table(split),
        "{{POOLED_SCORES}}": "\n\n".join(scores),
        "{{STARTUP_TABLE}}": startup_table(summary),
    }.items():
        text = text.replace(placeholder, content)
    (PROJECT / "INEKF_REPORT.md").write_text(text)
    plot_triggers(args.split, PROJECT / "figures/inekf_trigger_aligned.png")
    print("Wrote INEKF_REPORT.md and method-comparison diagnostics")


if __name__ == "__main__":
    main()
