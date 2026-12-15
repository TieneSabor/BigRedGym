"""Generate paired-update comparisons from completed per-run summary files."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from diagnose_inekf_updates import ERRORS, PROJECT, plot_updates


def pool_updates(summary):
    rows = []
    groups = ["variant", "period", "contact_group", "metric"]
    for keys, part in summary.groupby(groups):
        weights = part.updates.to_numpy()
        record = dict(zip(groups, keys))
        record["updates"] = int(weights.sum())
        for key in ["prediction_rmse", "correction_rmse"]:
            record[key] = np.sqrt(np.average(part[key] ** 2, weights=weights))
        for key in [
            "mean_abs_error_change",
            "improved_fraction",
            "worsened_fraction",
            "unchanged_fraction",
        ]:
            record[key] = np.average(part[key], weights=weights)
        rows.append(record)
    return pd.DataFrame(rows)


def pooled_table(frame):
    lines = [
        "| Variant | Metric | Prediction RMSE | Post-update RMSE | "
        "Mean Δabs error | Improved / worsened / unchanged |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in frame.iterrows():
        fractions = " / ".join(
            f"{100 * row[key]:.1f}%"
            for key in ["improved_fraction", "worsened_fraction", "unchanged_fraction"]
        )
        lines.append(
            f"| {row.variant} | {ERRORS[row.metric]} | {row.prediction_rmse:.6f} | "
            f"{row.correction_rmse:.6f} | {row.mean_abs_error_change:+.3e} | "
            f"{fractions} |"
        )
    return "\n".join(lines)


def run_table(summary):
    part = summary[
        (summary.variant == "split_augmentation")
        & (summary.period == "all")
        & (summary.contact_group == "all")
    ]
    lines = [
        "| Run | Height RMSE pred → post (m) | vz RMSE pred → post (m/s) | "
        "Mean Δabs vz (m/s) | vz improved / worsened / unchanged |",
        "|---|---:|---:|---:|---:|",
    ]
    for run, group in part.groupby("run"):
        height = group[group.metric == "height_error"].iloc[0]
        velocity = group[group.metric == "velocity_z_error"].iloc[0]
        fractions = " / ".join(
            f"{100 * velocity[key]:.1f}%"
            for key in ["improved_fraction", "worsened_fraction", "unchanged_fraction"]
        )
        lines.append(
            f"| {run} | {height.prediction_rmse:.6f} → "
            f"{height.correction_rmse:.6f} | {velocity.prediction_rmse:.6f} → "
            f"{velocity.correction_rmse:.6f} | "
            f"{velocity.mean_abs_error_change:+.3e} | {fractions} |"
        )
    return "\n".join(lines)


def support_table(directory):
    lines = [
        "| Variant | Runs | All replay updates | Sport-supported pairs | "
        "Distinct reference samples | Per-run p95 timestamp mismatch (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for path in sorted(directory.glob("*/audit.json")):
        runs = list(json.loads(path.read_text())["runs"].values())
        total = sum(run["prediction_correction_updates"] for run in runs)
        pairs = sum(run["sport_supported_updates"] for run in runs)
        references = sum(run["unique_reference_samples"] for run in runs)
        timing = [
            run["absolute_match_dt_p95_s"] * 1000
            for run in runs
            if run["absolute_match_dt_p95_s"] is not None
        ]
        interval = f"{min(timing):.3f}–{max(timing):.3f}" if timing else "unavailable"
        lines.append(
            f"| {path.parent.name} | {len(runs)} | {total} | {pairs} | "
            f"{references} | {interval} |"
        )
    return "\n".join(lines)


def findings(pooled):
    contact = pooled[
        (pooled.period == "all")
        & (pooled.contact_group == "contact")
        & (pooled.metric == "velocity_z_error")
    ]
    lines = []
    for _, row in contact.iterrows():
        lines.append(
            f"- **{row.variant}**, contact-supported: vertical-velocity "
            f"disagreement increases on **{100 * row.worsened_fraction:.1f}%** "
            f"of updates; mean change in absolute error is "
            f"**{row.mean_abs_error_change:+.3e} m/s per update**. "
            f"RMSE changes from {row.prediction_rmse:.6f} to "
            f"{row.correction_rmse:.6f} m/s."
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT / "figures/inekf_updates")
    parser.add_argument(
        "--plots", action="store_true", help="Redraw saved update pairs"
    )
    args = parser.parse_args()
    summary = pd.concat(
        [pd.read_csv(path) for path in sorted(args.input.glob("*/update_summary.csv"))],
        ignore_index=True,
    )
    pooled = pool_updates(summary)
    pooled.to_csv(args.input / "pooled_summary.csv", index=False)
    summary.to_csv(args.input / "all_runs_summary.csv", index=False)
    template = (PROJECT / "INEKF_UPDATES_REPORT.template.md").read_text()
    placeholders = {
        "{{ALL_TABLE}}": pooled_table(
            pooled[(pooled.period == "all") & (pooled.contact_group == "all")]
        ),
        "{{AFTER5_TABLE}}": pooled_table(
            pooled[(pooled.period == "after_5s") & (pooled.contact_group == "all")]
        ),
        "{{RUN_TABLE}}": run_table(summary),
        "{{SUPPORT_TABLE}}": support_table(args.input),
        "{{FINDINGS}}": findings(pooled),
        "{{CONTACT_TABLE}}": pooled_table(
            pooled[
                (pooled.period == "all")
                & pooled.contact_group.isin(["contact", "no_contact"])
                & pooled.metric.isin(["height_error", "velocity_z_error"])
            ].assign(variant=lambda part: part.variant + " / " + part.contact_group)
        ),
    }
    for placeholder, content in placeholders.items():
        template = template.replace(placeholder, content)
    (PROJECT / "INEKF_UPDATES_REPORT.md").write_text(template)
    if args.plots:
        for path in sorted(args.input.glob("*/*_updates.csv.gz")):
            plot_updates(
                pd.read_csv(path),
                path.name.removesuffix("_updates.csv.gz"),
                path.parent.name,
                path.parent,
            )
    print("Wrote INEKF_UPDATES_REPORT.md and pooled paired-update metrics")


if __name__ == "__main__":
    main()
