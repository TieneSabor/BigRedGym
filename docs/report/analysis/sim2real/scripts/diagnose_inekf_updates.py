"""Compare prediction/correction pairs at every update with valid sport support."""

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

from estimate_jump_height import ROOT, read_log
from go2_model import URDF, Go2Model
from replay_inekf import AXES, DEFAULTS, replay, state_record


PROJECT = Path(__file__).resolve().parents[1]
CORE = ["body_height", "imu_rpy_r", "imu_rpy_p", "imu_rpy_y"] + [
    f"{kind}_{a}" for kind in ("position", "velocity") for a in AXES
]
ERRORS = {
    "height_error": "Height (m)",
    "position_aligned_error": "Aligned XYZ position (m)",
    "velocity_z_error": "Vertical velocity (m/s)",
    "velocity_error": "XYZ velocity (m/s)",
    "attitude_error_deg": "Full attitude (deg)",
    "tilt_error_deg": "Tilt (deg)",
}


class UpdateComparison:
    """An observer only: sport never enters the estimator or its initialization."""

    def __init__(self, sport, model, tolerance):
        numeric = sport[["t"] + CORE].apply(pd.to_numeric, errors="coerce")
        self.reference = numeric[np.isfinite(numeric).all(axis=1)].copy()
        self.invalid_reference_rows = len(sport) - len(self.reference)
        self.reference = self.reference.sort_values("t").reset_index(drop=True)
        self.times = self.reference.t.to_numpy()
        self.values = self.reference[CORE].to_numpy()
        self.model = model
        self.tolerance = tolerance
        self.offsets = {}
        self.records = []
        self.pending = None
        self.updates = 0
        self.previous_contacts = None
        self.reference_rotations = np.array(
            [pin.rpy.rpyToMatrix(row[1:4]) for row in self.values]
        )

    def nearest(self, t):
        if not len(self.times):
            return None
        right = int(np.searchsorted(self.times, t))
        candidates = [i for i in (right - 1, right) if 0 <= i < len(self.times)]
        index = min(candidates, key=lambda i: abs(self.times[i] - t))
        return index if abs(self.times[index] - t) <= self.tolerance else None

    def __call__(self, stage, estimator, t, segment, age_s, imu, contacts):
        if stage == "prediction":
            self.updates += 1
            transition = self.previous_contacts is not None and not np.array_equal(
                contacts, self.previous_contacts
            )
            self.previous_contacts = contacts.copy()
            index = self.nearest(t)
            self.pending = None
            if index is not None:
                prior = state_record(
                    estimator, self.model, imu, t, segment, age_s, contacts
                )
                self.pending = (index, prior, transition)
            return
        if self.pending is None:
            return
        index, prior, transition = self.pending
        assert prior["t"] == t and prior["segment"] == segment
        posterior = state_record(
            estimator, self.model, imu, t, segment, age_s, contacts
        )
        ref = self.values[index]
        ref_position, ref_velocity = ref[4:7], ref[7:10]
        if segment not in self.offsets:
            self.offsets[segment] = self.vector(prior, "position") - ref_position
        result = {
            "t": t,
            "segment": segment,
            "age_s": age_s,
            "contacts": int(contacts.sum()),
            "contact_mask": sum(int(c) << j for j, c in enumerate(contacts)),
            "contact_transition": transition,
            "reference_index": index,
            "reference_t": self.times[index],
            "match_dt_s": t - self.times[index],
            **{f"ref_{key}": float(value) for key, value in zip(CORE, ref)},
        }
        rotation = self.reference_rotations[index]
        for prefix, record in [("pred", prior), ("post", posterior)]:
            result.update({f"{prefix}_{key}": value for key, value in record.items()})
            position_error = (
                self.vector(record, "position") - ref_position - self.offsets[segment]
            )
            velocity_error = self.vector(record, "velocity") - ref_velocity
            ekf_rotation = pin.rpy.rpyToMatrix(self.vector(record, "rpy"))
            errors = {
                "height_error": record["position_z"] - ref[0],
                "position_aligned_error": np.linalg.norm(position_error),
                "velocity_z_error": velocity_error[2],
                "velocity_error": np.linalg.norm(velocity_error),
                "attitude_error_deg": np.degrees(
                    np.linalg.norm(pin.log3(rotation.T @ ekf_rotation))
                ),
                "tilt_error_deg": np.degrees(
                    np.arccos(np.clip(rotation[2] @ ekf_rotation[2], -1, 1))
                ),
            }
            result.update({f"{prefix}_{key}": value for key, value in errors.items()})
            for j, axis in enumerate(AXES):
                result[f"{prefix}_position_{axis}_aligned_error"] = position_error[j]
                result[f"{prefix}_velocity_{axis}_error"] = velocity_error[j]
        for key in ERRORS:
            result[f"{key}_abs_change"] = abs(result[f"post_{key}"]) - abs(
                result[f"pred_{key}"]
            )
        self.records.append(result)
        self.pending = None

    @staticmethod
    def vector(record, prefix):
        return np.array([record[f"{prefix}_{a}"] for a in AXES])


def summarize(frame, run, variant):
    rows = []
    if frame.empty:
        return rows
    periods = {
        "all": np.ones(len(frame), dtype=bool),
        "startup_0_2s": frame.age_s < 2,
        "startup_2_5s": (frame.age_s >= 2) & (frame.age_s < 5),
        "after_5s": frame.age_s >= 5,
    }
    support = {
        "all": np.ones(len(frame), dtype=bool),
        "contact": frame.contacts > 0,
        "no_contact": frame.contacts == 0,
        "contact_transition": frame.contact_transition,
    }
    for period, time_mask in periods.items():
        for contact_group, contact_mask in support.items():
            part = frame[time_mask & contact_mask]
            if part.empty:
                continue
            for key in ERRORS:
                prior = part[f"pred_{key}"].to_numpy()
                post = part[f"post_{key}"].to_numpy()
                change = abs(post) - abs(prior)
                rows.append(
                    {
                        "variant": variant,
                        "run": run,
                        "period": period,
                        "contact_group": contact_group,
                        "metric": key,
                        "updates": len(part),
                        "unique_reference_samples": part.reference_index.nunique(),
                        "prediction_rmse": np.sqrt(np.mean(prior**2)),
                        "correction_rmse": np.sqrt(np.mean(post**2)),
                        "mean_abs_error_change": change.mean(),
                        "median_abs_error_change": np.median(change),
                        "p95_abs_correction_effect": np.quantile(abs(change), 0.95),
                        "improved_fraction": np.mean(change < -1e-10),
                        "worsened_fraction": np.mean(change > 1e-10),
                        "unchanged_fraction": np.mean(abs(change) <= 1e-10),
                    }
                )
    return rows


def plot_updates(frame, run, variant, output):
    if frame.empty:
        return
    fig, axes = plt.subplots(4, 2, figsize=(15, 12), sharex=True)
    time = frame.t - frame.t.iloc[0]
    for (left, right), key in zip(
        axes, ["height_error", "velocity_z_error", "velocity_error", "tilt_error_deg"]
    ):
        # Scatter only: never join points across missing reference telemetry.
        left.scatter(time, frame[f"pred_{key}"], s=1, label="After prediction")
        left.scatter(time, frame[f"post_{key}"], s=1, label="After correction")
        right.scatter(time, frame[f"{key}_abs_change"], s=1, color="C2")
        left.set_ylabel(ERRORS[key].replace(" (", " error ("))
        right.set_ylabel("Change in absolute error")
        for ax in (left, right):
            ax.axhline(0, color="black", linewidth=0.5)
            ax.grid(alpha=0.25)
    axes[0, 0].legend(markerscale=4)
    axes[0, 1].set_title("Post − prediction; negative means improved")
    for ax in axes[-1]:
        ax.set_xlabel("Seconds since first sport-supported update")
    fig.suptitle(
        f"{run} / {variant}\nPrediction/correction errors vs the same sport sample"
    )
    fig.tight_layout()
    fig.savefig(output / f"{run}_update_errors.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--logs", type=Path, default=ROOT / "deployment_logs")
    parser.add_argument(
        "--output", type=Path, default=PROJECT / "figures/inekf_updates"
    )
    parser.add_argument("--run")
    parser.add_argument("--clock", choices=["t", "tick"], default="t")
    parser.add_argument(
        "--variant",
        choices=["upstream_batch", "split_augmentation", "both"],
        default="both",
    )
    args = parser.parse_args()
    variants = (
        ["upstream_batch", "split_augmentation"]
        if args.variant == "both"
        else [args.variant]
    )
    model = Go2Model()
    for variant in variants:
        output = args.output / variant
        output.mkdir(parents=True, exist_ok=True)
        cfg = {
            **DEFAULTS,
            "split_contact_augmentation": variant == "split_augmentation",
        }
        audit = {
            "parameters": cfg,
            "clock": args.clock,
            "inekf_revision": "6047ef98b8984ad041ce10849b351df17de4dfe8",
            "urdf_sha256": hashlib.sha256(URDF.read_bytes()).hexdigest(),
            "onboard_covariance_available": False,
            "runs": {},
        }
        summaries = []
        for low_path in sorted(args.logs.rglob("lowstate.csv")):
            run = low_path.parent.name
            if args.run and args.run != run:
                continue
            sport_path = low_path.with_name("sportmodestate.csv")
            if not sport_path.exists():
                continue
            low, low_audit = read_log(low_path)
            sport, sport_audit = read_log(sport_path)
            observer = UpdateComparison(sport, model, cfg["match_tolerance_s"])
            _, replay_audit = replay(low, cfg, model, args.clock, observer=observer)
            frame = pd.DataFrame(observer.records)
            frame.to_csv(output / f"{run}_updates.csv.gz", index=False)
            summaries.extend(summarize(frame, run, variant))
            plot_updates(frame, run, variant, output)
            audit["runs"][run] = {
                **replay_audit,
                "lowstate": low_audit,
                "sport": sport_audit,
                "invalid_reference_rows": observer.invalid_reference_rows,
                "prediction_correction_updates": observer.updates,
                "sport_supported_updates": len(frame),
                "unique_reference_samples": int(frame.reference_index.nunique())
                if len(frame)
                else 0,
                "absolute_match_dt_p95_s": float(frame.match_dt_s.abs().quantile(0.95))
                if len(frame)
                else None,
                "shared_translation_offsets": {
                    str(k): v.tolist() for k, v in observer.offsets.items()
                },
            }
            print(
                f"{variant} / {run}: {len(frame)} sport-supported update pairs",
                flush=True,
            )
        pd.DataFrame(summaries).to_csv(output / "update_summary.csv", index=False)
        (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
