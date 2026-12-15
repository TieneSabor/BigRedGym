"""Plot foot force and IMU attitude for the first jump on 2026-12-08_06-34-11."""

from pathlib import Path

from plot_jump_foot_force import (
    GRAVITY,
    OUTPUT,
    ROOT,
    URDF,
    force_segments,
    model_mass_kg,
    triggered_lowstate,
)
from plot_jump_roll_pitch import ANGLES, angle_segments, plt

RUN = "2026-12-08_06-34-11"
WINDOW_S = 1.0


def main():
    title = f"{RUN} · trigger 1"
    (logs,) = (ROOT / "deployment_logs").rglob(f"{RUN}/control.csv")
    event = next(
        (item for item in triggered_lowstate(logs.parent) if item[0] == title), None
    )
    if event is None or event[3] is None:
        raise SystemExit(f"No confirmed flight for {title}")
    _, low, t0, (takeoff, landing) = event
    low = low.loc[(low.t - t0).between(0, WINDOW_S)]
    fig, (force_ax, angle_ax) = plt.subplots(
        1, 2, figsize=(10, 3.6), sharex=True, layout="constrained"
    )

    for t, force in force_segments(low, t0, newtons_per_unit=1):
        force_ax.plot(t, force, color="#0072B2", lw=1.2)
    weight = model_mass_kg(URDF) * GRAVITY
    force_ax.axhline(weight, color="0.25", ls="--", label=f"Weight: {weight:.1f} N")
    force_ax.set(title="Total foot force", ylabel="Force (N, assumed conversion)")
    force_ax.legend(loc="upper right")

    for field, label, color in ANGLES:
        for i, (t, y) in enumerate(angle_segments(low, t0, field, WINDOW_S)):
            angle_ax.plot(t, y, color=color, lw=1.15, label=label if i == 0 else None)
    angle_ax.axhline(0, color="0.45", lw=0.7)
    angle_ax.set(title="IMU roll and pitch", ylabel="Angle (°)", ylim=(-45, 45))
    angle_ax.legend(loc="upper right")

    for ax in (force_ax, angle_ax):
        ax.axvspan(takeoff, landing, color="#009E73", alpha=0.24, lw=0)
        ax.set(xlim=(0, WINDOW_S), xlabel="Time since trigger (s)")
        ax.grid(alpha=0.2)
    output = Path(OUTPUT) / f"{RUN}_trigger1_force_roll_pitch.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
