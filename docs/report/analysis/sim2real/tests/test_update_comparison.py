"""Prediction/correction pairs use one held-out reference and shared alignment."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagnose_inekf_updates import UpdateComparison, summarize  # noqa: E402
from estimate_jump_height import GRAVITY  # noqa: E402
from find_stable_pretrigger import stable_windows  # noqa: E402
from go2_model import Go2Model  # noqa: E402
from replay_inekf import ACCEL, DEFAULTS, FORCES, replay  # noqa: E402
from replay_flight_height import (  # noqa: E402
    FlightGate,
    SportInitializer,
    detect_flights,
    four_foot_contact_intervals,
)
from replay_rollover_recovery import RecoveryGate, phase_at  # noqa: E402
from report_inekf_updates import pool_updates  # noqa: E402
from test_inekf import stationary_data  # noqa: E402


def test_stable_pretrigger_windows_stay_within_lookback_and_reject_unloaded_feet():
    low = stationary_data(8)
    low.loc[low.t >= 2.8, FORCES[0]] = 19
    first, second = stable_windows(low, [3.2, 6.0])
    assert first["status"] == "found"
    assert 2.79 < first["end_t"] < 2.8
    assert first["end_t"] - first["start_t"] >= 2
    assert second["status"] == "no_stable_window"


def test_four_foot_contact_shading_stops_at_unloaded_foot_and_packet_gap():
    low = stationary_data(0.4)
    low.loc[low.t.between(0.100, 0.150, inclusive="left"), FORCES[0]] = 19
    low = low[~low.t.between(0.200, 0.300, inclusive="left")]
    spans = four_foot_contact_intervals(low, 20, 0.05)
    np.testing.assert_allclose(spans, [(0, 0.100), (0.150, 0.198), (0.300, 0.398)])


def test_four_foot_restart_uses_partial_contacts_and_coasts_only_at_zero():
    model = Go2Model()
    low = stationary_data(0.8)
    low.loc[low.t < 0.1, FORCES[0]] = 0
    low.loc[low.t.between(0.2, 0.25, inclusive="left"), FORCES[0]] = 0
    low.loc[low.t.between(0.3, 0.5, inclusive="left"), FORCES] = 0
    low.loc[low.t.between(0.5, 0.55, inclusive="left"), FORCES[1:]] = 0
    low.loc[low.t.between(0.3, 0.5, inclusive="left"), ACCEL[2]] = 0
    stages = []

    def observe(stage, estimator, t, segment, age, imu, contacts):
        anchors = estimator.getEstimatedContactPositions().todict()
        stages.append((stage, t, len(anchors)))

    states, audit = replay(
        low, DEFAULTS, model, observer=observe, four_foot_restart=True
    )
    assert audit["segments"] == 2
    starts = states.drop_duplicates("segment")
    np.testing.assert_allclose(starts.t, [0.1, 0.55])
    np.testing.assert_allclose(starts.position_z, starts.position_z.iloc[0])
    coast = states[states.t.between(0.3, 0.5, inclusive="left")]
    assert coast.phase.eq("waiting").all()
    assert coast.position_z.iloc[-1] < coast.position_z.iloc[0] - 0.1
    corrections = {t: count for stage, t, count in stages if stage == "correction"}
    assert corrections[0.2] == 3
    assert corrections[0.5] == 1
    assert not any(0.3 <= t < 0.5 for t in corrections)


def test_stance_velocity_matches_foot_motion_from_forward_kinematics():
    model = Go2Model()
    q = np.array([0.1, 0.8, -1.6] * 4)
    dq = np.linspace(-0.8, 0.6, 12)
    gyro = np.array([0.4, -0.2, 0.1])
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    feet, _, _ = model.kinematics(q, dq)
    velocity = model.stance_velocity(rotation, gyro, feet)
    eps = 1e-6
    plus, _, _ = model.kinematics(q + eps * dq, dq)
    minus, _, _ = model.kinematics(q - eps * dq, dq)
    expected = -rotation @ ((plus - minus) / (2 * eps) + np.cross(gyro, feet)).mean(0)
    np.testing.assert_allclose(velocity, expected, atol=1e-9)


def test_rollover_reset_requires_recovery_and_causal_sport_stream():
    gate = RecoveryGate(np.arange(0.6, 1.3, 0.01))
    upright = np.array([1.0, 0, 0, 0])
    inverted = np.array([0.0, 1, 0, 0])
    for t in np.arange(0, 0.8, 0.01):
        quat = inverted if 0.1 <= t < 0.4 else upright
        assert not gate(t, quat, t < 0.6)
    assert gate(0.8, upright, True)
    assert not gate(0.81, upright, True)
    assert gate.windows() == [(0.4, 0.8, True)]
    assert phase_at(np.array([0.39, 0.4, 0.8]), gate).tolist() == [
        "before_first_reset",
        "after_rollover_before_reset",
        "after_reset",
    ]


def test_rollover_without_recovered_sport_remains_marked():
    gate = RecoveryGate(np.array([0.0, 0.02, 0.04, 0.42]))
    upright = np.array([1.0, 0, 0, 0])
    inverted = np.array([0.0, 1, 0, 0])
    for t in np.arange(0, 0.7, 0.01):
        assert not gate(t, inverted if 0.1 <= t < 0.4 else upright, True)
    assert not gate.resets
    start, end, did_reset = gate.windows()[0]
    assert start == 0.4 and end > 0.6 and not did_reset


def test_rollover_reset_starts_a_new_lowstate_initialized_segment():
    model = Go2Model()
    low = stationary_data(2.6)
    inverted = (low.t >= 1) & (low.t < 1.4)
    low.loc[inverted, ["imu_quat_w", "imu_quat_x"]] = [0.0, 1.0]
    low.loc[inverted, FORCES] = 0
    reference = reference_data(low, model)
    reference = reference[(reference.t < 1) | (reference.t >= 1.7)]
    observer = UpdateComparison(reference, model, 0.012)
    gate = RecoveryGate(observer.times)
    states, audit = replay(low, DEFAULTS, model, observer=observer, recovery=gate)
    assert len(gate.resets) == 1
    assert gate.resets[0] >= 1.89
    assert audit["segments"] == 2
    first = states[states.segment == 1].iloc[0]
    assert first.t == gate.resets[0]
    assert first.age_s == 0
    np.testing.assert_allclose(first.position_z, reference.body_height.iloc[0])
    assert not any(row["t"] == first.t for row in observer.records)


def reference_data(frame, model):
    reference = frame[["t"]].copy()
    _, _, feet = model.kinematics(np.array([0, 0.8, -1.6] * 4), np.zeros(12))
    height = 0.022 - feet[:, 2].mean()
    reference["body_height"] = height
    for key in ["imu_rpy_r", "imu_rpy_p", "imu_rpy_y"]:
        reference[key] = 0.0
    for kind in ["position", "velocity"]:
        for axis in "xyz":
            reference[f"{kind}_{axis}"] = (
                height if kind == "position" and axis == "z" else 0.0
            )
    return reference


def test_imu_only_propagation_through_flight_and_wait_until_sport_reset():
    model = Go2Model()
    low = stationary_data(3.5)
    for start, end, force_z in [(0.8, 1.0, 0), (1.3, 1.5, 0), (2.7, 2.9, GRAVITY)]:
        mask = (low.t >= start) & (low.t < end)
        low.loc[mask, FORCES] = 0
        low.loc[mask, "imu_accel_z"] = force_z
    flights = list(detect_flights(low, [0.7, 1.2, 2.6]))
    assert flights[0].takeoff == 0.8
    assert flights[1].takeoff == 1.3
    assert flights[2] is None  # No foot forces alone do not prove flight.
    gate = FlightGate(flights[:2], np.arange(2, 3, 0.01))
    calls = []

    def observe(stage, estimator, t, segment, age, imu, contacts):
        calls.append((stage, t))

    states, _ = replay(low, DEFAULTS, model, phase_gate=gate, observer=observe)
    airborne = states[states.phase == "flight"]
    assert len(airborne) == 100
    assert airborne.t.max() < 1
    assert not any(stage == "correction" and 0.8 <= t < 1 for stage, t in calls)
    assert len(gate.resets) == 1 and 2.1 <= gate.resets[0] < 2.12
    waiting = states[states.t.between(1, gate.resets[0], inclusive="left")]
    assert len(waiting) and (waiting.phase == "waiting").all()
    assert waiting.t.min() == 1 and (waiting.segment == 0).all()
    assert waiting.position_z.iloc[-1] < waiting.position_z.iloc[0]
    assert not any(
        stage == "correction" and 1 <= t < gate.resets[0] for stage, t in calls
    )
    reset = states[states.t == gate.resets[0]].iloc[0]
    assert reset.segment == 1 and reset.age_s == 0


def test_sport_initialization_is_causal_and_seeds_base_pose_and_velocity():
    model = Go2Model()
    low = stationary_data(1.4)
    low["imu_gyro_y"] = 0.1
    reference = reference_data(low, model)
    reference = reference[(reference.t == 0.4) | (reference.t == 0.8)].copy()
    reference[["position_x", "position_y", "body_height"]] = [1.0, 2.0, 0.55]
    reference[["velocity_x", "velocity_y", "velocity_z"]] = [0.2, 0.4, 0.6]
    reference["imu_rpy_y"] = 0.5
    seed = SportInitializer(reference, model, 0.012)
    assert seed(0.795, np.zeros(6)) is None  # Neither stale nor future data.
    states, audit = replay(low, DEFAULTS, model, initializer=seed)
    first = states.iloc[0]
    assert audit["segments"] == 1
    assert first.t == first.initial_sport_t == 0.8
    np.testing.assert_allclose(
        first[["position_x", "position_y", "position_z"]], [1.0, 2.0, 0.55]
    )
    np.testing.assert_allclose(
        first[["velocity_x", "velocity_y", "velocity_z"]], [0.2, 0.4, 0.6]
    )
    np.testing.assert_allclose(first.rpy_z, 0.5)
    assert (states.initial_sport_t == 0.8).all()  # No continuous sport fusion.


def test_sport_bootstraps_again_after_landing_and_recovery():
    model = Go2Model()
    low = stationary_data(2.8)
    airborne = low.t.between(0.8, 1.0, inclusive="left")
    low.loc[airborne, FORCES] = 0
    low.loc[airborne, "imu_accel_z"] = 0
    reference = reference_data(low, model)
    reference = reference[(reference.t < 0.7) | (reference.t >= 1.6)].copy()
    reference.loc[reference.t >= 1.6, "body_height"] = 0.45
    gate = FlightGate(list(detect_flights(low, [0.7])), reference.t)
    states, _ = replay(
        low,
        DEFAULTS,
        model,
        phase_gate=gate,
        initializer=SportInitializer(reference, model, 0.012),
    )
    first, reset = list(states.drop_duplicates("segment").itertuples())
    assert first.initial_sport_t < 0.7
    assert reset.t >= 1.7 and reset.age_s == 0
    assert 1.6 <= reset.initial_sport_t <= reset.t
    np.testing.assert_allclose(reset.position_z, 0.45)
    waiting = states[states.t.between(1, reset.t, inclusive="left")]
    assert len(waiting) and (waiting.phase == "waiting").all()
    assert (waiting.initial_sport_t == first.initial_sport_t).all()


def test_fixed_world_offset_is_causal_and_accelerometer_bias_stays_locked():
    model = Go2Model()
    low = stationary_data(2.2)
    # Hold a tilted attitude with world-vertical specific force. The
    # correction must not follow body Z.
    x_rotation = np.pi / 3
    low[["imu_quat_w", "imu_quat_x"]] = [np.cos(x_rotation / 2), np.sin(x_rotation / 2)]
    low[["imu_accel_y", "imu_accel_z"]] = [
        9.5 * np.sin(x_rotation),
        9.5 * np.cos(x_rotation),
    ]
    low.loc[low.t >= 0.6, FORCES] = 0
    cfg = {**DEFAULTS, "split_contact_augmentation": True}
    states, _ = replay(low, cfg, model, fixed_world_z_offsets=[(1.2, 9.5 - GRAVITY)])
    assert (states[["accel_bias_x", "accel_bias_y", "accel_bias_z"]] == 0).all().all()
    before = states[states.t.between(0.8, 1.15)]
    after = states[states.t >= 1.3]
    assert before.velocity_z.iloc[-1] < before.velocity_z.iloc[0] - 0.05
    # Stance updates can still change attitude and gyro bias before release.
    np.testing.assert_allclose(after.velocity_z, after.velocity_z.iloc[0], atol=1e-3)


def test_observer_every_update_copies_prediction_before_correction():
    import pandas as pd

    model = Go2Model()
    low = stationary_data(1.8)
    low["imu_accel_z"] = 9.5
    low.loc[low.t >= 1.5, FORCES] = 0
    observer = UpdateComparison(reference_data(low, model), model, 0.012)
    exported, _ = replay(
        low, {**DEFAULTS, "split_contact_augmentation": True}, model, observer=observer
    )
    frame = pd.DataFrame(observer.records)
    assert len(frame) == observer.updates
    assert len(frame) > 4 * len(exported)
    assert (frame.age_s > 0).all()  # State construction is not a prediction.
    np.testing.assert_allclose(frame.pred_t, frame.post_t)
    np.testing.assert_allclose(frame.t, frame.reference_t)
    stance = frame[frame.contacts > 0]
    assert (stance.velocity_z_error_abs_change < -1e-10).any()
    flight = frame[frame.contacts == 0]
    for key in ["position_z", "velocity_z", "rpy_x", "accel_bias_z"]:
        np.testing.assert_allclose(flight[f"pred_{key}"], flight[f"post_{key}"])
    # Posterior uses the same translation gauge as the prediction.
    np.testing.assert_allclose(
        frame.post_position_z_aligned_error - frame.pred_position_z_aligned_error,
        frame.post_position_z - frame.pred_position_z,
    )
    summary = summarize(frame, "test", "split_augmentation")
    assert any(row["contact_group"] == "no_contact" for row in summary)


def test_reference_gaps_and_invalid_rows_are_not_interpolated():
    model = Go2Model()
    low = stationary_data(1.8)
    reference = reference_data(low, model)
    reference.loc[(reference.t > 0.8) & (reference.t < 1.3), "body_height"] = np.nan
    observer = UpdateComparison(reference, model, 0.012)
    assert observer.invalid_reference_rows > 0
    assert observer.nearest(1.0) is None
    assert observer.nearest(0.8) is not None
    replay(low, DEFAULTS, model, observer=observer)
    assert not any(0.82 < row["t"] < 1.28 for row in observer.records)


def test_sport_observer_never_changes_filter_state():
    import pandas as pd

    model = Go2Model()
    low = stationary_data()
    low["imu_accel_z"] = 9.5
    reference = reference_data(low, model)
    reference["body_height"] = 1234.0
    reference["velocity_z"] = -987.0
    observer = UpdateComparison(reference, model, 0.012)
    observed, _ = replay(low, DEFAULTS, model, observer=observer)
    baseline, _ = replay(low, DEFAULTS, model)
    pd.testing.assert_frame_equal(observed, baseline)


def test_pooled_rmse_uses_squared_errors_and_update_weights():
    import pandas as pd

    shared = {
        "variant": "test",
        "period": "all",
        "contact_group": "all",
        "metric": "height_error",
        "mean_abs_error_change": 0,
        "improved_fraction": 0,
        "worsened_fraction": 0,
        "unchanged_fraction": 1,
    }
    summary = pd.DataFrame(
        [
            {**shared, "updates": 1, "prediction_rmse": 1, "correction_rmse": 0},
            {**shared, "updates": 3, "prediction_rmse": 3, "correction_rmse": 2},
        ]
    )
    result = pool_updates(summary).iloc[0]
    assert result.updates == 4
    np.testing.assert_allclose(result.prediction_rmse, np.sqrt(7))
    np.testing.assert_allclose(result.correction_rmse, np.sqrt(3))
