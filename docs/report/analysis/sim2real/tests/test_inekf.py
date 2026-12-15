"""Native replay regressions; run in the isolated analysis uv project."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from go2_model import Go2Model  # noqa: E402
from replay_inekf import (  # noqa: E402
    ACCEL,
    DEFAULTS,
    DQ,
    FORCES,
    GYRO,
    Q,
    QUAT,
    compare,
    replay,
)


def stationary_data(duration=1.5):
    times = np.arange(0, duration, 0.002)
    frame = pd.DataFrame({"t": times, "tick": np.arange(len(times)) * 2})
    for columns, values in [
        (QUAT, [1, 0, 0, 0]),
        (GYRO, [0, 0, 0]),
        (ACCEL, [0, 0, 9.81]),
        (Q, [0, 0.8, -1.6] * 4),
        (DQ, [0] * 12),
        (FORCES, [60] * 4),
    ]:
        frame[columns] = np.tile(values, (len(frame), 1))
    return frame


def test_model_frames_order_and_covariance():
    model = Go2Model()
    np.testing.assert_allclose(model.imuMbase.translation, [0.02557, 0, -0.04232])
    joints = np.array([0, 0.8, -1.6] * 4)
    positions, covariance, base_feet = model.kinematics(joints, np.zeros(12))
    assert base_feet[0, 1] > 0 and base_feet[1, 1] < 0
    assert base_feet[0, 0] > base_feet[2, 0]
    np.testing.assert_allclose(positions - base_feet, [model.imuMbase.translation] * 4)
    assert np.linalg.eigvalsh(covariance).min() >= -1e-12
    # Compare translational Jacobian covariance to numerical perturbations.
    jac = np.zeros((3, 12))
    for j in range(12):
        perturbed = joints.copy()
        perturbed[j] += 1e-6
        jac[:, j] = (
            model.kinematics(perturbed, np.zeros(12))[0][0] - positions[0]
        ) / 1e-6
    np.testing.assert_allclose(covariance[0], jac @ jac.T, atol=1e-7)


def test_ground_height_initialization():
    model = Go2Model()
    _, _, feet = model.kinematics(np.array([0, 0.8, -1.6] * 4), np.zeros(12))
    quat = pin.Quaternion(pin.rpy.rpyToMatrix(np.array([0.1, -0.05, 0.7])))
    rotation, imu_position = model.initial_pose([quat.w, quat.x, quat.y, quat.z], feet)
    base_position = imu_position + rotation @ model.imuMbase.translation
    np.testing.assert_allclose(base_position[:2], 0, atol=1e-12)
    assert abs(np.mean((rotation @ feet.T)[2] + base_position[2]) - 0.022) < 1e-12
    assert abs(pin.rpy.matrixToRpy(rotation)[2] - 0.7) < 1e-12


def test_stationary_then_ballistic_flight():
    frame = stationary_data(1.702)
    frame.loc[frame.t >= 1.5, ACCEL + FORCES] = 0.0
    estimated, audit = replay(frame, DEFAULTS, Go2Model())
    rest = estimated[estimated.t < 1.5]
    np.testing.assert_allclose(rest.velocity_z, 0, atol=1e-8)
    np.testing.assert_allclose(rest.position_z, rest.position_z.iloc[0], atol=1e-8)
    # Last recorded acceleration is held over each interval; flight starts after t=1.5.
    last = estimated.iloc[-1]
    elapsed = last.t - 1.5
    assert abs(last.velocity_z + 9.81 * elapsed) < 1e-7
    assert abs(last.position_z - rest.position_z.iloc[0] + 4.905 * elapsed**2) < 1e-7
    assert audit["segments"] == 1


def test_gap_reinitializes_after_stationary_wait():
    frame = stationary_data(3)
    frame.loc[frame.t >= 1.5, "t"] += 0.2
    frame.loc[frame.t >= 1.7, "tick"] += 200
    estimated, audit = replay(frame, DEFAULTS, Go2Model())
    assert audit["segments"] == 2
    assert estimated[estimated.segment == 1].t.min() >= 2.19


def test_motion_prevents_zero_velocity_initialization():
    frame = stationary_data()
    frame[DQ] = 0.5
    import pytest

    with pytest.raises(ValueError, match="No stationary"):
        replay(frame, DEFAULTS, Go2Model())


def test_sensor_rollback_requires_fresh_stationary_window():
    frame = stationary_data(3)
    frame.loc[frame.t >= 1.5, "tick"] -= 400
    estimated, audit = replay(frame, DEFAULTS, Go2Model())
    assert audit["segments"] == 2
    assert estimated[estimated.segment == 1].t.min() >= 1.99


def test_reference_placeholders_are_not_measurements():
    estimated, _ = replay(stationary_data(), DEFAULTS, Go2Model())
    reference = estimated.iloc[:3][["t"]].copy()
    for key in ["body_height", "imu_rpy_r", "imu_rpy_p", "imu_rpy_y"]:
        reference[key] = 0.0
    for kind in ["position", "velocity"]:
        for axis in "xyz":
            reference[f"{kind}_{axis}"] = 0.0
    for i in range(12):
        reference[f"foot_position_body_{i}"] = 0.0
    reference.loc[reference.index[1], "imu_rpy_r"] = np.nan
    joined = compare(estimated, reference, DEFAULTS)
    assert len(joined) == 2
    assert joined.foot_coordinate_rmse_m.isna().all()
    np.testing.assert_allclose(joined.velocity_z_error, 0, atol=1e-8)


def test_split_augmentation_preserves_bias_learning():
    frame = stationary_data(5)
    frame["imu_accel_z"] = 9.5
    baseline, _ = replay(frame, DEFAULTS, Go2Model())
    corrected, _ = replay(
        frame, {**DEFAULTS, "split_contact_augmentation": True}, Go2Model()
    )
    # Reproduce the upstream bug, and verify the adapter avoids it.
    assert abs(baseline.accel_bias_z.iloc[-1]) < 0.001
    assert abs(corrected.accel_bias_z.iloc[-1] + 0.31) < 0.01
    assert abs(corrected.velocity_z.iloc[-1]) < 0.001
