"""Numerical regressions for the standalone report analysis."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


PATH = (
    Path(__file__).resolve().parents[2]
    / "docs/report/analysis/sim2real/scripts/estimate_jump_height.py"
)
spec = importlib.util.spec_from_file_location("estimate_jump_height", PATH)
height = importlib.util.module_from_spec(spec)
spec.loader.exec_module(height)


def test_quaternion_rotation_and_gravity():
    # Body tilted +90 degrees about y: world-up force appears as body -x.
    q = np.array([[1, 0, 0, 0], [np.sqrt(0.5), 0, np.sqrt(0.5), 0]])
    acceleration = np.array([[0, 0, height.GRAVITY], [-height.GRAVITY, 0, 0]])
    result = height.world_acceleration(q * 1.01, acceleration)
    np.testing.assert_allclose(result[:, 2] - height.GRAVITY, 0, atol=1e-12)
    np.testing.assert_allclose(result[:, :2], 0, atol=1e-12)


def test_integration_both_directions_from_anchor():
    times = np.linspace(-2, 3, 501)
    h, v = height.integrate_height(times, np.full(len(times), 2.0), 0, 0.3, 0.5)
    np.testing.assert_allclose(h, 0.3 + 0.5 * times + times**2, atol=1e-12)
    np.testing.assert_allclose(v, 0.5 + 2 * times, atol=1e-12)


def test_multiple_triggers_and_missing_reset_row():
    control = pd.DataFrame(
        {
            "t": np.arange(9, dtype=float),
            "state": ["CUSTOM_CTRL"] * 9,
            "obs_time_since_trigger_0": [-1, 0, 1, -1, 0, 1, 0, 1, 2],
            "obs_goal_height_0": [0.55] * 9,
        }
    )
    assert [e["trigger_time"] for e in height.trigger_events(control, 1)] == [1, 4, 6]
    # A recording beginning with an already active timer has no observed edge.
    assert height.trigger_events(control.iloc[2:3], 1) == []


def test_bias_correction_and_gap_truncation():
    times = np.arange(-6, 6.001, 0.002)
    times = times[(times < 2) | (times > 2.2)]
    imu = pd.DataFrame(
        {"t": times, "specific_force_z": height.GRAVITY - 0.3, "gyro_norm": 0.0}
    )
    sport = pd.DataFrame({"t": [-1.0], "body_height": [0.32], "velocity_z": [0.0]})
    samples, details = height.estimate_event(
        imu, sport, {"trigger_time": 0.0}, 5, 5, 0.05
    )
    assert details["stationary_calibration_passed"]
    assert samples.relative_time_s.max() < 2.01
    np.testing.assert_allclose(samples.height_bias_corrected_m, 0.32, atol=1e-10)
    assert samples.height_gravity_only_m.iloc[-1] < 0
