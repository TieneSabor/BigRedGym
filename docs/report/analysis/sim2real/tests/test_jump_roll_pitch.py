"""Check the trigger window, angular units, and breaks in the plot."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plot_jump_roll_pitch import angle_segments  # noqa: E402


def test_angle_segments_do_not_connect_wraps_or_gaps():
    low = pd.DataFrame(
        {
            "t": [9.99, 10, 10.01, 10.02, 10.2, 15.01],
            "imu_rpy_r": np.deg2rad([0, 170, 179, -179, -120, 10]),
        }
    )
    first, second, third = angle_segments(low, 10, "imu_rpy_r")
    np.testing.assert_allclose(first[0], [0, 0.01])
    np.testing.assert_allclose(first[1], [170, 179])
    np.testing.assert_allclose(second[1], [-179])
    np.testing.assert_allclose(third[1], [-120])
