"""Check trigger-relative windows and summed force coverage."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plot_jump_foot_force import FORCES, force_segments  # noqa: E402


def test_force_sum_only_uses_complete_samples_in_trigger_window():
    low = pd.DataFrame({"t": [9.99, 10, 10.01, 10.02, 15, 15.01]})
    for i, name in enumerate(FORCES, start=1):
        low[name] = float(i)
    low.loc[2, FORCES[1]] = np.nan

    (first_t, first_force), (last_t, last_force) = force_segments(low, 10, 2)

    np.testing.assert_allclose(first_t, [0, 0.01, 0.02])
    np.testing.assert_allclose(first_force, [20, np.nan, 20])
    np.testing.assert_array_equal(last_t, [5])
    np.testing.assert_array_equal(last_force, [20])
