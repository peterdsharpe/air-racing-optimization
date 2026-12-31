"""The whole pipeline (pathfinding, 2D, 3D) solves to the recorded optimum.

Needs the terrain data (`python terrain_model/download_raw_data.py`), and takes about two minutes.
"""
import aerosandbox.numpy as np
import pytest


def test_3D_optimum():
    import threeD_continuous_optimization as trajectory

    assert trajectory.sol.success
    # Recorded with AeroSandbox 5 on an AMD EPYC 7J13, where it is the same to the last digit from run to run. The
    # problem has many local optima nearby, and another CPU takes another path through them, as do another linear
    # solver or version: 0.6% lower objective, 1.1% longer, 0.8% lower on another node of the same cluster.
    assert trajectory.sol.objective == pytest.approx(15.8938, rel=1e-2)
    assert trajectory.dyn.other_fields["time"][-1] == pytest.approx(257.94, rel=2e-2)  # s
    assert np.mean(trajectory.dyn.altitude) == pytest.approx(432.27, rel=2e-2)  # m
    assert np.min(trajectory.dyn.other_fields["altitude_agl"]) >= 50 * 0.3048 * (1 - 1e-6)  # m
