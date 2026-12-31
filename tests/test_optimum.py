"""The whole pipeline (pathfinding, 2D, 3D) solves to the recorded optimum.

Needs the terrain data (`python terrain_model/download_raw_data.py`), and takes about two minutes.
"""
import aerosandbox.numpy as np
import pytest


def test_3D_optimum():
    import threeD_continuous_optimization as trajectory

    assert trajectory.sol.status == "Solve_Succeeded"
    # Recorded with AeroSandbox 5 at 7a5ae229. The objective has many local optima nearby: another linear solver or
    # version can end in one that differs by about 1%.
    assert trajectory.sol.objective == pytest.approx(15.8938, rel=1e-3)
    assert trajectory.dyn.other_fields["time"][-1] == pytest.approx(257.94, rel=1e-3)  # s
    assert np.mean(trajectory.dyn.altitude) == pytest.approx(432.27, rel=1e-3)  # m
    assert np.min(trajectory.dyn.other_fields["altitude_agl"]) >= 50 * 0.3048 * (1 - 1e-6)  # m
