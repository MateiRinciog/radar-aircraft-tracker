
import numpy as np
from src.real_state import RealState
from src.analysis import TrackingAnalysis

def test_real_state_calculations():
    aircraft = RealState(5000, 3000, 200, 50)
    x, y = aircraft.real_state_calculations(10)

    assert x == 7000
    assert y == 3500

def test_trajectory_shape():
    aircraft = RealState(5000, 3000, 200, 50)
    trajectory = aircraft.calculate_trajectory(120, 10)

    assert trajectory.shape == (13, 4)
    np.testing.assert_array_equal(trajectory[0], [5000, 3000, 200, 50])
    np.testing.assert_array_equal(trajectory[-1], [29000, 9000, 200, 50])

def test_trajectory_time_step():
    aircraft = RealState(5000, 3000, 200, 50)
    trajectory = aircraft.calculate_trajectory(120, 35)

    assert trajectory.shape == (5, 4)
    np.testing.assert_array_equal(trajectory[-1], [33000, 10000, 200, 50])

def test_analysis_errors_and_rmse():
    trajectory = np.array([
        [0, 0, 2, 0],
        [2, 0, 2, 0]
    ])
    measurements = np.array([
        [3, 4],
        [5, 4]
    ])
    estimates = np.array([
        [0, 0, 2, 0],
        [2, 4, 2, 0]
    ])

    analysis = TrackingAnalysis(trajectory, measurements, estimates)
    radar_errors, kalman_errors = analysis.calculate_errors()
    radar_rmse, kalman_rmse = analysis.calculate_rmse()

    np.testing.assert_allclose(radar_errors, [5, 5])
    np.testing.assert_allclose(kalman_errors, [0, 4])
    assert np.isclose(radar_rmse, 5)
    assert np.isclose(kalman_rmse, np.sqrt(8))
