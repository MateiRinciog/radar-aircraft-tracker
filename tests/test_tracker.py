
import numpy as np
from src.real_state import RealState
from src.radar_measurements import Radar
from src.kalman_state import KalmanFilter
from src.tracker import AircraftTracker

def test_tracker_estimates_shape():
    aircraft = RealState(5000, 3000, 200, 50)
    trajectory = aircraft.calculate_trajectory(120, 10)

    radar = Radar(0)
    measurements = radar.generate_measurements(trajectory)

    kalman = KalmanFilter(measurements[0], 10)
    tracker = AircraftTracker(kalman)
    estimates = tracker.track(measurements)

    assert estimates.shape == (13, 4)
    assert np.all(np.isfinite(estimates))

def test_tracker_initial_estimate():
    aircraft = RealState(5000, 3000, 200, 50)
    trajectory = aircraft.calculate_trajectory(120, 10)

    radar = Radar(0)
    measurements = radar.generate_measurements(trajectory)

    kalman = KalmanFilter(measurements[0], 10)
    tracker = AircraftTracker(kalman)
    estimates = tracker.track(measurements)

    np.testing.assert_array_equal(estimates[0], [5000, 3000, 0, 0])

def test_tracker_estimates_velocity():
    aircraft = RealState(5000, 3000, 200, 50)
    trajectory = aircraft.calculate_trajectory(120, 10)

    radar = Radar(0)
    measurements = radar.generate_measurements(trajectory)

    kalman = KalmanFilter(measurements[0], 10)
    tracker = AircraftTracker(kalman)
    estimates = tracker.track(measurements)

    assert estimates[-1, 2] > 0
    assert estimates[-1, 3] > 0
