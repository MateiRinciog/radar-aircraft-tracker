
import numpy as np
from src.kalman_state import KalmanFilter

def test_kalman_initialization():
    kalman = KalmanFilter([5000, 3000], 10)

    assert kalman.x_est.shape == (4,)
    assert kalman.F.shape == (4, 4)
    assert kalman.H.shape == (2, 4)
    assert kalman.P.shape == (4, 4)
    assert kalman.Q.shape == (4, 4)
    assert kalman.R.shape == (2, 2)

    np.testing.assert_array_equal(kalman.x_est, [5000, 3000, 0, 0])

def test_kalman_prediction():
    kalman = KalmanFilter([5000, 3000], 10)
    kalman.x_est[2] = 200
    kalman.x_est[3] = 50

    kalman.predict()

    np.testing.assert_allclose(kalman.x_est, [7000, 3500, 200, 50])

def test_kalman_update():
    kalman = KalmanFilter([5000, 3000], 10)
    kalman.predict()

    measurement = np.array([7000, 3500])
    position_before = kalman.x_est[:2].copy()

    kalman.update(measurement)

    error_before = np.linalg.norm(position_before - measurement)
    error_after = np.linalg.norm(kalman.x_est[:2] - measurement)

    assert error_after < error_before
    assert np.all(np.isfinite(kalman.x_est))
    assert np.all(np.isfinite(kalman.P))
