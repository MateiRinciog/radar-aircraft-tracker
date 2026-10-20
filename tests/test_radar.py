
import numpy as np
from src.radar_measurements import Radar

def test_radar_measure_without_noise():
    radar = Radar(0)
    x, y = radar.measure(5000, 3000)

    assert x == 5000
    assert y == 3000

def test_radar_measurements_shape():
    radar = Radar(100)
    trajectory = np.array([
        [5000, 3000, 200, 50],
        [7000, 3500, 200, 50],
        [9000, 4000, 200, 50]
    ])

    measurements = radar.generate_measurements(trajectory)

    assert measurements.shape == (3, 2)
    assert np.all(np.isfinite(measurements))

def test_radar_uses_only_position():
    radar = Radar(0)
    trajectory = np.array([
        [5000, 3000, 200, 50],
        [7000, 3500, 200, 50]
    ])

    measurements = radar.generate_measurements(trajectory)

    np.testing.assert_array_equal(measurements, trajectory[:, :2])
