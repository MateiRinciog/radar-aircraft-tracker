import numpy as np

class TrackingAnalysis:
    def __init__(self, trajectory, measurements, estimates):
        self.trajectory = trajectory
        self.measurements = measurements
        self.estimates = estimates
        
    def calculate_errors(self):
        true_positions = self.trajectory[:, :2]
        radar_positions = self.measurements[:, :2]
        kalman_positions = self.estimates[:, :2]

        radar_errors = np.sqrt(np.sum((radar_positions - true_positions)**2, axis=1))
        kalman_errors = np.sqrt(np.sum((kalman_positions - true_positions)**2, axis=1))

        self.radar_errors = radar_errors
        self.kalman_errors = kalman_errors

        return self.radar_errors, self.kalman_errors
    
    def calculate_rmse(self):
        self.radar_rmse = np.sqrt(np.mean(self.radar_errors**2))
        self.kalman_rmse = np.sqrt(np.mean(self.kalman_errors**2))

        return self.radar_rmse, self.kalman_rmse