import numpy as np

class KalmanFilter:
    
    def __init__(self, initial_measurement, time_step):
        self.initial_measurement = initial_measurement
        self.time_step = time_step
        sigma_a = 0.5 #m/s^2
        sigma_r = 100 #m
        self.x_est = np.array([initial_measurement[0], initial_measurement[1], 0, 0], dtype= float)
        
        self.F = np.array([[1, 0, time_step, 0], 
                          [0, 1, 0, time_step],
                          [0, 0, 1, 0],
                          [0, 0, 0, 1]])
        
        self.H = np.array([[1, 0, 0, 0],
                          [0, 1, 0, 0]])
        
        self.P = np.array([[10000, 0, 0, 0],
                           [0, 10000, 0, 0],
                           [0, 0, 40000, 0],
                           [0, 0, 0, 40000]], dtype= float)
        
        self.Q = sigma_a**2 * np.array([[time_step**4 / 4, 0, time_step**3 / 2, 0],
                                     [0, time_step**4 / 4, 0, time_step**3 / 2],
                                     [time_step**3 / 2, 0, time_step**2, 0],
                                     [0, time_step**3 / 2, 0, time_step**2]])
        
        self.R = np.array([[sigma_r**2, 0],
                           [0, sigma_r**2]])
        
    def predict(self):
        self.x_est = self.F @ self.x_est
        self.P = self.F @ self.P @ self.F.T + self.Q
        
    def update(self, measurement):
        r = measurement - self.H @ self.x_est
        s = self.H @ self.P @ self.H.T + self.R
        k = self.P @ self.H.T @ np.linalg.inv(s)
        self.x_est = self.x_est + k @ r
        self.P = (np.eye(4) - k @ self.H) @ self.P
        
        
    
        