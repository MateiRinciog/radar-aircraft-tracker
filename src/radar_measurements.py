import numpy as np

class Radar:
    
    def __init__(self, sigma):
        self.sigma = sigma
        
    def measure(self, x, y):
        noise_x = np.random.normal(0, self.sigma)
        noise_y = np.random.normal(0, self.sigma)
        
        x_measured = x + noise_x
        y_measured = y + noise_y
        
        return x_measured, y_measured
    
    def generate_measurements(self, trajectory):
        measurements = []
        
        for row in trajectory:
            new_x, new_y = self.measure(row[0], row[1])
            measurements.append([new_x, new_y])
        
        radar_measurements = np.array(measurements)
        
        self.radar_measurements = radar_measurements
        
        return self.radar_measurements
                
                

        
        
        