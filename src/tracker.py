import numpy as np

class AircraftTracker:
    
    def __init__(self, kalman_filter):
        self.kalman_filter = kalman_filter
        
    def track(self, measurements):
        estimates = []
        initial_estimation = self.kalman_filter.x_est.copy()
        estimates.append(initial_estimation)
        
        for measure in measurements[1:]:
            prediction = self.kalman_filter.predict()
            update = self.kalman_filter.update(measure)
            estimates.append(self.kalman_filter.x_est.copy())
            
        final_estimates = np.array(estimates)
        self.final_estimates = final_estimates
        
        return self.final_estimates
            
            
        