import numpy as np

class RealState:
    def __init__(self, x , y , vx , vy):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        
    def real_state_calculations(self, t):
        x_future = self.x + self.vx * t
        y_future = self.y + self.vy * t
        
        return x_future, y_future
    
    def calculate_trajectory(self, total_time, time_step):
        trajectory = []
          
        for i in range(0, total_time + time_step, time_step):
            x, y = self.real_state_calculations(i)
            trajectory.append([x, y, self.vx, self.vy])
            
        self.trajectory = np.array(trajectory)
        
        return self.trajectory
            
        
        
    
    
    
    