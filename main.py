from src.real_state import RealState
from src.radar_measurements import Radar
from src.kalman_state import KalmanFilter
from src.tracker import AircraftTracker
from src.analysis import TrackingAnalysis
from src.visualization import TrackingVisualization

total_time = int(input("Enter a desired period of time(in seconds): "))
while total_time <= 0:
    total_time = int(input("Invalid period of time. Try another one: "))
    
time_step = int(input("Enter a time step(in seconds): "))
while time_step <= 0:
    time_step = int(input("Invalid time step. Try another one: "))
        
aircraft_real_state = RealState(5000, 3000, 200, 50)
trajectory = aircraft_real_state.calculate_trajectory(total_time, time_step)
print(trajectory)

radar = Radar(100)
measurements = radar.generate_measurements(trajectory)
print(measurements)

kalman_filter = KalmanFilter(measurements[0], time_step)
aircraft_tracker = AircraftTracker(kalman_filter)
estimates = aircraft_tracker.track(measurements)
print(estimates)

analysis = TrackingAnalysis(trajectory, measurements, estimates)
radar_errors, kalman_errors = analysis.calculate_errors()
radar_rmse, kalman_rmse = analysis.calculate_rmse()

print(f"Radar RMSE: {radar_rmse:.2f} m")
print(f"Kalman RMSE: {kalman_rmse:.2f} m")

visualization = TrackingVisualization(trajectory, measurements, estimates, time_step)
visualization.plot_trajectories()
visualization.plot_errors(radar_errors, kalman_errors)

print("Plots saved successfully.")

