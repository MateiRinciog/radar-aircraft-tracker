
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

class TrackingVisualization:
    def __init__(self, trajectory, measurements, estimates, time_step):
        self.trajectory = trajectory
        self.measurements = measurements
        self.estimates = estimates
        self.time_step = time_step
        self.plots_dir = Path(__file__).resolve().parent.parent / "plots"
        self.plots_dir.mkdir(parents=True, exist_ok=True)

    def plot_trajectories(self):
        plt.figure(figsize=(10, 7))

        plt.plot(self.trajectory[:, 0], self.trajectory[:, 1],
                 color="blue", marker="o", label="True Trajectory")

        plt.scatter(self.measurements[:, 0], self.measurements[:, 1],
                    color="red", marker="x", s=50, label="Radar Measurements")

        plt.plot(self.estimates[:, 0], self.estimates[:, 1],
                 color="green", linestyle="--", marker=".",
                 label="Kalman Estimate")

        plt.title("Radar Aircraft Tracking")
        plt.xlabel("X Position (m)")
        plt.ylabel("Y Position (m)")
        plt.legend()
        plt.grid(True)
        plt.axis("equal")
        plt.tight_layout()
        plt.savefig(self.plots_dir / "trajectory_comparison.png", dpi=300)
        plt.close()

    def plot_errors(self, radar_errors, kalman_errors):
        times = np.arange(len(radar_errors)) * self.time_step

        plt.figure(figsize=(10, 6))

        plt.plot(times, radar_errors, color="red",
                 marker="x", label="Radar Error")

        plt.plot(times, kalman_errors, color="green",
                 marker="o", label="Kalman Error")

        plt.title("Radar vs Kalman Position Errors")
        plt.xlabel("Time (s)")
        plt.ylabel("Position Error (m)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(self.plots_dir / "position_errors.png", dpi=300)
        plt.close()
