import torch
import numpy as np
from typing import Tuple


def generate_spiral_dataset(
    num_samples: int = 100,
    num_timestamps: int = 50,
    t_max: float = 2.0 * np.pi,
    noise_std: float = 0.0,
    seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates synthetic 2D spiral trajectory dataset using dynamics dz/dt = A * z^3.
    Args:
        num_samples: Number of trajectory initial points
        num_timestamps: Number of time points per trajectory
        t_max: Final time
        noise_std: Standard deviation of additive Gaussian noise
        seed: Random seed
    Returns:
        (t_grid, trajectories)
        t_grid: Tensor of shape [num_timestamps]
        trajectories: Tensor of shape [num_timestamps, num_samples, 2]
    """
    np.random.seed(seed)
    torch.manual_seed(seed)

    t_grid = torch.linspace(0.0, t_max, num_timestamps, dtype=torch.float32)

    # Initial points along a circle of radius r ~ U(0.5, 1.5)
    r = np.random.uniform(0.5, 1.5, size=num_samples)
    theta0 = np.random.uniform(0, 2 * np.pi, size=num_samples)
    x0 = r * np.cos(theta0)
    y0 = r * np.sin(theta0)

    # Dynamics matrix A = [-0.1, -1.0; 1.0, -0.1]
    A = np.array([[-0.1, -1.0], [1.0, -0.1]])

    # Analytic/numerical integration of true spiral system
    # dz/dt = A @ z^3
    trajectories = np.zeros((num_timestamps, num_samples, 2), dtype=np.float32)
    dt = (t_max / (num_timestamps - 1)) / 10.0  # fine integration grid

    for s in range(num_samples):
        z_curr = np.array([x0[s], y0[s]], dtype=np.float32)
        trajectories[0, s] = z_curr

        fine_steps = 0
        for i in range(1, num_timestamps):
            t_target = t_grid[i].item()
            t_curr = t_grid[i - 1].item()

            while t_curr < t_target - 1e-6:
                dz_dt = A @ (z_curr ** 3)
                z_curr = z_curr + dt * dz_dt
                t_curr += dt

            trajectories[i, s] = z_curr

    trajectories_tensor = torch.from_numpy(trajectories)
    if noise_std > 0.0:
        trajectories_tensor = trajectories_tensor + torch.randn_like(trajectories_tensor) * noise_std

    return t_grid, trajectories_tensor
