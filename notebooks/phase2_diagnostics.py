import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import numpy as np
import matplotlib.pyplot as plt

from src.models.torchdiffeq_wrapper import TorchDiffeqDerivative, TorchDiffeqODE
from src.data.synthetic import generate_spiral_dataset


class NFETrackingDerivative(TorchDiffeqDerivative):
    """Subclass that tracks Number of Function Evaluations (NFE)."""
    def __init__(self, hidden_dim: int = 2, width: int = 64):
        super().__init__(hidden_dim=hidden_dim, width=width)
        self.nfe = 0

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        self.nfe += 1
        return super().forward(t, h)

    def reset_nfe(self):
        self.nfe = 0


def run_phase2_diagnostics():
    """
    Executes Phase 2 Diagnostics:
    1. Trains torchdiffeq ODE model using odeint_adjoint on 2D synthetic spiral data.
    2. Benchmarks solvers: adaptive (dopri5) vs fixed-step (rk4, euler).
    3. Profiles NFE (Number of Function Evaluations) and runtime.
    4. Saves comparison plots to 'notebooks/phase2_solver_comparison.png'.
    """
    os.makedirs("notebooks", exist_ok=True)
    print("=== Running Phase 2 torchdiffeq Integration & Solver Benchmarks ===")

    # 1. Dataset Generation
    t_grid, target_traj = generate_spiral_dataset(
        num_samples=20, num_timestamps=25, t_max=2.0 * np.pi, seed=42
    )
    h0 = target_traj[0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_grid = t_grid.to(device)
    target_traj = target_traj.to(device)
    h0 = h0.to(device)

    # 2. Model Training with torchdiffeq odeint_adjoint
    func = NFETrackingDerivative(hidden_dim=2, width=64).to(device)
    model = TorchDiffeqODE(func, solver="dopri5", use_adjoint=True, rtol=1e-3, atol=1e-4)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    print("Training Neural ODE via torchdiffeq.odeint_adjoint (dopri5 adaptive solver)...", flush=True)
    losses = []
    start_time = time.time()
    for epoch in range(1, 16):
        optimizer.zero_grad()
        func.reset_nfe()
        pred_traj = model(h0, t_grid)
        loss = torch.mean((pred_traj - target_traj) ** 2)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/15 | Loss: {loss.item():.6f} | Forward NFE: {func.nfe}", flush=True)

    elapsed_time = time.time() - start_time
    print(f"Training completed in {elapsed_time:.2f} seconds.")

    # 3. Solver Benchmarking (dopri5 vs rk4 vs euler)
    print("\n--- Benchmarking Solvers: dopri5 vs rk4 vs euler ---")
    
    solvers = ["dopri5", "rk4", "euler"]
    results = {}

    dt_step = (t_grid[1] - t_grid[0]).item()

    with torch.no_grad():
        for s in solvers:
            func.reset_nfe()
            eval_model = TorchDiffeqODE(func, solver=s, use_adjoint=False)
            
            t0_bench = time.time()
            if s in ["rk4", "euler"]:
                traj = eval_model(h0, t_grid, step_size=dt_step)
            else:
                traj = eval_model(h0, t_grid)
            t_eval = (time.time() - t0_bench) * 1000.0  # ms

            nfe = func.nfe
            mse = torch.mean((traj - target_traj) ** 2).item()
            results[s] = {"nfe": nfe, "time_ms": t_eval, "mse": mse, "traj": traj.cpu().numpy()}
            print(f"Solver: {s:6s} | NFE: {nfe:4d} | Runtime: {t_eval:6.2f} ms | MSE Loss: {mse:.6f}")

    # 4. Plotting Diagnostic Comparison
    target_np = target_traj.cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Plot 1: Trajectory Comparison
    ax1 = axes[0]
    for sample_idx in range(min(10, target_np.shape[1])):
        ax1.plot(target_np[:, sample_idx, 0], target_np[:, sample_idx, 1], 'k--', alpha=0.3, label='Ground Truth' if sample_idx == 0 else '')
        ax1.plot(results["dopri5"]["traj"][:, sample_idx, 0], results["dopri5"]["traj"][:, sample_idx, 1], 'g-', alpha=0.7, label='dopri5' if sample_idx == 0 else '')
        ax1.plot(results["rk4"]["traj"][:, sample_idx, 0], results["rk4"]["traj"][:, sample_idx, 1], 'b:', alpha=0.7, label='rk4' if sample_idx == 0 else '')
    ax1.set_title("Phase 2: torchdiffeq Fitted Trajectories")
    ax1.set_xlabel("z1")
    ax1.set_ylabel("z2")
    ax1.legend()
    ax1.grid(True)

    # Plot 2: NFE vs Solver
    ax2 = axes[1]
    nfe_vals = [results[s]["nfe"] for s in solvers]
    bars2 = ax2.bar(solvers, nfe_vals, color=['teal', 'royalblue', 'coral'], width=0.5)
    ax2.set_ylabel("Number of Function Evaluations (NFE)")
    ax2.set_title("Solver Computational Overhead (NFE)")
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, yval + max(nfe_vals)*0.02, f"{yval}", ha='center', va='bottom', fontweight='bold')

    # Plot 3: Runtime Latency (ms)
    ax3 = axes[2]
    time_vals = [results[s]["time_ms"] for s in solvers]
    bars3 = ax3.bar(solvers, time_vals, color=['teal', 'royalblue', 'coral'], width=0.5)
    ax3.set_ylabel("Inference Latency (ms)")
    ax3.set_title("Inference Speed Benchmark")
    for bar in bars3:
        yval = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2, yval + max(time_vals)*0.02, f"{yval:.1f} ms", ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plot_path = "notebooks/phase2_solver_comparison.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved solver benchmark plot to '{plot_path}'.")


if __name__ == "__main__":
    run_phase2_diagnostics()
