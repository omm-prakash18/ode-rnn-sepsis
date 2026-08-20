import torch
import numpy as np

from src.models.torchdiffeq_wrapper import TorchDiffeqDerivative, TorchDiffeqODE
from src.data.synthetic import generate_spiral_dataset


def test_torchdiffeq_adjoint_forward_backward():
    """Verify forward solving and backward gradient flow using torchdiffeq.odeint_adjoint."""
    torch.manual_seed(42)
    func = TorchDiffeqDerivative(hidden_dim=2, width=32)
    model = TorchDiffeqODE(func, solver="dopri5", use_adjoint=True)

    t_grid, target_traj = generate_spiral_dataset(num_samples=5, num_timestamps=10, t_max=1.0)
    h0 = target_traj[0].clone().detach().requires_grad_(True)

    # Forward pass
    pred_traj = model(h0, t_grid)
    loss = torch.mean((pred_traj - target_traj) ** 2)

    # Backward pass
    loss.backward()

    assert h0.grad is not None, "Initial state gradient is None!"
    assert torch.abs(h0.grad).sum() > 0, "Initial state gradient is all zeros!"

    for p_name, p in model.named_parameters():
        assert p.grad is not None, f"Parameter gradient for {p_name} is None!"
        assert not torch.isnan(p.grad).any(), f"Parameter gradient for {p_name} contains NaNs!"

    print("SUCCESS: torchdiffeq adjoint solver forward/backward test passed!")


def test_adaptive_vs_fixed_solver_equivalence():
    """Verify adaptive (dopri5) vs fixed-step (rk4) solver predictions on learned spiral ODE."""
    torch.manual_seed(42)
    func = TorchDiffeqDerivative(hidden_dim=2, width=32)

    t_grid, target_traj = generate_spiral_dataset(num_samples=10, num_timestamps=20, t_max=2.0)
    h0 = target_traj[0]

    model_adaptive = TorchDiffeqODE(func, solver="dopri5", use_adjoint=False, rtol=1e-5, atol=1e-6)
    model_fixed_rk4 = TorchDiffeqODE(func, solver="rk4", use_adjoint=False)

    step_size = (t_grid[1] - t_grid[0]).item() / 5.0

    with torch.no_grad():
        out_adaptive = model_adaptive(h0, t_grid)
        out_fixed_rk4 = model_fixed_rk4(h0, t_grid, step_size=step_size)

    max_diff = torch.max(torch.abs(out_adaptive - out_fixed_rk4)).item()
    print(f"Max trajectory discrepancy (dopri5 vs rk4): {max_diff:.6e}")
    assert max_diff < 1e-3, f"Adaptive vs RK4 solver discrepancy too high! Diff: {max_diff}"
