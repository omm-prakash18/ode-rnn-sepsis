import torch
import torch.nn as nn
import numpy as np

from src.models.manual_ode import (
    DerivativeMLP,
    manual_odeint_naive,
    manual_adjoint_gradients
)
from src.data.synthetic import generate_spiral_dataset


def test_solvers_forward_equivalence():
    """Verify Euler and RK4 numerical outputs on 2D linear ODE system."""
    class LinearODE(nn.Module):
        def forward(self, t, h):
            return -0.5 * h

    func = LinearODE()
    h0 = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    t_grid = torch.linspace(0.0, 2.0, 20)

    res_euler = manual_odeint_naive(func, h0, t_grid, solver="euler")
    res_rk4 = manual_odeint_naive(func, h0, t_grid, solver="rk4")

    # Analytical solution h(t) = h0 * exp(-0.5 * t)
    expected_end = h0 * torch.exp(torch.tensor([-1.0]))

    assert torch.allclose(res_rk4[-1], expected_end, atol=1e-3), "RK4 forward solution failed."
    assert torch.allclose(res_euler[-1], expected_end, atol=5e-2), "Euler forward solution error bound exceeded."


def test_gradient_matching_naive_vs_adjoint():
    """
    Core Phase 1 Verification:
    Compare gradients computed via naive backprop-through-solver vs manual Adjoint Sensitivity.
    """
    torch.manual_seed(42)
    func = DerivativeMLP(hidden_dim=2, width=32)

    # Small batch & short time grid for numerical precision
    t_grid, target_traj = generate_spiral_dataset(num_samples=4, num_timestamps=10, t_max=1.0)
    h0 = target_traj[0].clone().detach().requires_grad_(True)

    def compute_loss(traj):
        return torch.mean((traj - target_traj) ** 2)

    # 1. Naive Backprop through Solver (Autograd unrolled)
    func_naive = DerivativeMLP(hidden_dim=2, width=32)
    func_naive.load_state_dict(func.state_dict())
    h0_naive = h0.clone().detach().requires_grad_(True)

    traj_naive = manual_odeint_naive(func_naive, h0_naive, t_grid, solver="rk4")
    loss_naive = compute_loss(traj_naive)
    loss_naive.backward()

    grad_h0_naive = h0_naive.grad
    grad_params_naive = [p.grad for p in func_naive.parameters()]

    # 2. Manual Adjoint Sensitivity Backward Pass
    func_adj = DerivativeMLP(hidden_dim=2, width=32)
    func_adj.load_state_dict(func.state_dict())
    h0_adj = h0.clone().detach()

    loss_adj, (grad_h0_adj, grad_params_adj) = manual_adjoint_gradients(
        func_adj,
        h0_adj,
        t_grid,
        loss_fn=compute_loss,
        solver="rk4",
        num_substeps=2
    )

    # 3. Assertions
    assert torch.allclose(loss_naive, loss_adj, atol=1e-5), "Losses between naive and adjoint solvers differ."

    # Compare initial state gradient
    h0_diff = torch.max(torch.abs(grad_h0_naive - grad_h0_adj)).item()
    print(f"Max h0 gradient discrepancy (Naive vs Adjoint): {h0_diff:.6e}")
    assert torch.allclose(grad_h0_naive, grad_h0_adj, rtol=1e-2, atol=1e-3), (
        f"Initial state gradient mismatch! Max diff: {h0_diff}"
    )

    # Compare parameter gradients
    for p_idx, (g_naive, g_adj) in enumerate(zip(grad_params_naive, grad_params_adj)):
        param_diff = torch.max(torch.abs(g_naive - g_adj)).item()
        assert torch.allclose(g_naive, g_adj, rtol=5e-2, atol=5e-3), (
            f"Param {p_idx} gradient mismatch! Max diff: {param_diff}"
        )

    print("SUCCESS: Gradient matching test passed between Naive Autograd and Manual Adjoint!")
