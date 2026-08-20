import torch
import torch.nn as nn
from typing import Callable, Tuple, List


class DerivativeMLP(nn.Module):
    """
    MLP representing the derivative function f_θ(h, t) = dh/dt.
    Takes hidden state h and time t as inputs.
    """
    def __init__(self, hidden_dim: int = 2, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + 1, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, hidden_dim),
        )

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: Scalar or batch of timestamps [1] or [B, 1]
            h: Hidden state [B, hidden_dim] or [hidden_dim]
        Returns:
            dh/dt of shape matching h.
        """
        if h.dim() == 1:
            h_in = h.unsqueeze(0)
        else:
            h_in = h

        if not isinstance(t, torch.Tensor):
            t_tensor = torch.tensor([t], dtype=h_in.dtype, device=h_in.device)
        else:
            t_tensor = t.to(dtype=h_in.dtype, device=h_in.device)

        if t_tensor.dim() == 0 or t_tensor.numel() == 1:
            t_expanded = t_tensor.reshape(1, 1).expand(h_in.shape[0], 1)
        else:
            t_expanded = t_tensor.reshape(-1, 1)

        inputs = torch.cat([h_in, t_expanded], dim=-1)
        dh_dt = self.net(inputs)

        if h.dim() == 1:
            return dh_dt.squeeze(0)
        return dh_dt


def euler_step(func: Callable, t: torch.Tensor, h: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    """Single forward Euler step: h_{n+1} = h_n + dt * f(t_n, h_n)."""
    return h + dt * func(t, h)


def rk4_step(func: Callable, t: torch.Tensor, h: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    """Single 4th-order Runge-Kutta step."""
    k1 = func(t, h)
    k2 = func(t + 0.5 * dt, h + 0.5 * dt * k1)
    k3 = func(t + 0.5 * dt, h + 0.5 * dt * k2)
    k4 = func(t + dt, h + dt * k3)
    return h + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def manual_odeint_naive(
    func: Callable,
    h0: torch.Tensor,
    t_grid: torch.Tensor,
    solver: str = "rk4"
) -> torch.Tensor:
    """
    Naive ODE solver unrolling computation graph through autograd.
    Args:
        func: f(t, h) derivative module.
        h0: Initial state [B, dim] or [dim]
        t_grid: Time grid [N_steps] monotonically increasing
        solver: "euler" or "rk4"
    Returns:
        Trajectory tensor of shape [N_steps, B, dim] or [N_steps, dim]
    """
    step_fn = euler_step if solver == "euler" else rk4_step
    trajectory = [h0]
    h_curr = h0

    for i in range(len(t_grid) - 1):
        t_curr = t_grid[i]
        t_next = t_grid[i + 1]
        dt = t_next - t_curr
        h_curr = step_fn(func, t_curr, h_curr, dt)
        trajectory.append(h_curr)

    return torch.stack(trajectory, dim=0)


def manual_adjoint_gradients(
    func: nn.Module,
    h0: torch.Tensor,
    t_grid: torch.Tensor,
    loss_fn: Callable[[torch.Tensor], torch.Tensor],
    solver: str = "rk4",
    num_substeps: int = 1
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
    """
    Computes gradients wrt h0 and func parameters using the manual Adjoint Sensitivity method.
    Reverse-integrates augmented system [h(t), a(t), a_θ(t)] back from t_N to t_0.

    Args:
        func: Derivative network f_θ(h, t)
        h0: Initial state [B, dim]
        t_grid: Time sequence [N]
        loss_fn: Scalar loss function of final state or full trajectory
        solver: "euler" or "rk4"
        num_substeps: Number of integration sub-steps per interval [t_i, t_{i+1}]
    Returns:
        (loss, (grad_h0, grad_params...))
    """
    # 1. Forward Pass without graph storage (in torch.no_grad())
    with torch.no_grad():
        step_fn = euler_step if solver == "euler" else rk4_step
        trajectory = [h0.detach()]
        h_curr = h0.detach()
        
        for i in range(len(t_grid) - 1):
            t_start = t_grid[i]
            t_end = t_grid[i + 1]
            dt = (t_end - t_start) / num_substeps
            for s in range(num_substeps):
                t_sub = t_start + s * dt
                h_curr = step_fn(func, t_sub, h_curr, dt)
            trajectory.append(h_curr)
            
        h_pred_stack = torch.stack(trajectory, dim=0)

    # 2. Compute loss and terminal adjoint state dL/dh(t_N)
    h_pred_stack.requires_grad_(True)
    loss = loss_fn(h_pred_stack)
    grad_traj = torch.autograd.grad(loss, h_pred_stack)[0]  # [N_steps, B, dim]

    params = list(func.parameters())
    grad_params = [torch.zeros_like(p) for p in params]

    # Initialize terminal adjoint state a(t_N) = dL / dh(t_N)
    h_curr = trajectory[-1].clone().detach().requires_grad_(True)
    a_curr = grad_traj[-1].clone().detach()

    # 3. Backward Integration from t_N to t_0
    for i in range(len(t_grid) - 1, 0, -1):
        # Accumulate direct gradient from intermediate loss if applicable
        if i < len(t_grid) - 1:
            a_curr = a_curr + grad_traj[i]

        t_end = t_grid[i]
        t_start = t_grid[i - 1]
        dt = (t_start - t_end) / num_substeps  # Negative dt for reverse integration

        for s in range(num_substeps):
            t_sub = t_end + s * dt  # Moving backward

            # Compute dynamics for augmented system:
            # dh/dt = f_θ(h, t)
            # da/dt = - a^T (df/dh)
            # da_θ/dt = - a^T (df/dθ)

            # We use autograd to compute VJPs
            def augmented_dynamics(t_val, h_val, a_val):
                with torch.enable_grad():
                    h_in = h_val.detach().requires_grad_(True)
                    f_val = func(t_val, h_in)
                    
                    # Compute vector-Jacobian products for h and params
                    grads = torch.autograd.grad(
                        outputs=f_val,
                        inputs=(h_in,) + tuple(params),
                        grad_outputs=a_val,
                        allow_unused=True,
                        retain_graph=False
                    )
                    
                    vjp_h = grads[0] if grads[0] is not None else torch.zeros_like(h_in)
                    vjp_params = [g if g is not None else torch.zeros_like(p) for g, p in zip(grads[1:], params)]
                    
                return f_val.detach(), -vjp_h.detach(), [-vp.detach() for vp in vjp_params]

            if solver == "euler":
                f_val, da_dt, da_theta = augmented_dynamics(t_sub, h_curr, a_curr)
                h_curr = h_curr + dt * f_val
                a_curr = a_curr + dt * da_dt
                for idx in range(len(params)):
                    grad_params[idx] = grad_params[idx] + dt * da_theta[idx]

            elif solver == "rk4":
                # RK4 step for augmented system
                # k1
                f1, da1, dp1 = augmented_dynamics(t_sub, h_curr, a_curr)
                # k2
                f2, da2, dp2 = augmented_dynamics(
                    t_sub + 0.5 * dt, h_curr + 0.5 * dt * f1, a_curr + 0.5 * dt * da1
                )
                # k3
                f3, da3, dp3 = augmented_dynamics(
                    t_sub + 0.5 * dt, h_curr + 0.5 * dt * f2, a_curr + 0.5 * dt * da2
                )
                # k4
                f4, da4, dp4 = augmented_dynamics(
                    t_sub + dt, h_curr + dt * f3, a_curr + dt * da3
                )

                h_curr = h_curr + (dt / 6.0) * (f1 + 2 * f2 + 2 * f3 + f4)
                a_curr = a_curr + (dt / 6.0) * (da1 + 2 * da2 + 2 * da3 + da4)
                for idx in range(len(params)):
                    grad_params[idx] = grad_params[idx] + (dt / 6.0) * (
                        dp1[idx] + 2 * dp2[idx] + 2 * dp3[idx] + dp4[idx]
                    )

    # Accumulate gradient from t_0 observation if applicable
    a_curr = a_curr + grad_traj[0]
    grad_h0 = a_curr

    return loss, (grad_h0, tuple(grad_params))
