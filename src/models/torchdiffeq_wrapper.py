import torch
import torch.nn as nn
from typing import Tuple, Optional
from torchdiffeq import odeint, odeint_adjoint


class TorchDiffeqDerivative(nn.Module):
    """
    Adapter for torchdiffeq convention: func(t, h).
    Contains an internal MLP representing dh/dt = f_θ(h, t).
    """
    def __init__(self, hidden_dim: int = 2, width: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + 1, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, hidden_dim)
        )

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """
        torchdiffeq signature: f(t, h)
        """
        if t.dim() == 0:
            t_tensor = t.repeat(h.shape[0], 1)
        elif t.dim() == 1 and t.shape[0] == 1:
            t_tensor = t.expand(h.shape[0], 1)
        else:
            t_tensor = t.view(-1, 1)

        inputs = torch.cat([h, t_tensor], dim=-1)
        return self.net(inputs)


class TorchDiffeqODE(nn.Module):
    """
    Neural ODE wrapper using torchdiffeq library routines.
    """
    def __init__(
        self,
        func: nn.Module,
        solver: str = "dopri5",
        use_adjoint: bool = True,
        rtol: float = 1e-4,
        atol: float = 1e-5
    ):
        super().__init__()
        self.func = func
        self.solver = solver
        self.use_adjoint = use_adjoint
        self.rtol = rtol
        self.atol = atol

    def forward(
        self,
        h0: torch.Tensor,
        t_grid: torch.Tensor,
        step_size: Optional[float] = None
    ) -> torch.Tensor:
        """
        Args:
            h0: Initial hidden state tensor of shape [B, dim]
            t_grid: Timestamps tensor of shape [N_steps]
            step_size: Step size for fixed-step solvers (euler, rk4)
        Returns:
            Integrated trajectory of shape [N_steps, B, dim]
        """
        options = {}
        if step_size is not None and self.solver in ["euler", "rk4"]:
            options["step_size"] = step_size

        integrate_fn = odeint_adjoint if self.use_adjoint else odeint

        return integrate_fn(
            self.func,
            h0,
            t_grid,
            method=self.solver,
            rtol=self.rtol,
            atol=self.atol,
            options=options if options else None
        )
