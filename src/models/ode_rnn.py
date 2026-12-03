import torch
import torch.nn as nn
from typing import List, Tuple, Dict, Any, Optional
from torchdiffeq import odeint_adjoint, odeint


class ODEDerivativeFunc(nn.Module):
    """
    Learned ODE vector field f_θ(h, t) = dh/dt for continuous hidden state evolution.
    """
    def __init__(self, hidden_dim: int, width: int = 64):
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
        if t.dim() == 0:
            t_tensor = t.repeat(h.shape[0], 1)
        elif t.dim() == 1 and t.shape[0] == 1:
            t_tensor = t.expand(h.shape[0], 1)
        else:
            t_tensor = t.view(-1, 1)

        inputs = torch.cat([h, t_tensor], dim=-1)
        return self.net(inputs)


class ODERNNCell(nn.Module):
    """
    Continuous-Time ODE-RNN Cell.
    Combines continuous ODE integration between observations with discrete GRU updates at observation times.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        solver: str = "rk4",
        use_adjoint: bool = True,
        solver_options: Optional[Dict[str, Any]] = None
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.solver = solver
        self.use_adjoint = use_adjoint
        self.solver_options = solver_options or {"step_size": 1.0}

        self.ode_func = ODEDerivativeFunc(hidden_dim)
        # GRU update cell takes concatenated (values, mask) as input
        self.gru_cell = nn.GRUCell(input_dim * 2, hidden_dim)

    def ode_step(self, h: torch.Tensor, t_start: torch.Tensor, t_end: torch.Tensor) -> torch.Tensor:
        """Evolves hidden state h continuously from t_start to t_end."""
        if torch.abs(t_end - t_start) < 1e-6:
            return h

        t_span = torch.stack([t_start, t_end]).to(dtype=h.dtype, device=h.device)
        integrate_fn = odeint_adjoint if self.use_adjoint else odeint

        # [2, B, hidden_dim] -> return state at t_end
        h_evolved = integrate_fn(
            self.ode_func,
            h,
            t_span,
            method=self.solver,
            options=self.solver_options
        )[1]
        return h_evolved

    def gru_step(self, x: torch.Tensor, mask: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Discrete state jump update at observation timestamp."""
        gru_input = torch.cat([x, mask], dim=-1)
        return self.gru_cell(gru_input, h)


class ODERNNClassifier(nn.Module):
    """
    Sequence classifier using Continuous-Time ODE-RNN.
    Processes irregular timestamps and un-imputed values + masks.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        solver: str = "rk4",
        use_adjoint: bool = True
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.cell = ODERNNCell(input_dim, hidden_dim, solver=solver, use_adjoint=use_adjoint)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(
        self,
        values: torch.Tensor,
        timestamps: torch.Tensor,
        mask: torch.Tensor,
        seq_lengths: torch.Tensor,
        return_hidden_trajectory: bool = False
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """
        Args:
            values: [B, max_obs, input_dim]
            timestamps: [B, max_obs]
            mask: [B, max_obs, input_dim]
            seq_lengths: [B]
        Returns:
            logits: [B, 1]
            (Optional) hidden_trajectory: List of hidden state snapshots across time
        """
        batch_size, max_obs, _ = values.shape
        device = values.device

        h = torch.zeros(batch_size, self.hidden_dim, device=device)
        final_states = torch.zeros(batch_size, self.hidden_dim, device=device)
        hidden_trajectory = [] if return_hidden_trajectory else None

        for i in range(max_obs):
            # Mask out patients who have reached their max sequence length
            active_mask = (i < seq_lengths).float().unsqueeze(-1)  # [B, 1]

            if i > 0:
                # Continuous ODE evolution from t_{i-1} to t_i
                t_prev = timestamps[:, i - 1].mean()  # Assuming synchronized timestamps or mean step
                t_curr = timestamps[:, i].mean()

                h_ode = self.cell.ode_step(h, t_prev, t_curr)
                # Keep old state if patient sequence has ended
                h = active_mask * h_ode + (1.0 - active_mask) * h

            if return_hidden_trajectory:
                hidden_trajectory.append(h.detach().clone())

            # Discrete GRU jump update at timestamp t_i
            x_i = values[:, i, :]
            m_i = mask[:, i, :]
            h_gru = self.cell.gru_step(x_i, m_i, h)
            h = active_mask * h_gru + (1.0 - active_mask) * h

            # Save final valid hidden state for each patient
            is_last_step = (i == (seq_lengths - 1)).float().unsqueeze(-1)
            final_states = is_last_step * h + (1.0 - is_last_step) * final_states

        logits = self.classifier(final_states)
        return logits, hidden_trajectory


class LSTMBaseline(nn.Module):
    """
    Standard LSTM baseline consuming fixed time-bucketed / zero-filled input.
    """
    def __init__(self, input_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(input_dim * 2, hidden_dim, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
        seq_lengths: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            values: [B, max_obs, input_dim]
            mask: [B, max_obs, input_dim]
            seq_lengths: [B]
        """
        lstm_input = torch.cat([values, mask], dim=-1)
        out, (h_n, _) = self.lstm(lstm_input)

        # Extract last valid output per patient
        batch_size = values.shape[0]
        last_indices = (seq_lengths - 1).view(-1, 1, 1).expand(batch_size, 1, out.shape[-1])
        last_out = out.gather(1, last_indices).squeeze(1)

        return self.classifier(last_out)
