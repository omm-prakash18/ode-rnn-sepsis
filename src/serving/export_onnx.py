import os
import torch
import torch.nn as nn
from typing import Tuple

from src.models.ode_rnn import ODERNNClassifier, ODEDerivativeFunc


class DerivativeONNXWrapper(nn.Module):
    """Wrapper for exporting derivative MLP f_θ(h, t) to ONNX."""
    def __init__(self, func: ODEDerivativeFunc):
        super().__init__()
        self.func = func

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return self.func(t, h)


class GRUClassifierONNXWrapper(nn.Module):
    """Wrapper for exporting discrete GRU update cell & classifier head to ONNX."""
    def __init__(self, gru_cell: nn.GRUCell, classifier: nn.Module):
        super().__init__()
        self.gru_cell = gru_cell
        self.classifier = classifier

    def forward(self, gru_input: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_next = self.gru_cell(gru_input, h)
        logits = self.classifier(h_next)
        return h_next, logits


def export_ode_rnn_to_onnx(
    model: ODERNNClassifier,
    output_dir: str = "models"
) -> Tuple[str, str]:
    """
    Exports ODE-RNN components to ONNX:
    1. Derivative network f_θ(h, t) -> models/ode_derivative.onnx
    2. Discrete GRU update + Classifier head -> models/gru_classifier.onnx

    Design Rationale:
    Dynamic adaptive solvers (e.g. dopri5) contain control flow loops that fail native ONNX graph tracing.
    By exporting f_θ and GRU update functions independently, serving microservices (FastAPI / C++) execute
    a zero-overhead, lightweight fixed-step RK4 integration loop around ONNX Runtime instances.
    """
    os.makedirs(output_dir, exist_ok=True)
    model.eval()

    hidden_dim = model.hidden_dim
    input_dim = model.input_dim

    # 1. Export Derivative Network f_θ
    func_wrapper = DerivativeONNXWrapper(model.cell.ode_func)
    dummy_t = torch.tensor([0.0], dtype=torch.float32)
    dummy_h = torch.randn(1, hidden_dim, dtype=torch.float32)

    derivative_onnx_path = os.path.join(output_dir, "ode_derivative.onnx")
    torch.onnx.export(
        func_wrapper,
        (dummy_t, dummy_h),
        derivative_onnx_path,
        input_names=["t", "h"],
        output_names=["dh_dt"],
        dynamic_axes={"h": {0: "batch_size"}, "dh_dt": {0: "batch_size"}},
        opset_version=14
    )
    print(f"Exported ODE derivative network to '{derivative_onnx_path}'.")

    # 2. Export GRU Update + Classifier
    gru_wrapper = GRUClassifierONNXWrapper(model.cell.gru_cell, model.classifier)
    dummy_input = torch.randn(1, input_dim * 2, dtype=torch.float32)
    
    gru_onnx_path = os.path.join(output_dir, "gru_classifier.onnx")
    torch.onnx.export(
        gru_wrapper,
        (dummy_input, dummy_h),
        gru_onnx_path,
        input_names=["gru_input", "h"],
        output_names=["h_next", "logits"],
        dynamic_axes={"gru_input": {0: "batch_size"}, "h": {0: "batch_size"}, "h_next": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=14
    )
    print(f"Exported GRU Cell & Classifier to '{gru_onnx_path}'.")

    return derivative_onnx_path, gru_onnx_path


if __name__ == "__main__":
    model = ODERNNClassifier(input_dim=4, hidden_dim=32)
    export_ode_rnn_to_onnx(model)
