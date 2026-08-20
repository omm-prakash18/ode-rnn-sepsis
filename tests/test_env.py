import torch
import torchdiffeq
import numpy as np
import pandas as pd
import sklearn
import matplotlib


def test_imports_and_versions():
    """Verify that all core libraries are imported correctly and version requirements met."""
    assert hasattr(torch, "__version__"), "PyTorch must be installed."
    assert hasattr(torchdiffeq, "__version__"), "torchdiffeq must be installed."
    
    print(f"PyTorch version: {torch.__version__}")
    print(f"torchdiffeq version: {torchdiffeq.__version__}")
    print(f"NumPy version: {np.__version__}")
    print(f"Pandas version: {pd.__version__}")
    print(f"Scikit-Learn version: {sklearn.__version__}")


def test_torchdiffeq_basic_integration():
    """Verify torchdiffeq odeint and odeint_adjoint run correctly on a simple ODE."""
    # Define simple linear system dy/dt = -y
    class SimpleODE(torch.nn.Module):
        def forward(self, t, y):
            return -y

    func = SimpleODE()
    y0 = torch.tensor([1.0], dtype=torch.float32)
    t = torch.tensor([0.0, 1.0], dtype=torch.float32)

    # Test odeint
    res_standard = torchdiffeq.odeint(func, y0, t)
    expected = torch.exp(torch.tensor([-1.0]))
    assert torch.allclose(res_standard[1], expected, atol=1e-3), "odeint failed accuracy check."

    # Test odeint_adjoint
    res_adjoint = torchdiffeq.odeint_adjoint(func, y0, t)
    assert torch.allclose(res_adjoint[1], expected, atol=1e-3), "odeint_adjoint failed accuracy check."
