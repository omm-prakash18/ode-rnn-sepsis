# Continuous-Time ODE-RNN for Irregular Clinical Time Series

A PyTorch implementation of Continuous-Time Neural ODE-RNNs for modeling irregularly-sampled multivariate clinical time series (e.g., ICU vitals and sepsis prediction).

## Overview

Traditional Recurrent Neural Networks (RNNs, LSTMs, GRUs) assume discrete, regularly-spaced time steps \(t_1, t_2, \dots, t_N\). When applied to irregular clinical data, common workarounds include fixed-interval time bucketing, zero-imputation, or forward-fill. 

**ODE-RNNs** replace discrete state updates between observations with continuous hidden state dynamics governed by a learned Ordinary Differential Equation (ODE):

\[
\frac{dh(t)}{dt} = f_\theta(h(t), t)
\]

When a new observation \(x_t\) arrives at timestamp \(t\), the ODE-evolved state \(h(t^-)\) undergoes a discrete GRU-style state update:

\[
h(t^+) = \text{GRUCell}(x_t, h(t^-))
\]

---

## Project Structure

```
├── pyproject.toml         # Package and dependency configuration
├── requirements.txt       # Explicitly pinned library versions
├── README.md              # Project overview and phase progress
├── src/
│   ├── models/            # Neural ODE dynamics and ODE-RNN cell definitions
│   ├── data/              # Irregular clinical time series dataset & collate_fn
│   └── training/          # Training routines, loss functions, & dynamics diagnostics
├── notebooks/             # Diagnostic plots and visualization notebooks
└── tests/                 # Unit tests & numerical verification suites
```

---

## Implementation Roadmap & Phase Tracking

- [x] **Phase 0 — Environment & Repo Scaffolding**
  - Dependency pinning (`torch`, `torchdiffeq==0.2.4`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `pytest`).
  - Directory structure and environment verification tests (`tests/test_env.py`).
- [x] **Phase 1 — From-Scratch Neural ODE on Toy Data (No `torchdiffeq`)**
  - Handcrafted Euler & RK4 solvers.
  - Manual Adjoint Sensitivity method implementation and gradient matching against unrolled autograd.
- [x] **Phase 2 — `torchdiffeq` Integration & Solver Benchmark**
  - `odeint` vs `odeint_adjoint` validation on 2D spiral trajectories.
  - Adaptive (`dopri5`) vs fixed-step (`rk4`, `euler`) solver trade-offs & ONNX export flags.
- [x] **Phase 3 — Irregular Time Series Data Pipeline**
  - Synthetic ICU vitals dataset generator with missingness & irregular timestamps.
  - Masking, custom `collate_fn` without value imputation, and pipeline tests.
- [x] **Phase 4 — ODE-RNN Model & Synthetic Sepsis Training**
  - Continuous-discrete hybrid ODE-RNN cell implementation.
  - Baseline LSTM comparison and hidden state dynamics (\(\|h(t)\|\)) monitoring.
- [x] **Phase 5 — Evaluation, ONNX Export & FastAPI Serving**
  - PhysioNet / MIMIC-III sepsis evaluation pipeline.
  - ONNX export of derivative function \(f_\theta\) and FastAPI microservice with Docker containerization.

---

## Solvers & Architectural Trade-offs

| Solver | Type | NFE / Step Count | Precision / MSE | ONNX Graph Export | Recommended Usage |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`dopri5`** | Adaptive (Dormand-Prince) | Dynamic (Error Tolerances `rtol`/`atol`) | Highest | ❌ Dynamic control-flow prevents native tracing | Model Training & High-Accuracy Offline Benchmarks |
| **`rk4`** | Fixed-step (4th-order Runge-Kutta) | Predictable (Fixed `step_size`) | Very High (Equiv. to `dopri5` at fine step size) |  Exportable derivative \(f_\theta\) + fixed loop runtime | **Final Model Production Deployment (Phase 5)** |
| **`euler`** | Fixed-step (1st-order Euler) | Low (Fastest) | Lower (First-order truncation error) |  Exportable | Fast Prototyping |

> [!IMPORTANT]
> **Production ONNX Strategy for Final Model**: We train the Continuous-Time ODE-RNN using `dopri5` with `odeint_adjoint` for maximal trajectory precision and \(O(1)\) memory scaling. For production FastAPI serving (Phase 5), we export the learned derivative neural network \(f_\theta\) into ONNX format and pair it with a lightweight, fixed-step `rk4` integration loop implemented inside the Python/C++ service layer.
