# piDMD - Physics-informed Dynamic Mode Decomposition

Python implementation of physics-informed DMD for cylinder flow analysis.

**Based on:** Original MATLAB code by Peter J. Baddoo et al. (https://github.com/baddoo/piDMD)  
**Reference:** [Physics-informed dynamic mode decomposition](https://arxiv.org/abs/2112.04307), arXiv:2112.04307

---

## Project Overview

This project implements and evaluates physics-informed Dynamic Mode Decomposition (piDMD) on flow around a cylinder, comparing multiple DMD variants with different physics constraints.

### What is piDMD?

Traditional DMD finds the "best" linear dynamics operator without constraints. **piDMD** constrains the operator to lie on a matrix manifold that respects known physics:

```
minimize ||Y - AX||  subject to  A ∈ M
```

where `M` is a physics-informed matrix manifold (e.g., orthogonal, symmetric, circulant).

---

## Installation

```bash
# Install dependencies in your virtual environment
pip install -r requirements.txt
```

**Requirements:**
- Python 3.7+
- NumPy, SciPy, Matplotlib, Jupyter

---

## Quick Start

### Run the Main Analysis

```bash
# Open Jupyter notebook
jupyter notebook pidmd_cylinder_flow.ipynb
```

Or execute all cells programmatically:
```bash
jupyter nbconvert --to notebook --execute pidmd_cylinder_flow.ipynb
```

### Run Tests

```bash
cd tests
python test_orthogonal.py  # Test energy-preserving DMD
python test_circulant.py   # Test periodic DMD
```

---

## Using piDMD in Your Code

```python
import numpy as np
from pidmd import pidmd

# Prepare data: X at time t, Y at time t+1
X = data[:, :-1]
Y = data[:, 1:]

# Apply physics-informed DMD
A, eigenvalues = pidmd(X, Y, 'orthogonal', rank=20)

# Predict future states
next_state = A(current_state)
```

### Available Physics Constraints

| Method | Physics | Eigenvalue Constraint |
|--------|---------|----------------------|
| `'exact'` | None (standard DMD) | None |
| `'orthogonal'` | Energy-preserving | On unit circle |
| `'symmetric'` | Hermitian | Real only |
| `'skewsymmetric'` | Anti-Hermitian | Imaginary only |
| `'diagonal'` | Local interactions | None |
| `'circulant'` | 1D periodic | None |
| `'toeplitz'` | Shift-invariant | None |

---

## Cylinder Flow Analysis

### Dataset

**VORTALL.mat** - Vorticity field from flow around a cylinder
- **Spatial dimension:** 89,351 points (449×199 grid)
- **Temporal dimension:** 151 snapshots
- **Physics:** Viscous incompressible flow (von Kármán vortex street)

### Methods Compared

1. **POD** (Proper Orthogonal Decomposition)
   - Spatial decomposition only
   - Energy-ordered modes
   - NOT a temporal predictor

2. **Standard DMD**
   - Low-rank dynamics operator
   - No physics constraints

3. **Orthogonal piDMD**
   - Energy-preserving constraint
   - All eigenvalues on unit circle

4. **Symmetric piDMD**
   - Hermitian operator
   - Real eigenvalues only

5. **Skew-symmetric piDMD**
   - Anti-Hermitian operator
   - Imaginary eigenvalues only

---

## Key Results

### Performance Comparison

**Evaluation Method:**
- Start from initial state `X[:, 0]`
- Use learned operator `A` to predict forward: `X(t+1) = A·X(t)`
- Iterate for 1, 5, 10, 25, 50 time steps
- Compare predicted vs actual measured data
- Metric: Relative error `||predicted - actual|| / ||actual||`

**Winner: Standard DMD** 🏆

| Time Horizon | Best Method | Error |
|--------------|-------------|-------|
| 1-step ahead | Standard DMD | 0.001128 |
| 5-step ahead | Standard DMD | 0.001466 |
| 10-step ahead | Standard DMD | 0.001456 |
| 25-step ahead | Standard DMD | 0.001452 |
| 50-step ahead | Standard DMD | 0.001469 |

**Performance Ranking:**
1. 🥇 **Standard DMD** - ~0.0014 error (best)
2. 🥈 **Orthogonal piDMD** - ~0.008-0.013 error (5-10× worse)
3. 🥉 **Symmetric piDMD** - ~0.4-0.7 error (very poor)
4. **Skew-symmetric piDMD** - ~1.0 error (complete failure)

### Why Standard DMD Wins

The cylinder wake flow has:
- ✅ **Viscous dissipation** → eigenvalues should be *inside* unit circle (damped)
- ✅ **Complex oscillations** → eigenvalues need both real and imaginary parts
- ❌ **Not energy-preserving** → orthogonal constraint is physically incorrect

**Orthogonal piDMD** forces all eigenvalues exactly on the unit circle (no decay), which **violates the physics** of this viscous flow! The energy-preserving assumption is wrong for dissipative systems.

### When Would Physics-Informed DMD Win?

Physics constraints help when they match the actual system:
- **Orthogonal piDMD:** Inviscid flows, Hamiltonian systems, conservative mechanics
- **Symmetric piDMD:** Self-adjoint operators, certain diffusion processes
- **Skew-symmetric piDMD:** Pure oscillatory systems, frictionless dynamics
- **Circulant piDMD:** Periodic boundary conditions

For this **viscous flow**, the physics constraints are too restrictive, so unconstrained DMD performs better.

---

## Project Structure

```
pidmd/
├── pidmd/                              # Core package
│   ├── core.py                         # Main piDMD (14+ methods)
│   ├── utils.py                        # TLS, RQ decomposition
│   └── plotting.py                     # Visualization tools
├── data/                               # Flow data
│   └── VORTALL.mat                     # Cylinder vorticity (89K × 151)
├── tests/                              # Unit tests
│   ├── test_orthogonal.py
│   └── test_circulant.py
├── results/                            # Generated visualizations
│   ├── comparison_mode*_vertical.png   # A4-format comparisons
│   ├── *_6modes.png                    # Method deep dives
│   ├── temporal_error_comparison.png   # Performance plot
│   └── ...
├── pidmd_cylinder_flow.ipynb          # Main analysis notebook
├── pidmd_cylinder_flow_executed.ipynb # With results
├── requirements.txt                    # Dependencies
└── README.md                          # This file
```

---

## Generated Visualizations

All plots saved in `results/` folder:

### For Research Papers (A4-friendly, 5×1 vertical layout):
- `comparison_mode1_vertical.png` - Mode 1: POD, DMD, and 3 piDMD variants
- `comparison_mode3_vertical.png` - Mode 3 comparison
- `comparison_mode5_vertical.png` - Mode 5 comparison

### Method Deep Dives (6 modes each, 3×2 grid):
- `pod_6modes.png` - POD modes 1-6 (energy-ordered)
- `standard_dmd_6modes.png` - Standard DMD modes 1-6
- `orthogonal_pidmd_6modes.png` - Orthogonal piDMD modes 1-6
- `symmetric_pidmd_6modes.png` - Symmetric piDMD modes 1-6
- `skewsymmetric_pidmd_6modes.png` - Skew-symmetric piDMD modes 1-6

### Analysis Plots:
- `temporal_error_comparison.png` - Performance over time horizons
- `pidmd_cylinder_eigenvalues.png` - Eigenvalue spectra (2×2 grid)
- `pidmd_cylinder_comparison.png` - Combined eigenvalue plot
- `pod_energy_spectrum.png` - POD singular values

---

## Important Concepts

### POD vs DMD

**POD (Proper Orthogonal Decomposition):**
- 📸 **Spatial decomposition** - finds dominant spatial patterns
- ❌ **Not a temporal predictor** - cannot predict future states on its own
- ✅ **Energy-ordered** - modes ranked by variance captured
- **Use:** Understanding spatial structures, data compression

**DMD (Dynamic Mode Decomposition):**
- ⏱️ **Temporal dynamics model** - learns operator `A: X(t) → X(t+1)`
- ✅ **Can predict forward in time** - iterate `A` to forecast
- ✅ **Dynamics-ordered** - modes ranked by temporal importance
- **Use:** Prediction, forecasting, stability analysis, control

**Key Difference:** POD tells you *what* spatial patterns exist, DMD tells you *how* they evolve in time.

### Eigenvalue Interpretation

**Standard DMD:**
- Eigenvalues can be anywhere in complex plane
- Magnitude < 1: Decaying mode (dissipation)
- Magnitude = 1: Neutral oscillation
- Magnitude > 1: Growing mode (instability)

**Orthogonal piDMD:**
- All eigenvalues exactly on unit circle (|λ| = 1)
- Represents energy-preserving dynamics
- Appropriate for conservative systems only

**Symmetric piDMD:**
- All eigenvalues real (λ ∈ ℝ)
- No oscillations, pure growth/decay
- Rarely appropriate for fluid flows

**Skew-symmetric piDMD:**
- All eigenvalues imaginary (λ ∈ iℝ)
- Pure oscillation, no growth/decay
- Too restrictive for most real flows

---

## Implementation Notes

### Conversion from MATLAB

This Python implementation is a direct translation of the original MATLAB code with the following adaptations:

**Matrix Operations:**
- `A'` (MATLAB) → `A.T` or `A.conj().T` (Python/NumPy)
- `A*B` → `A @ B`
- `svd(X,0)` → `np.linalg.svd(X, full_matrices=False)`

**Function Handles:**
```matlab
% MATLAB
A = @(v) Ux*(Aproj*(Ux'*v));
```
```python
# Python
A = lambda v: Ux @ (Aproj @ (Ux.T @ v))
```

**Why Return Functions?**
For large systems (89K+ states), storing the full matrix would require ~60GB of memory. Function handles allow us to apply the operator without materializing the matrix.

### Validated Implementation

All methods tested against synthetic data where ground truth is known:
- ✓ Orthogonal DMD: Error < 1e-10 on orthogonal systems
- ✓ Circulant DMD: Correctly recovers circulant matrices
- ✓ Eigenvalue constraints: Verified for all methods

---

## Usage Examples

### Basic Usage

```python
from pidmd import pidmd
import numpy as np

# Your data
X = flow_data[:, :-1]  # States at time t
Y = flow_data[:, 1:]   # States at time t+1

# Standard DMD
A, evals = pidmd(X, Y, 'exact', rank=20)

# Orthogonal piDMD (energy-preserving)
A_orth, evals_orth = pidmd(X, Y, 'orthogonal', rank=20)

# Predict 10 steps forward
x = X[:, 0]
for _ in range(10):
    x = A(x)
```

### Visualization

```python
from pidmd.plotting import plot_eigenvalues

# Compare eigenvalue spectra
evals_dict = {
    'Standard DMD': evals,
    'Orthogonal piDMD': evals_orth
}
plot_eigenvalues(evals_dict)
```

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{baddoo2021physics,
  title={Physics-informed dynamic mode decomposition (piDMD)},
  author={Baddoo, Peter J and Herrmann, Benjamin and McKeon, Beverley J and Kutz, J Nathan and Brunton, Steven L},
  journal={arXiv preprint arXiv:2112.04307},
  year={2021}
}
```

---

## References

1. **Original MATLAB Implementation:**  
   https://github.com/baddoo/piDMD

2. **Paper:**  
   Baddoo et al., "Physics-informed dynamic mode decomposition (piDMD)", arXiv:2112.04307, 2021

3. **Classical DMD:**  
   Schmid, "Dynamic mode decomposition of numerical and experimental data", J. Fluid Mech., 2010

---

## License

MIT License (matching original MATLAB implementation)

Copyright (c) 2022 Peter Baddoo (original MATLAB)  
Python conversion: 2025

---

## Key Takeaways

1. **Physics constraints must match actual physics** - Orthogonal piDMD assumes energy conservation, which fails for viscous flows

2. **Standard DMD is often better for real-world systems** - Most physical systems have some dissipation/growth

3. **POD ≠ DMD** - POD gives spatial patterns, DMD gives temporal dynamics

4. **Visual inspection is crucial** - Mode shapes reveal what the decomposition captures

5. **Match method to physics:**
   - Dissipative flows → Standard DMD
   - Conservative mechanics → Orthogonal piDMD
   - Periodic systems → Circulant piDMD
   - Local interactions → Diagonal piDMD

---

## Contact & Contributions

For issues with the original algorithm, see the [MATLAB repository](https://github.com/baddoo/piDMD).

For Python implementation issues, please check the code in `pidmd/core.py` and compare with the original MATLAB `piDMD.m`.
