# FA-5 Standalone Reproducibility Archive (`v2`)

> **Verified v2.0.0 Archive:** Zenodo DOI [`10.5281/zenodo.25173322`](https://doi.org/10.5281/zenodo.25173322) (Concept DOI [`10.5281/zenodo.25138469`](https://doi.org/10.5281/zenodo.25138469), updated 2026-12-13).


This archive accompanies the manuscript *"Weighted Shifted-Schur Preconditioning and Field-of-Values Obstructions for Indefinite Vibroacoustic Fluid--Structure Interaction"* (SIAM Journal on Numerical Analysis).

## Contents

- `lean/FaMathlib/FA5/*.lean` and `lean/FaMathlib/Lib/OperatorBounds.lean`: Read-only copies of the Lean 4 + Mathlib formalization (5 FA-5 modules, 44 theorems/lemmas, zero `sorry`, standard classical axioms only).
- `witnesses/FA5/verify_wave_{1,2,3}.py` and `wave_{1,2,3}_results.json`: Symbolic and numerical witnesses for the two-mode obstruction, shifted-Schur lower bound, and genuinely indefinite 3D Riesz FSI mesh-refinement sweep (`omega = 9.5`).
- `benchmarks/bench_fa5_3d_vibroacoustics.py`, `benchmarks/bench_common.py`, and `benchmarks/results/fa5_3d_vibroacoustic_results.json`: Full 3D D-THB two-chamber FSI (Part A), sparse 3D Q1 FEM scaling ladder up to 21,870 DOFs (Part B), low-damping wavenumber and overshift sweeps (Part C), and targeted ablations (Parts D1 and D2).
- `external_dthb_sim/sim/`: Read-only D-THB spline assembly modules enabling standalone execution of Part A without external checkouts.
- `audit_arma/verify_manuscript_sympy.py`: Symbolic SymPy verification of every algebraic identity and threshold in the manuscript.
- `build_paper_assets.py` and `facts/`: Deterministic LaTeX table/macro/figure generator and `sci-ledger` provenance manifests.

## Standalone Execution

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" python3 audit_arma/verify_manuscript_sympy.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" python3 witnesses/FA5/verify_wave_1.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" python3 witnesses/FA5/verify_wave_2.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" python3 witnesses/FA5/verify_wave_3.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" python3 benchmarks/bench_fa5_3d_vibroacoustics.py --dry-run
```
