# KAN Round 2 Delta Reproduction Report

## 1. Scope
- Paper: KAN: Kolmogorov-Arnold Networks.
- Round 1 baseline: `reproduction/paper_reproduction_output/liu2024/`.
- Round 2 output: `reproduction/paper_reproduction_output/liu2024_round2/`.
- Goal: delta reproduction. Round 1 artifacts were preserved; Round 2 adds missing or more complete subset experiments.
- Data policy: all data were generated from paper/code formulas or local pykan helper formulas. No user private dataset was used.

Round 1 completed a scaled local reproduction for toy fitting, grid extension, interpretability/symbolic recovery, and continual learning. Its not-comparable gaps were special functions, Feynman equations, PDE, unsupervised toy, knot theory, and Anderson localization.

## 2. Environment
| Item | Value |
|---|---|
| OS | Windows, Python reported `Windows-10-10.0.26200-SP0` |
| Conda env | `kan` |
| Python | `3.9.7` |
| PyTorch | `2.2.2+cpu` |
| CUDA | `False` |
| numpy | `1.24.4` |
| pykan path | `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\pykan` |
| pykan commit | `f163fb347e25cbe22cb92fd092e6e3801125dfd3` |
| Reproduction mode | CPU-safe API reproduction |

Environment exports and API checks are in `env_setup/`.

## 3. Round 1 Gap Analysis
| Paper claim / experiment | Round 1 status | Round 2 action |
|---|---|---|
| Toy Figure 3.1 Pareto | 2 scaled toy functions only | Expanded to 5 toy functions, 3 KAN configs and 2 MLP configs per function |
| Grid extension | 20 steps per grid, up to G=50 | Extended to G=100, 40 steps/grid, full curves |
| Special functions | Not run | Ran 3 representative special functions |
| Feynman_no_units | Not run | Ran 3 verified local pykan Feynman helper equations |
| Poisson PDE | Not run | Ran simplified 2D Poisson PINN with KAN and MLP |
| Unsupervised toy | Not run | Ran simplified positive/corrupted-negative 6D relation discovery task |
| Knot theory | Not run | Documented not_run because required `knot_data.csv` is absent |
| Anderson localization | Not run | Documented not_run because no local official data/minimal script was detected |

Machine-readable gap files:
- `run_outputs/outputs/round1_gap_analysis.json`
- `run_outputs/outputs/round1_gap_analysis.md`

## 4. Round 2 Experiments
### 4.1 Extended Toy Function Fitting
Five toy functions were run: `exp_sin_y2`, `xy`, `bessel_j0`, `high_dim_additive_multiplicative`, and `four_dim_composition`. The first two match Round 1; the other three are clearly marked fallback structured toy functions.

| Function | Best KAN | Best MLP | Interpretation |
|---|---|---|---|
| `exp_sin_y2` | 84 params, RMSE 0.004678 | 4417 params, RMSE 0.042537 | KAN strongly better and smaller |
| `xy` | 84 params, RMSE 0.003362 | 4417 params, RMSE 0.000389 | MLP lower error but much larger |
| `bessel_j0` | 56 params, RMSE 0.024508 | 4353 params, RMSE 0.100580 | KAN better and smaller |
| `high_dim_additive_multiplicative` | 84 params, RMSE 0.821303 | 4673 params, RMSE 0.286589 | MLP better under this short CPU-safe budget |
| `four_dim_composition` | 140 params, RMSE 0.678419 | 4545 params, RMSE 0.034714 | MLP better under this short CPU-safe budget |

Conclusion: Round 2 expands the toy evidence beyond Round 1. KAN remains strongly parameter-efficient on low-dimensional structured formulas, but the small CPU-safe KAN sweep is not enough for the harder fallback high-dimensional/compositional toys.

### 4.2 Long Grid Extension
Function: `exp(sin(pi*x)+y^2)`. Schedule: `G=[3,5,10,20,50,100]`, 40 LBFGS steps per grid.

| Grid | Params | Train RMSE | Test RMSE |
|---:|---:|---:|---:|
| 3 | 36 | 0.730924 | 0.728007 |
| 5 | 42 | 0.691250 | 0.711224 |
| 10 | 57 | 0.639244 | 0.668067 |
| 20 | 87 | 0.396659 | 0.588039 |
| 50 | 177 | 0.344097 | 0.671943 |
| 100 | 327 | 0.206358 | 0.771430 |

Conclusion: train RMSE decreases as grid grows; test RMSE improves until G=20 and then worsens. This preserves Round 1's qualitative bias-variance pattern with a longer grid schedule.

### 4.3 Special Functions
Selected subset: Bessel `J0(20x)`, Legendre `P3(x)`, and real spherical harmonic `Y_1^0`.

| Function | Best KAN | Best MLP | Verdict |
|---|---|---|---|
| `bessel_j0` | 56 params, RMSE 0.024238 | 4353 params, RMSE 0.100580 | KAN better |
| `legendre_p3` | 56 params, RMSE 0.000505 | 4353 params, RMSE 0.000535 | comparable, KAN slightly better |
| `spherical_harmonic_real` | 42 params, RMSE 0.000221 | 4417 params, RMSE 0.001729 | KAN better |

Conclusion: the Round 1 special-functions gap is now covered by a successful subset reproduction. This is not the full 15-function paper table.

### 4.4 Feynman Subset
Formula source: local `pykan/kan/feynman.py` helper. To avoid a helper inconsistency observed in `I.16.6`, Round 2 used three internally consistent equations: `I.12.1`, `I.14.4`, and `I.13.4`.

| Equation | Best result | Pruned KAN |
|---|---|---|
| `I.12.1` | MLP, 1185 params, RMSE 0.000419 | 84 params, RMSE 0.004302 |
| `I.14.4` | unpruned KAN, 84 params, RMSE 0.001426 | 42 params, RMSE 0.006695 |
| `I.13.4` | unpruned KAN, 140 params, RMSE 0.003703 | 140 params, RMSE 0.008239 |

Conclusion: Feynman is now subset-comparable. Results match the paper's qualitative message that KAN and MLP can be comparable, and pruning often yields smaller but sometimes less accurate structures. This is not the full Table 3 reproduction.

### 4.5 Poisson PDE
Problem: 2D Poisson on `[0,1]^2`, true solution `u=sin(pi*x)sin(pi*y)`, boundary `u=0`.

| Model | Params | Final total loss | L2 MSE | H1 MSE |
|---|---:|---:|---:|---:|
| KAN `[2,3,1]`, G=5 | 126 | 61.8283 | 0.143016 | 3.086671 |
| MLP `[2,32,32,1]` | 1185 | 39.4730 | 1.582523 | 2.247578 |

Conclusion: simplified PDE training runs and produces interpretable curves/heatmaps. KAN has lower L2 MSE with far fewer parameters, while MLP has lower final residual/H1 under this very short Adam budget. This should be treated as a CPU-safe simplified reproduction, not the paper's `1e-7` PDE result.

### 4.6 Unsupervised Toy
Data relation: `x3=x1^2+x2^2`, `x5=sin(pi*x4)`, `x6` independent; negatives are generated by per-column permutation.

| Seed | Model | Params | Test accuracy | Test BCE |
|---:|---|---:|---:|---:|
| 0 | KAN | 294 | 0.783854 | 0.636895 |
| 0 | MLP | 1313 | 0.684896 | 0.585577 |
| 2024 | KAN | 294 | 0.777344 | 0.621710 |
| 2024 | MLP | 1313 | 0.675781 | 0.594747 |

Conclusion: both KAN runs are clearly above random 0.5 accuracy and above the MLP baseline in accuracy. Relation evidence is saved as KAN plots, prediction histograms, and permutation-importance graph.

### 4.7 Knot / Anderson
- Knot theory: not run. Local pykan examples require `knot_data.csv`, which is not bundled. See `run_outputs/outputs/knot_theory_not_run.md`.
- Anderson localization: not run. No official local data/minimal script was detected. See `run_outputs/outputs/anderson_localization_not_run.md`.

## 5. Combined Verdict
| Experiment | Paper content | Round 1 | Round 2 | Final status |
|---|---|---|---|---|
| Environment / smoke | pykan runs | reproduced | reproduced | reproduced |
| Toy fitting | KAN/MLP Pareto | scaled 2-function run | expanded 5-function CPU-safe sweep | reproduced, expanded subset |
| Grid extension | refinement improves fit with test optimum | qualitative scaled run | longer schedule, G=100 | reproduced, improved subset |
| Interpretability / symbolic | pruning/symbolification | reproduced in Round 1 | not repeated | reproduced from Round 1 |
| Continual learning | sequential Gaussian peaks | reproduced in Round 1 | not repeated | reproduced from Round 1 |
| Special functions | special-function table | not comparable | 3-function subset | subset reproduced |
| Feynman | Feynman_no_units table | not comparable | 3-equation subset with pruned KAN | subset reproduced |
| PDE | Poisson PDE | not comparable | simplified Poisson PINN | simplified reproduced |
| Unsupervised toy | relation discovery | not comparable | simplified 6D contrastive task | simplified reproduced |
| Knot theory | knot invariant/signature examples | not comparable | not_run documented | not run with reason |
| Anderson localization | physics application | not comparable | not_run documented | not run with reason |

Overall status: successful delta reproduction. The key Round 1 not-comparable categories were converted into runnable subset results, except Knot and Anderson, which are explicitly documented as not run due missing official data/scripts.

## 6. Files Produced
Key CSV/JSON outputs:
- `run_outputs/outputs/comparison_table_round2.csv`
- `run_outputs/outputs/reproduction_metrics_round2.json`
- `run_outputs/outputs/toy_extended_results.csv`
- `run_outputs/outputs/toy_extended_curves.json`
- `run_outputs/outputs/toy_extended_summary.json`
- `run_outputs/outputs/grid_extension_long_results.csv`
- `run_outputs/outputs/grid_extension_long_curves.json`
- `run_outputs/outputs/special_functions_results.csv`
- `run_outputs/outputs/special_functions_metadata.json`
- `run_outputs/outputs/feynman_subset_results.csv`
- `run_outputs/outputs/feynman_subset_metadata.json`
- `run_outputs/outputs/pde_poisson_results.csv`
- `run_outputs/outputs/pde_poisson_curves.json`
- `run_outputs/outputs/pde_poisson_metadata.json`
- `run_outputs/outputs/unsupervised_toy_results.csv`
- `run_outputs/outputs/unsupervised_toy_metadata.json`

Key figures:
- `run_outputs/outputs/figures/toy_extended_pareto.png`
- `run_outputs/outputs/figures/toy_extended_loss_curves.png`
- `run_outputs/outputs/figures/grid_extension_long_loss_curve.png`
- `run_outputs/outputs/figures/grid_extension_long_summary.png`
- `run_outputs/outputs/figures/special_functions_pareto.png`
- `run_outputs/outputs/figures/special_functions_fit_examples.png`
- `run_outputs/outputs/figures/feynman_subset_pareto.png`
- `run_outputs/outputs/figures/feynman_subset_fit_examples.png`
- `run_outputs/outputs/figures/pde_poisson_loss_curve.png`
- `run_outputs/outputs/figures/pde_poisson_solution.png`
- `run_outputs/outputs/figures/pde_poisson_error_heatmap.png`
- `run_outputs/outputs/figures/unsupervised_toy_relation_graph.png`
- `run_outputs/outputs/figures/unsupervised_toy_predictions.png`

Reports/scripts:
- `env_setup/setup_report.md`
- `run_outputs/round2_smoke_test.py`
- `run_outputs/round2_smoke_test_report.md`
- `run_outputs/round2_reproduction_script.py`
- `run_outputs/round2_full_run_report.md`
- `tasklog_round2.jsonl`

## 7. Reproducibility Checklist
- [x] environment saved
- [x] script saved
- [x] smoke test passed
- [x] all attempted experiments logged
- [x] failures recorded
- [x] result figures saved
- [x] comparison table saved
- [x] fallback/subset status explicitly labeled
- [x] Knot/Anderson not_run status documented without fabricating data
