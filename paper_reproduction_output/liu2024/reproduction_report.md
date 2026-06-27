# Reproduction Report

## Paper Identity
- Title: KAN: Kolmogorov-Arnold Networks
- Authors: Ziming Liu, Yixuan Wang, Sachin Vaidya, Fabian Ruehle, James Halverson, Marin Soljacic, Thomas Y. Hou, Max Tegmark
- Venue/Year: ICLR 2025, arXiv v5 dated 2025-02-09
- Reproduction date: 2026-06-27
- Scope: scaled local reproduction based on `KAN复现建议.md`

## Overall Verdict

**Status: Reproduced, scaled scope.**

The local `pykan` code, configured `kan` conda environment, smoke test, and four scaled reproduction experiments all completed successfully. The reproduction supports the paper's core course-reproduction claims: KANs can be parameter-efficient on structured toy fitting, grid extension improves training fit and shows a test-loss optimum, pruning/symbolification recovers the target formula, and KAN's local spline structure helps in the 5-peak continual-learning toy. This is not a full numerical reproduction of all paper figures: full Pareto sweeps, PDE runs, special-function tables, and Feynman-table sweeps were intentionally excluded because the provided reproduction advice marks them as expensive or optional.

## Key Metrics Comparison

| # | Metric / Claim | Dataset | Paper | Reproduced | Diff | Verdict |
|---:|---|---|---|---|---|---|
| 1 | KAN parameter efficiency on structured toy function | `exp(sin(pi*x)+y^2)` | KANs have better Pareto frontiers than MLPs on Figure 3.1 toy tasks | Best scaled KAN: 210 params, RMSE 0.0106; best MLP: 4417 params, RMSE 0.0300 | KAN 2.8x lower RMSE with ~21x fewer params | Match |
| 2 | KAN vs MLP on multiplication toy | `x*y` | Figure 3.1 reports favorable KAN scaling | Best scaled KAN: 210 params, RMSE 0.000905; best MLP: 4417 params, RMSE 0.000476 | MLP absolute RMSE ~1.9x lower, but uses ~21x parameters | Deviation / partial support |
| 3 | Grid extension improves KAN fit and has test optimum | `exp(sin(pi*x)+y^2)` | Loss drops after grid refinement; test loss first improves then can worsen | Train RMSE fell 0.696 -> 0.259 as G 3 -> 50; test RMSE best at G=20 (0.524), slightly worse at G=50 (0.529) | Qualitative pattern reproduced, numerical loss far above full paper due 20-step scaled run | Match, qualitative |
| 4 | Pruning and symbolic recovery | `exp(sin(pi*x)+y^2)` | Prune sparse `[2,5,1]` KAN and recover formula close to `exp(y^2+sin(pi*x))` | Params 210 -> 84; pruned RMSE 0.00569; symbolic formula recovered `exp(y^2 + sin(pi*x))` up to tiny affine/noise terms | Formula structure recovered | Match |
| 5 | Continual learning toy | 5 sequential Gaussian peaks | KAN avoids severe catastrophic forgetting; MLP forgets | Final global RMSE: KAN 0.1148 with 290 params vs MLP 9.065 with 4353 params | KAN much lower error | Match |
| 6 | PDE numeric claim | Poisson PDE | 2-layer width-10 KAN `1e-7` MSE vs 4-layer width-100 MLP `1e-5` | Not run | N/A | Not comparable |
| 7 | Special function table | 15 scipy special functions | Table 1 RMSE values | Not run | N/A | Not comparable |
| 8 | Feynman table | Feynman_no_units equations | Table 2 RMSE values | Not run | N/A | Not comparable |

**Summary:** 4 of 5 comparable scaled core claims match, 1 partially deviates, and 3 full-paper numerical result groups are not comparable because they were outside the selected scope.

## Deviation Analysis

### Multiplication Toy: KAN 0.000905 vs MLP 0.000476
- Direction: the best MLP achieved lower absolute RMSE in the short scaled run.
- First divergence point: model selection/training budget. The scaled run used only 20 LBFGS steps per model and a small sweep. The paper's Figure 3.1 is a Pareto frontier from broader depth/width/grid sweeps and grid schedules.
- Interpretation: this does not refute the paper's full claim; it shows that a short local run can let a large MLP win absolute RMSE on a very simple function. KAN remains parameter-efficient here: 210 parameters reached RMSE 0.000905, while the best MLP used 4417 parameters.

### Grid Extension: High Absolute Test RMSE
- The qualitative pattern is reproduced, but absolute RMSE is much higher than the paper's Figure 2.3.
- Most likely cause: this run used 20 steps per grid, not 200 steps per grid, and stopped at `G=50`, not `G=1000`.
- The result should be used as evidence that the mechanism works locally, not as a numerical match to the paper.

## Experiments That Failed

Final full run: none.

Resolved first-run script issues:

| Issue | Root Cause | Fix |
|---|---|---|
| `MLP.fit()` rejected `update_grid` | `MLP.fit` signature differs from `KAN.fit` | `fit_model` now checks the signature before passing `update_grid` |
| `KAN.refine()` raised `IndexError` | `model.speed()` disabled activation caching needed by `refine` | grid-extension block now calls `get_act()` before refinement |
| `prune()` raised missing `history.txt` | pykan logging expects a checkpoint history file even when auto-save is mostly disabled | script now creates `history.txt` before pruning |

## Reproducibility Assessment

### What Worked
- Local `pykan` import works in the provided `kan` conda environment.
- All required imports passed: torch, numpy, matplotlib, sklearn, sympy, pandas, tqdm, yaml, seaborn, scipy, kan.
- Smoke test passed on CPU.
- Tool-mode reproduction script completed all 4 scaled experiments.
- Symbolic recovery produced the intended formula structure for `exp(sin(pi*x)+y^2)`.
- Generated CSV, JSON, figures, logs, environment exports, and reports are all saved under `paper_reproduction_output/liu2024/`.

### What Did Not Work Or Was Not Attempted
- Full paper Pareto sweeps were not run.
- PDE reproduction was not run because the paper and README both identify PDE training as expensive.
- Special-function and Feynman full tables were not run.
- The first full-run attempt exposed API-version quirks and required script fixes.

## Recommendations
- Use `model.fit(...)` with the current pykan checkout. Older docs may show `model.train(dataset, ...)`, which conflicts with PyTorch's `Module.train` convention in newer code.
- For `KAN.refine(...)`, ensure activations have been cached with `model.get_act(...)`; calling `model.speed()` before refinement can remove the cache.
- For pruning workflows, keep a valid `ckpt_path/history.txt` or let pykan auto-create checkpoints.
- Treat the scaled run as a report-ready core reproduction. For exact paper figures, increase training to the paper schedule: 200 LBFGS steps per grid and larger sweeps over widths/depths/seeds.
- Save CPU/GPU details with results; this local run used CPU-only PyTorch, so runtime and convergence should not be compared directly with another machine.

## Files Produced
- Methodology extraction: `paper_reproduction_output/liu2024/paper_reading/extracted_methodology.md`
- Resource map: `paper_reproduction_output/liu2024/paper_reading/resource_map.md`
- Environment report: `paper_reproduction_output/liu2024/env_setup/setup_report.md`
- Smoke test report: `paper_reproduction_output/liu2024/run_outputs/smoke_test_report.md`
- Full run report: `paper_reproduction_output/liu2024/run_outputs/full_run_report.md`
- Raw outputs: `paper_reproduction_output/liu2024/run_outputs/outputs/`
- Main script: `paper_reproduction_output/liu2024/run_outputs/reproduction_script.py`

## Reproduction Checklist
- [x] Code repository found and matched to paper
- [x] Environment verified and all imports checked
- [x] Smoke test passed
- [x] Required scaled datasets generated locally
- [x] Scaled full experiments completed
- [x] Results compared against paper claims
- [x] Discrepancies analyzed
