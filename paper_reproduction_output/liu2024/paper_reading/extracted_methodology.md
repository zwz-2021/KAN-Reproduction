# Extracted Methodology

## Paper Identity
- Title: KAN: Kolmogorov-Arnold Networks
- Authors: Ziming Liu, Yixuan Wang, Sachin Vaidya, Fabian Ruehle, James Halverson, Marin Soljacic, Thomas Y. Hou, Max Tegmark
- Venue/Year: ICLR 2025, arXiv version v5 dated 2025-02-09
- arXiv ID: 2404.19756
- Local PDF: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\KAN.pdf`

## Method Summary
Kolmogorov-Arnold Networks (KANs) replace scalar linear weights in MLPs with learnable univariate functions on edges. Each edge function is parametrized as a B-spline plus a residual base function, while nodes mainly sum incoming activations. The paper argues that this gives KANs both external degrees of freedom for compositional structure and internal degrees of freedom for accurate 1D function fitting. The main empirical claims compare KANs and MLPs on small science-oriented regression, PDE, and symbolic-discovery tasks.

## Algorithm / Model Architecture
- A KAN layer is a matrix of trainable univariate functions `phi_{q,p}` with input dimension `n_in` and output dimension `n_out`.
- A KAN is built by stacking KAN layers, analogous to stacking affine-plus-activation layers in an MLP.
- Each trainable edge function uses B-spline basis functions with grid size `G` and spline order `k`, usually cubic splines with `k=3`.
- Model size is approximately `O(N^2 L (G + k))` for depth `L`, width `N`, and grid size `G`.
- Grid extension refines an already trained coarse spline grid to a finer grid by least-squares fitting the fine-grid spline to the coarse-grid function, then continuing training.
- Interpretability workflow:
  1. Train a larger KAN with sparsity regularization.
  2. Visualize edge functions with transparency proportional to activation magnitude.
  3. Prune unimportant hidden nodes using default threshold `theta=1e-2`.
  4. Optionally set or suggest symbolic functions on edges, fit affine parameters, and export a SymPy formula.

## Hyperparameters
| Parameter | Value | Paper Section |
|---|---:|---|
| Spline order | `k=3` cubic splines | 2.3, 3.1 |
| Toy/grid extension optimizer | LBFGS | 2.4, 3.1 |
| Grid extension cadence | increase grid every 200 LBFGS steps | 2.4, 3.1 |
| Grid sequence for toy scaling | `{3,5,10,20,50,100,200,500,1000}` | 3.1 |
| Grid sequence for special/Feynman | `{3,5,10,20,50,100,200}` | 3.2, 3.3 |
| Toy training length | 1800 LBFGS steps | 3.1 |
| Special/Feynman random seeds | 3 seeds per hyperparameter combination | 3.2, 3.3 |
| Sparsity regularization | `lambda=1e-2` or `1e-3` in special/Feynman experiments | 3.2, 3.3 |
| Default pruning threshold | `theta=1e-2` | 2.5.1 |
| PDE interior points | `n_i=10000` | 3.4 |
| PDE boundary points | `n_b=800` | 3.4 |
| PDE loss balance | `alpha=0.01` | 3.4 |

## Datasets Used
| Dataset | Role | Size | Source |
|---|---|---:|---|
| Toy functions | Train/test regression | typically 1000 train for grid example; paper uses generated samples | Synthetic formulas in paper |
| Special functions | Train/test regression | not fully specified in extracted text | Generated via `scipy.special` APIs |
| Feynman_no_units equations | Train/test regression | generated tuples per equation | AI Feynman / Feynman_no_units formulas |
| Poisson PDE | PINN interior/boundary residual | `n_i=10000`, `n_b=800` | Synthetic PDE with known solution |
| Continual learning toy | Sequential 1D regression | 5 Gaussian peaks | Synthetic formula |

## Dependencies Mentioned
- Python packages or tools mentioned directly or implied: `pykan`, `torch`, `numpy`, `scipy`, `sympy`, `matplotlib`, `pandas`, `tqdm`, `scikit-learn`.
- Repository requirements additionally list: `seaborn`, `pyyaml`, `setuptools`.
- External data: none required for the required toy, grid, interpretability, and continual-learning reproductions; data are formula-generated.

## Key Claimed Results
| Metric | Value | Dataset | Context | Comparison Baseline |
|---|---:|---|---|---|
| KAN scaling exponent theory | `alpha=k+1=4` with `k=3` | Toy regression | Section 2.3 / 3.1 | MLP slower scaling |
| Grid extension training grids | starts `G=3`, increases every 200 LBFGS steps to `G=1000` | `exp(sin(pi x)+y^2)` | Figure 2.3 | N/A |
| `[2,5,1]` KAN parameter estimate | `15G` parameters | Grid extension toy | Section 2.4 | N/A |
| Interpolation threshold estimate | `G=1000/15 ~= 67`, observed around `G~50` | Grid extension toy | Section 2.4 | N/A |
| `[2,1,1]` KAN grid scaling | mean RMSE roughly `G^-3`, median squared RMSE closer to `G^-4` | Grid extension toy | Section 2.4 | Theoretical `G^-4` |
| Toy KAN vs MLP claim | KANs nearly saturate `N^-4`; MLPs scale slowly and plateau | 5 toy functions | Figure 3.1 | MLP depths 2-5 |
| PDE MSE comparison | 2-layer width-10 KAN `10^-7` vs 4-layer width-100 MLP `10^-5` MSE | Poisson equation | Section 3.4 / Figure 3.3 | MLP |
| PDE parameter comparison | KAN `10^2` vs MLP `10^4` parameters | Poisson equation | Section 3.4 | MLP |
| Special function example | `lpmv(m=0)` best/minimal KAN RMSE `5.25e-5`, MLP `1.74e-2` | Table 1 | Special functions | MLP |
| Special function example | `sph_harm(m=0,n=1)` KAN RMSE `2.21e-7`, MLP `1.25e-6` | Table 1 | Special functions | MLP |
| Feynman example | `I.16.6` MLP `6.20e-4`, pruned KAN lowest `1.19e-3`, unpruned KAN `1.53e-3` | Table 2 | Feynman | MLP comparable/better |
| Continual learning qualitative result | KAN avoids catastrophic forgetting in 5-peak toy; MLP forgets severely | Figure 3.4 | Sequential Gaussian peaks | MLP |

## Reproducibility Notes from Paper
- Code release: `https://github.com/KindXiaoming/pykan`; installable with `pip install pykan`.
- The repository README says tutorials usually run on a single CPU in under 10 minutes, full paper experiments under one CPU day, and PDE training can take hours to days.
- The paper's full Pareto frontiers depend on large sweeps over KAN/MLP sizes, depths, grids, and random seeds; this reproduction uses a scaled-down subset chosen from `KAN复现建议.md`.

## Potential Pitfalls
- Full paper Pareto frontiers are expensive: thousands of small KAN/MLP runs are outside an interactive reproduction budget.
- PDE experiments may run for hours or days on CPU and are not part of the required local full run.
- Some exact paper settings are only visible from figures or appendix tables; training sample counts are not fully explicit for all special/Feynman tasks.
- PyKAN API has version drift: older docs sometimes call `model.train(dataset, ...)`, while the current source exposes `model.fit(...)`.
- KAN training may be slower than MLP, and the README recommends `model.speed()` when symbolic branches are not needed.
