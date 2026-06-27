# Environment Setup Report

## Upstream Dependencies
| Upstream Tool | Installed | Version | Status |
|---|---|---|---|
| none | N/A | N/A | not required; experiments use formula-generated data |

## Platform
- OS: Windows 10.0.26200
- Processor: Intel64 Family 6 Model 186 Stepping 2, GenuineIntel
- Python version: 3.9.7
- Python executable: `E:\miniconda3\envs\kan\python.exe`
- pip version: 26.0.1
- stdout encoding: UTF-8
- CUDA available: no
- PyTorch build: `2.2.2+cpu`
- GPU: none visible to PyTorch
- numpy ABI pin applied: effectively yes; environment has `numpy==1.24.4`
- numpy ABI probe result: compatible

## Environment
- Type: conda
- Name: `kan`
- Path: `E:\miniconda3\envs\kan`
- Activation command: `conda activate kan`
- Non-interactive command used by reproduction: `conda run -n kan python <script>`

## Mirror Status
- Default PyPI: not changed during reproduction
- Pip mirror used: none
- Default conda channels: not changed during reproduction
- Conda mirror used: none
- `environment.yml` channels rewritten: no

## Installed Packages
| Package | Version | Source |
|---|---|---|
| python | 3.9.7 | conda env |
| pip | 26.0.1 | conda env |
| numpy | 1.24.4 | pip |
| matplotlib | 3.6.2 | pip |
| scikit-learn | 1.1.3 | pip |
| sympy | 1.11.1 | pip |
| torch | 2.2.2+cpu | pip |
| tqdm | 4.66.2 | pip |
| pandas | 2.0.1 | pip |
| scipy | 1.13.1 | pip |
| seaborn | 0.13.2 | pip |
| pyyaml | 6.0.3 | pip |
| pykan | local checkout | `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\pykan` |

Full package exports:
- `paper_reproduction_output/liu2024/env_setup/pip_list.txt`
- `paper_reproduction_output/liu2024/env_setup/conda_list.txt`
- `paper_reproduction_output/liu2024/env_setup/conda_env.yml`

## Import Verification
- Verification script: `paper_reproduction_output/liu2024/env_setup/verify_imports.py`
- Total packages checked: 11
- Passed: 11
- Failed: 0

Passed imports: `torch`, `numpy`, `matplotlib`, `sklearn`, `sympy`, `pandas`, `tqdm`, `yaml`, `seaborn`, `scipy`, `kan`.

## API Surface (verified signatures)
| Function | Signature | Notes |
|---|---|---|
| `KAN` | `(width=None, grid=3, k=3, ..., ckpt_path='./model', device='cpu')` | Main KAN model class |
| `create_dataset` | `(f, n_var=2, ranges=[-1, 1], train_num=1000, test_num=1000, device='cpu', seed=0, ...)` | Generates synthetic train/test tensors |
| `MLP` | `(width, act='silu', save_act=True, seed=0, device='cpu')` | Baseline MLP class |
| `KAN.fit` | `(dataset, opt='LBFGS', steps=100, log=1, lamb=0.0, ..., update_grid=True, ...)` | Use this instead of older `model.train(dataset, ...)` docs |
| `KAN.refine` | `(new_grid)` | Grid extension |
| `KAN.prune` | `(node_th=0.01, edge_th=0.03)` | Prune nodes and edges |
| `KAN.auto_symbolic` | `(a_range=(-10, 10), b_range=(-10, 10), lib=None, verbose=1, ...)` | Symbolic suggestion/fix |
| `KAN.symbolic_formula` | `(var=None, normalizer=None, output_normalizer=None)` | SymPy export |
| `KAN.speed` | `(compile=False)` | Disables symbolic branch for faster numeric training |
| `MLP.fit` | `(dataset, opt='LBFGS', steps=100, log=1, lamb=0.0, ..., device='cpu')` | Baseline training |

## Failed Packages
None.

## Setup Status
SUCCESS

## Notes for Next Steps
- Use CPU-only experiments; no CUDA is available.
- Keep full-paper PDE and large Pareto sweeps out of the interactive run because the paper and README both flag them as expensive.
- Use `ckpt_path` under `paper_reproduction_output/liu2024/run_outputs/outputs/checkpoints/` so pykan checkpoints do not pollute the project root.
