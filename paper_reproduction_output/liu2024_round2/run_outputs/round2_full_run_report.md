# Round 2 Full Run Report

## Reproduction Mode
- Mode: tool/API-based local reproduction
- Package: local `pykan` checkout
- Reproduction script: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\reproduction\paper_reproduction_output\liu2024_round2\run_outputs\round2_reproduction_script.py`

## Environment
- Working directory: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN`
- Activation command used: `conda run -n kan python ...`
- Python: `3.9.7`
- PyTorch: `2.2.2+cpu`
- CUDA available: `False`
- CPU-safe mode: `True`

## Data Download
| Dataset | Download time | Size on disk | Status |
|---|---:|---:|---|
| Formula-generated synthetic data | 0 s | N/A | generated locally |

## Experiment Runs
| Experiment | Status | Wall time (s) | Notes |
|---|---:|---:|---|
| special_functions | completed | 33.5 |  |
| feynman_subset | completed | 34.1 |  |
| pde_poisson | completed | 3.5 |  |
| unsupervised_toy | completed | 12.5 |  |
| toy_extended | completed | 45.3 |  |
| grid_extension_long | completed | 29.9 |  |

## Key Outputs Parsed
| Experiment | Round 2 result | Verdict |
|---|---|---|
| Extended toy fitting | model=MLP; config=mlp_64_64; params=4417; test_rmse=0.0003892716194968 | expanded subset |
| Long grid extension | params=87; test_rmse=0.5880388021469116; grid=20 | improved CPU-safe |
| Special functions | model=KAN; config=kan_1_grid5; params=42; test_rmse=0.0002206069621024; grid=5.0 | subset comparable |
| Feynman subset | model=MLP; variant=mlp; config=mlp_32_32; params=1185; test_rmse=0.0004189384635537 | subset comparable |
| Poisson PDE | model=KAN; config=kan_3_grid5; params=126; l2_mse=0.1430155336856842; h1_mse=3.0866706371307373; grid=5.0 | simplified reproduced |
| Unsupervised toy | model=KAN; config=kan_6_3_1_grid5; params=294; test_acc=0.7838541865348816; grid=5.0 | simplified reproduced |
| Knot theory | not run; see not_run document | not_run documented |
| Anderson localization | not run; see not_run document | not_run documented |

## Summary
- Total experiment blocks attempted: 6
- Completed: 6
- Failed: 0
- Total wall time across blocks: 158.9 seconds

Overall assessment: Round 2 produced CPU-safe subset results for the main Round 1 gaps and preserved all attempted outputs as CSV, JSON, PNG, logs, and not_run documents.
