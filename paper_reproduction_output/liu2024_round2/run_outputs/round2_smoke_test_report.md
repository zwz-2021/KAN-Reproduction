# Round 2 Smoke Test Report

## Entry Point
- File: `run_outputs/round2_smoke_test.py`
- Source: self-written minimal API test based on local `pykan`
- Command: `conda run -n kan python reproduction\paper_reproduction_output\liu2024_round2\run_outputs\round2_smoke_test.py`

## Result
- Status: PASSED
- Runtime: 1.06 seconds inside Python
- Exit code: 0
- Environment: CPU-only

## Checks Performed
- Imported local `kan`, `KAN`, `create_dataset`, `MLP`, and `get_feynman_dataset`.
- Created a tiny synthetic toy regression dataset.
- Trained one KAN and one MLP for 2 LBFGS steps.
- Called pykan's Feynman dataset helper on `I.16.6`.
- Verified second derivatives through a KAN forward pass for the Poisson/PINN path.

## Metrics
| Metric | Value |
|---|---:|
| KAN params | 36 |
| MLP params | 33 |
| KAN test RMSE after 2 steps | 1.008560 |
| MLP test RMSE after 2 steps | 0.919669 |
| One-unit benchmark | 0.97 s |

## Output Files
- `run_outputs/outputs/round2_smoke_metrics.json`
- `run_outputs/round2_smoke_test_output.txt`

## Notes
PowerShell printed a `conda.exe :` NativeCommandError wrapper because tqdm emitted progress output on stderr, but the command returned exit code 0 and all smoke checks completed.

## Assessment
The environment is ready for the Round 2 full run.
