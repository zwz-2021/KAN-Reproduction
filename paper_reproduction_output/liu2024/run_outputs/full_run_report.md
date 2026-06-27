# Full Run Report

## Reproduction Mode
- Mode: tool (API-based reproduction)
- Package: local `pykan` checkout
- Reproduction script: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\paper_reproduction_output\liu2024\run_outputs\reproduction_script.py`

## Environment
- Activation command used: `conda run -n kan python paper_reproduction_output\liu2024\run_outputs\reproduction_script.py`
- Working directory: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN`
- Python version: `3.9.7`
- GPU used: none; CPU-only PyTorch

## Data Download
| Dataset | Download Time | Size on Disk | Status |
|---|---:|---:|---|
| Formula-generated toy datasets | 0 s | N/A | generated locally |

## Experiment Runs

### Experiment: toy_kan_vs_mlp
- Paper reference: Figure 3.1 / Section 3.1
- Status: completed
- Wall time: 13.9 s
- csv: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\paper_reproduction_output\liu2024\run_outputs\outputs\toy_results.csv`
- figure: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\paper_reproduction_output\liu2024\run_outputs\outputs\figures\toy_pareto_frontier.png`
- Key parsed outputs:

| Function | Best model | Config | Params | Test RMSE |
|---|---|---|---:|---:|
| exp_sin_y2 | KAN | KAN width=[2, 5, 1] grid=5 | 210 | 0.01055 |
| xy | MLP | MLP width=[2, 64, 64, 1] | 4417 | 0.0004764 |

### Experiment: grid_extension
- Paper reference: Figure 2.3 / Section 2.4
- Status: completed
- Wall time: 11.6 s
- csv: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\paper_reproduction_output\liu2024\run_outputs\outputs\grid_extension_results.csv`
- figure: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\paper_reproduction_output\liu2024\run_outputs\outputs\figures\grid_extension_loss_curve.png`
- figure: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\paper_reproduction_output\liu2024\run_outputs\outputs\figures\grid_extension_summary.png`
- Best grid in scaled run: `G=20`, params `87`, test RMSE `0.524`

### Experiment: interpretability
- Paper reference: Section 2.5 / Figure 2.4
- Status: completed
- Wall time: 11.4 s
- csv: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\paper_reproduction_output\liu2024\run_outputs\outputs\interpretability_results.csv`
- figure: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\paper_reproduction_output\liu2024\run_outputs\outputs\figures\interpretability_trained_kan.png`
- figure: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\paper_reproduction_output\liu2024\run_outputs\outputs\figures\interpretability_pruned_kan.png`
- Symbolic status: completed
- Symbolic formula: `1.00000188203735*exp(0.999999052570822*(-x_2 - 2.08902965733711e-8)**2 + 0.999999382169356*sin(3.14159202575684*x_1 + 1.5625960259058e-7)) + 1.21953681214819e-6*cos(2.53006529808044*x_1 + 7.78780078887939) - 2.27071720449584e-6`

### Experiment: continual_learning
- Paper reference: Figure 3.4 / Section 3.5
- Status: completed
- Wall time: 5.8 s
- csv: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\paper_reproduction_output\liu2024\run_outputs\outputs\continual_learning_results.csv`
- figure: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\paper_reproduction_output\liu2024\run_outputs\outputs\figures\continual_learning_predictions.png`
- Final phase global RMSE:

| Model | Params | Global RMSE |
|---|---:|---:|
| KAN | 290 | 0.1148 |
| MLP | 4353 | 9.065 |

## Summary
- Total experiments attempted: 4
- Completed successfully: 4
- Failed: 0
- Total wall time: 42.7 s
- Overall assessment: The scaled reproduction executed the core local pykan workflows recommended for a course-style reproduction. It does not attempt the full paper Pareto sweeps or expensive PDE run.
