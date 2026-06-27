# Smoke Test Report

## Entry Point
- File: `paper_reproduction_output/liu2024/run_outputs/smoke_test.py`
- Source: self-written from README/docs quickstart (`KAN`, `create_dataset`, `model.fit`)
- Command: `conda run -n kan python paper_reproduction_output\liu2024\run_outputs\smoke_test.py`

## Result
- Status: PASSED
- Runtime: 0.65 seconds for the measured training section
- Exit code: 0

## Output
```text
{
  "status": "passed",
  "device": "cpu",
  "params": 36,
  "forward_shape": [5, 1],
  "steps": 5,
  "runtime_seconds": 0.6481827,
  "initial_train_rmse": 0.585608720779419,
  "final_train_rmse": 0.5095692276954651,
  "initial_test_rmse": 0.7402819991111755,
  "final_test_rmse": 0.7692031860351562,
  "unit_workload": "5 LBFGS steps on 64 train / 64 test samples with KAN [2,1,1], grid=3"
}
```

The short smoke run only verifies code execution. Test RMSE is not expected to improve reliably in 5 steps on 64 samples.

## Errors Encountered
| Error | Attempted Fix | Result |
|---|---|---|
| none | N/A | N/A |

## Self-Written Smoke Test
The smoke script is saved at `paper_reproduction_output/liu2024/run_outputs/smoke_test.py`. It:
1. imports local `pykan`;
2. creates synthetic data for `f(x,y)=exp(sin(pi*x)+y^2)`;
3. initializes a `[2,1,1]` KAN with `grid=3`, `k=3`;
4. runs one forward pass and 5 LBFGS steps;
5. writes `outputs/smoke_metrics.json`.

## Assessment
The environment is ready for the scaled full reproduction.

## Time Estimate
| Metric | Value |
|---|---|
| 1-unit workload | 5 LBFGS steps on 64 train / 64 test samples with KAN `[2,1,1]`, `grid=3` |
| 1-unit time | 0.65 s |
| Planned scaled full run | toy KAN/MLP comparisons, grid extension, interpretability/pruning/symbolic, lightweight continual learning |
| Estimated full run | roughly 5-10 minutes on CPU, depending on larger `[2,5,1]` KAN and plotting overhead |
| Decision | proceed |
