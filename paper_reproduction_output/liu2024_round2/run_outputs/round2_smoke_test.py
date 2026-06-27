import json
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import torch


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SCRIPT = Path(__file__).resolve()
BASE = SCRIPT.parents[1]
ROOT = SCRIPT.parents[4]
PYKAN = ROOT / "pykan"
if str(PYKAN) not in sys.path:
    sys.path.insert(0, str(PYKAN))

from kan import KAN, create_dataset  # noqa: E402
from kan.MLP import MLP  # noqa: E402
from kan.feynman import get_feynman_dataset  # noqa: E402


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def rmse(model, x, y):
    with torch.no_grad():
        pred = model(x)
        return float(torch.sqrt(torch.mean((pred - y) ** 2)).cpu())


def main():
    start = time.time()
    device = "cpu"
    out_dir = BASE / "run_outputs" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / "checkpoints" / "smoke"
    ckpt.mkdir(parents=True, exist_ok=True)

    f = lambda x: torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]] ** 2)
    dataset = create_dataset(
        f,
        n_var=2,
        ranges=[-1, 1],
        train_num=32,
        test_num=32,
        device=device,
        seed=0,
    )

    kan = KAN(width=[2, 1, 1], grid=3, k=3, seed=0, device=device, auto_save=False, ckpt_path=str(ckpt / "kan"))
    mlp = MLP(width=[2, 8, 1], seed=0, device=device)

    one_unit_start = time.time()
    with open(os.devnull, "w") as devnull, redirect_stdout(devnull):
        kan_curve = kan.fit(dataset, opt="LBFGS", steps=2, log=1, update_grid=False)
        mlp_curve = mlp.fit(dataset, opt="LBFGS", steps=2, log=1)
    one_unit_time = time.time() - one_unit_start

    _, expr, feynman_fn, ranges = get_feynman_dataset("I.16.6")
    sample = torch.tensor([[0.1, 0.2, 1.0]], dtype=torch.float32)
    feynman_value = float(feynman_fn(sample)[0, 0])

    xy = torch.rand(16, 2, requires_grad=True)
    u = kan(xy)
    grad = torch.autograd.grad(u, xy, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(grad[:, [0]], xy, grad_outputs=torch.ones_like(grad[:, [0]]), create_graph=True)[0][:, [0]]
    u_yy = torch.autograd.grad(grad[:, [1]], xy, grad_outputs=torch.ones_like(grad[:, [1]]), create_graph=True)[0][:, [1]]
    pde_probe = float(torch.mean(u_xx + u_yy).detach().cpu())

    metrics = {
        "status": "passed",
        "runtime_seconds": time.time() - start,
        "one_unit_time_seconds": one_unit_time,
        "kan_params": count_params(kan),
        "mlp_params": count_params(mlp),
        "kan_train_rmse": rmse(kan, dataset["train_input"], dataset["train_label"]),
        "kan_test_rmse": rmse(kan, dataset["test_input"], dataset["test_label"]),
        "mlp_train_rmse": rmse(mlp, dataset["train_input"], dataset["train_label"]),
        "mlp_test_rmse": rmse(mlp, dataset["test_input"], dataset["test_label"]),
        "kan_curve_keys": list(kan_curve.keys()),
        "mlp_curve_keys": list(mlp_curve.keys()),
        "feynman_expr": str(expr),
        "feynman_ranges": str(ranges),
        "feynman_probe_value": feynman_value,
        "pde_second_derivative_probe": pde_probe,
    }
    (out_dir / "round2_smoke_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
