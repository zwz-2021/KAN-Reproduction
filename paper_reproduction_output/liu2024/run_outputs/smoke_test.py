import json
import sys
import time
from pathlib import Path


if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


ROOT = Path(__file__).resolve().parents[3]
PYKAN = ROOT / "pykan"
if str(PYKAN) not in sys.path:
    sys.path.insert(0, str(PYKAN))


import torch
from kan import KAN, create_dataset


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    out_dir = Path(__file__).resolve().parent / "outputs"
    ckpt_dir = out_dir / "checkpoints" / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = "cpu"
    torch.manual_seed(0)

    f = lambda x: torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]] ** 2)
    dataset = create_dataset(
        f,
        n_var=2,
        train_num=64,
        test_num=64,
        device=device,
        seed=0,
    )

    model = KAN(
        width=[2, 1, 1],
        grid=3,
        k=3,
        seed=0,
        device=device,
        ckpt_path=str(ckpt_dir),
        auto_save=False,
    )
    model.speed()

    with torch.no_grad():
        pred = model(dataset["test_input"][:5])

    start = time.perf_counter()
    results = model.fit(
        dataset,
        opt="LBFGS",
        steps=5,
        log=10,
        update_grid=False,
    )
    elapsed = time.perf_counter() - start

    metrics = {
        "status": "passed",
        "device": device,
        "params": count_params(model),
        "forward_shape": list(pred.shape),
        "steps": 5,
        "runtime_seconds": elapsed,
        "initial_train_rmse": float(results["train_loss"][0]),
        "final_train_rmse": float(results["train_loss"][-1]),
        "initial_test_rmse": float(results["test_loss"][0]),
        "final_test_rmse": float(results["test_loss"][-1]),
        "unit_workload": "5 LBFGS steps on 64 train / 64 test samples with KAN [2,1,1], grid=3",
    }

    (out_dir / "smoke_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
