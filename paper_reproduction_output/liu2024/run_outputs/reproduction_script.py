"""
Scaled reproduction script for:
KAN: Kolmogorov-Arnold Networks

This script follows the paper-reproduction tool-mode path. It uses the local
pykan package and formula-generated datasets to reproduce the core qualitative
claims recommended in KAN复现建议.md without running the full paper sweeps.
"""

import json
import math
import os
import inspect
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path


if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


ROOT = Path(__file__).resolve().parents[3]
PYKAN = ROOT / "pykan"
if str(PYKAN) not in sys.path:
    sys.path.insert(0, str(PYKAN))


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from kan import KAN, create_dataset
from kan.MLP import MLP


OUT_DIR = Path(__file__).resolve().parent / "outputs"
FIG_DIR = OUT_DIR / "figures"
CKPT_DIR = OUT_DIR / "checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cpu"
SEED = 0


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def rmse(model, x, y):
    with torch.no_grad():
        pred = model(x)
        return float(torch.sqrt(torch.mean((pred - y) ** 2)).detach().cpu())


def fit_model(model, dataset, steps, lamb=0.0, lamb_entropy=2.0, update_grid=False):
    kwargs = {
        "opt": "LBFGS",
        "steps": steps,
        "log": max(steps + 1, 10),
        "lamb": lamb,
        "lamb_entropy": lamb_entropy,
    }
    if "update_grid" in inspect.signature(model.fit).parameters:
        kwargs["update_grid"] = update_grid
    results = model.fit(dataset, **kwargs)
    return {
        "train_rmse_last": float(results["train_loss"][-1]),
        "test_rmse_last": float(results["test_loss"][-1]),
        "train_curve": [float(x) for x in results["train_loss"]],
        "test_curve": [float(x) for x in results["test_loss"]],
    }


def ensure_history_file(model):
    ckpt_path = Path(model.ckpt_path)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    history = ckpt_path / "history.txt"
    if not history.exists():
        history.write_text("", encoding="utf-8")
    return history


def save_json(name, data):
    path = OUT_DIR / name
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return str(path)


def experiment_wrapper(name, fn):
    print("\n" + "=" * 72)
    print(f"Experiment: {name}")
    print(f"Start: {datetime.now().isoformat(timespec='seconds')}")
    start = time.perf_counter()
    try:
        result = fn()
        elapsed = time.perf_counter() - start
        result["status"] = "completed"
        result["wall_time_seconds"] = elapsed
        print(f"Completed {name} in {elapsed:.1f}s")
        return result
    except Exception as exc:
        elapsed = time.perf_counter() - start
        trace = traceback.format_exc()
        print(f"FAILED {name} after {elapsed:.1f}s: {exc}")
        print(trace)
        return {
            "status": "failed",
            "wall_time_seconds": elapsed,
            "error": str(exc),
            "traceback": trace,
        }


def run_toy_comparison():
    set_seed()
    functions = [
        {
            "name": "exp_sin_y2",
            "n_var": 2,
            "formula": "exp(sin(pi*x)+y^2)",
            "fn": lambda x: torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]] ** 2),
            "kan_configs": [
                {"width": [2, 1, 1], "grid": 3, "steps": 20},
                {"width": [2, 1, 1], "grid": 10, "steps": 20},
                {"width": [2, 5, 1], "grid": 5, "steps": 20},
            ],
            "mlp_configs": [
                {"width": [2, 16, 1], "steps": 20},
                {"width": [2, 64, 64, 1], "steps": 20},
            ],
        },
        {
            "name": "xy",
            "n_var": 2,
            "formula": "x*y",
            "fn": lambda x: x[:, [0]] * x[:, [1]],
            "kan_configs": [
                {"width": [2, 2, 1], "grid": 3, "steps": 20},
                {"width": [2, 2, 1], "grid": 10, "steps": 20},
                {"width": [2, 5, 1], "grid": 5, "steps": 20},
            ],
            "mlp_configs": [
                {"width": [2, 16, 1], "steps": 20},
                {"width": [2, 64, 64, 1], "steps": 20},
            ],
        },
    ]

    rows = []
    for spec in functions:
        dataset = create_dataset(
            spec["fn"],
            n_var=spec["n_var"],
            train_num=256,
            test_num=256,
            device=DEVICE,
            seed=SEED,
        )

        for cfg in spec["kan_configs"]:
            set_seed()
            label = f"KAN width={cfg['width']} grid={cfg['grid']}"
            t0 = time.perf_counter()
            model = KAN(
                width=cfg["width"],
                grid=cfg["grid"],
                k=3,
                seed=SEED,
                device=DEVICE,
                ckpt_path=str(CKPT_DIR / f"toy_{spec['name']}_kan_{cfg['grid']}_{len(cfg['width'])}"),
                auto_save=False,
            )
            model.speed()
            fit_model(model, dataset, steps=cfg["steps"], update_grid=False)
            elapsed = time.perf_counter() - t0
            rows.append(
                {
                    "experiment": "toy_function_fitting",
                    "function": spec["name"],
                    "formula": spec["formula"],
                    "model": "KAN",
                    "config": label,
                    "params": count_params(model),
                    "train_rmse": rmse(model, dataset["train_input"], dataset["train_label"]),
                    "test_rmse": rmse(model, dataset["test_input"], dataset["test_label"]),
                    "seconds": elapsed,
                    "seed": SEED,
                }
            )

        for cfg in spec["mlp_configs"]:
            set_seed()
            label = f"MLP width={cfg['width']}"
            t0 = time.perf_counter()
            model = MLP(width=cfg["width"], seed=SEED, device=DEVICE)
            fit_model(model, dataset, steps=cfg["steps"], update_grid=False)
            elapsed = time.perf_counter() - t0
            rows.append(
                {
                    "experiment": "toy_function_fitting",
                    "function": spec["name"],
                    "formula": spec["formula"],
                    "model": "MLP",
                    "config": label,
                    "params": count_params(model),
                    "train_rmse": rmse(model, dataset["train_input"], dataset["train_label"]),
                    "test_rmse": rmse(model, dataset["test_input"], dataset["test_label"]),
                    "seconds": elapsed,
                    "seed": SEED,
                }
            )

    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "toy_results.csv"
    df.to_csv(csv_path, index=False)

    plt.figure(figsize=(8, 4.5))
    for function_name, part in df.groupby("function"):
        for model_name, model_part in part.groupby("model"):
            marker = "o" if model_name == "KAN" else "s"
            plt.scatter(
                model_part["params"],
                model_part["test_rmse"],
                label=f"{function_name} {model_name}",
                marker=marker,
                s=60,
            )
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("trainable parameters")
    plt.ylabel("test RMSE")
    plt.title("Scaled KAN vs MLP toy fitting")
    plt.legend(fontsize=8)
    plt.tight_layout()
    fig_path = FIG_DIR / "toy_pareto_frontier.png"
    plt.savefig(fig_path, dpi=180)
    plt.close()

    best = (
        df.sort_values(["function", "test_rmse"])
        .groupby("function")
        .head(1)[["function", "model", "config", "params", "test_rmse"]]
        .to_dict(orient="records")
    )
    return {
        "paper_reference": "Figure 3.1 / Section 3.1",
        "csv": str(csv_path),
        "figure": str(fig_path),
        "rows": len(rows),
        "best_by_function": best,
    }


def run_grid_extension():
    set_seed()
    f = lambda x: torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]] ** 2)
    dataset = create_dataset(f, n_var=2, train_num=512, test_num=512, device=DEVICE, seed=SEED)
    grids = [3, 5, 10, 20, 50]
    steps_per_grid = 20

    rows = []
    train_curve = []
    test_curve = []
    model = None
    for grid in grids:
        t0 = time.perf_counter()
        if model is None:
            model = KAN(
                width=[2, 1, 1],
                grid=grid,
                k=3,
                seed=SEED,
                device=DEVICE,
                ckpt_path=str(CKPT_DIR / "grid_extension"),
                auto_save=False,
            )
        else:
            model.save_act = True
            model.get_act(dataset["train_input"])
            model = model.refine(grid)
            model.auto_save = False
        model.speed()
        fit = fit_model(model, dataset, steps=steps_per_grid, update_grid=False)
        elapsed = time.perf_counter() - t0
        train_curve.extend(fit["train_curve"])
        test_curve.extend(fit["test_curve"])
        rows.append(
            {
                "grid": grid,
                "params": count_params(model),
                "train_rmse": rmse(model, dataset["train_input"], dataset["train_label"]),
                "test_rmse": rmse(model, dataset["test_input"], dataset["test_label"]),
                "seconds": elapsed,
                "steps": steps_per_grid,
            }
        )

    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "grid_extension_results.csv"
    df.to_csv(csv_path, index=False)

    plt.figure(figsize=(8, 4.5))
    plt.plot(train_curve, label="train")
    plt.plot(test_curve, label="test")
    for i in range(1, len(grids)):
        plt.axvline(i * steps_per_grid, color="gray", linestyle="--", linewidth=0.8)
    plt.yscale("log")
    plt.xlabel("LBFGS step")
    plt.ylabel("RMSE")
    plt.title("Grid extension loss curve")
    plt.legend()
    plt.tight_layout()
    curve_path = FIG_DIR / "grid_extension_loss_curve.png"
    plt.savefig(curve_path, dpi=180)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(df["grid"], df["train_rmse"], marker="o", label="train")
    plt.plot(df["grid"], df["test_rmse"], marker="o", label="test")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("grid")
    plt.ylabel("RMSE")
    plt.title("Grid vs RMSE")
    plt.legend()
    plt.tight_layout()
    summary_path = FIG_DIR / "grid_extension_summary.png"
    plt.savefig(summary_path, dpi=180)
    plt.close()

    return {
        "paper_reference": "Figure 2.3 / Section 2.4",
        "csv": str(csv_path),
        "figures": [str(curve_path), str(summary_path)],
        "best_grid_row": df.sort_values("test_rmse").head(1).to_dict(orient="records")[0],
        "rows": len(rows),
    }


def run_interpretability():
    set_seed()
    f = lambda x: torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]] ** 2)
    dataset = create_dataset(f, n_var=2, train_num=512, test_num=512, device=DEVICE, seed=SEED)
    model = KAN(
        width=[2, 5, 1],
        grid=5,
        k=3,
        seed=SEED,
        device=DEVICE,
        ckpt_path=str(CKPT_DIR / "interpretability"),
        auto_save=False,
    )

    t0 = time.perf_counter()
    fit_model(model, dataset, steps=25, lamb=0.01, lamb_entropy=10.0, update_grid=False)
    trained_time = time.perf_counter() - t0
    model(dataset["train_input"])
    model.plot()
    trained_fig = FIG_DIR / "interpretability_trained_kan.png"
    plt.savefig(trained_fig, dpi=180, bbox_inches="tight")
    plt.close()

    trained_metrics = {
        "stage": "sparse_trained",
        "params": count_params(model),
        "train_rmse": rmse(model, dataset["train_input"], dataset["train_label"]),
        "test_rmse": rmse(model, dataset["test_input"], dataset["test_label"]),
        "seconds": trained_time,
    }

    t1 = time.perf_counter()
    ensure_history_file(model)
    pruned = model.prune()
    pruned.auto_save = False
    ensure_history_file(pruned)
    pruned(dataset["train_input"])
    pruned.plot()
    pruned_fig = FIG_DIR / "interpretability_pruned_kan.png"
    plt.savefig(pruned_fig, dpi=180, bbox_inches="tight")
    plt.close()
    fit_model(pruned, dataset, steps=25, update_grid=False)
    pruned_time = time.perf_counter() - t1

    pruned_metrics = {
        "stage": "pruned_refit",
        "params": count_params(pruned),
        "train_rmse": rmse(pruned, dataset["train_input"], dataset["train_label"]),
        "test_rmse": rmse(pruned, dataset["test_input"], dataset["test_label"]),
        "seconds": pruned_time,
    }

    symbolic_status = "not_attempted"
    symbolic_formula = None
    symbolic_error = None
    symbolic_time = 0.0
    try:
        t2 = time.perf_counter()
        lib = ["x", "x^2", "x^3", "exp", "sin", "cos", "tanh"]
        pruned.auto_symbolic(lib=lib, verbose=0)
        fit_model(pruned, dataset, steps=20, update_grid=False)
        symbolic_time = time.perf_counter() - t2
        formula_obj = pruned.symbolic_formula()[0][0]
        symbolic_formula = str(formula_obj)
        symbolic_status = "completed"
    except Exception as exc:
        symbolic_status = "failed"
        symbolic_error = str(exc)

    rows = [trained_metrics, pruned_metrics]
    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "interpretability_results.csv"
    df.to_csv(csv_path, index=False)

    summary = {
        "paper_reference": "Section 2.5 / Figure 2.4",
        "csv": str(csv_path),
        "figures": [str(trained_fig), str(pruned_fig)],
        "stages": rows,
        "symbolic_status": symbolic_status,
        "symbolic_formula": symbolic_formula,
        "symbolic_error": symbolic_error,
        "symbolic_seconds": symbolic_time,
    }
    save_json("interpretability_symbolic.json", summary)
    return summary


def gaussian_sum(x):
    centers = torch.tensor([-0.8, -0.4, 0.0, 0.4, 0.8], device=x.device)
    widths = 0.06
    values = torch.zeros(x.shape[0], 1, device=x.device)
    for c in centers:
        values += torch.exp(-((x[:, [0]] - c) ** 2) / (2 * widths**2))
    return values


def make_stage_dataset(center, train_num=80, test_num=400):
    train_x = torch.linspace(center - 0.12, center + 0.12, train_num).reshape(-1, 1)
    train_x = torch.clamp(train_x, -1.0, 1.0)
    test_x = torch.linspace(-1.0, 1.0, test_num).reshape(-1, 1)
    return {
        "train_input": train_x.to(DEVICE),
        "train_label": gaussian_sum(train_x).to(DEVICE),
        "test_input": test_x.to(DEVICE),
        "test_label": gaussian_sum(test_x).to(DEVICE),
    }


def run_continual_learning():
    set_seed()
    centers = [-0.8, -0.4, 0.0, 0.4, 0.8]
    kan = KAN(
        width=[1, 5, 1],
        grid=20,
        k=3,
        seed=SEED,
        device=DEVICE,
        grid_range=[-1, 1],
        ckpt_path=str(CKPT_DIR / "continual_kan"),
        auto_save=False,
    )
    kan.speed()
    mlp = MLP(width=[1, 64, 64, 1], seed=SEED, device=DEVICE)

    rows = []
    pred_grid = torch.linspace(-1.0, 1.0, 400).reshape(-1, 1).to(DEVICE)
    truth = gaussian_sum(pred_grid).cpu().numpy().reshape(-1)
    predictions = {"x": pred_grid.cpu().numpy().reshape(-1).tolist(), "truth": truth.tolist()}

    for phase, center in enumerate(centers, start=1):
        dataset = make_stage_dataset(center)

        t0 = time.perf_counter()
        fit_model(kan, dataset, steps=12, update_grid=False)
        kan_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        fit_model(mlp, dataset, steps=12, update_grid=False)
        mlp_time = time.perf_counter() - t1

        for model_name, model, elapsed in [("KAN", kan, kan_time), ("MLP", mlp, mlp_time)]:
            global_rmse = rmse(model, dataset["test_input"], dataset["test_label"])
            rows.append(
                {
                    "phase": phase,
                    "center": center,
                    "model": model_name,
                    "global_rmse": global_rmse,
                    "seconds": elapsed,
                    "params": count_params(model),
                }
            )
            with torch.no_grad():
                predictions[f"{model_name}_phase_{phase}"] = (
                    model(pred_grid).detach().cpu().numpy().reshape(-1).tolist()
                )

    df = pd.DataFrame(rows)
    csv_path = OUT_DIR / "continual_learning_results.csv"
    df.to_csv(csv_path, index=False)
    save_json("continual_predictions.json", predictions)

    fig, axes = plt.subplots(2, len(centers), figsize=(13, 4.6), sharex=True, sharey=True)
    x_np = np.array(predictions["x"])
    for idx, phase in enumerate(range(1, len(centers) + 1)):
        for row_idx, model_name in enumerate(["KAN", "MLP"]):
            ax = axes[row_idx, idx]
            ax.plot(x_np, truth, color="black", linewidth=1.2, label="truth")
            ax.plot(x_np, predictions[f"{model_name}_phase_{phase}"], color="tab:blue", linewidth=1.0)
            ax.axvline(centers[phase - 1], color="gray", linestyle="--", linewidth=0.8)
            ax.set_title(f"{model_name} phase {phase}", fontsize=9)
            if idx == 0:
                ax.set_ylabel("y")
    plt.tight_layout()
    fig_path = FIG_DIR / "continual_learning_predictions.png"
    plt.savefig(fig_path, dpi=180)
    plt.close(fig)

    final = df[df["phase"] == len(centers)][["model", "global_rmse", "params"]].to_dict(orient="records")
    return {
        "paper_reference": "Figure 3.4 / Section 3.5",
        "csv": str(csv_path),
        "figure": str(fig_path),
        "final_phase": final,
        "rows": len(rows),
    }


def write_full_run_report(results, total_wall_time):
    completed = sum(1 for item in results.values() if item.get("status") == "completed")
    failed = sum(1 for item in results.values() if item.get("status") == "failed")
    lines = [
        "# Full Run Report",
        "",
        "## Reproduction Mode",
        "- Mode: tool (API-based reproduction)",
        "- Package: local `pykan` checkout",
        f"- Reproduction script: `{Path(__file__)}`",
        "",
        "## Environment",
        "- Activation command used: `conda run -n kan python paper_reproduction_output\\liu2024\\run_outputs\\reproduction_script.py`",
        f"- Working directory: `{ROOT}`",
        f"- Python version: `{sys.version.split()[0]}`",
        "- GPU used: none; CPU-only PyTorch",
        "",
        "## Data Download",
        "| Dataset | Download Time | Size on Disk | Status |",
        "|---|---:|---:|---|",
        "| Formula-generated toy datasets | 0 s | N/A | generated locally |",
        "",
        "## Experiment Runs",
    ]

    for name, result in results.items():
        lines.extend(
            [
                "",
                f"### Experiment: {name}",
                f"- Paper reference: {result.get('paper_reference', 'N/A')}",
                f"- Status: {result.get('status')}",
                f"- Wall time: {result.get('wall_time_seconds', 0.0):.1f} s",
            ]
        )
        if result.get("status") == "failed":
            lines.append(f"- Error: `{result.get('error')}`")
            continue
        for key in ["csv", "figure"]:
            if key in result:
                lines.append(f"- {key}: `{result[key]}`")
        if "figures" in result:
            for path in result["figures"]:
                lines.append(f"- figure: `{path}`")
        if name == "toy_kan_vs_mlp":
            lines.append("- Key parsed outputs:")
            lines.append("")
            lines.append("| Function | Best model | Config | Params | Test RMSE |")
            lines.append("|---|---|---|---:|---:|")
            for row in result["best_by_function"]:
                lines.append(
                    f"| {row['function']} | {row['model']} | {row['config']} | {row['params']} | {row['test_rmse']:.4g} |"
                )
        elif name == "grid_extension":
            row = result["best_grid_row"]
            lines.append(
                f"- Best grid in scaled run: `G={row['grid']}`, params `{row['params']}`, test RMSE `{row['test_rmse']:.4g}`"
            )
        elif name == "interpretability":
            lines.append(f"- Symbolic status: {result.get('symbolic_status')}")
            if result.get("symbolic_formula"):
                lines.append(f"- Symbolic formula: `{result['symbolic_formula']}`")
            if result.get("symbolic_error"):
                lines.append(f"- Symbolic error: `{result['symbolic_error']}`")
        elif name == "continual_learning":
            lines.append("- Final phase global RMSE:")
            lines.append("")
            lines.append("| Model | Params | Global RMSE |")
            lines.append("|---|---:|---:|")
            for row in result["final_phase"]:
                lines.append(f"| {row['model']} | {row['params']} | {row['global_rmse']:.4g} |")

    lines.extend(
        [
            "",
            "## Summary",
            f"- Total experiments attempted: {len(results)}",
            f"- Completed successfully: {completed}",
            f"- Failed: {failed}",
            f"- Total wall time: {total_wall_time:.1f} s",
            "- Overall assessment: The scaled reproduction executed the core local pykan workflows recommended for a course-style reproduction. It does not attempt the full paper Pareto sweeps or expensive PDE run.",
        ]
    )

    report_path = Path(__file__).resolve().parent / "full_run_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(report_path)


def main():
    print("Scaled KAN reproduction")
    print(f"Start: {datetime.now().isoformat(timespec='seconds')}")
    print(f"Python: {sys.version}")
    print(f"Working directory: {os.getcwd()}")
    print(f"Output directory: {OUT_DIR}")
    print(f"Device: {DEVICE}")

    start = time.perf_counter()
    results = {
        "toy_kan_vs_mlp": experiment_wrapper("toy_kan_vs_mlp", run_toy_comparison),
        "grid_extension": experiment_wrapper("grid_extension", run_grid_extension),
        "interpretability": experiment_wrapper("interpretability", run_interpretability),
        "continual_learning": experiment_wrapper("continual_learning", run_continual_learning),
    }
    total_wall_time = time.perf_counter() - start
    metrics_path = save_json("reproduction_metrics.json", results)
    report_path = write_full_run_report(results, total_wall_time)

    print("\n" + "=" * 72)
    print(f"All experiments finished in {total_wall_time:.1f}s")
    print(f"Metrics: {metrics_path}")
    print(f"Report: {report_path}")

    if any(item.get("status") == "failed" for item in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
