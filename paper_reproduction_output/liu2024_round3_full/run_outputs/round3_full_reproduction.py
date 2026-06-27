from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import special
from torch import autograd, nn


THIS_FILE = Path(__file__).resolve()
BASE_DIR = THIS_FILE.parents[1]
PROJECT_DIR = THIS_FILE.parents[4]
PYKAN_DIR = PROJECT_DIR / "pykan"
sys.path.insert(0, str(PYKAN_DIR))

from kan import KAN, create_dataset  # noqa: E402
from kan.LBFGS import LBFGS  # noqa: E402
from kan.feynman import get_feynman_dataset  # noqa: E402


DEVICE = torch.device("cpu")
SEEDS_3 = [0, 1, 2]
TOY_GRIDS = [3, 5, 10, 20, 50, 100, 200, 500, 1000]
PAPER_GRIDS = [3, 5, 10, 20, 50, 100, 200]
TOY_STEPS_PER_GRID = 200
PAPER_STEPS_PER_GRID = 200
MLP_TOY_STEPS = 1800
MLP_PAPER_STEPS = 1400
PDE_STEPS = 250
TRAIN_NUM = 1000
TEST_NUM = 1000

OUT_ROOT = BASE_DIR / "run_outputs" / "outputs"
LOG_DIR = OUT_ROOT / "logs"
CKPT_DIR = OUT_ROOT / "checkpoints"
FIG_DIR = OUT_ROOT / "figures"
MASTER_JSONL = OUT_ROOT / "all_runs_master.jsonl"
COMPLETED_JSONL = OUT_ROOT / "completed_runs.jsonl"
ERROR_JSONL = OUT_ROOT / "errors.jsonl"
MANIFEST_JSON = OUT_ROOT / "manifest.json"

MODULE_DIRS = {
    "fig31": BASE_DIR / "fig31_toy_scaling",
    "fig23": BASE_DIR / "fig23_grid_extension",
    "special": BASE_DIR / "fig32_table2_special_functions",
    "feynman": BASE_DIR / "table3_feynman",
    "pde": BASE_DIR / "fig33_pde",
    "continual": BASE_DIR / "fig34_continual_learning",
    "fig41": BASE_DIR / "fig41_supervised_interpretability",
    "fig42": BASE_DIR / "fig42_unsupervised_toy",
}


def ensure_dirs() -> None:
    for path in [OUT_ROOT, LOG_DIR, CKPT_DIR, FIG_DIR, *MODULE_DIRS.values()]:
        path.mkdir(parents=True, exist_ok=True)
    for module, path in MODULE_DIRS.items():
        (path / "all_runs").mkdir(exist_ok=True)
        (path / "pareto_frontier").mkdir(exist_ok=True)
        (path / "figures").mkdir(exist_ok=True)
        (path / "curves").mkdir(exist_ok=True)
        (path / "models").mkdir(exist_ok=True)


def log(msg: str) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    with (LOG_DIR / "round3_full_reproduction.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return float(obj.detach().cpu())
        return obj.detach().cpu().tolist()
    return str(obj)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=json_default) + "\n")


def stable_id(spec: dict[str, Any]) -> str:
    payload = json.dumps(spec, sort_keys=True, ensure_ascii=True, default=json_default)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def read_completed() -> set[str]:
    done: set[str] = set()
    if COMPLETED_JSONL.exists():
        for line in COMPLETED_JSONL.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                done.add(row["run_id"])
            except Exception:
                continue
    return done


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tensor_rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean((pred - target) ** 2)).detach().cpu())


def tensor_median_sq(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.median((pred - target) ** 2).detach().cpu())


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def width_to_str(width: list[Any]) -> str:
    return json.dumps(width, ensure_ascii=True, separators=(",", ":"))


def plain_width(width: list[Any]) -> list[int]:
    out = []
    for item in width:
        if isinstance(item, (list, tuple)):
            out.append(int(sum(item)))
        else:
            out.append(int(item))
    return out


def prepare_run_ckpt(run_id: str) -> Path:
    path = CKPT_DIR / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_kan(
    width: list[int],
    grid: int,
    seed: int,
    run_id: str,
    *,
    k: int = 3,
    save_act: bool = True,
    symbolic_enabled: bool = True,
    noise_scale: float = 0.3,
    base_fun: str = "silu",
    sp_trainable: bool = True,
    sb_trainable: bool = True,
    grid_range: list[float] | list[list[float]] = [-1, 1],
) -> KAN:
    ckpt_path = prepare_run_ckpt(run_id)
    return KAN(
        width=copy.deepcopy(width),
        grid=grid,
        k=k,
        seed=seed,
        save_act=save_act,
        symbolic_enabled=symbolic_enabled,
        noise_scale=noise_scale,
        base_fun=base_fun,
        sp_trainable=sp_trainable,
        sb_trainable=sb_trainable,
        grid_range=grid_range,
        ckpt_path=str(ckpt_path),
        auto_save=True,
        device=DEVICE,
    )


def make_torch_dataset(
    fn: Callable[[torch.Tensor], torch.Tensor],
    n_var: int,
    ranges: list[Any] | np.ndarray = [-1, 1],
    train_num: int = TRAIN_NUM,
    test_num: int = TEST_NUM,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    return create_dataset(
        fn,
        n_var=n_var,
        ranges=ranges,
        train_num=train_num,
        test_num=test_num,
        device=str(DEVICE),
        seed=seed,
    )


def sample_numpy_dataset(
    fn: Callable[[np.ndarray], np.ndarray],
    n_var: int,
    ranges: list[list[float]],
    train_num: int = TRAIN_NUM,
    test_num: int = TEST_NUM,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    ranges_arr = np.asarray(ranges, dtype=np.float64)

    def draw(num: int) -> tuple[np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        attempts = 0
        while sum(x.shape[0] for x in xs) < num:
            attempts += 1
            if attempts > 200:
                raise RuntimeError("Unable to draw enough finite samples")
            batch = max(num, 2048)
            u = rng.random((batch, n_var))
            x = ranges_arr[:, 0] + u * (ranges_arr[:, 1] - ranges_arr[:, 0])
            y = np.asarray(fn(x), dtype=np.float64).reshape(-1, 1)
            mask = np.isfinite(y.reshape(-1))
            mask &= np.all(np.isfinite(x), axis=1)
            if mask.any():
                xs.append(x[mask])
                ys.append(y[mask])
        x_all = np.concatenate(xs, axis=0)[:num]
        y_all = np.concatenate(ys, axis=0)[:num]
        return x_all, y_all

    x_train, y_train = draw(train_num)
    x_test, y_test = draw(test_num)
    return {
        "train_input": torch.tensor(x_train, dtype=torch.float32, device=DEVICE),
        "train_label": torch.tensor(y_train, dtype=torch.float32, device=DEVICE),
        "test_input": torch.tensor(x_test, dtype=torch.float32, device=DEVICE),
        "test_label": torch.tensor(y_test, dtype=torch.float32, device=DEVICE),
    }


def evaluate_regression(model: nn.Module, dataset: dict[str, torch.Tensor]) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        train_pred = model(dataset["train_input"])
        test_pred = model(dataset["test_input"])
    return {
        "train_rmse": tensor_rmse(train_pred, dataset["train_label"]),
        "test_rmse": tensor_rmse(test_pred, dataset["test_label"]),
        "train_median_sq": tensor_median_sq(train_pred, dataset["train_label"]),
        "test_median_sq": tensor_median_sq(test_pred, dataset["test_label"]),
    }


def fit_kan_schedule(
    dataset: dict[str, torch.Tensor],
    width: list[int],
    grids: list[int],
    steps_per_grid: int,
    seed: int,
    run_id: str,
    *,
    lamb: float = 0.0,
    update_grid: bool = True,
    speed: bool = True,
    save_act: bool | None = None,
    noise_scale: float = 0.3,
    base_fun: str = "silu",
    sp_trainable: bool = True,
    sb_trainable: bool = True,
    grid_range: list[float] | list[list[float]] = [-1, 1],
    curve_path: Path | None = None,
    prune_after: bool = False,
    fit_kwargs: dict[str, Any] | None = None,
) -> tuple[KAN, dict[str, Any]]:
    set_seed(seed)
    fit_kwargs = fit_kwargs or {}
    if save_act is None:
        save_act = lamb > 0 or prune_after
    model: KAN | None = None
    curves: list[dict[str, Any]] = []
    start_time = time.time()

    for grid_idx, grid in enumerate(grids):
        if model is None:
            model = make_kan(
                width,
                grid,
                seed,
                run_id,
                save_act=save_act,
                noise_scale=noise_scale,
                base_fun=base_fun,
                sp_trainable=sp_trainable,
                sb_trainable=sb_trainable,
                grid_range=grid_range,
            )
        else:
            model.save_act = True
            model.get_act(dataset["train_input"])
            model = model.refine(grid)
            if not save_act:
                model.save_act = False
        if speed and lamb == 0.0 and not prune_after:
            model = model.speed()
        before = time.time()
        results = model.fit(
            dataset,
            opt="LBFGS",
            steps=steps_per_grid,
            lamb=lamb,
            update_grid=update_grid,
            log=max(1, steps_per_grid // 5),
            **fit_kwargs,
        )
        seg_elapsed = time.time() - before
        for local_step, (tr, te) in enumerate(zip(results["train_loss"], results["test_loss"])):
            curves.append(
                {
                    "run_id": run_id,
                    "grid": grid,
                    "grid_index": grid_idx,
                    "local_step": local_step,
                    "global_step": grid_idx * steps_per_grid + local_step,
                    "train_rmse": float(tr),
                    "test_rmse": float(te),
                }
            )
        seg_eval = evaluate_regression(model, dataset)
        curves.append(
            {
                "run_id": run_id,
                "grid": grid,
                "grid_index": grid_idx,
                "local_step": steps_per_grid,
                "global_step": (grid_idx + 1) * steps_per_grid,
                "segment_elapsed_sec": seg_elapsed,
                **seg_eval,
            }
        )

    assert model is not None
    if curve_path is not None:
        pd.DataFrame(curves).to_csv(curve_path, index=False)

    final_eval = evaluate_regression(model, dataset)
    final_eval.update(
        {
            "params": count_params(model),
            "final_grid": grids[-1],
            "elapsed_sec": time.time() - start_time,
            "curve_file": str(curve_path) if curve_path else None,
            "final_width": width_to_str(plain_width(model.width)),
        }
    )
    if prune_after:
        model.save_act = True
        model.get_act(dataset["train_input"])
        pruned = model.prune()
        pruned_eval = evaluate_regression(pruned, dataset)
        for key, value in pruned_eval.items():
            final_eval[f"pruned_{key}"] = value
        final_eval["pruned_params"] = count_params(pruned)
        final_eval["pruned_width"] = width_to_str(plain_width(pruned.width))
        model = pruned
    return model, final_eval


class SimpleMLP(nn.Module):
    def __init__(self, width: list[int], activation: str, seed: int) -> None:
        super().__init__()
        set_seed(seed)
        layers: list[nn.Module] = []
        for idx in range(len(width) - 1):
            layers.append(nn.Linear(width[idx], width[idx + 1]))
            if idx < len(width) - 2:
                if activation.lower() == "tanh":
                    layers.append(nn.Tanh())
                elif activation.lower() == "relu":
                    layers.append(nn.ReLU())
                elif activation.lower() == "silu":
                    layers.append(nn.SiLU())
                else:
                    raise ValueError(f"Unknown activation: {activation}")
        self.net = nn.Sequential(*layers)
        self.width = width
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_mlp_lbfgs(
    dataset: dict[str, torch.Tensor],
    width: list[int],
    activation: str,
    steps: int,
    seed: int,
    run_id: str,
    *,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    curve_path: Path | None = None,
) -> tuple[SimpleMLP, dict[str, Any]]:
    set_seed(seed)
    model = SimpleMLP(width, activation, seed).to(DEVICE)
    optimizer = LBFGS(
        model.parameters(),
        lr=1,
        history_size=10,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-32,
        tolerance_change=1e-32,
        tolerance_ys=1e-32,
    )
    if loss_fn is None:
        loss_fn = lambda pred, target: torch.mean((pred - target) ** 2)
    curves: list[dict[str, Any]] = []
    start = time.time()
    for step in range(steps):
        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            pred = model(dataset["train_input"])
            loss = loss_fn(pred, dataset["train_label"])
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            train_pred = model(dataset["train_input"])
            test_pred = model(dataset["test_input"])
            train_loss = loss_fn(train_pred, dataset["train_label"])
            test_loss = loss_fn(test_pred, dataset["test_label"])
        curves.append(
            {
                "run_id": run_id,
                "step": step,
                "train_rmse": float(torch.sqrt(train_loss).detach().cpu()),
                "test_rmse": float(torch.sqrt(test_loss).detach().cpu()),
            }
        )
    if curve_path is not None:
        pd.DataFrame(curves).to_csv(curve_path, index=False)
    final = evaluate_regression(model, dataset)
    final.update(
        {
            "params": count_params(model),
            "elapsed_sec": time.time() - start,
            "curve_file": str(curve_path) if curve_path else None,
            "final_width": width_to_str(width),
        }
    )
    return model, final


def run_training(
    module: str,
    spec: dict[str, Any],
    train_fn: Callable[[str], dict[str, Any]],
    completed: set[str],
    *,
    resume: bool = True,
    stop_on_error: bool = False,
) -> dict[str, Any] | None:
    spec = copy.deepcopy(spec)
    spec["module"] = module
    run_id = stable_id(spec)
    spec["run_id"] = run_id
    if resume and run_id in completed:
        log(f"SKIP {module} {run_id} {spec.get('task', '')} {spec.get('model_family', '')}")
        return None
    log(f"START {module} {run_id} {spec.get('task', '')} {spec.get('model_family', '')}")
    start = time.time()
    try:
        metrics = train_fn(run_id)
        row = {**spec, **metrics, "status": "completed", "total_elapsed_sec": time.time() - start}
        append_jsonl(MASTER_JSONL, row)
        append_jsonl(MODULE_DIRS[module] / "all_runs" / f"{module}_all_runs.jsonl", row)
        append_jsonl(COMPLETED_JSONL, {"run_id": run_id, "module": module, "completed_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        completed.add(run_id)
        log(f"DONE {module} {run_id} test_rmse={row.get('test_rmse', row.get('pruned_test_rmse', 'NA'))}")
        return row
    except Exception as exc:
        err = {
            **spec,
            "status": "error",
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "total_elapsed_sec": time.time() - start,
        }
        append_jsonl(ERROR_JSONL, err)
        append_jsonl(MODULE_DIRS[module] / "all_runs" / f"{module}_errors.jsonl", err)
        log(f"ERROR {module} {run_id}: {exc!r}")
        if stop_on_error:
            raise
        return None


def read_module_rows(module: str) -> pd.DataFrame:
    path = MODULE_DIRS[module] / "all_runs" / f"{module}_all_runs.jsonl"
    if not path.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)


def pareto_frontier(df: pd.DataFrame, x_col: str = "params", y_col: str = "test_rmse") -> pd.DataFrame:
    if df.empty or x_col not in df or y_col not in df:
        return pd.DataFrame()
    sub = df.dropna(subset=[x_col, y_col]).copy()
    if sub.empty:
        return sub
    sub = sub.sort_values([x_col, y_col], ascending=[True, True])
    keep = []
    best = math.inf
    for idx, row in sub.iterrows():
        val = float(row[y_col])
        if val < best:
            keep.append(idx)
            best = val
    return sub.loc[keep].copy()


def export_module_csvs(module: str) -> None:
    df = read_module_rows(module)
    if df.empty:
        return
    out = MODULE_DIRS[module] / "all_runs" / f"{module}_all_runs.csv"
    df.to_csv(out, index=False)
    group_cols = [c for c in ["task", "model_family", "equation", "function", "seed"] if c in df.columns]
    if "task" in df.columns:
        pareto_rows = []
        for keys, sub in df.groupby(["task", "model_family"], dropna=False):
            frontier = pareto_frontier(sub)
            if not frontier.empty:
                pareto_rows.append(frontier)
        if pareto_rows:
            pf = pd.concat(pareto_rows, ignore_index=True)
            pf.to_csv(MODULE_DIRS[module] / "pareto_frontier" / f"{module}_pareto_frontier.csv", index=False)
    if group_cols:
        best = df.sort_values("test_rmse" if "test_rmse" in df else df.columns[-1]).groupby(group_cols, dropna=False).head(1)
        best.to_csv(MODULE_DIRS[module] / f"{module}_best_by_group.csv", index=False)


def save_pareto_plot(module: str, title: str, group_col: str = "task") -> None:
    df = read_module_rows(module)
    if df.empty or "params" not in df or "test_rmse" not in df:
        return
    plt.figure(figsize=(8, 6))
    for (task, family), sub in df.groupby([group_col, "model_family"], dropna=False):
        plt.scatter(sub["params"], sub["test_rmse"], s=12, alpha=0.35, label=f"{task}/{family}")
        pf = pareto_frontier(sub)
        if not pf.empty:
            plt.plot(pf["params"], pf["test_rmse"], linewidth=1.2)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Number of trainable parameters")
    plt.ylabel("Test RMSE")
    plt.title(title)
    handles, labels = plt.gca().get_legend_handles_labels()
    if len(labels) <= 20:
        plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(MODULE_DIRS[module] / "figures" / f"{module}_pareto.png", dpi=220)
    plt.close()


def toy_specs() -> list[dict[str, Any]]:
    return [
        {
            "task": "j0_20x",
            "n_var": 1,
            "ranges": [[-1, 1]],
            "fn": lambda x: torch.special.bessel_j0(20 * x[:, [0]]),
            "kan_widths": [[1, 1]],
        },
        {
            "task": "exp_sin_pi_x_plus_y2",
            "n_var": 2,
            "ranges": [[-1, 1], [-1, 1]],
            "fn": lambda x: torch.exp(torch.sin(torch.pi * x[:, [0]]) + x[:, [1]] ** 2),
            "kan_widths": [[2, 1, 1]],
        },
        {
            "task": "xy",
            "n_var": 2,
            "ranges": [[-1, 1], [-1, 1]],
            "fn": lambda x: x[:, [0]] * x[:, [1]],
            "kan_widths": [[2, 2, 1]],
        },
        {
            "task": "high_dim_100",
            "n_var": 100,
            "ranges": [[-1, 1]] * 100,
            "fn": lambda x: torch.exp(torch.mean(torch.sin(torch.pi * x / 2) ** 2, dim=1, keepdim=True)),
            "kan_widths": [[100, 1, 1]],
        },
        {
            "task": "four_dim_deep_composition",
            "n_var": 4,
            "ranges": [[-1, 1]] * 4,
            "fn": lambda x: torch.exp(
                0.5
                * (
                    torch.sin(torch.pi * (x[:, [0]] ** 2 + x[:, [1]] ** 2))
                    + torch.sin(torch.pi * (x[:, [2]] ** 2 + x[:, [3]] ** 2))
                )
            ),
            "kan_widths": [[4, 4, 2, 1], [4, 2, 2, 1], [4, 9, 1]],
        },
    ]


def run_fig31(completed: set[str], args: argparse.Namespace) -> None:
    for spec in toy_specs():
        dataset = make_torch_dataset(spec["fn"], spec["n_var"], spec["ranges"], seed=0)
        for width in spec["kan_widths"]:
            run_spec = {
                "task": spec["task"],
                "model_family": "KAN",
                "width": width,
                "seed": 0,
                "grids": TOY_GRIDS,
                "steps_per_grid": TOY_STEPS_PER_GRID,
            }

            def train(run_id: str, width: list[int] = width, dataset: dict[str, torch.Tensor] = dataset) -> dict[str, Any]:
                curve = MODULE_DIRS["fig31"] / "curves" / f"{run_id}.csv"
                _, metrics = fit_kan_schedule(dataset, width, TOY_GRIDS, TOY_STEPS_PER_GRID, 0, run_id, curve_path=curve)
                return metrics

            run_training("fig31", run_spec, train, completed, resume=args.resume, stop_on_error=args.stop_on_error)

        for depth in [2, 3, 4, 5]:
            for hidden in [1, 2, 5, 10, 20, 50, 100]:
                width = [spec["n_var"]] + [hidden] * (depth - 1) + [1]
                run_spec = {
                    "task": spec["task"],
                    "model_family": "MLP",
                    "width": width,
                    "activation": "silu",
                    "depth": depth,
                    "hidden_width": hidden,
                    "seed": 0,
                    "steps": MLP_TOY_STEPS,
                }

                def train(run_id: str, width: list[int] = width, dataset: dict[str, torch.Tensor] = dataset) -> dict[str, Any]:
                    curve = MODULE_DIRS["fig31"] / "curves" / f"{run_id}.csv"
                    _, metrics = fit_mlp_lbfgs(dataset, width, "silu", MLP_TOY_STEPS, 0, run_id, curve_path=curve)
                    return metrics

                run_training("fig31", run_spec, train, completed, resume=args.resume, stop_on_error=args.stop_on_error)
    export_module_csvs("fig31")
    save_pareto_plot("fig31", "Figure 3.1 full toy scaling reproduction")


def run_fig23(completed: set[str], args: argparse.Namespace) -> None:
    spec = toy_specs()[1]
    dataset = make_torch_dataset(spec["fn"], spec["n_var"], spec["ranges"], seed=1)
    for width in [[2, 5, 1], [2, 1, 1]]:
        run_spec = {
            "task": "grid_extension_exp_sin_pi_x_plus_y2",
            "model_family": "KAN",
            "width": width,
            "seed": 1,
            "grids": TOY_GRIDS,
            "steps_per_grid": TOY_STEPS_PER_GRID,
        }

        def train(run_id: str, width: list[int] = width) -> dict[str, Any]:
            curve = MODULE_DIRS["fig23"] / "curves" / f"{run_id}.csv"
            _, metrics = fit_kan_schedule(dataset, width, TOY_GRIDS, TOY_STEPS_PER_GRID, 1, run_id, curve_path=curve)
            return metrics

        run_training("fig23", run_spec, train, completed, resume=args.resume, stop_on_error=args.stop_on_error)
    export_module_csvs("fig23")
    save_grid_extension_plot()


def save_grid_extension_plot() -> None:
    paths = list((MODULE_DIRS["fig23"] / "curves").glob("*.csv"))
    if not paths:
        return
    plt.figure(figsize=(8, 5))
    for path in paths:
        df = pd.read_csv(path)
        label = path.stem
        plt.plot(df["global_step"], df["test_rmse"], label=label, alpha=0.9)
    plt.yscale("log")
    plt.xlabel("LBFGS step")
    plt.ylabel("Test RMSE")
    plt.title("Figure 2.3 grid extension long curves")
    if len(paths) <= 8:
        plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(MODULE_DIRS["fig23"] / "figures" / "fig23_grid_extension_curves.png", dpi=220)
    plt.close()


SPECIAL_SPECS: list[dict[str, Any]] = [
    {
        "task": "ellipj",
        "api": "ellipj(x,y)_sn",
        "ranges": [[-3.0, 3.0], [0.0, 0.99]],
        "fn": lambda x: special.ellipj(x[:, 0], x[:, 1])[0],
    },
    {"task": "ellipkinc", "api": "ellipkinc(x,y)", "ranges": [[-1.2, 1.2], [0.0, 0.99]], "fn": lambda x: special.ellipkinc(x[:, 0], x[:, 1])},
    {"task": "ellipeinc", "api": "ellipeinc(x,y)", "ranges": [[-1.2, 1.2], [0.0, 0.99]], "fn": lambda x: special.ellipeinc(x[:, 0], x[:, 1])},
    {"task": "jv", "api": "jv(x,y)", "ranges": [[0.0, 5.0], [0.5, 10.0]], "fn": lambda x: special.jv(x[:, 0], x[:, 1])},
    {"task": "yv", "api": "yv(x,y)", "ranges": [[0.0, 5.0], [0.5, 10.0]], "fn": lambda x: special.yv(x[:, 0], x[:, 1])},
    {"task": "kv", "api": "kv(x,y)", "ranges": [[0.0, 5.0], [0.5, 10.0]], "fn": lambda x: special.kv(x[:, 0], x[:, 1])},
    {"task": "iv", "api": "iv(x,y)", "ranges": [[0.0, 5.0], [0.5, 10.0]], "fn": lambda x: special.iv(x[:, 0], x[:, 1])},
    {"task": "lpmv_m0", "api": "lpmv(0,x,y)", "ranges": [[0.0, 5.0], [-0.9, 0.9]], "fn": lambda x: special.lpmv(0, x[:, 0], x[:, 1])},
    {"task": "lpmv_m1", "api": "lpmv(1,x,y)", "ranges": [[1.0, 5.0], [-0.9, 0.9]], "fn": lambda x: special.lpmv(1, x[:, 0], x[:, 1])},
    {"task": "lpmv_m2", "api": "lpmv(2,x,y)", "ranges": [[2.0, 6.0], [-0.9, 0.9]], "fn": lambda x: special.lpmv(2, x[:, 0], x[:, 1])},
    {"task": "sph_harm_m0_n1", "api": "real(sph_harm(0,1,x,y))", "ranges": [[0.0, 2 * math.pi], [0.0, math.pi]], "fn": lambda x: np.real(special.sph_harm(0, 1, x[:, 0], x[:, 1]))},
    {"task": "sph_harm_m1_n1", "api": "real(sph_harm(1,1,x,y))", "ranges": [[0.0, 2 * math.pi], [0.0, math.pi]], "fn": lambda x: np.real(special.sph_harm(1, 1, x[:, 0], x[:, 1]))},
    {"task": "sph_harm_m0_n2", "api": "real(sph_harm(0,2,x,y))", "ranges": [[0.0, 2 * math.pi], [0.0, math.pi]], "fn": lambda x: np.real(special.sph_harm(0, 2, x[:, 0], x[:, 1]))},
    {"task": "sph_harm_m1_n2", "api": "real(sph_harm(1,2,x,y))", "ranges": [[0.0, 2 * math.pi], [0.0, math.pi]], "fn": lambda x: np.real(special.sph_harm(1, 2, x[:, 0], x[:, 1]))},
    {"task": "sph_harm_m2_n2", "api": "real(sph_harm(2,2,x,y))", "ranges": [[0.0, 2 * math.pi], [0.0, math.pi]], "fn": lambda x: np.real(special.sph_harm(2, 2, x[:, 0], x[:, 1]))},
]


SPECIAL_TABLE_SHAPES = {
    "ellipj": {"minimal": [2, 2, 1], "best": [2, 3, 2, 1, 1, 1]},
    "ellipkinc": {"minimal": [2, 2, 1, 1], "best": [2, 2, 1, 1, 1]},
    "ellipeinc": {"minimal": [2, 2, 1, 1], "best": [2, 2, 1, 1]},
    "jv": {"minimal": [2, 2, 1], "best": [2, 3, 1, 1, 1]},
    "yv": {"minimal": [2, 3, 1], "best": [2, 2, 2, 1]},
    "kv": {"minimal": [2, 1, 1], "best": [2, 2, 1]},
    "iv": {"minimal": [2, 4, 3, 2, 1, 1], "best": [2, 4, 3, 2, 1, 1]},
    "lpmv_m0": {"minimal": [2, 2, 1], "best": [2, 2, 1]},
    "lpmv_m1": {"minimal": [2, 4, 1], "best": [2, 4, 1]},
    "lpmv_m2": {"minimal": [2, 2, 1], "best": [2, 3, 2, 1]},
    "sph_harm_m0_n1": {"minimal": [2, 1, 1], "best": [2, 1, 1]},
    "sph_harm_m1_n1": {"minimal": [2, 2, 1], "best": [2, 3, 2, 1]},
    "sph_harm_m0_n2": {"minimal": [2, 1, 1], "best": [2, 1, 1]},
    "sph_harm_m1_n2": {"minimal": [2, 2, 1], "best": [2, 2, 1, 1]},
    "sph_harm_m2_n2": {"minimal": [2, 2, 1], "best": [2, 2, 3, 2, 1]},
}


def run_special(completed: set[str], args: argparse.Namespace) -> None:
    for spec in SPECIAL_SPECS:
        dataset = sample_numpy_dataset(spec["fn"], 2, spec["ranges"], seed=0)
        shapes = SPECIAL_TABLE_SHAPES[spec["task"]]
        table_widths = [shapes["minimal"], shapes["best"]]
        for seed in SEEDS_3:
            for depth in [2, 3, 4, 5, 6]:
                width = [2] + [5] * (depth - 1) + [1]
                for family, lamb, prune_after in [("KAN_unpruned", 0.0, False), ("KAN_pruned_lamb_1e-2", 1e-2, True), ("KAN_pruned_lamb_1e-3", 1e-3, True)]:
                    run_spec = {
                        "task": spec["task"],
                        "function": spec["api"],
                        "model_family": family,
                        "width": width,
                        "depth": depth,
                        "seed": seed,
                        "grids": PAPER_GRIDS,
                        "steps_per_grid": PAPER_STEPS_PER_GRID,
                        "domain": spec["ranges"],
                    }

                    def train(run_id: str, width: list[int] = width, dataset: dict[str, torch.Tensor] = dataset, lamb: float = lamb, prune_after: bool = prune_after) -> dict[str, Any]:
                        curve = MODULE_DIRS["special"] / "curves" / f"{run_id}.csv"
                        model, metrics = fit_kan_schedule(
                            dataset,
                            width,
                            PAPER_GRIDS,
                            PAPER_STEPS_PER_GRID,
                            seed,
                            run_id,
                            lamb=lamb,
                            prune_after=prune_after,
                            curve_path=curve,
                        )
                        if prune_after:
                            save_model_plot(model, dataset, MODULE_DIRS["special"] / "figures" / f"{run_id}_pruned.png")
                        return metrics

                    run_training("special", run_spec, train, completed, resume=args.resume, stop_on_error=args.stop_on_error)

            for table_kind, width in [("table_minimal", table_widths[0]), ("table_best", table_widths[1])]:
                run_spec = {
                    "task": spec["task"],
                    "function": spec["api"],
                    "model_family": f"KAN_{table_kind}",
                    "width": width,
                    "seed": seed,
                    "grids": PAPER_GRIDS,
                    "steps_per_grid": PAPER_STEPS_PER_GRID,
                    "domain": spec["ranges"],
                }

                def train(run_id: str, width: list[int] = width, dataset: dict[str, torch.Tensor] = dataset) -> dict[str, Any]:
                    curve = MODULE_DIRS["special"] / "curves" / f"{run_id}.csv"
                    _, metrics = fit_kan_schedule(dataset, width, PAPER_GRIDS, PAPER_STEPS_PER_GRID, seed, run_id, curve_path=curve)
                    return metrics

                run_training("special", run_spec, train, completed, resume=args.resume, stop_on_error=args.stop_on_error)

            for hidden in [5, 100]:
                for depth in [2, 3, 4, 5, 6]:
                    width = [2] + [hidden] * (depth - 1) + [1]
                    run_spec = {
                        "task": spec["task"],
                        "function": spec["api"],
                        "model_family": "MLP",
                        "width": width,
                        "hidden_width": hidden,
                        "depth": depth,
                        "activation": "silu",
                        "seed": seed,
                        "steps": MLP_PAPER_STEPS,
                        "domain": spec["ranges"],
                    }

                    def train(run_id: str, width: list[int] = width, dataset: dict[str, torch.Tensor] = dataset) -> dict[str, Any]:
                        curve = MODULE_DIRS["special"] / "curves" / f"{run_id}.csv"
                        _, metrics = fit_mlp_lbfgs(dataset, width, "silu", MLP_PAPER_STEPS, seed, run_id, curve_path=curve)
                        return metrics

                    run_training("special", run_spec, train, completed, resume=args.resume, stop_on_error=args.stop_on_error)
    export_module_csvs("special")
    save_pareto_plot("special", "Figure 3.2 / Table 1 special functions full reproduction")
    build_special_summary()


FEYNMAN_NAMES = [
    "I.6.20",
    "I.6.20b",
    "I.9.18",
    "I.12.11",
    "I.13.12",
    "I.15.3x",
    "I.16.6",
    "I.18.4",
    "I.26.2",
    "I.27.6",
    "I.29.16",
    "I.30.3",
    "I.30.5",
    "I.37.4",
    "I.40.1",
    "I.44.4",
    "I.50.26",
    "II.2.42",
    "II.6.15a",
    "II.11.17",
    "II.11.27",
    "II.35.18",
    "II.36.38",
    "II.38.3",
    "III.9.52",
    "III.10.19",
    "III.17.37",
]

FEYNMAN_PAPER_NAME = {
    "I.6.20": "I.6.2",
    "I.6.20b": "I.6.2b",
    "II.11.17": "II.11.7/PDF, II.11.17/pykan",
}

FEYNMAN_HUMAN_SHAPES = {
    "I.6.20": [2, 2, 1, 1],
    "I.6.20b": [3, 2, 2, 1, 1],
    "I.9.18": [6, 4, 2, 1, 1],
    "I.12.11": [2, 2, 2, 1],
    "I.13.12": [2, 2, 1],
    "I.15.3x": [2, 2, 1, 1],
    "I.16.6": [2, 2, 2, 2, 2, 1],
    "I.18.4": [2, 2, 2, 1, 1],
    "I.26.2": [2, 2, 2, 1, 1],
    "I.27.6": [2, 2, 1, 1],
    "I.29.16": [3, 2, 2, 3, 2, 1, 1],
    "I.30.3": [2, 3, 2, 2, 1, 1],
    "I.30.5": [2, 1, 1],
    "I.37.4": [2, 3, 2, 1],
    "I.40.1": [2, 1, 1],
    "I.44.4": [2, 2, 1],
    "I.50.26": [2, 2, 3, 1],
    "II.2.42": [2, 2, 1],
    "II.6.15a": [3, 2, 2, 2, 1],
    "II.11.17": [3, 3, 3, 2, 2, 1],
    "II.11.27": [2, 2, 1, 2, 1],
    "II.35.18": [2, 1, 1],
    "II.36.38": [3, 3, 1],
    "II.38.3": [2, 1, 1],
    "III.9.52": [3, 2, 3, 1, 1],
    "III.10.19": [2, 1, 1],
    "III.17.37": [3, 3, 3, 2, 2, 1],
}


def adjust_width_input(width: list[int], n_var: int) -> tuple[list[int], bool]:
    if width[0] == n_var:
        return copy.deepcopy(width), False
    new_width = copy.deepcopy(width)
    new_width[0] = n_var
    return new_width, True


def feynman_dataset(name: str, seed: int) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    symbol, expr, f, ranges = get_feynman_dataset(name)
    n_var = len(symbol) if isinstance(symbol, (list, tuple)) else 1
    dataset = make_torch_dataset(f, n_var, ranges, seed=seed)
    meta = {
        "n_var": n_var,
        "symbols": [str(s) for s in symbol] if isinstance(symbol, (list, tuple)) else [str(symbol)],
        "expr": str(expr),
        "ranges": ranges,
    }
    return dataset, meta


def run_feynman(completed: set[str], args: argparse.Namespace) -> None:
    for name in FEYNMAN_NAMES:
        for seed in SEEDS_3:
            dataset, meta = feynman_dataset(name, seed)
            n_var = meta["n_var"]
            human_width, adjusted = adjust_width_input(FEYNMAN_HUMAN_SHAPES[name], n_var)
            run_spec = {
                "task": name,
                "equation": name,
                "paper_equation": FEYNMAN_PAPER_NAME.get(name, name),
                "model_family": "KAN_human",
                "width": human_width,
                "paper_human_width": FEYNMAN_HUMAN_SHAPES[name],
                "input_dim_adjusted": adjusted,
                "seed": seed,
                "grids": PAPER_GRIDS,
                "steps_per_grid": PAPER_STEPS_PER_GRID,
                **meta,
            }

            def train(run_id: str, width: list[int] = human_width, dataset: dict[str, torch.Tensor] = dataset) -> dict[str, Any]:
                curve = MODULE_DIRS["feynman"] / "curves" / f"{run_id}.csv"
                _, metrics = fit_kan_schedule(dataset, width, PAPER_GRIDS, PAPER_STEPS_PER_GRID, seed, run_id, curve_path=curve)
                return metrics

            run_training("feynman", run_spec, train, completed, resume=args.resume, stop_on_error=args.stop_on_error)

            for depth in [2, 3, 4, 5, 6]:
                width = [n_var] + [5] * (depth - 1) + [1]
                for family, lamb, prune_after in [("KAN_unpruned", 0.0, False), ("KAN_pruned_lamb_1e-2", 1e-2, True), ("KAN_pruned_lamb_1e-3", 1e-3, True)]:
                    run_spec = {
                        "task": name,
                        "equation": name,
                        "paper_equation": FEYNMAN_PAPER_NAME.get(name, name),
                        "model_family": family,
                        "width": width,
                        "depth": depth,
                        "seed": seed,
                        "grids": PAPER_GRIDS,
                        "steps_per_grid": PAPER_STEPS_PER_GRID,
                        **meta,
                    }

                    def train(
                        run_id: str,
                        width: list[int] = width,
                        dataset: dict[str, torch.Tensor] = dataset,
                        lamb: float = lamb,
                        prune_after: bool = prune_after,
                    ) -> dict[str, Any]:
                        curve = MODULE_DIRS["feynman"] / "curves" / f"{run_id}.csv"
                        model, metrics = fit_kan_schedule(
                            dataset,
                            width,
                            PAPER_GRIDS,
                            PAPER_STEPS_PER_GRID,
                            seed,
                            run_id,
                            lamb=lamb,
                            prune_after=prune_after,
                            curve_path=curve,
                        )
                        if prune_after:
                            save_model_plot(model, dataset, MODULE_DIRS["feynman"] / "figures" / f"{run_id}_pruned.png")
                        return metrics

                    run_training("feynman", run_spec, train, completed, resume=args.resume, stop_on_error=args.stop_on_error)

            for hidden in [5, 20]:
                for depth in [2, 3, 4, 5, 6]:
                    for activation in ["tanh", "relu", "silu"]:
                        width = [n_var] + [hidden] * (depth - 1) + [1]
                        run_spec = {
                            "task": name,
                            "equation": name,
                            "paper_equation": FEYNMAN_PAPER_NAME.get(name, name),
                            "model_family": "MLP",
                            "width": width,
                            "hidden_width": hidden,
                            "hidden_width_source": "PDF_width5_and_user_doc_width20",
                            "depth": depth,
                            "activation": activation,
                            "seed": seed,
                            "steps": MLP_PAPER_STEPS,
                            **meta,
                        }

                        def train(run_id: str, width: list[int] = width, dataset: dict[str, torch.Tensor] = dataset, activation: str = activation) -> dict[str, Any]:
                            curve = MODULE_DIRS["feynman"] / "curves" / f"{run_id}.csv"
                            _, metrics = fit_mlp_lbfgs(dataset, width, activation, MLP_PAPER_STEPS, seed, run_id, curve_path=curve)
                            return metrics

                        run_training("feynman", run_spec, train, completed, resume=args.resume, stop_on_error=args.stop_on_error)
    export_module_csvs("feynman")
    save_pareto_plot("feynman", "Table 2/3 and Appendix D Feynman reproduction")
    build_feynman_summary()


def save_model_plot(model: KAN, dataset: dict[str, torch.Tensor], path: Path) -> None:
    try:
        model(dataset["train_input"])
        model.plot(folder=str(path.parent))
        plt.savefig(path, bbox_inches="tight", dpi=220)
        plt.close()
    except Exception as exc:
        log(f"plot failed for {path.name}: {exc!r}")


def batch_jacobian(func: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, create_graph: bool = False) -> torch.Tensor:
    def _func_sum(z: torch.Tensor) -> torch.Tensor:
        return func(z).sum(dim=0)

    return autograd.functional.jacobian(_func_sum, x, create_graph=create_graph).permute(1, 0, 2)


def pde_points() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_i_side = 100
    n_b_side = 200
    x_mesh = torch.linspace(-1, 1, steps=n_i_side, device=DEVICE)
    y_mesh = torch.linspace(-1, 1, steps=n_i_side, device=DEVICE)
    X, Y = torch.meshgrid(x_mesh, y_mesh, indexing="ij")
    x_i = torch.stack([X.reshape(-1), Y.reshape(-1)]).T
    b = torch.linspace(-1, 1, steps=n_b_side, device=DEVICE)
    xb1 = torch.stack([torch.full_like(b, -1), b]).T
    xb2 = torch.stack([torch.full_like(b, 1), b]).T
    xb3 = torch.stack([b, torch.full_like(b, -1)]).T
    xb4 = torch.stack([b, torch.full_like(b, 1)]).T
    x_b = torch.cat([xb1, xb2, xb3, xb4], dim=0)
    x_eval = x_i.clone()
    return x_i, x_b, x_eval


def pde_solution(x: torch.Tensor) -> torch.Tensor:
    return torch.sin(torch.pi * x[:, [0]]) * torch.sin(torch.pi * x[:, [1]] ** 2)


def pde_source(x: torch.Tensor) -> torch.Tensor:
    return -(torch.pi**2) * (1 + 4 * x[:, [1]] ** 2) * torch.sin(torch.pi * x[:, [0]]) * torch.sin(torch.pi * x[:, [1]] ** 2) + 2 * torch.pi * torch.sin(torch.pi * x[:, [0]]) * torch.cos(torch.pi * x[:, [1]] ** 2)


def pde_true_grad(x: torch.Tensor) -> torch.Tensor:
    ux = torch.pi * torch.cos(torch.pi * x[:, [0]]) * torch.sin(torch.pi * x[:, [1]] ** 2)
    uy = 2 * torch.pi * x[:, [1]] * torch.sin(torch.pi * x[:, [0]]) * torch.cos(torch.pi * x[:, [1]] ** 2)
    return torch.cat([ux, uy], dim=1)


def pde_eval(model: nn.Module, x_eval: torch.Tensor) -> dict[str, float]:
    x = x_eval.clone().detach().requires_grad_(True)
    pred = model(x)
    true = pde_solution(x)
    l2 = torch.mean((pred - true) ** 2)
    pred_grad = batch_jacobian(model, x, create_graph=False)[:, 0, :]
    grad_true = pde_true_grad(x)
    grad_mse = torch.mean(torch.sum((pred_grad - grad_true) ** 2, dim=1, keepdim=True))
    h1 = l2 + grad_mse
    return {"l2_sq": float(l2.detach().cpu()), "h1_sq": float(h1.detach().cpu()), "grad_mse": float(grad_mse.detach().cpu())}


def fit_pde_model(
    model_kind: str,
    width: list[int],
    seed: int,
    run_id: str,
    *,
    grid: int | None = None,
    activation: str = "silu",
    steps: int = PDE_STEPS,
) -> tuple[nn.Module, dict[str, Any]]:
    set_seed(seed)
    x_i, x_b, x_eval = pde_points()
    alpha = 0.01
    if model_kind == "KAN":
        assert grid is not None
        model = make_kan(width, grid, seed, run_id, save_act=False, symbolic_enabled=False)
        model = model.speed()
    else:
        model = SimpleMLP(width, activation, seed).to(DEVICE)
    optimizer = LBFGS(
        model.parameters(),
        lr=1,
        history_size=10,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-32,
        tolerance_change=1e-32,
        tolerance_ys=1e-32,
    )
    curves = []
    start = time.time()
    for step in range(steps):
        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            sol_d1_fun = lambda z: batch_jacobian(model, z, create_graph=True)[:, 0, :]
            sol_d1 = sol_d1_fun(x_i)
            sol_d2 = batch_jacobian(sol_d1_fun, x_i, create_graph=True)
            lap = torch.sum(torch.diagonal(sol_d2, dim1=1, dim2=2), dim=1, keepdim=True)
            pde_loss = torch.mean((lap - pde_source(x_i)) ** 2)
            bc_loss = torch.mean((model(x_b) - pde_solution(x_b)) ** 2)
            loss = alpha * pde_loss + bc_loss
            loss.backward()
            closure.pde_loss = pde_loss.detach()
            closure.bc_loss = bc_loss.detach()
            return loss

        if model_kind == "KAN" and step % 5 == 0 and step < 20:
            model.update_grid_from_samples(x_i)
        optimizer.step(closure)
        evals = pde_eval(model, x_eval)
        curves.append(
            {
                "run_id": run_id,
                "step": step,
                "pde_loss": float(getattr(closure, "pde_loss").cpu()),
                "bc_loss": float(getattr(closure, "bc_loss").cpu()),
                **evals,
            }
        )
    curve = MODULE_DIRS["pde"] / "curves" / f"{run_id}.csv"
    pd.DataFrame(curves).to_csv(curve, index=False)
    final = pde_eval(model, x_eval)
    final.update(
        {
            "params": count_params(model),
            "elapsed_sec": time.time() - start,
            "curve_file": str(curve),
            "test_rmse": math.sqrt(final["l2_sq"]),
            "train_rmse": math.sqrt(final["l2_sq"]),
            "final_width": width_to_str(width),
        }
    )
    return model, final


def run_pde(completed: set[str], args: argparse.Namespace) -> None:
    dynamic_specs = [
        ("KAN", [2, 10, 1], 5, "silu"),
        ("MLP", [2, 10, 1], None, "silu"),
        ("MLP", [2, 100, 100, 100, 1], None, "silu"),
    ]
    for kind, width, grid, activation in dynamic_specs:
        run_spec = {
            "task": "pde_dynamics",
            "model_family": kind,
            "width": width,
            "grid": grid,
            "activation": activation,
            "seed": 0,
            "steps": PDE_STEPS,
            "n_i": 10000,
            "n_b": 800,
            "alpha": 0.01,
        }

        def train(run_id: str, kind: str = kind, width: list[int] = width, grid: int | None = grid, activation: str = activation) -> dict[str, Any]:
            _, metrics = fit_pde_model(kind, width, 0, run_id, grid=grid, activation=activation, steps=PDE_STEPS)
            return metrics

        run_training("pde", run_spec, train, completed, resume=args.resume, stop_on_error=args.stop_on_error)

    for width_hidden in [5, 7, 10]:
        for grid in [5, 10, 20]:
            width = [2, width_hidden, 1]
            run_spec = {
                "task": "pde_scaling",
                "model_family": "KAN",
                "width": width,
                "grid": grid,
                "seed": 0,
                "steps": PDE_STEPS,
                "n_i": 10000,
                "n_b": 800,
                "alpha": 0.01,
            }

            def train(run_id: str, width: list[int] = width, grid: int = grid) -> dict[str, Any]:
                _, metrics = fit_pde_model("KAN", width, 0, run_id, grid=grid, steps=PDE_STEPS)
                return metrics

            run_training("pde", run_spec, train, completed, resume=args.resume, stop_on_error=args.stop_on_error)

    for depth in [2, 3, 4, 5]:
        for hidden in [10, 20, 50, 100]:
            width = [2] + [hidden] * (depth - 1) + [1]
            run_spec = {
                "task": "pde_scaling",
                "model_family": "MLP",
                "width": width,
                "depth": depth,
                "hidden_width": hidden,
                "activation": "silu",
                "seed": 0,
                "steps": PDE_STEPS,
                "n_i": 10000,
                "n_b": 800,
                "alpha": 0.01,
            }

            def train(run_id: str, width: list[int] = width) -> dict[str, Any]:
                _, metrics = fit_pde_model("MLP", width, 0, run_id, activation="silu", steps=PDE_STEPS)
                return metrics

            run_training("pde", run_spec, train, completed, resume=args.resume, stop_on_error=args.stop_on_error)
    export_module_csvs("pde")
    save_pde_plots()


def save_pde_plots() -> None:
    paths = list((MODULE_DIRS["pde"] / "curves").glob("*.csv"))
    if not paths:
        return
    for metric, name in [("l2_sq", "L2 squared"), ("h1_sq", "H1 squared")]:
        plt.figure(figsize=(8, 5))
        for path in paths:
            df = pd.read_csv(path)
            if "pde_dynamics" in path.stem or True:
                plt.plot(df["step"], df[metric], alpha=0.55, label=path.stem[:10])
        plt.yscale("log")
        plt.xlabel("LBFGS step")
        plt.ylabel(name)
        plt.title(f"Figure 3.3 PDE {name} dynamics")
        plt.tight_layout()
        plt.savefig(MODULE_DIRS["pde"] / "figures" / f"pde_{metric}_dynamics.png", dpi=220)
        plt.close()


def run_continual(completed: set[str], args: argparse.Namespace) -> None:
    run_spec = {
        "task": "five_gaussian_peaks",
        "model_family": "KAN",
        "width": [1, 1],
        "grid": 200,
        "k": 3,
        "steps_per_phase": 100,
        "n_peak": 5,
        "n_num_per_peak": 100,
        "seed": 0,
    }

    def train(run_id: str) -> dict[str, Any]:
        return train_continual_kan(run_id)

    run_training("continual", run_spec, train, completed, resume=args.resume, stop_on_error=args.stop_on_error)

    run_spec_mlp = {
        "task": "five_gaussian_peaks",
        "model_family": "MLP",
        "width": [1, 100, 100, 1],
        "activation": "silu",
        "steps_per_phase": 100,
        "n_peak": 5,
        "n_num_per_peak": 100,
        "seed": 0,
        "architecture_source": "paper_unspecified_global_activation_baseline",
    }

    def train_mlp(run_id: str) -> dict[str, Any]:
        return train_continual_mlp(run_id)

    run_training("continual", run_spec_mlp, train_mlp, completed, resume=args.resume, stop_on_error=args.stop_on_error)
    export_module_csvs("continual")
    save_continual_plot()


def continual_data() -> dict[str, Any]:
    n_peak = 5
    n_num_per_peak = 100
    n_sample = n_peak * n_num_per_peak
    x_grid = torch.linspace(-1, 1, steps=n_sample, device=DEVICE)
    centers = 2 / n_peak * (np.arange(n_peak) - n_peak / 2 + 0.5)
    x_sample = torch.stack([torch.linspace(-1 / n_peak, 1 / n_peak, steps=n_num_per_peak, device=DEVICE) + float(center) for center in centers]).reshape(-1)
    y_grid = torch.zeros_like(x_grid)
    y_sample = torch.zeros_like(x_sample)
    for center in centers:
        y_grid += torch.exp(-((x_grid - float(center)) ** 2) * 300)
        y_sample += torch.exp(-((x_sample - float(center)) ** 2) * 300)
    return {"n_peak": n_peak, "n_num_per_peak": n_num_per_peak, "x_grid": x_grid, "x_sample": x_sample, "y_grid": y_grid, "y_sample": y_sample, "centers": centers}


def region_rmse_matrix(preds: list[np.ndarray], data: dict[str, Any]) -> np.ndarray:
    n_peak = data["n_peak"]
    n_num = data["n_num_per_peak"]
    y_true = data["y_grid"].detach().cpu().numpy()
    x_grid = data["x_grid"].detach().cpu().numpy()
    mat = np.zeros((len(preds), n_peak))
    centers = data["centers"]
    for phase, pred in enumerate(preds):
        for j, center in enumerate(centers):
            mask = np.abs(x_grid - center) <= 1 / n_peak
            mat[phase, j] = float(np.sqrt(np.mean((pred[mask] - y_true[mask]) ** 2)))
    return mat


def train_continual_kan(run_id: str) -> dict[str, Any]:
    data = continual_data()
    model = make_kan(
        [1, 1],
        200,
        0,
        run_id,
        noise_scale=0.1,
        sp_trainable=False,
        sb_trainable=False,
        base_fun="zero",
        save_act=True,
    )
    preds: list[np.ndarray] = []
    rows = []
    start = time.time()
    for phase in range(data["n_peak"]):
        a = phase * data["n_num_per_peak"]
        b = (phase + 1) * data["n_num_per_peak"]
        dataset = {
            "train_input": data["x_sample"][a:b, None],
            "train_label": data["y_sample"][a:b, None],
            "test_input": data["x_sample"][a:b, None],
            "test_label": data["y_sample"][a:b, None],
        }
        result = model.fit(dataset, opt="LBFGS", steps=100, update_grid=False, log=20)
        with torch.no_grad():
            pred = model(data["x_grid"][:, None]).detach().cpu().numpy()[:, 0]
        preds.append(pred)
        rows.extend({"run_id": run_id, "phase": phase, "step": i, "train_rmse": float(tr), "test_rmse": float(te)} for i, (tr, te) in enumerate(zip(result["train_loss"], result["test_loss"])))
    pd.DataFrame(rows).to_csv(MODULE_DIRS["continual"] / "curves" / f"{run_id}.csv", index=False)
    np.save(MODULE_DIRS["continual"] / f"{run_id}_predictions.npy", np.stack(preds))
    mat = region_rmse_matrix(preds, data)
    pd.DataFrame(mat).to_csv(MODULE_DIRS["continual"] / f"{run_id}_region_rmse_matrix.csv", index=False)
    forgetting = mat[-1] - np.minimum.accumulate(mat, axis=0)[-1]
    pd.DataFrame({"peak": list(range(5)), "forgetting_rmse": forgetting}).to_csv(MODULE_DIRS["continual"] / f"{run_id}_forgetting.csv", index=False)
    final_rmse = float(np.sqrt(np.mean((preds[-1] - data["y_grid"].detach().cpu().numpy()) ** 2)))
    return {"params": count_params(model), "train_rmse": final_rmse, "test_rmse": final_rmse, "elapsed_sec": time.time() - start, "region_rmse_matrix": str(MODULE_DIRS["continual"] / f"{run_id}_region_rmse_matrix.csv")}


def train_continual_mlp(run_id: str) -> dict[str, Any]:
    data = continual_data()
    model = SimpleMLP([1, 100, 100, 1], "silu", 0).to(DEVICE)
    preds: list[np.ndarray] = []
    rows = []
    start = time.time()
    for phase in range(data["n_peak"]):
        a = phase * data["n_num_per_peak"]
        b = (phase + 1) * data["n_num_per_peak"]
        dataset = {
            "train_input": data["x_sample"][a:b, None],
            "train_label": data["y_sample"][a:b, None],
            "test_input": data["x_sample"][a:b, None],
            "test_label": data["y_sample"][a:b, None],
        }
        optimizer = LBFGS(model.parameters(), lr=1, history_size=10, line_search_fn="strong_wolfe", tolerance_grad=1e-32, tolerance_change=1e-32, tolerance_ys=1e-32)
        for step in range(100):
            def closure() -> torch.Tensor:
                optimizer.zero_grad()
                loss = torch.mean((model(dataset["train_input"]) - dataset["train_label"]) ** 2)
                loss.backward()
                return loss

            optimizer.step(closure)
            with torch.no_grad():
                tr = tensor_rmse(model(dataset["train_input"]), dataset["train_label"])
                te = tensor_rmse(model(dataset["test_input"]), dataset["test_label"])
            rows.append({"run_id": run_id, "phase": phase, "step": step, "train_rmse": tr, "test_rmse": te})
        with torch.no_grad():
            pred = model(data["x_grid"][:, None]).detach().cpu().numpy()[:, 0]
        preds.append(pred)
    pd.DataFrame(rows).to_csv(MODULE_DIRS["continual"] / "curves" / f"{run_id}.csv", index=False)
    np.save(MODULE_DIRS["continual"] / f"{run_id}_predictions.npy", np.stack(preds))
    mat = region_rmse_matrix(preds, data)
    pd.DataFrame(mat).to_csv(MODULE_DIRS["continual"] / f"{run_id}_region_rmse_matrix.csv", index=False)
    forgetting = mat[-1] - np.minimum.accumulate(mat, axis=0)[-1]
    pd.DataFrame({"peak": list(range(5)), "forgetting_rmse": forgetting}).to_csv(MODULE_DIRS["continual"] / f"{run_id}_forgetting.csv", index=False)
    final_rmse = float(np.sqrt(np.mean((preds[-1] - data["y_grid"].detach().cpu().numpy()) ** 2)))
    return {"params": count_params(model), "train_rmse": final_rmse, "test_rmse": final_rmse, "elapsed_sec": time.time() - start, "region_rmse_matrix": str(MODULE_DIRS["continual"] / f"{run_id}_region_rmse_matrix.csv")}


def save_continual_plot() -> None:
    data = continual_data()
    files = list(MODULE_DIRS["continual"].glob("*_predictions.npy"))
    if not files:
        return
    x = data["x_grid"].detach().cpu().numpy()
    y = data["y_grid"].detach().cpu().numpy()
    fig, axes = plt.subplots(len(files), 5, figsize=(15, 2.5 * len(files)), squeeze=False)
    for r, file in enumerate(files):
        preds = np.load(file)
        for phase in range(5):
            ax = axes[r, phase]
            ax.plot(x, y, color="black", alpha=0.15)
            ax.plot(x, preds[phase], color="black", linewidth=1)
            ax.set_xlim(-1, 1)
            ax.set_ylim(-0.2, 1.4)
            ax.set_title(f"{file.stem[:8]} P{phase+1}", fontsize=8)
    plt.tight_layout()
    plt.savefig(MODULE_DIRS["continual"] / "figures" / "fig34_continual_predictions.png", dpi=220)
    plt.close()


def fig41_specs() -> list[dict[str, Any]]:
    return [
        {"task": "multiplication_xy", "n_var": 2, "ranges": [[-1, 1], [-1, 1]], "width": [2, 5, 1], "fn": lambda x: x[:, [0]] * x[:, [1]], "lib": ["x", "x^2"]},
        {"task": "division_x_over_y", "n_var": 2, "ranges": [[0.5, 2], [0.5, 2]], "width": [2, 5, 1], "fn": lambda x: x[:, [0]] / x[:, [1]], "lib": ["x", "log", "exp"]},
        {"task": "special_exp_j0_y2", "n_var": 2, "ranges": [[-1, 1], [-1, 1]], "width": [2, 5, 1], "fn": lambda x: torch.exp(torch.special.bessel_j0(20 * x[:, [0]]) + x[:, [1]] ** 2), "lib": ["x", "x^2", "exp"]},
        {"task": "phase_transition_quartic", "n_var": 3, "ranges": [[-1, 1], [-1, 1], [-1, 1]], "width": [3, 5, 1], "fn": lambda x: torch.tanh(5 * (x[:, [0]] ** 4 + x[:, [1]] ** 4 + x[:, [2]] ** 4 - 1)), "lib": ["x", "x^4", "tanh"]},
        {"task": "deeper_distance", "n_var": 4, "ranges": [[-1, 1]] * 4, "width": [4, 3, 3, 1], "fn": lambda x: torch.sqrt((x[:, [0]] - x[:, [1]]) ** 2 + (x[:, [2]] - x[:, [3]]) ** 2 + 1e-8), "lib": ["x", "x^2", "sqrt"]},
    ]


def decimal_dataset(seed: int = 0) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    def make(num: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = rng.random((num, 1)).astype(np.float32)
        digit = np.floor(10 * x[:, 0]).astype(int)
        digit = np.clip(digit, 0, 9)
        y = np.zeros((num, 10), dtype=np.float32)
        y[np.arange(num), digit] = 1.0
        return torch.tensor(x, device=DEVICE), torch.tensor(y, device=DEVICE)
    tr_x, tr_y = make(TRAIN_NUM)
    te_x, te_y = make(TEST_NUM)
    return {"train_input": tr_x, "train_label": tr_y, "test_input": te_x, "test_label": te_y}


def run_fig41(completed: set[str], args: argparse.Namespace) -> None:
    for spec in fig41_specs():
        dataset = make_torch_dataset(spec["fn"], spec["n_var"], spec["ranges"], seed=0)
        run_spec = {
            "task": spec["task"],
            "model_family": "KAN_prune_symbolic",
            "width": spec["width"],
            "seed": 0,
            "grids": PAPER_GRIDS,
            "steps_per_grid": PAPER_STEPS_PER_GRID,
            "symbolic_lib": spec["lib"],
        }

        def train(run_id: str, spec: dict[str, Any] = spec, dataset: dict[str, torch.Tensor] = dataset) -> dict[str, Any]:
            curve = MODULE_DIRS["fig41"] / "curves" / f"{run_id}.csv"
            model, metrics = fit_kan_schedule(
                dataset,
                spec["width"],
                PAPER_GRIDS,
                PAPER_STEPS_PER_GRID,
                0,
                run_id,
                lamb=1e-3,
                prune_after=True,
                curve_path=curve,
            )
            save_model_plot(model, dataset, MODULE_DIRS["fig41"] / "figures" / f"{run_id}_pruned.png")
            sym_path = MODULE_DIRS["fig41"] / f"{run_id}_symbolic.txt"
            try:
                model.auto_symbolic(lib=spec["lib"], verbose=0)
                formula = model.symbolic_formula()[0]
                sym_path.write_text(str(formula), encoding="utf-8")
                metrics["symbolic_formula_file"] = str(sym_path)
            except Exception as exc:
                sym_path.write_text(f"symbolic extraction failed: {exc!r}\n", encoding="utf-8")
                metrics["symbolic_formula_file"] = str(sym_path)
                metrics["symbolic_error"] = repr(exc)
            return metrics

        run_training("fig41", run_spec, train, completed, resume=args.resume, stop_on_error=args.stop_on_error)

    dataset = decimal_dataset(seed=0)
    run_spec = {
        "task": "first_decimal_digit_one_hot",
        "model_family": "KAN_multiclass_regression",
        "width": [1, 10],
        "seed": 0,
        "grid": 100,
        "steps": 1000,
    }

    def train_decimal(run_id: str) -> dict[str, Any]:
        model = make_kan([1, 10], 100, 0, run_id, save_act=True)
        result = model.fit(dataset, opt="LBFGS", steps=1000, lamb=1e-3, log=100)
        curve = MODULE_DIRS["fig41"] / "curves" / f"{run_id}.csv"
        pd.DataFrame({"run_id": run_id, "step": range(len(result["train_loss"])), "train_rmse": result["train_loss"], "test_rmse": result["test_loss"]}).to_csv(curve, index=False)
        save_model_plot(model, dataset, MODULE_DIRS["fig41"] / "figures" / f"{run_id}.png")
        metrics = evaluate_regression(model, dataset)
        metrics.update({"params": count_params(model), "curve_file": str(curve), "final_width": width_to_str(plain_width(model.width))})
        with torch.no_grad():
            pred = model(dataset["test_input"]).argmax(dim=1)
            true = dataset["test_label"].argmax(dim=1)
        metrics["test_accuracy"] = float((pred == true).float().mean().cpu())
        return metrics

    run_training("fig41", run_spec, train_decimal, completed, resume=args.resume, stop_on_error=args.stop_on_error)
    export_module_csvs("fig41")


def contrastive_dataset(seed: int, train_num: int = 500, test_num: int = 500) -> dict[str, torch.Tensor]:
    set_seed(seed)

    def generate(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch = x.shape[0]
        x = x.clone()
        x[:, 2] = torch.exp(torch.sin(torch.pi * x[:, 0]) + x[:, 1] ** 2)
        x[:, 4] = x[:, 3] ** 3

        def corrupt(tensor: torch.Tensor) -> torch.Tensor:
            y = tensor.clone()
            for i in range(y.shape[1]):
                y[:, i] = y[:, i][torch.randperm(y.shape[0])]
            return y

        x_cor = corrupt(x)
        x_all = torch.cat([x, x_cor], dim=0)
        y_all = torch.cat([torch.ones(batch), torch.zeros(batch)], dim=0)[:, None]
        return x_all.to(DEVICE), y_all.to(DEVICE)

    x = torch.rand(train_num, 6) * 2 - 1
    train_x, train_y = generate(x)
    x = torch.rand(test_num, 6) * 2 - 1
    test_x, test_y = generate(x)
    return {"train_input": train_x, "train_label": train_y, "test_input": test_x, "test_label": test_y}


def run_fig42(completed: set[str], args: argparse.Namespace) -> None:
    for seed in [0, 2024]:
        dataset = contrastive_dataset(seed)
        run_spec = {
            "task": "unsupervised_6d_contrastive",
            "model_family": "KAN_gaussian_last_activation",
            "width": [6, 1, 1],
            "grid": 3,
            "k": 3,
            "seed": seed,
            "steps": 50,
            "lamb": 0.002,
            "lamb_entropy": 10.0,
            "lamb_coef": 1.0,
            "relation_x3": "exp(sin(pi*x1)+x2^2)",
            "relation_x5": "x4^3",
        }

        def train(run_id: str, seed: int = seed, dataset: dict[str, torch.Tensor] = dataset) -> dict[str, Any]:
            model = make_kan([6, 1, 1], 3, seed, run_id, save_act=True)
            model.fix_symbolic(1, 0, 0, "gaussian", fit_params_bool=False)
            result = model.fit(dataset, opt="LBFGS", steps=50, lamb=0.002, lamb_entropy=10.0, lamb_coef=1.0, log=10)
            curve = MODULE_DIRS["fig42"] / "curves" / f"{run_id}.csv"
            pd.DataFrame({"run_id": run_id, "step": range(len(result["train_loss"])), "train_rmse": result["train_loss"], "test_rmse": result["test_loss"]}).to_csv(curve, index=False)
            save_model_plot(model, dataset, MODULE_DIRS["fig42"] / "figures" / f"{run_id}.png")
            metrics = evaluate_regression(model, dataset)
            metrics.update({"params": count_params(model), "curve_file": str(curve), "final_width": width_to_str(plain_width(model.width))})
            try:
                model.attribute()
                metrics["input_scores"] = json.dumps(model.node_scores[0].detach().cpu().tolist())
            except Exception as exc:
                metrics["input_scores_error"] = repr(exc)
            return metrics

        run_training("fig42", run_spec, train, completed, resume=args.resume, stop_on_error=args.stop_on_error)
    export_module_csvs("fig42")


def build_special_summary() -> None:
    df = read_module_rows("special")
    if df.empty:
        return
    rows = []
    for task, sub in df.groupby("task"):
        row = {"task": task}
        for family in ["KAN_table_minimal", "KAN_table_best", "KAN_unpruned", "KAN_pruned_lamb_1e-2", "KAN_pruned_lamb_1e-3", "MLP"]:
            fam = sub[sub["model_family"] == family]
            if not fam.empty:
                best = fam.sort_values("test_rmse").iloc[0]
                row[f"{family}_test_rmse"] = best["test_rmse"]
                row[f"{family}_params"] = best["params"]
                row[f"{family}_width"] = best.get("final_width", best.get("width"))
        rows.append(row)
    pd.DataFrame(rows).to_csv(MODULE_DIRS["special"] / "table1_reproduced_summary.csv", index=False)


def build_feynman_summary() -> None:
    df = read_module_rows("feynman")
    if df.empty:
        return
    rows = []
    for eq, sub in df.groupby("equation"):
        row = {"equation": eq, "paper_equation": FEYNMAN_PAPER_NAME.get(eq, eq)}
        for family in ["KAN_human", "KAN_unpruned", "KAN_pruned_lamb_1e-2", "KAN_pruned_lamb_1e-3", "MLP"]:
            fam = sub[sub["model_family"] == family]
            if not fam.empty:
                best = fam.sort_values("test_rmse").iloc[0]
                row[f"{family}_test_rmse"] = best["test_rmse"]
                row[f"{family}_params"] = best["params"]
                row[f"{family}_width"] = best.get("final_width", best.get("width"))
                if family == "KAN_human":
                    row["human_input_dim_adjusted"] = bool(best.get("input_dim_adjusted", False))
        rows.append(row)
    pd.DataFrame(rows).to_csv(MODULE_DIRS["feynman"] / "table2_or_3_reproduced_summary.csv", index=False)


def write_manifest(args: argparse.Namespace) -> None:
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "project_dir": str(PROJECT_DIR),
        "pykan_dir": str(PYKAN_DIR),
        "python": sys.executable,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(DEVICE),
        "args": vars(args),
        "modules": list(MODULE_DIRS.keys()),
        "scope": "Round3 full reproduction excluding only custom dataset transfer, Knot theory, and Anderson localization.",
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=["all"], choices=["all", "fig31", "fig23", "special", "feynman", "pde", "continual", "fig41", "fig42"])
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", action="store_false", dest="resume")
    parser.add_argument("--stop-on-error", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    write_manifest(args)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    log("Round3 full reproduction started")
    log(f"python={sys.executable}")
    log(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()} threads={torch.get_num_threads()}")
    selected = list(MODULE_DIRS.keys()) if "all" in args.only else args.only
    completed = read_completed()
    log(f"resume={args.resume} completed_runs={len(completed)} selected={selected}")

    runners = {
        "fig31": run_fig31,
        "fig23": run_fig23,
        "special": run_special,
        "feynman": run_feynman,
        "pde": run_pde,
        "continual": run_continual,
        "fig41": run_fig41,
        "fig42": run_fig42,
    }
    for module in selected:
        log(f"MODULE START {module}")
        runners[module](completed, args)
        export_module_csvs(module)
        log(f"MODULE DONE {module}")
    for module in selected:
        export_module_csvs(module)
    log("Round3 full reproduction completed")


if __name__ == "__main__":
    main()
