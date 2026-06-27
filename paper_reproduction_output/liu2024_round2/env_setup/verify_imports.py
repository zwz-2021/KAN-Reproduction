import importlib
import json
import platform
import sys
from pathlib import Path


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[4]
PYKAN = ROOT / "pykan"
if str(PYKAN) not in sys.path:
    sys.path.insert(0, str(PYKAN))

packages = [
    "torch",
    "numpy",
    "matplotlib",
    "sklearn",
    "sympy",
    "pandas",
    "tqdm",
    "yaml",
    "seaborn",
    "scipy",
    "kan",
]

results = {}
failed = []
for pkg in packages:
    try:
        mod = importlib.import_module(pkg)
        version = getattr(mod, "__version__", "unknown")
        origin = getattr(mod, "__file__", "builtin")
        results[pkg] = {"status": "ok", "version": version, "origin": origin}
        print(f"OK {pkg} {version} {origin}")
    except Exception as exc:
        failed.append(pkg)
        results[pkg] = {"status": "failed", "error": repr(exc)}
        print(f"FAILED {pkg}: {exc}")

try:
    import torch

    results["torch_cuda_available"] = bool(torch.cuda.is_available())
except Exception as exc:
    results["torch_cuda_available"] = f"unavailable: {exc!r}"

results["python"] = sys.version
results["platform"] = platform.platform()
results["project_root"] = str(ROOT)
results["pykan_source_path_expected"] = str(PYKAN)

print(json.dumps(results, indent=2, ensure_ascii=False))
if failed:
    raise SystemExit(1)
