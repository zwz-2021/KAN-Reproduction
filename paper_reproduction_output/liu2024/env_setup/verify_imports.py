import importlib
import sys


if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


PACKAGES = [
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


def main():
    failed = []
    for package in PACKAGES:
        try:
            module = importlib.import_module(package)
            version = getattr(module, "__version__", "unknown")
            print(f"PASS {package} {version}")
        except Exception as exc:
            print(f"FAIL {package}: {exc}")
            failed.append(package)

    if failed:
        print(f"FAILED {len(failed)} package(s): {', '.join(failed)}")
        raise SystemExit(1)

    print(f"All {len(PACKAGES)} packages imported successfully.")


if __name__ == "__main__":
    main()
