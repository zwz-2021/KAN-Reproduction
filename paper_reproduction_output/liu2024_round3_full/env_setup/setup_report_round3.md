# Round3 Environment Setup Report

Command environment:
- Workspace: `E:/MyKnowledgeBase/01_Projects/Deep_Learning/KAN`.
- Python environment: `conda activate kan`.
- Python executable observed through `conda run -n kan`: `E:/miniconda3/envs/kan/python.exe`.

Python packages observed:
- PyTorch: `2.2.2+cpu`.
- CUDA available inside this environment: `False`.
- NumPy: `1.24.4`.
- SciPy: `1.13.1`.
- Matplotlib: `3.6.2`.
- Pandas: `2.0.1`.
- pykan import path: `E:/MyKnowledgeBase/01_Projects/Deep_Learning/KAN/pykan/kan/__init__.py`.

Hardware observed:
- System: LENOVO 82XV.
- RAM: 16961822720 bytes.
- CPU: 13th Gen Intel(R) Core(TM) i5-13500H, 12 cores, 16 logical processors.
- GPU present: NVIDIA GeForce RTX 4050 Laptop GPU, driver 32.0.15.6094.

Important note:
- The active `kan` environment uses CPU-only PyTorch, so Round3 executes on CPU even though the machine has an NVIDIA GPU. This is recorded as an environment fact, not as an experimental simplification.

Reproduction mode:
- Full paper-scale reproduction as described in `完整复现.md`.
- No smoke-test-only, reduced-size, reduced-step, or subset reproduction is used for final results.
- The driver is resumable and writes each completed model run to disk immediately.
