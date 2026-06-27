# Round 1 Gap Analysis

- Round 1 dir: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\reproduction\paper_reproduction_output\liu2024`

| Paper claim | Round 1 status | Round 2 action |
|---|---|---|
| Figure 3.1 toy function fitting and KAN/MLP Pareto | Only 2 toy functions with small scaled sweep | Expanded to 5 CPU-safe toy functions with at least 3 KAN and 2 MLP configs each |
| Grid extension with longer refinement schedule | G=3,5,10,20,50 with 20 steps/grid | Run G=3,5,10,20,50,100 with 40 steps/grid and full curves |
| Special functions table | Not run | Run 3 representative scipy/torch special functions |
| Feynman_no_units table | Not run | Run 3 verified equations from pykan feynman helper with KAN, pruned KAN, MLP |
| Poisson PDE KAN vs MLP | Not run | Run simplified 2D Poisson PINN with KAN and MLP |
| Unsupervised relation discovery toy | Not run | Run positive/corrupted-negative 6D relation toy with 2 seeds |
| Knot theory supervised/unsupervised examples | Not run | Document not_run because local pykan examples require missing knot_data.csv |
| Anderson localization / GAAM / MAAM physics data | Not run | Document not_run because no local official data or minimal script was detected |
