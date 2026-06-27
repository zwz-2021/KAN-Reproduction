# Round3 Full Reproduction Methodology

Source inputs:
- Paper PDF in the project folder, extracted to `KAN_pdf_text_pdfplumber.txt` and `KAN_pdf_tables_pdfplumber.tsv`.
- Official pykan source in `pykan/`.
- User-supplied final scope document `完整复现.md`.

Round3 scope follows `完整复现.md` and excludes only the parts explicitly excluded there:
- no custom/user dataset transfer experiment;
- no Knot theory reproduction;
- no Anderson localization reproduction.

Everything below is in scope and must be run at paper scale, not as a smoke test or reduced run.

## Figure 3.1 Toy Function Fitting

Run all five toy functions:
1. `f(x)=J0(20x)`.
2. `f(x,y)=exp(sin(pi*x)+y^2)`.
3. `f(x,y)=x*y`.
4. `f(x_1,...,x_100)=exp(mean_i sin^2(pi*x_i/2))`.
5. `f(x1,x2,x3,x4)=exp((sin(pi*(x1^2+x2^2))+sin(pi*(x3^2+x4^2)))/2)`.

Paper schedule:
- KAN grid schedule `G={3,5,10,20,50,100,200,500,1000}`.
- 200 LBFGS steps at each grid, total 1800 steps.
- MLP baselines are trained for 1800 LBFGS steps.
- Save all runs and Pareto frontiers.

KAN shapes from the PDF text/figure:
- `J0(20x)`: `[1,1]`.
- `exp(sin(pi*x)+y^2)`: `[2,1,1]`.
- `x*y`: `[2,2,1]`.
- 100D function: `[100,1,1]`.
- 4D composition: paper text contains both `[4,4,2,1]` and a later comparison of depth-3 `[4,2,2,1]` against depth-2 `[4,9,1]`; Round3 runs all three to avoid silently dropping a paper-listed architecture.

## Figure 2.3 Grid Extension

Task:
- `f(x,y)=exp(sin(pi*x)+y^2)`.
- KAN shapes `[2,5,1]` and `[2,1,1]`.
- Initial grid `G=3`, increase every 200 LBFGS steps through `G={3,5,10,20,50,100,200,500,1000}`.
- Training samples: 1000, test samples: 1000.
- Save per-grid train/test RMSE and median squared residuals.

## Figure 3.2 and Table 1 Special Functions

Run all 15 scipy special functions listed in Table 1:
- `ellipj(x,y)`
- `ellipkinc(x,y)`
- `ellipeinc(x,y)`
- `jv(x,y)`
- `yv(x,y)`
- `kv(x,y)`
- `iv(x,y)`
- `lpmv(0,x,y)`
- `lpmv(1,x,y)`
- `lpmv(2,x,y)`
- `sph_harm(0,1,x,y)`
- `sph_harm(1,1,x,y)`
- `sph_harm(0,2,x,y)`
- `sph_harm(1,2,x,y)`
- `sph_harm(2,2,x,y)`

Paper schedule:
- KAN grid schedule `G={3,5,10,20,50,100,200}`, 200 LBFGS steps at each grid.
- Unpruned KAN: fixed width 5, depths `{2,3,4,5,6}`.
- Pruned KAN: train fixed-shape KANs with sparsification `lambda in {1e-2,1e-3}`, then prune.
- MLP: width in `{5,100}`, depths `{2,3,4,5,6}`.
- Three random seeds per hyperparameter combination.
- Save all runs and Pareto frontiers.

Implementation conventions needed because the PDF does not list sampling domains:
- Use valid real-valued mathematical domains for each scipy API to avoid undefined/NaN labels.
- For complex-valued `sph_harm`, fit the real component, matching the paper's real-valued RMSE tables.
- For `ellipj`, fit the first returned component `sn`.

## Table 2 and Appendix D Feynman

Run all 27 equations in Table 2 using `kan.feynman.get_feynman_dataset` from the official pykan source:
- `I.6.20`, `I.6.20b`, `I.9.18`, `I.12.11`, `I.13.12`, `I.15.3x`, `I.16.6`, `I.18.4`, `I.26.2`, `I.27.6`, `I.29.16`, `I.30.3`, `I.30.5`, `I.37.4`, `I.40.1`, `I.44.4`, `I.50.26`, `II.2.42`, `II.6.15a`, `II.11.17`, `II.11.27`, `II.35.18`, `II.36.38`, `II.38.3`, `III.9.52`, `III.10.19`, `III.17.37`.

Paper schedule:
- Human-constructed KAN shapes from Table 2.
- Unpruned KAN: fixed width 5, depths `{2,3,4,5,6}`.
- Pruned KAN: fixed-shape KANs with sparsification `lambda in {1e-2,1e-3}`, then pruning.
- MLP: run fixed width 5 from the PDF text and fixed width 20 from `完整复现.md`, depths `{2,3,4,5,6}`, activations `{Tanh, ReLU, SiLU}`.
- KAN grid schedule `G={3,5,10,20,50,100,200}`, 200 LBFGS steps at each grid.
- Three random seeds per hyperparameter combination.
- Save all runs, Pareto frontiers, and method-wise best/minimal summaries.

Implementation convention:
- The local official `pykan/kan/feynman.py` helper is used as the formula/data generator for the 27 canonical equations. A few PDF Table 2 "dimensionless formula" human shapes have input dimensions that differ from the helper's actual formula dimensions. In those cases, Round3 records the PDF human shape and trains an input-dimension-adjusted shape, with `input_dim_adjusted=True` in the output row.

## Figure 3.3 PDE

Poisson PINN task from the PDF:
- Domain `[-1,1]^2`.
- Boundary condition `u=0`.
- True solution `u=sin(pi*x)*sin(pi*y^2)`.
- Source term `f=-(pi^2)*(1+4*y^2)*sin(pi*x)*sin(pi*y^2)+2*pi*sin(pi*x)*cos(pi*y^2)`.
- Interior samples `n_i=10000`, boundary samples `n_b=800`, `alpha=0.01`.
- Report L2 squared and H1 squared errors.
- Training-dynamics curves for `KAN [2,10,1]`, `MLP [2,10,1]`, and `MLP [2,100,100,100,1]`.
- Scaling curves for KAN `[2,5,1]`, `[2,7,1]`, `[2,10,1]` and MLP depths `{2,3,4,5}`.

## Figure 3.4 Continual Learning

Use the official pykan continual-learning construction:
- `n_peak=5`, `n_num_per_peak=100`, `n_sample=500`.
- Centers `[-0.8,-0.4,0,0.4,0.8]`.
- Target is the sum of five Gaussian peaks with coefficient `300`.
- KAN: `KAN(width=[1,1], grid=200, k=3, noise_scale=0.1, sp_trainable=False, sb_trainable=False, base_fun='zero')`.
- Train 100 LBFGS steps per peak with `update_grid=False`.
- Save phase-wise predictions, region RMSE matrix, and forgetting matrix.

## Figure 4.1 Supervised Interpretability

Run all six symbolic tasks from Figure 4.1:
- multiplication `f(x,y)=x*y`, `[2,5,1] -> [2,2,1]`.
- division on positive inputs `f(x,y)=x/y`, `[2,5,1] -> [2,1,1]`.
- first-decimal-digit one-hot classification on `[0,1]`.
- special function `f(x,y)=exp(J0(20x)+y^2)`.
- phase transition `f(x1,x2,x3)=tanh(5*(x1^4+x2^4+x3^4-1))`.
- deeper composition `f(x1,x2,x3,x4)=sqrt((x1-x2)^2+(x3-x4)^2)`, `[4,3,3,1] -> [4,2,1,1]`.

Save KAN plots before/after pruning and symbolic suggestions/formulas where the pykan API can produce them.

## Figure 4.2 Unsupervised Toy Dataset

Use the 6D toy relation from the paper text and official `Example_12`:
- `(x1,x2,x3)` dependent with `x3=exp(sin(pi*x1)+x2^2)`.
- `(x4,x5)` dependent with `x5=x4^3`.
- `x6` independent.
- Positive samples are true data; negative samples are created by feature-wise permutation.
- Last KAN activation fixed to `gaussian`.
- Run seeds `0` and `2024` as in the paper.
- Save relation plots and saliency summaries.
