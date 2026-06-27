# Round3 Resource Map

## Local Inputs

- Paper PDF: project root PDF used for extracted text/tables and rendered page checks.
- Scope document: `E:/MyKnowledgeBase/01_Projects/Deep_Learning/KAN/完整复现.md`.
- pykan source: `E:/MyKnowledgeBase/01_Projects/Deep_Learning/KAN/pykan`.
- Round1/Round2 reports: used only as historical context; Round3 writes into a separate output tree.

## Extracted Paper Artifacts

- `paper_reading/KAN_pdf_text_pdfplumber.txt`: full text extracted from the PDF.
- `paper_reading/KAN_pdf_tables_pdfplumber.tsv`: extracted PDF tables.
- `paper_reading/rendered_pages/page_14.png`: Figure 3.1 and toy fitting settings.
- `paper_reading/rendered_pages/page_20.png`: Figure 4.1 formulas and first supervised toy descriptions.
- `paper_reading/rendered_pages/page_21.png`: Figure 4.2 setup text.

## Official pykan References Used

- `pykan/docs/Example/Example_1_function_fitting.rst`: grid extension example.
- `pykan/docs/Example/Example_3_deep_formula.rst`: 4D deep composition example.
- `pykan/docs/Example/Example_5_special_functions.rst`: Bessel/special-function fitting example.
- `pykan/docs/Example/Example_6_PDE_interpretation.rst`: PDE interpretability tutorial context.
- `pykan/docs/Example/Example_7_PDE_accuracy.rst`: PINN implementation pattern.
- `pykan/docs/Example/Example_8_continual_learning.rst`: exact continual-learning toy data generation.
- `pykan/docs/Example/Example_10_relativity-addition.rst`: symbolic rapidity example.
- `pykan/docs/Example/Example_12_unsupervised_learning.rst`: unsupervised toy implementation.
- `pykan/docs/Example/Example_13_phase_transition.rst`: phase-transition context.
- `pykan/kan/feynman.py`: canonical Feynman formulas and sampling ranges.
- `pykan/kan/MultKAN.py`: KAN fitting, refinement, pruning, plotting, and symbolic API.
- `pykan/kan/utils.py`: `create_dataset` and symbolic function library.
- `pykan/kan/MLP.py`: checked but not used for activation sweeps because its constructor ignores the `act` argument and always uses SiLU.

## Output Tree

- `fig31_toy_scaling/`: Figure 3.1 metrics, Pareto fronts, and figures.
- `fig23_grid_extension/`: Figure 2.3 per-grid curves and residual summaries.
- `fig32_table2_special_functions/`: Figure 3.2/Table 1 all-runs and Pareto outputs.
- `table3_feynman/`: Table 2/Appendix D all-runs, Pareto outputs, and method summaries.
- `fig33_pde/`: Figure 3.3 PINN dynamics and scaling outputs.
- `fig34_continual_learning/`: Figure 3.4 predictions and forgetting metrics.
- `fig41_supervised_interpretability/`: Figure 4.1 plots and symbolic summaries.
- `fig42_unsupervised_toy/`: Figure 4.2 plots and relation summaries.
- `run_outputs/`: executable driver, logs, checkpoints, manifests, and raw run CSVs.
