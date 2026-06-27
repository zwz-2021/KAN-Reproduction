# Knot Theory Not Run

## Paper/pykan target
pykan includes supervised and unsupervised knot examples that predict or discover
relationships involving knot invariants and signature.

## Local evidence
The local examples `Example_14_knot_supervised.rst` and
`Example_15_knot_unsupervised.rst` both call `pd.read_csv("./knot_data.csv")`.
That data file is not bundled in this checkout or in the Round 1 output.

## Round 2 decision
Not run. The guide explicitly says not to fabricate knot data. A valid future
run should first fetch the DeepMind mathematics_conjectures knot dataset, save
`knot_data.csv`, then run KAN and MLP classifiers/regression baselines with
feature normalization recorded.
