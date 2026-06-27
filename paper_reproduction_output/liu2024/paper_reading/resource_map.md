# Resource Map

## Data Availability Summary
| Status | Count |
|---|---:|
| Local/synthetic generators usable | 5 |
| External working URLs required | 0 |
| Unreachable URLs | 0 |
| Unverified external datasets | 0 |

The required reproduction path uses formula-generated data from the paper and does not require downloading an external dataset.

## Code Repository
- Primary URL: `https://github.com/KindXiaoming/pykan`
- Local path: `E:\MyKnowledgeBase\01_Projects\Deep_Learning\KAN\pykan`
- Remote HEAD checked by `git ls-remote`: `ecde4ec3274d3bef1ad737479cf126aed38ab530`
- Local HEAD used for reproduction: `f163fb347e25cbe22cb92fd092e6e3801125dfd3` (`环境配置并测试`)
- Local upstream base: `origin/master` at `ecde4ec3274d3bef1ad737479cf126aed38ab530`
- README quality: good. It includes installation instructions, requirements, computation requirements, tutorial links, efficiency-mode advice, and citation.
- Installation instructions in README: developer install uses `pip install -e .`; PyPI install uses `pip install pykan`; requirements are provided in `requirements.txt`.
- Paper citation in README: yes, cites `KAN: Kolmogorov-Arnold Networks` and `KAN 2.0: Kolmogorov-Arnold Networks Meet Science`.
- Known issues from GitHub Issues: not queried in detail because the local environment is already configured and the local import smoke test passes.

## Datasets
| Dataset | URL Status | Download URL | Size | Download Method | Format | Notes |
|---|---|---|---:|---|---|---|
| Toy function fitting | [LOCAL-GENERATED] | N/A | configurable | `kan.utils.create_dataset` | tensors / CSV outputs | Required |
| Grid extension toy | [LOCAL-GENERATED] | N/A | 1000 train/test by default | `create_dataset` | tensors / CSV outputs | Required |
| Interpretability toy | [LOCAL-GENERATED] | N/A | configurable | `create_dataset` | tensors / figures | Required |
| Continual learning toy | [LOCAL-GENERATED] | N/A | configurable | local script | tensors / CSV outputs | Optional scaled reproduction |
| Special/Feynman/PDE | [NOT RUN IN FULL] | N/A | N/A | formulas in paper | N/A | Documented; not required by reproduction advice |

## Dependency Files Found
- [x] `requirements.txt`
- [ ] `environment.yml`
- [x] `setup.py`
- [ ] `pyproject.toml`
- [ ] `Dockerfile`
- [x] `.github/workflows/docs.yml`
- [x] `.github/workflows/publish.yml`

## Upstream Dependencies
| Upstream Tool | Purpose | Install Method | Input -> Output | Notes |
|---|---|---|---|---|
| none | N/A | N/A | formulas -> tensors | Required experiments are self-contained |

## Dependency File Contents
`requirements.txt`:

```text
matplotlib==3.6.2
numpy==1.24.4
scikit_learn==1.1.3
setuptools==65.5.0
sympy==1.11.1
torch==2.2.2
tqdm==4.66.2
pandas==2.0.1
seaborn
pyyaml
```

`setup.py` declares package name `pykan`, version `0.2.8`, Python `>=3.6`, and uses `setuptools.find_packages()`.

## Repository Health Assessment
| Factor | Status |
|---|---|
| Local git status | clean at time of assessment |
| Local HEAD | `f163fb347e25cbe22cb92fd092e6e3801125dfd3` |
| Remote master HEAD | `ecde4ec3274d3bef1ad737479cf126aed38ab530` |
| CI available | GitHub workflows for docs and publish exist locally |
| Docker available | no Dockerfile found |
| Installation smoke test | `import kan` succeeds in conda env `kan` |

## Recommended Approach
Use the existing conda environment `kan`, import the local `pykan` checkout directly, and run a scaled tool-mode reproduction script under `paper_reproduction_output/liu2024/run_outputs/`. Use `model.fit(...)` rather than older documented `model.train(dataset, ...)`, and call `model.speed()` for non-symbolic accuracy runs.
