# SGTLearn
[![Total](https://img.shields.io/pepy/dt/sgtlearn)](https://pepy.tech/project/sgtlearn)
![sgt visualization](assets/SGT_Viz.png)

`sgtlearn` is a Python package with a C++ backend for learning [Shape Generalized Trees (SGTs)](https://neurips.cc/virtual/2025/loc/san-diego/poster/115950) — decision trees where each internal node applies a learnable, axis-aligned shape function to one or two logical features.

**Using a coding agent?** Point it at [docs/agents.md](docs/agents.md) (or the [published guide](https://sgtlearn.readthedocs.io/en/latest/agents.html)).

## What's Included in v1.1.0

- **ShapeCART (`SGTClassifier`, `SGTRegressor`)**: Fast native induction with `inner_discretizer="multivariate"` (joint cross-feature binning, default 8 bins via `inner_max_leaf_nodes=8`), root-weight-normalized outer penalties, multi-way branching (`branching_factor`), opt-in bivariate splits (`pairwise_candidates`), multi-output targets, native soft-probability fitting (`y_probs`) for [model distillation](docs/tutorials/distilling-tabular-foundation-models.ipynb), and learned missing-value routing.
- **Random Forests (`RandomSGForestClassifier`, `RandomSGForestRegressor`)**: Parallel bootstrap ensembles of SGTs with weighted bootstrap resampling and native `y_probs` support.
- **Optimal SGTs (`sgtlearn.optimal`)**: `LiteratiClassifier` and `LiteratiRegressor` — anytime optimal shape-generalized trees with certified primal/dual bounds, native `predict_proba` / `predict_log_proba`, and scikit-learn tree API parity (`get_depth`, `get_n_leaves`).
- **Post-Fit Refinement (`TAO_refine`)**: Explicit Tree-Alternating Optimization for fitted ShapeCART trees and forests.
- **Unified Inspection (`plot_tree`, `export_text`, `export_graphviz`)**: Visualize node shape functions and export rules or DOT graphs for both ShapeCART and Literati trees.
- **Tuning Helpers (`sgtlearn.tune`)**: Recommended scikit-learn grids and Optuna search spaces for ShapeCART (`suggested_params`, `suggest_params`) and Literati (`suggested_literati_params`, `suggest_literati_params`).

## Installation

```bash
pip install sgtlearn
```

Wheels are published for CPython 3.11–3.14 on Linux, macOS, and Windows (x86_64 and arm64); no compiler is needed. To include Optuna for hyperparameter tuning:

```bash
pip install "sgtlearn[tune]"
```

See the [hyperparameter tuning tutorial](docs/tutorials/hyperparameter-tuning.ipynb) and [tuning API reference](https://sgtlearn.readthedocs.io/en/latest/api/tune.html) for scikit-learn and Optuna search workflows. To build from source, see [Developer Setup](#developer-setup).

## Quick Start

### ShapeCART and TAO refinement

```python
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sgtlearn import SGTClassifier, TAO_refine, export_text, make_plus, plot_tree

X, y = make_plus(n_samples=1500, grid=3, margin=0.07, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = SGTClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
print(export_text(model))

# Optional post-fit TAO refinement (in place)
TAO_refine(model, X_train, y_train, n_runs=10)

plot_tree(model, X=X_train)
plt.show()
```

### Optimal SGTs with Literati

```python
from sgtlearn import plot_tree
from sgtlearn.optimal import LiteratiClassifier

opt = LiteratiClassifier(max_depth=3, lambda_=0.01, time_limit=10.0).fit(X_train, y_train)
print(f"test accuracy: {opt.score(X_test, y_test):.3f}, certified: {opt.is_solved()}")
plot_tree(opt, X=X_train)
```

### Hyperparameter tuning

```python
from sklearn.model_selection import RandomizedSearchCV
from sgtlearn import SGTClassifier
from sgtlearn.tune import suggested_params

search = RandomizedSearchCV(
    SGTClassifier(),
    suggested_params(use_bivariate=True),
    n_iter=30, cv=3, scoring="balanced_accuracy", random_state=42,
)
model = search.fit(X_train, y_train).best_estimator_
```

Full documentation: https://sgtlearn.readthedocs.io/en/latest/

## v1.0.0 Migration Notes

- **`num_partitions` renamed to `branching_factor`** ([#94](https://github.com/optimal-uoft/sgtlearn/issues/94)):
  Pass `branching_factor=` instead of `num_partitions=` to `SGTClassifier`, `SGTRegressor`, `RandomSGForestClassifier`, `RandomSGForestRegressor`, and `sgtlearn.tune` helpers. (`tree_export()["num_partitions"]` is unchanged.)
- **TAO separated from estimator constructors** ([#93](https://github.com/optimal-uoft/sgtlearn/issues/93)):
  `tao_n_runs`, `tao_lambda`, and `tao_pair_scale` were removed from tree and forest constructors, and `use_tao` was removed from `suggest_params` / `suggested_params`. `fit()` runs ShapeCART only (preserving impurity-based `feature_importances_`). Call `TAO_refine(model, X_train, y_train, ...)` explicitly after fitting.
- **Multivariate inner discretizer default**:
  ShapeCART and Literati default to `inner_discretizer="multivariate"` (with `inner_max_leaf_nodes=8` on ShapeCART). Pass `inner_discretizer="univariate"` for independent per-feature 1D inner trees.

## Developer Setup

Use a project-local virtual environment (`.venv`) with **Python ≥ 3.11**.

### Path 1 — `uv` (recommended)

```bash
uv sync --all-extras
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### Path 2 — `pip` + `venv` (editable)

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -e ".[dev]"
```

The editable install builds the C++ extensions via `scikit-build-core` and installs `sgtlearn` plus native modules into `.venv`.

### Path 3 — `pip` non-editable (into the active environment)

```bash
pip install .
pip install ".[dev]"   # dev extras (pytest, ruff, black, mypy, ...) only if needed
```

> **Anaconda users:** Do not bootstrap `.venv` from Anaconda Python. Anaconda ships an older `libstdc++.so.6` that can fail at import time with `ImportError: GLIBCXX_3.4.NN not found` against recent compilers (gcc ≥ 13). Use `uv venv --python 3.12 .venv`, `pyenv`, or system `python3`.

## Build Workflow (scikit-build-core + CMake)

`pip install .` drives this build path:

1. `pyproject.toml` selects `scikit_build_core.build` as the backend.
2. CMake is configured from `cpp/CMakeLists.txt`.
3. Each file in `cpp/bindings/*.cpp` becomes one pybind11 module target.
4. `pybind11-stubgen` generates a matching `.pyi` (best effort) installed alongside each `.so`.

### C++ Layout & CMake Targets

- `cpp/src/`: C++ core library (`sgtlearn_core` static library).
- `cpp/bindings/`: pybind11 entrypoints (one `.cpp` per top-level Python extension module).
- `cpp/tests/`: Catch2 unit tests (`cpp_tests` target), disabled by default in `pyproject.toml` (`-DSGTLEARN_BUILD_TESTS=OFF`).

To build C++ tests for one install:

```bash
pip install . --config-settings=cmake.args="-DSGTLEARN_BUILD_TESTS=ON"
```

## License

MIT License — see [LICENSE](LICENSE) for details.

## Contributing

Contributions are welcome. Feel free to open an issue or pull request.

## Citation

If you use ShapeCART, ShapeTAO, or SGTs in your research, please cite:

```bibtex
@article{upadhya2026empowering,
  title={Empowering Decision Trees via Shape Function Branching},
  author={Upadhya, Nakul and Cohen, Eldan},
  journal={Advances in Neural Information Processing Systems},
  volume={38},
  pages={122263--122308},
  year={2026}
}
```

If you use Literati (`sgtlearn.optimal`), please also cite:

```bibtex
@article{upadhya2026literati,
  title={Literati: Towards Anytime Optimal Shape Generalized Trees via AO*},
  author={Upadhya, Nakul and Cohen, Eldan},
  journal={arXiv preprint arXiv:2609.09299},
  year={2026}
}
```

Check out our other works on our [lab website](https://optimal.mie.utoronto.ca/).
