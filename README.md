# SGTLearn
[![Total](https://img.shields.io/pepy/dt/sgtlearn)](https://pepy.tech/project/sgtlearn)
![sgt visualization](assets/SGT_Viz.png)

`sgtlearn` is a Python package for learning [Shape Generalized Trees (SGTs)](https://neurips.cc/virtual/2025/loc/san-diego/poster/115950).

**Using a coding agent?** Point it at the [sgtlearn agent guide](docs/agents.md) or its [published version](https://sgtlearn.readthedocs.io/en/latest/agents.html) for fitting, tuning, and inspecting a model.

- 🌳 **Shape Generalized Trees (SGTs):** A class of decision trees where each node applies a learnable, axis-aligned shape function to one or two logical features for non-linear and interpretable splits.
- 👁 **Interpretability:** Each node's shape function can be visualized directly.
- ⚡ **ShapeCART Algorithm:** An efficient induction method for learning SGTs from data.
- 🔀 **Extensions:**
  - **Shape²GT (S²GT):** Bivariate shape functions for richer splits.
  - **SGT<sub>K</sub>:** Multi-way branching generalization.
  - **Shape²CART & ShapeCART<sub>K</sub>:** Algorithms for learning S²GTs and SGT<sub>K</sub>s.

## Installation

```bash
pip install sgtlearn
```

Wheels are published for CPython 3.11–3.14 on Linux, macOS, and Windows
(x86_64 + arm64); no compiler is needed for a binary install. To build from
source instead, see [Developer Setup](#developer-setup).

For Optuna tuning, install `pip install 'sgtlearn[tune]'` and use
`from sgtlearn.tune import suggest_params`. Calling `suggest_params(trial)`
returns keyword arguments for `SGTClassifier` or `SGTRegressor`.
Pass `use_bivariate=True` to `suggest_params` to include bivariate splits
during tuning (default `False`).
For sklearn searches, `from sgtlearn.tune import suggested_params` provides
a list of parameter grids for `GridSearchCV` or `RandomizedSearchCV`, with the
same optional `use_bivariate` flag. The binary (`branching_factor=2`) and
ternary (`branching_factor=3`) grids are separate so only ternary trees search
`branching_penalty`. Prefer randomized search for the full space, or narrow
the candidate lists before running an exhaustive grid search. Both helpers omit
constants and inactive parameters.

```python
from sklearn.model_selection import RandomizedSearchCV
from sgtlearn import SGTClassifier, TAO_refine
from sgtlearn.tune import suggested_params

search = RandomizedSearchCV(
    SGTClassifier(),
    suggested_params(use_bivariate=True),
    n_iter=30, cv=3, scoring="balanced_accuracy", random_state=42,
)
search.fit(X_train, y_train)
model = search.best_estimator_
# Optional post-fit TAO refinement:
# TAO_refine(model, X_train, y_train, n_runs=10)
```

Follow the [tuning tutorial](docs/tutorials/hyperparameter-tuning.ipynb) to train
a model, tune its parameters, and make predictions for classification or regression.

The [12-dataset default-selection report](docs/research/2026-10-26-tuning-defaults.md)
records the Pareto compromise, held-out results, and useful parameter ranges.
That study evaluated TAO-refined configurations, so its reported scores apply
to TAO-refined models rather than unrefined ShapeCART defaults.
The common defaults use binary branching (`branching_factor=2`), outer depth 4,
and regularization. Ordinary `fit()` runs ShapeCART only; apply TAO explicitly
after fitting via `TAO_refine(model, X, y, ...)`. Bivariate splits are off by
default; set `pairwise_candidates=0.5` for the study-recommended opt-in
starting point.

## Quick Start

```python
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sgtlearn import SGTClassifier, plot_tree, make_plus

X, y = make_plus(n_samples=1500, grid=3, margin=0.07, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = SGTClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)

plot_tree(model, X=X_train)
plt.show()
```

Read the full docs here: https://sgtlearn.readthedocs.io/en/latest/index.html 

Outer growth now always selects the best available regularized split and
strictly respects `max_leaf_nodes`, including multiway splits. Its impurity
improvement uses total sample weight and the mean across target outputs.
`min_impurity_decrease`, `branching_penalty` (new, default `0.0`), and
`pairwise_penalty` subtract constant costs in these units; existing positive
penalties may need retuning. Inner CART and TAO retain their separate settings.
See [outer-growth semantics](docs/api/estimators.rst) for the scoring formula.

Regressors now standardize each target using training-only, sample-weighted
statistics. Predictions and exported leaf values remain in original units;
regression impurities and penalties use standardized units. Supply original
targets to later `TAO_refine` calls, which reuse the fitted transformation.

For `SGTRegressor` and `RandomSGForestRegressor`, MAE (`criterion="absolute_error"`
or `"mae"`) leaves coordinate descent disabled by default. Each top-level fit
emits one `UserWarning`, including parallel forest fits. Set the environment
variable `SGTLEARN_MAE_CD=1` before fitting to enable it and omit the warning.
The native flag also accepts exactly `true`, `TRUE`, or `yes`; other values keep
CD disabled. This does not change TAO settings or affect classification/MSE.

## v1.0.0 Migration Notes

- **`num_partitions` renamed to `branching_factor`** ([#94](https://github.com/optimal-uoft/sgtlearn/issues/94)):
  Pass `branching_factor=` instead of `num_partitions=` to `SGTClassifier`,
  `SGTRegressor`, `RandomSGForestClassifier`, `RandomSGForestRegressor`, and
  `sgtlearn.tune` helpers. (`tree_export()["num_partitions"]` is unchanged.)
- **TAO separated from estimator constructors** ([#93](https://github.com/optimal-uoft/sgtlearn/issues/93)):
  `tao_n_runs`, `tao_lambda`, and `tao_pair_scale` were removed from tree and
  forest constructors, and `use_tao` was removed from `suggest_params` /
  `suggested_params`. `fit()` runs ShapeCART only (preserving impurity-based
  `feature_importances_`). Call `TAO_refine` explicitly after fitting:

  ```python
  from sgtlearn import SGTClassifier, TAO_refine

  model = SGTClassifier(max_depth=4, branching_factor=2, random_state=42).fit(X_train, y_train)
  TAO_refine(model, X_train, y_train, n_runs=10, lambda_=1e-4, tao_pair_scale=2.0)
  ```

## Developer Setup

Use a **project-local virtual environment** (`.venv`) so Python, pytest, and
scikit-learn stay isolated and reproducible. Pick one of the paths below
(`uv` is recommended). All require **Python ≥ 3.11**.

### Path 1 — `uv` (recommended)

`uv` provisions a hermetic CPython and resolves the dev extras in one step:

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

The editable install builds the C++ extensions via scikit-build-core and
installs the `sgtlearn` package plus native modules into `.venv`.

### Path 3 — `pip` non-editable (into the active environment)

```bash
pip install .
pip install ".[dev]"   # dev extras (pytest, ruff, black, mypy, ...) only if needed
```

> **Anaconda users:** Do not bootstrap the venv from an Anaconda Python.
> Anaconda ships a `libstdc++.so.6` that lags the symbol versions produced by
> recent system compilers (gcc ≥ 13), so the install succeeds but
> `import sgtlearn` fails with `ImportError: GLIBCXX_3.4.NN not found`. Use a
> non-Anaconda Python — e.g. `uv venv --python 3.12 .venv` (downloads a
> hermetic CPython), `pyenv`, or your distro's `python3`.

## Build Workflow (scikit-build-core + CMake)

`pip install .` drives this build path:

1. `pyproject.toml` selects `scikit_build_core.build` as the backend.
2. CMake is configured from `cpp/CMakeLists.txt`.
3. Each file in `cpp/bindings/*.cpp` becomes one pybind11 module target.
4. After each module is built, `pybind11-stubgen` generates a matching `.pyi` (best effort; a missing or failing `pybind11-stubgen` does not break the build).
5. Any generated `.pyi` is installed in the same location as the module `.so`.

## C++ Folder Conventions

- `cpp/src/`: C++ headers and implementation for the core library (the public include directory of `sgtlearn_core`).
- `cpp/bindings/`: pybind11 binding entrypoints; one `.cpp` file maps to one Python extension module.
- `cpp/tests/`: C++ unit tests consumed by the `cpp_tests` executable target.

## CMake Targets

- `sgtlearn_core` (static library): shared C++ logic used by Python modules and tests.
- `<module_name>` (pybind11 module, one per file in `cpp/bindings/`): compiled extension modules installed as top-level modules next to the `sgtlearn` package.
- `cpp_tests` (Catch2 executable): optional C++ test target, controlled by:
  - `-DSGTLEARN_BUILD_TESTS=ON` (build C++ tests)
  - `-DSGTLEARN_BUILD_TESTS=OFF` (default for `pip install`; the CMake option itself defaults to `ON`, but `pyproject.toml` overrides this so wheels don't ship test binaries)

### Overriding CMake options from `pip`

Example (build C++ tests for one install):

```bash
pip install . --config-settings=cmake.args="-DSGTLEARN_BUILD_TESTS=ON"
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contributing

Contributions are welcome. Please feel free to submit a pull request.

## Citation

If you use this package in your research, please cite:

```text
@article{upadhya2026empowering,
  title={Empowering Decision Trees via Shape Function Branching},
  author={Upadhya, Nakul and Cohen, Eldan},
  journal={Advances in Neural Information Processing Systems},
  volume={38},
  pages={122263--122308},
  year={2026}
}
```

Additionally, check out our other works on our [lab website](https://optimal.mie.utoronto.ca/).
