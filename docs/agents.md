# For AI coding agents

`sgtlearn` fits Shape Generalized Trees (SGTs) with ShapeCART (`SGTClassifier`, `SGTRegressor`), random forests (`RandomSGForestClassifier`, `RandomSGForestRegressor`), and anytime optimal SGTs with Literati (`sgtlearn.optimal.LiteratiClassifier`, `LiteratiRegressor`). Each internal node applies a learnable, axis-aligned shape function over one feature (or an opt-in pair of features in ShapeCART).

The recipes below target **sgtlearn 1.1.0**.
Install with `python -m pip install sgtlearn` (wheels for CPython 3.11–3.14 on Linux, macOS, and Windows; no compiler needed). Install `python -m pip install "sgtlearn[tune]"` for Optuna and `pandas` for DataFrame inputs.

## Fit, compare, and inspect

```python
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sgtlearn import SGTClassifier, export_text, make_plus, plot_tree

X, y = make_plus(n_samples=1500, grid=3, margin=0.07, random_state=42)
X = pd.DataFrame(X, columns=["x0", "x1"])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
sgt = SGTClassifier(
    branching_factor=2,
    inner_discretizer="multivariate",
    pairwise_candidates=0,
    random_state=42,
)
depths = [1, 2, 3]
search = GridSearchCV(sgt, {"max_depth": depths, "inner_max_leaf_nodes": [2, 4]}, cv=3)
model = search.fit(X_train, y_train).best_estimator_

baseline = GridSearchCV(
    DecisionTreeClassifier(random_state=42), {"max_depth": depths}, cv=3
).fit(X_train, y_train).best_estimator_

print("SGT accuracy:", model.score(X_test, y_test))
print("CART accuracy:", baseline.score(X_test, y_test))
print(export_text(model, feature_names=X.columns.tolist()))
plot_tree(model, X=X_train, feature_names=X.columns.tolist())
plt.show()
```

Estimators follow the scikit-learn API and work in `Pipeline`, `cross_val_score`, and CV search objects. Fit preprocessing inside each fold. Use `SGTRegressor` or `LiteratiRegressor` for regression.

## Distilling from soft probabilities (`y_probs`)

`SGTClassifier` and `RandomSGForestClassifier` natively fit on soft class probability matrices of shape `(n_samples, n_classes)` (or a list of such matrices for multi-output) without sample duplication—using the probabilities directly in C++ Gini/entropy calculations while preserving true sample counts for `min_samples_leaf`:

```python
from tabicl import TabICLClassifier  # optional: pip install tabicl
from sgtlearn import SGTClassifier

teacher = TabICLClassifier(random_state=42).fit(X_train, y_train)
y_train_probs = teacher.predict_proba(X_train)

# Pass y=None when fitting on y_probs (y and y_probs are mutually exclusive)
student = SGTClassifier(criterion="entropy", max_depth=4, random_state=42).fit(
    X_train, y=None, y_probs=y_train_probs
)
```

Use distillation when you want a compact, fast, interpretable ShapeCART tree that captures the smoother decision surface of a stronger teacher—such as any tabular foundation model (TabICLv2, TabPFN, Kumo-Tabular, etc.), an ensemble, or a calibrated neural network. See the [distilling tabular foundation models tutorial](tutorials/distilling-tabular-foundation-models.ipynb). This method adapts McTavish et al., [Distilling Tabular Foundation Models to Simple Decision Trees](https://neurips.cc/virtual/2026/loc/atlanta/171760) (NeurIPS 2026).

## Optimal SGTs (Literati)

When you need a shallow, globally optimized SGT with certified primal/dual bounds, use `sgtlearn.optimal`:

```python
from sgtlearn import export_text, plot_tree
from sgtlearn.optimal import LiteratiClassifier

opt = LiteratiClassifier(
    max_depth=3,
    lambda_=0.005,
    alpha_=0.001,
    max_order=2,
    inner_discretizer="multivariate",
    time_limit=10.0,
    n_jobs=-1,
).fit(X_train, y_train)

print("Literati accuracy:", opt.score(X_test, y_test), "solved:", opt.is_solved())
print(export_text(opt, feature_names=X.columns.tolist()))
plot_tree(opt, X=X_train, feature_names=X.columns.tolist())
```

Best practices for Literati:

- **Low switchpoints (`max_order` 2–3) vs. high switchpoints:** Keep Literati at `max_order` 2 or 3 (few change points per split). If the problem benefits from high-switchpoint shape functions (many bins/change points per node), use **ShapeCART** (and optionally **`TAO_refine`**) instead — see [Choosing an Algorithm](algorithms.rst).
- **Always set `time_limit`:** Literati is an anytime solver (default `time_limit=300.0`). Set a tight per-fit budget (e.g., `2.0`–`15.0`s) inside CV searches and inspect `is_solved()`, `root_dual`, and `root_primal` to see whether the tree is proven optimal or stopped at the best incumbent.
- **Tune `lambda_` and `alpha_` with `alpha_ <= lambda_`:** Both default to `1e-6` (`inner_discretizer="multivariate"`). For classification, search `1e-6`–`1e-2` (log-spaced) with `alpha_ <= lambda_`; for regression, scale both with target variance. Prefer compact `n_candidates_list` schedules (`(8, 8)`, `(16, 8)`) before trying `"univariate"`.
- **Sklearn parity & constraints:** `LiteratiClassifier` natively supports `predict_proba()`, `predict_log_proba()`, `get_depth()`, and `get_n_leaves()` (matching `SGTClassifier`). Both Literati estimators require finite `float64` numeric `X` and `y` (no NaNs), use binary univariate splits only, and do not use `TAO_refine`.

## Hyperparameter tuning

Use `sgtlearn.tune` instead of hand-rolling search spaces:

- **ShapeCART / RandomSGForest**: `suggested_params(use_bivariate=False)` returns sklearn grids for `GridSearchCV` / `RandomizedSearchCV`; `suggest_params(trial, use_bivariate=False)` returns kwargs for an Optuna `Trial` or `FixedTrial`. Both search `inner_discretizer` (`"multivariate"` / `"univariate"`), depth, leaf limits, and root-weight-normalized penalties (`min_impurity_decrease`, `branching_penalty`, `pairwise_penalty` — scale-invariant to dataset size and uniform `sample_weight` rescaling).
- **Literati**: `suggested_literati_params()` returns sklearn grids (split by `lambda_` so every combination satisfies `0 <= alpha_ <= lambda_`); `suggest_literati_params(trial)` samples kwargs for Optuna (enforcing `1e-6 <= alpha_ <= lambda_` via per-order `alpha_ratio_order_{2,3}`). Both use `inner_discretizer="multivariate"`. Set resource limits (`time_limit`, `max_iter`, `memory_limit`, `n_jobs`) directly on the estimator.
- **TAO refinement**: `fit()` runs ShapeCART only. Call `TAO_refine(model, X_train, y_train, n_runs=10)` explicitly after fitting.

See the [hyperparameter tuning tutorial](tutorials/hyperparameter-tuning.ipynb) for worked sklearn and Optuna examples.

## Choose the smallest model that works

| Model | Settings |
| --- | --- |
| Binary SGT | Start with `SGTClassifier` / `SGTRegressor` (`branching_factor=2`, `inner_discretizer="multivariate"`, `pairwise_candidates=0`). Try `inner_discretizer="univariate"` if per-feature 1D binning generalizes better. |
| Distilled SGT | Fit `SGTClassifier` on a teacher's training probabilities via `fit(X_train, y=None, y_probs=teacher_probs)` (e.g., from TabICLv2, TabPFN, Kumo-Tabular, or another teacher) when you want foundation-model accuracy in a single interpretable tree. |
| Binary SGT + TAO | Fit the tree, then call `TAO_refine(model, X_train, y_train, n_runs=10)`. |
| Ternary SGT (SGT₃) | Set `branching_factor=3` (optionally with `branching_penalty` and post-fit `TAO_refine`). |
| Bivariate SGT (S²GT) | Set `pairwise_candidates=0.5` with `branching_factor=2` (and optionally `branching_factor=3` last). |
| Optimal SGT (Literati) | Use `LiteratiClassifier` / `LiteratiRegressor` (`max_depth=2..6`, `max_order=2..3`, `lambda_`, `alpha_ <= lambda_`, explicit `time_limit`) for shallow, **low-switchpoint** trees when global optimality or minimal tree size is the priority. Use ShapeCART + `TAO_refine` for **high-switchpoint** shape functions. |
| Random SG Forest | Use `RandomSGForestClassifier` / `RandomSGForestRegressor` when predictive accuracy matters more than a single-tree explanation. |

Use the same CV folds and metric across candidates. Time one representative fit before launching a large search.

## Data and evaluation

- Pass dense numeric arrays or DataFrames with identical column order at fit and predict time.
- ShapeCART casts features to `float32`, supports learned NaN routing, and rejects infinities and missing targets. Literati uses `float64` and requires finite `X` and `y`.
- For categorical features in ShapeCART, one-hot encode using training-fold vocabularies and pass `feature_dict={"color": ["color_red", "color_blue"]}` to `fit()`. See [categorical features](tutorials/categorical-features.ipynb).
- Fix `random_state` on estimators, splits, and randomized searches.

## Public API

| Import | Purpose |
| --- | --- |
| `sgtlearn.SGTClassifier`, `SGTRegressor` | ShapeCART classifier and regressor (`inner_discretizer="multivariate"`, `inner_max_leaf_nodes=8`, `predict_proba`/`predict_log_proba`, `get_depth`/`get_n_leaves`, native `y_probs`). |
| `sgtlearn.RandomSGForestClassifier`, `RandomSGForestRegressor` | Parallel weighted-bootstrap ensembles of SGTs (with native `y_probs` on the classifier). |
| `sgtlearn.optimal.LiteratiClassifier`, `LiteratiRegressor` | Anytime optimal SGTs (`lambda_=1e-6`, `alpha_=1e-6`) with primal/dual bounds (`is_solved()`, `root_primal`, `root_dual`), `predict_proba`/`predict_log_proba`, `get_depth`/`get_n_leaves`. |
| `sgtlearn.TAO_refine` / `sgtlearn.tao.TAO_refine` | In-place post-fit TAO refinement for ShapeCART trees and forests. |
| `sgtlearn.plot_tree` | Plot a fitted ShapeCART or Literati tree and its node shape functions. |
| `sgtlearn.export_text`, `export_graphviz` | Export routing rules or Graphviz DOT for ShapeCART or Literati trees. |
| `sgtlearn.tune.suggested_params`, `suggest_params` | Sklearn grids and Optuna suggestions for ShapeCART / forests. |
| `sgtlearn.tune.suggested_literati_params`, `suggest_literati_params` | Sklearn grids and Optuna suggestions for Literati estimators. |
| `sgtlearn.configure_feature_dict`, `ProcessedFeatures` | Resolve and reuse logical feature groups. |
| `sgtlearn.make_plus` | Generate the synthetic Plus Sign classification dataset. |

Check exact signatures in the [API reference](api/index.rst) and runnable scripts in [`examples/`](https://github.com/optimal-uoft/sgtlearn/tree/main/examples) and [`example.py`](https://github.com/optimal-uoft/sgtlearn/blob/main/example.py).
Implemented and planned features are tracked in [the roadmap](roadmap.rst).
For background and citations, see [Empowering Decision Trees via Shape Function Branching](https://arxiv.org/abs/2510.19040) (NeurIPS 2025), [Literati](https://arxiv.org/abs/2609.09299) (built into `sgtlearn.optimal`), [Distilling Tabular Foundation Models to Simple Decision Trees](https://neurips.cc/virtual/2026/loc/atlanta/171760) (NeurIPS 2026, adapted for native `y_probs` distillation), and the [README BibTeX](https://github.com/optimal-uoft/sgtlearn#citation).
