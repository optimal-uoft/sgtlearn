# Release Roadmap

## v0.1.0
- [x] ShapeCART Classifier & Regressor
- [x] Support for higher branching factors (SGT$_K$)
- [x] Basic plotting via `matplotlib`
- [x] Random forest ensembling for ShapeCART and Shape$_K$CART
- [x] Weighted samples for all SGTs

## v0.2.0
- [x] Superset branching on categorical features
- [x] More plotting options
- [x] Feature importances matching scikit-learn's API for SGTs and SGT$_K$
- [x] TAO refinement
- [x] Sklearn-style NaN support: split search uses finite values only, and each univariate node learns which child receives missing values
- [x] NaN routing at predict: if training saw missing at that split, follow the stored direction; otherwise route to the majority child

## v0.3.0
- [x] Multi-output support
- [x] Opt-in Shape$^2$CART for SGT classifiers and regressors, including continuous/categorical pairs, joint missing routing, and multiway outer branching ([tutorial](https://sgtlearn.readthedocs.io/en/latest/tutorials/bivariate-branching.html))
- [x] Shape$^2$CART random forest ensembling
- [x] Pair-aware TAO refinement ([#48](https://github.com/optimal-uoft/sgtlearn/issues/48))
- [x] Shape$^2$CART routing heatmap visualization ([#28](https://github.com/optimal-uoft/sgtlearn/issues/28))

See the implementation specification in [#42](https://github.com/optimal-uoft/sgtlearn/issues/42) and the umbrella issue [#27](https://github.com/optimal-uoft/sgtlearn/issues/27).

## v0.3.1
- [x] Regularized best-first outer growth with `branching_penalty` and strict `max_leaf_nodes` budgets for multiway splits

## v0.3.2
- [x] Text export of fitted trees with `export_text`

## v0.4.0
- [x] Graphviz DOT export with node shape-function panels (`export_graphviz`, [#69](https://github.com/optimal-uoft/sgtlearn/issues/69))
- [x] Recommended scikit-learn and Optuna search spaces and regularized estimator defaults
- [x] Regression target standardization with predictions in the original units
- [x] Coding-agent guide and `llms.txt`

## v1.0.0
- [x] Separate TAO refinement from ShapeCART estimators ([#93](https://github.com/optimal-uoft/sgtlearn/issues/93))
- [x] Rename `num_partitions` to `branching_factor` ([#94](https://github.com/optimal-uoft/sgtlearn/issues/94))
- [x] Cross-feature tree binning (`inner_discretizer="multivariate"` default, similar to [DPDT](https://github.com/KohlerHECTOR/DPDTreeEstimator))
- [x] Anytime optimal SGTs via Literati (`sgtlearn.optimal.LiteratiClassifier`, `LiteratiRegressor`) with unified `plot_tree`, `export_text`, `export_graphviz`, and `sgtlearn.tune` helpers

## Planned
- [ ] Boosting
- [ ] Built-in Optuna runner / default Optuna support
