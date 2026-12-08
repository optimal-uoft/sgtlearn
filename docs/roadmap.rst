Release Roadmap
===============

Implemented and planned features across ``sgtlearn`` releases.

v0.1.0
------

- ✅ ShapeCART Classifier & Regressor
- ✅ Support for higher branching factors (:math:`\mathrm{SGT}_K`)
- ✅ Basic plotting via ``matplotlib``
- ✅ Random forest ensembling for ShapeCART and :math:`\mathrm{Shape}_K\mathrm{CART}`
- ✅ Weighted samples for all SGTs

v0.2.0
------

- ✅ Superset branching on categorical features
- ✅ More plotting options
- ✅ Feature importances matching scikit-learn's API for SGTs and :math:`\mathrm{SGT}_K`
- ✅ TAO refinement
- ✅ Sklearn-style NaN support: split search uses finite values only, and each
  univariate node learns which child receives missing values
- ✅ NaN routing at predict: if training saw missing at that split, follow the
  stored direction; otherwise route to the majority child

v0.3.0
------

- ✅ Multi-output support
- ✅ Opt-in :math:`\mathrm{Shape}^2\mathrm{CART}` for SGT classifiers and
  regressors, including continuous/categorical pairs, joint missing routing,
  and multiway outer branching (see :doc:`tutorials/bivariate-branching`)
- ✅ :math:`\mathrm{Shape}^2\mathrm{CART}` random forest ensembling
- ✅ Pair-aware TAO refinement (see
  `issue #48 <https://github.com/optimal-uoft/sgtlearn/issues/48>`_)
- ✅ Shape²CART routing heatmap visualization (see
  `issue #28 <https://github.com/optimal-uoft/sgtlearn/issues/28>`_)

See the implementation specification in `issue #42
<https://github.com/optimal-uoft/sgtlearn/issues/42>`_ and the umbrella
`issue #27 <https://github.com/optimal-uoft/sgtlearn/issues/27>`_.

v0.3.1
------

- ✅ Regularized best-first outer growth with ``branching_penalty`` and strict
  ``max_leaf_nodes`` budgets for multiway splits

v0.3.2
------

- ✅ Text export of fitted trees with :func:`~sgtlearn.export_text`

v0.4.0
------

- ✅ Graphviz DOT export with node shape-function panels (:func:`~sgtlearn.export_graphviz`,
  see `issue #69 <https://github.com/optimal-uoft/sgtlearn/issues/69>`_)
- ✅ Recommended scikit-learn and Optuna search spaces and regularized
  estimator defaults (see :doc:`tutorials/hyperparameter-tuning`)
- ✅ Regression target standardization with predictions in the original units
- ✅ :doc:`agents` and a published ``llms.txt``

v1.0.0
------

- ✅ Separate TAO refinement from ShapeCART estimators (see
  `issue #93 <https://github.com/optimal-uoft/sgtlearn/issues/93>`_)
- ✅ Rename ``num_partitions`` to ``branching_factor`` (see
  `issue #94 <https://github.com/optimal-uoft/sgtlearn/issues/94>`_)
- ✅ Cross-feature tree binning (``inner_discretizer="multivariate"`` default,
  similar to `DPDT <https://github.com/KohlerHECTOR/DPDTreeEstimator>`_)
- ✅ Anytime optimal SGTs via Literati (:class:`~sgtlearn.optimal.LiteratiClassifier`,
  :class:`~sgtlearn.optimal.LiteratiRegressor`) with unified
  :func:`~sgtlearn.plot_tree`, :func:`~sgtlearn.export_text`,
  :func:`~sgtlearn.export_graphviz`, and ``sgtlearn.tune`` helpers

Planned
-------

- ⬜ Boosting
- ⬜ Built-in Optuna runner / default Optuna support
