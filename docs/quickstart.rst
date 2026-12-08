Quick Start
===========

ShapeCART classification and inspection
---------------------------------------

Fit an :class:`~sgtlearn.SGTClassifier` on the built-in Plus Sign dataset, print
its routing rules with :func:`~sgtlearn.export_text`, and plot its node shape
functions with :func:`~sgtlearn.plot_tree`:

.. code-block:: python

   import matplotlib.pyplot as plt
   from sklearn.model_selection import train_test_split
   from sgtlearn import SGTClassifier, export_text, make_plus, plot_tree

   X, y = make_plus(n_samples=1500, grid=3, margin=0.07, random_state=42)
   X_train, X_test, y_train, y_test = train_test_split(
       X, y, test_size=0.2, random_state=42
   )

   model = SGTClassifier(max_depth=4, random_state=42).fit(X_train, y_train)
   print(f"test accuracy: {model.score(X_test, y_test):.3f}")
   print(export_text(model))

   plot_tree(model, X=X_train)
   plt.show()

By default, each internal node discretizes continuous features with
``inner_discretizer="multivariate"`` (joint best-first CART binning up to
``inner_max_leaf_nodes=32`` bins) and splits into up to ``branching_factor=2``
children. Pass ``inner_discretizer="univariate"`` for independent 1D inner
trees, or raise ``branching_factor`` (e.g. ``3``) for multi-way
:math:`\mathrm{SGT}_K` splits.

``fit()`` runs ShapeCART only and leaves bivariate splits off
(``pairwise_candidates=0``). See :doc:`tutorials/hyperparameter-tuning` for
scikit-learn and Optuna tuning workflows.

Regression
----------

:class:`~sgtlearn.SGTRegressor` uses the same parameters and standardizes
targets internally while returning predictions in the original units:

.. code-block:: python

   from sklearn.datasets import make_friedman1
   from sgtlearn import SGTRegressor

   X_reg, y_reg = make_friedman1(n_samples=500, random_state=0)
   reg = SGTRegressor(max_depth=4, random_state=42).fit(X_reg, y_reg)
   preds = reg.predict(X_reg[:5])

Random forests
--------------

Bootstrap-aggregate SGTs with :class:`~sgtlearn.RandomSGForestClassifier` or
:class:`~sgtlearn.RandomSGForestRegressor`:

.. code-block:: python

   from sgtlearn import RandomSGForestClassifier

   forest = RandomSGForestClassifier(
       n_estimators=50,
       max_depth=4,
       max_features="sqrt",
       random_state=42,
       n_jobs=-1,
   ).fit(X_train, y_train)
   probs = forest.predict_proba(X_test[:5])

Optimal SGTs (Literati)
-----------------------

For compact, globally optimized SGTs with certified primal/dual bounds, use
:class:`~sgtlearn.optimal.LiteratiClassifier` or
:class:`~sgtlearn.optimal.LiteratiRegressor` from ``sgtlearn.optimal``.
``plot_tree``, ``export_text``, and ``export_graphviz`` work on Literati
estimators identically to ShapeCART trees:

.. code-block:: python

   from sgtlearn import export_text, plot_tree
   from sgtlearn.optimal import LiteratiClassifier, LiteratiRegressor

   opt_clf = LiteratiClassifier(
       max_depth=3,
       lambda_=0.01,
       max_order=2,
       time_limit=10.0,
   ).fit(X_train, y_train)
   print(f"test accuracy: {opt_clf.score(X_test, y_test):.3f}, solved: {opt_clf.is_solved()}")
   print(export_text(opt_clf))
   plot_tree(opt_clf, X=X_train)

   opt_reg = LiteratiRegressor(
       max_depth=3,
       lambda_=0.01,
       time_limit=10.0,
   ).fit(X_reg, y_reg)

TAO refinement
--------------

Apply Tree-Alternating Optimization explicitly after fitting a ShapeCART tree
or forest to refine routing rules in place without changing tree topology:

.. code-block:: python

   from sgtlearn import TAO_refine

   TAO_refine(model, X_train, y_train, n_runs=10)
   TAO_refine(forest, X_train, y_train, n_runs=10)

See :doc:`api/tao` for ``lambda_``, ``tao_pair_scale``, and ``n_jobs``.

Categorical features and bivariate splits
-----------------------------------------

Group one-hot encoded columns into a single logical feature with
``feature_dict`` (indices for NumPy arrays or column names for pandas
DataFrames):

.. code-block:: python

   clf = SGTClassifier(max_depth=4, random_state=0)
   clf.fit(X_df, y, feature_dict={"color": ["red", "green", "blue", "grey"]})

Unlisted columns stay individual continuous features. See
:doc:`tutorials/categorical-features` and :func:`~sgtlearn.configure_feature_dict`.

To allow bivariate splits (:math:`\mathrm{Shape}^2\mathrm{CART}`), set
``pairwise_candidates`` to a positive integer or feature fraction (``0.5`` is a
good starting point):

.. code-block:: python

   bi_model = SGTClassifier(
       max_depth=3,
       pairwise_candidates=0.5,
       random_state=42,
   ).fit(X_train, y_train)

See :doc:`tutorials/bivariate-branching` for routing heatmaps and pair-aware TAO.
