Choosing an Algorithm: ShapeCART, TAO, and Literati
===================================================

``sgtlearn`` provides three ways to build Shape Generalized Trees (SGTs) —
**ShapeCART**, **TAO refinement**, and **Literati** — plus random-forest
ensembles (:class:`~sgtlearn.RandomSGForestClassifier`,
:class:`~sgtlearn.RandomSGForestRegressor`). Each targets a different point on
the trade-off between shape expressivity, speed, and optimality.

At a Glance
-----------

.. list-table::
   :header-rows: 1
   :widths: 18 27 27 28

   * - Dimension
     - ShapeCART (``SGT*``)
     - ShapeCART + ``TAO_refine``
     - Literati (``sgtlearn.optimal.Literati*``)
   * - Induction strategy
     - Greedy top-down
     - Greedy top-down, then alternating local optimization
     - Anytime globally optimal AO* search with primal/dual bounds
   * - Best shape complexity
     - High-switchpoint shape functions (default up to 8 bins via ``inner_max_leaf_nodes=8``)
     - High-switchpoint shape functions (refines fitted node shapes and leaves jointly)
     - Low-switchpoint shape functions (``max_order`` around 2–3 change points per node)
   * - Runtime profile
     - Milliseconds to seconds; scales to large datasets
     - Fast post-fit passes (``n_runs``); scales well to medium/large data
     - Controlled by ``time_limit`` (default 300s); best for shallow trees (``max_depth`` 2–6)
   * - Optimality certificate
     - None
     - Local monotonic improvement on training objective
     - Certified ``root_dual`` / ``root_primal`` bounds (``is_solved()``)
   * - Branching & splits
     - Binary or multi-way (``branching_factor``); optional bivariate splits (``pairwise_candidates``)
     - Same as the fitted ShapeCART tree or forest
     - Binary univariate shape splits only
   * - Inputs & features
     - ``float32``; learned NaN routing; categorical ``feature_dict``; multi-output; soft ``y_probs`` (classification)
     - Same as the fitted ShapeCART tree or forest
     - Finite ``float64`` numeric ``X`` and ``y`` only (no NaNs)

When to Use Each
----------------

Use **ShapeCART** (:class:`~sgtlearn.SGTClassifier`, :class:`~sgtlearn.SGTRegressor`) when:

- You want **high-switchpoint shape functions** that capture multi-modal or
  fine-grained nonlinearities within a single node.
- You need fast fits on larger datasets, multi-way branching
  (``branching_factor > 2``), bivariate splits (``pairwise_candidates``),
  grouped categorical features (``feature_dict``), multi-output targets, or
  missing-value routing.

Add **TAO refinement** (:func:`~sgtlearn.tao.TAO_refine`) after fitting ShapeCART when:

- You want better accuracy or sparser effective splits without giving up
  high-switchpoint shape functions or fast runtimes.
- Remember that ``fit()`` runs ShapeCART only (preserving impurity-based
  ``feature_importances_``). Calling ``TAO_refine(model, X_train, y_train, n_runs=10)``
  modifies the fitted tree or forest in place and clears ``feature_importances_``.

Use **Literati** (:class:`~sgtlearn.optimal.LiteratiClassifier`,
:class:`~sgtlearn.optimal.LiteratiRegressor`) when:

- You want a **shallow, compact tree** (``max_depth`` 2–6) with **low-switchpoint
  shape functions** (``max_order`` 2 or 3) and either proven global optimality
  over the candidate space or a certified optimality gap.
- Always set an explicit ``time_limit`` (especially inside cross-validation) so
  hard instances return their best anytime incumbent on schedule.
- Tune ``lambda_`` and ``alpha_`` with ``alpha_ <= lambda_`` (see
  :doc:`api/tune` and :doc:`tutorials/literati`).

Use **Random SG Forests** (:class:`~sgtlearn.RandomSGForestClassifier`,
:class:`~sgtlearn.RandomSGForestRegressor`) when:

- Predictive accuracy matters more than explaining a single tree (and optionally
  follow with ``TAO_refine``).

Rule of Thumb
-------------

- **High-switchpoint shape functions** → start with **ShapeCART**, then test
  **TAO refinement**.
- **Low-switchpoint shape functions (2–3 change points) and global optimality**
  → use **Literati** with a realistic ``time_limit``.
- **Maximum accuracy without single-tree interpretability** → use
  **Random SG Forests**.
