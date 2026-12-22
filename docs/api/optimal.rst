Optimal Trees (Literati)
========================

.. currentmodule:: sgtlearn.optimal

``sgtlearn.optimal`` provides anytime optimal Shape Generalized Trees via
AO* best-first search with adaptive CART lookahead candidate generation.

At each depth level, CART proposes candidate split thresholds according to
``inner_discretizer`` (``"multivariate"`` joint best-first CART across features
by default, or ``"univariate"`` independent per-feature 1D CART), and the AO*
solver searches over binary shape-function splits with up to ``max_order``
change points. Complexity is regularized per sample by ``lambda_`` (per split)
and ``alpha_`` (per change point beyond the first when ``max_order > 1``).
Because search is anytime, stopping early on ``time_limit``, ``max_iter``, or
``memory_limit`` still yields a valid incumbent tree with primal/dual bounds
(:attr:`~LiteratiClassifier.root_primal`, :attr:`~LiteratiClassifier.root_dual`)
and convergence history (``history_``).

Fitted estimators expose :meth:`~LiteratiClassifier.tree_export`, which returns
the common dictionary format accepted by :func:`~sgtlearn.plot_tree`,
:func:`~sgtlearn.export_text`, and :func:`~sgtlearn.export_graphviz` (see
:doc:`plotting`), as well as :meth:`~LiteratiClassifier.export_tree` for
preorder node dictionaries. :class:`LiteratiClassifier` also provides native
:meth:`~LiteratiClassifier.predict_proba`,
:meth:`~LiteratiClassifier.predict_log_proba`,
:meth:`~LiteratiClassifier.get_depth`, and
:meth:`~LiteratiClassifier.get_n_leaves` matching scikit-learn's
``DecisionTreeClassifier`` API. See :doc:`../tutorials/literati` for a worked
example.

LiteratiClassifier
------------------

.. autoclass:: LiteratiClassifier
   :members:
   :inherited-members: BaseEstimator, ClassifierMixin
   :show-inheritance:

LiteratiRegressor
-----------------

.. autoclass:: LiteratiRegressor
   :members:
   :inherited-members: BaseEstimator, RegressorMixin
   :show-inheritance:
