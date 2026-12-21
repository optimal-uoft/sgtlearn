sgtlearn
========

``sgtlearn`` is a Python package for learning **Shape Generalized Trees (SGTs)** —
decision trees where each internal node applies a learnable, axis-aligned
*shape function* to one or two logical features, producing non-linear yet
interpretable splits.

It implements the algorithms from the NeurIPS 2025 paper
`Empowering Decision Trees via Shape Function Branching
<https://neurips.cc/virtual/2025/loc/san-diego/poster/115950>`_ and the
NeurIPS 2026 paper `Literati: Towards Anytime Optimal Shape Generalized Trees
via AO* <https://arxiv.org/abs/2609.09299>`_, with a ``scikit-learn``-compatible
estimator API backed by native C++/pybind11 extensions.

Highlights
----------

- **ShapeCART induction:** fast native induction for :class:`~sgtlearn.SGTClassifier`
  and :class:`~sgtlearn.SGTRegressor` with multivariate inner discretization by
  default (``inner_discretizer="multivariate"``), multi-way branching
  (``branching_factor``), and opt-in bivariate splits (:math:`\mathrm{S}^2\mathrm{GT}`).
- **Literati optimal trees:** anytime AO* search with adaptive CART lookahead
  in ``sgtlearn.optimal`` (:class:`~sgtlearn.optimal.LiteratiClassifier`,
  :class:`~sgtlearn.optimal.LiteratiRegressor`).
- **Explicit TAO refinement:** post-induction Tree-Alternating Optimization via
  :func:`~sgtlearn.tao.TAO_refine` for single trees and forests.
- **Ensembles & tuning:** bootstrap ensembles via
  :class:`~sgtlearn.RandomSGForestClassifier` /
  :class:`~sgtlearn.RandomSGForestRegressor` and search spaces in
  :doc:`api/tune`.
- **Unified inspection:** visualize and export both ShapeCART and Literati trees
  with :func:`~sgtlearn.plot_tree`, :func:`~sgtlearn.export_text`, and
  :func:`~sgtlearn.export_graphviz`.

See :doc:`roadmap` for implemented and planned features, or the canonical
research repository at `optimal-uoft/Empowering-DTs-via-Shape-Functions
<https://github.com/optimal-uoft/Empowering-DTs-via-Shape-Functions>`_.

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   installation
   quickstart
   algorithms
   agents

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorials/shape-functions
   tutorials/bivariate-branching
   tutorials/categorical-features
   tutorials/feature-importance
   tutorials/sgt-k
   tutorials/structure-and-accuracy
   tutorials/inspecting-trees
   tutorials/forests
   tutorials/regression
   tutorials/tao
   tutorials/literati
   tutorials/distilling-tabular-foundation-models
   tutorials/hyperparameter-tuning

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/index

.. toctree::
   :maxdepth: 1
   :caption: Project

   roadmap

Indices
-------

* :ref:`genindex`
* :ref:`search`
