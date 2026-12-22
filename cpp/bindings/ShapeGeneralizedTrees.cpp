/**
 * @file ShapeGeneralizedTrees.cpp
 * @brief pybind11 module ``ShapeGeneralizedTrees`` exposing the classification
 *        and regression shape-generalized tree estimators.
 *
 * Inputs follow the sklearn convention (X is (n_samples, n_features),
 * C-contiguous). The `_arma_bridge.h` helper turns those into Armadillo
 * matrices with zero copies in the canonical case. The wrapper classes
 * themselves live in `_sgt_estimators.h` so sibling modules (e.g.
 * ``TreeAlternatingOptimization``) can operate on the same estimator types.
 */

#include "_sgt_estimators.h"

#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <string>

namespace py = pybind11;
using sgt::bindings::ClassificationShapeGeneralizedTreePy;
using sgt::bindings::RegressionShapeGeneralizedTreePy;

PYBIND11_MODULE(ShapeGeneralizedTrees, m) {
  m.doc() =
      "Shape-Generalized Tree bindings (classification and regression).";

  py::class_<ClassificationShapeGeneralizedTreePy>(
      m, "ClassificationShapeGeneralizedTree")
      .def(py::init([](std::string criterion, py::object num_classes,
                       size_t num_partitions, size_t outer_min_leaf_size,
                       double outer_min_gain_split, size_t outer_max_depth,
                       size_t outer_max_leaf_nodes, size_t inner_min_leaf_size,
                       double inner_min_gain_split, size_t inner_max_depth,
                       size_t inner_max_leaf_nodes,
                       size_t coordinate_descent_max_iters,
                       size_t coordinate_descent_patience,
                       uint64_t random_state,
                       py::object max_features, size_t pairwise_candidates,
                       double pairwise_penalty, double branching_penalty,
                       std::string inner_discretizer) {
             return ClassificationShapeGeneralizedTreePy(
                 std::move(criterion), std::move(num_classes), num_partitions,
                 outer_min_leaf_size, outer_min_gain_split, outer_max_depth,
                 outer_max_leaf_nodes, inner_min_leaf_size, inner_min_gain_split,
                 inner_max_depth, inner_max_leaf_nodes,
                 coordinate_descent_max_iters, coordinate_descent_patience,
                 random_state,
                 std::move(max_features), pairwise_candidates,
                 pairwise_penalty, branching_penalty,
                 std::move(inner_discretizer));
           }),
           py::arg("criterion") = "gini", py::arg("num_classes"),
           py::arg("num_partitions") = 2,
           py::arg("outer_min_leaf_size") = 1,
           py::arg("outer_min_gain_split") = 1e-7,
           py::arg("outer_max_depth") = 0,
           py::arg("outer_max_leaf_nodes") = 0,
           py::arg("inner_min_leaf_size") = 1,
           py::arg("inner_min_gain_split") = 1e-7,
           py::arg("inner_max_depth") = 0,
           py::arg("inner_max_leaf_nodes") = 32,
           py::arg("coordinate_descent_max_iters") = 10,
           py::arg("coordinate_descent_patience") = 5,
           py::arg("random_state") = 42,
           py::arg("max_features") = py::none(),
           py::arg("pairwise_candidates") = 0,
           py::arg("pairwise_penalty") = 0.0,
           py::arg("branching_penalty") = 0.0,
           py::arg("inner_discretizer") = "multivariate")
      .def("fit", &ClassificationShapeGeneralizedTreePy::fit, py::arg("X"),
           py::arg("y"), py::arg("sample_weight") = py::none(),
           py::arg("features"),
           "Fit the routing tree. X is (n_samples, n_features) float32; y is "
           "uint class labels, 1-D (n_samples,) or 2-D (n_samples, n_outputs). "
           "Optional sample_weight is 1-D float32. features is a list of dicts "
           "with 'type' ('continuous' or 'categorical') and 'indices' (the X "
           "columns of each logical feature).")
      .def("fit_probs", &ClassificationShapeGeneralizedTreePy::fitProbs,
           py::arg("X"), py::arg("y_probs"),
           py::arg("sample_weight") = py::none(), py::arg("features"),
           "Fit the routing tree directly on soft class probability targets. "
           "X is (n_samples, n_features) float32; y_probs is (n_samples, "
           "sum(num_classes)) float64 with non-negative rows summing to 1 per "
           "output. Optional sample_weight is 1-D float32.")
      .def("predict", &ClassificationShapeGeneralizedTreePy::predict,
           py::arg("X"),
           "Predict class labels for X (shape (n_samples, n_features)). Returns "
           "(n_samples,) for a single output or (n_samples, n_outputs) for "
           "multi-output.")
      .def("predict_proba", &ClassificationShapeGeneralizedTreePy::predictProba,
           py::arg("X"),
           "Predict class probabilities for X. Single output: a "
           "(n_samples, n_classes) array. Multi-output: a list of such arrays, "
           "one per output.")
      .def_property_readonly(
          "num_leaves", &ClassificationShapeGeneralizedTreePy::numLeaves)
      .def_property_readonly(
          "num_nodes", &ClassificationShapeGeneralizedTreePy::numNodes)
      .def_property_readonly(
          "depth", &ClassificationShapeGeneralizedTreePy::depth)
      .def_property_readonly(
          "n_outputs", &ClassificationShapeGeneralizedTreePy::nOutputs)
      .def_property_readonly(
          "classes_per_output",
          &ClassificationShapeGeneralizedTreePy::classesPerOutput)
      .def_property_readonly(
          "is_fitted", &ClassificationShapeGeneralizedTreePy::isFitted)
      .def_property_readonly(
          "has_pair_nodes", &ClassificationShapeGeneralizedTreePy::hasPairNodes)
      .def_property_readonly(
          "feature_importance",
          &ClassificationShapeGeneralizedTreePy::featureImportance,
          "Normalized feature importances aligned with the features sequence "
          "passed to fit (all zeros if the tree has no split). Computed at fit "
          "and not updated by TreeAlternatingOptimization. Available only "
          "after training.")
      .def("tree_export", &ClassificationShapeGeneralizedTreePy::tree_export,
           "Return a flat snapshot of the fitted tree as a Python dict.");

  py::class_<RegressionShapeGeneralizedTreePy>(
      m, "RegressionShapeGeneralizedTree")
      .def(py::init([](std::string criterion, size_t num_partitions,
                       size_t outer_min_leaf_size, double outer_min_gain_split,
                       size_t outer_max_depth, size_t outer_max_leaf_nodes,
                       size_t inner_min_leaf_size, double inner_min_gain_split,
                       size_t inner_max_depth, size_t inner_max_leaf_nodes,
                       size_t coordinate_descent_max_iters,
                       size_t coordinate_descent_patience,
                       uint64_t random_state,
                       py::object max_features, size_t pairwise_candidates,
                       double pairwise_penalty, double branching_penalty,
                       std::string inner_discretizer) {
             return RegressionShapeGeneralizedTreePy(
                 std::move(criterion), num_partitions, outer_min_leaf_size,
                 outer_min_gain_split, outer_max_depth, outer_max_leaf_nodes,
                 inner_min_leaf_size, inner_min_gain_split, inner_max_depth,
                 inner_max_leaf_nodes, coordinate_descent_max_iters,
                 coordinate_descent_patience,
                 random_state, std::move(max_features), pairwise_candidates,
                 pairwise_penalty, branching_penalty,
                 std::move(inner_discretizer));
           }),
           py::arg("criterion") = "squared_error",
           py::arg("num_partitions") = 2, py::arg("outer_min_leaf_size") = 1,
           py::arg("outer_min_gain_split") = 1e-7, py::arg("outer_max_depth") = 0,
           py::arg("outer_max_leaf_nodes") = 0,
           py::arg("inner_min_leaf_size") = 1,
           py::arg("inner_min_gain_split") = 1e-7, py::arg("inner_max_depth") = 0,
           py::arg("inner_max_leaf_nodes") = 32,
           py::arg("coordinate_descent_max_iters") = 10,
           py::arg("coordinate_descent_patience") = 5,
           py::arg("random_state") = 42, py::arg("max_features") = py::none(),
           py::arg("pairwise_candidates") = 0,
           py::arg("pairwise_penalty") = 0.0,
           py::arg("branching_penalty") = 0.0,
           py::arg("inner_discretizer") = "multivariate",
           R"(Regression tree. For each branch count, ``squared_error`` seeds bins with
weighted k-means over bin means, starts from the inner tree's root split instead
when that is no worse, and refines with coordinate descent, keeping the best
feasible assignment per arity. ``absolute_error`` / ``mae`` score the root split
and round-robin seeds and skip coordinate descent unless ``SGTLEARN_MAE_CD=1``.)")
      .def("fit", &RegressionShapeGeneralizedTreePy::fit, py::arg("X"),
           py::arg("y"), py::arg("sample_weight") = py::none(),
           py::arg("features"),
           "Fit the routing tree. X is (n_samples, n_features) float32; y is "
           "float32 targets, 1-D (n_samples,) or 2-D (n_samples, n_outputs). "
           "Optional sample_weight is 1-D float32. features is a list of dicts "
           "with 'type' ('continuous' or 'categorical') and 'indices' (the X "
           "columns of each logical feature).")
      .def("predict", &RegressionShapeGeneralizedTreePy::predict, py::arg("X"),
           "Predict targets for X. Returns (n_samples,) for a single output or "
           "(n_samples, n_outputs) for multi-output.")
      .def_property_readonly("num_leaves",
                             &RegressionShapeGeneralizedTreePy::numLeaves)
      .def_property_readonly("num_nodes",
                             &RegressionShapeGeneralizedTreePy::numNodes)
      .def_property_readonly("depth",
                             &RegressionShapeGeneralizedTreePy::depth)
      .def_property_readonly("n_outputs",
                             &RegressionShapeGeneralizedTreePy::nOutputs)
      .def_property_readonly("is_fitted",
                             &RegressionShapeGeneralizedTreePy::isFitted)
      .def_property_readonly(
          "has_pair_nodes", &RegressionShapeGeneralizedTreePy::hasPairNodes)
      .def_property_readonly(
          "feature_importance",
          &RegressionShapeGeneralizedTreePy::featureImportance,
          "Normalized feature importances aligned with the features sequence "
          "passed to fit (all zeros if the tree has no split). Computed at fit "
          "and not updated by TreeAlternatingOptimization. Available only "
          "after training.")
      .def_property_readonly(
          "leaf_regression_stats",
          &RegressionShapeGeneralizedTreePy::leafRegressionStats)
      .def_property_readonly("leaf_num_samples",
                             &RegressionShapeGeneralizedTreePy::leafNumSamples)
      .def("tree_export", &RegressionShapeGeneralizedTreePy::tree_export,
           "Return a flat snapshot of the fitted tree as a Python dict.");
}
