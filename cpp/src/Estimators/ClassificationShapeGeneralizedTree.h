#pragma once

/**
 * @file Estimators/ClassificationShapeGeneralizedTree.h
 * @brief Multivariate shape-generalized classification tree (outer ``OuterTreeBuilder`` + inner branching fits).
 */

#include <stdexcept>
#include <functional>
#include "Domain/LearningCriterion.h"
#include "Domain/FeatureInfo.h"
#include "Estimators/ShapeGeneralizedTree.h"
#include "Estimators/ShapeFunctions/ShapeFunctionNode.h"
#include "algorithms/FeatureBagging.h"
#include "algorithms/ShapeGeneralizedTreeParams.h"
#include "algorithms/OuterTreeBuilder.h"

#include <armadillo>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

/**
 * Shape-Generalized Tree, classification variant.
 *
 * Responsibilities (by phase):
 * - **Outer growth** (`OuterTreeBuilder`): best-first regularized expansion;
 *   per-node split search and child creation via lambdas in ``fit``; commit
 *   step remains a local lambda in ``fit``.
 * - **Per-node split search** (``fit`` lambdas): compare root and weighted
 *   k-means initialization, then retain the lowest-penalized-impurity feasible
 *   assignment encountered, including rejected coordinate-descent moves.
 * - **Leaf state**: `fillLeafHistogram` or aggregated discretizer stats after a
 *   committed split.
 * - **Inference**: `predict` / `predictProba` walk childIndices_ using
 *   `routeFeatureValueToPartition`.
 *
 * At every outer-tree node, for each candidate feature:
 *   1. **Discretize**: train `UnivariateClassificationDiscretizer` on the
 *      node's samples (per-bin class counts and training column indices).
 *   2. **Partition search** : for each
 *      ``k`` in ``[2, min(numBins, numPartitions)]``, seed assignments
 *      with the lower-impurity root/k-means map and run coordinate descent.
 *   3. **Selection**: retain feasible binary roots/fallbacks and every feasible
 *      scored trial. Rank total weighted impurity decrease minus constant complexity costs;
 *      compact occupied labels and require ``minLeafSize`` per utilized branch.
 *      Only features with admissible univariate splits enter pair screening.
 *
 * The best-scoring feature wins; its inner discretizer + bin->partition
 * mapping become the routing rule for that node, with ``k`` children (``k``
 * may be less than ``numPartitions``). The outer loop uses `OuterTreeBuilder`
 * like Python's heap over impurity decrease.
 *
 * Inputs use Armadillo's column-major convention: X has shape
 * (numFeatures, numSamples); each column is one sample. Outer routing
 * considers every row index ``0 .. numFeatures-1`` (no separate candidate list).
 *
 * @note Only `LearningCriterion::Entropy` and `LearningCriterion::Gini` are
 *       accepted; other criteria throw from the constructor.
 */
class ClassificationShapeGeneralizedTree : public ShapeGeneralizedTree {
public:
  /**
   * @param criterion       impurity for inner splits, partition scoring, and
   *                        coordinate descent (Entropy or Gini).
   * @param numClasses      per-output class counts. A single entry is expanded
   *                        to match ``y.n_rows`` at ``fit``; length may also
   *                        equal the number of outputs. Scalar single-output
   *                        is just ``{K}``.
   * @param numPartitions   fan-out of every internal routing node (>= 2).
   * @param outerParams     tree-building params for the outer routing tree.
   * @param innerParams     tree-building params for the per-feature inner
   *                        univariate discretizer.
   * @param cdParams         coordinate-descent loop parameters.
   * @param random_state     seed for the tree-owned RNG (reseeds at each ``fit``).
   * @param featureBagging   per-node subset of candidate feature indices; empty
   *                         ``std::function`` defaults to all candidates.
   */
  ClassificationShapeGeneralizedTree(
      LearningCriterion criterion, std::vector<size_t> numClasses,
      size_t numPartitions, TreeBuildingParams outerParams = {},
      TreeBuildingParams innerParams = {1, 1e-7, 0, 32, 0.0},
      CoordinateDescentParams cdParams = {}, uint64_t random_state = 42,
      FeatureBaggingPickFn featureBagging = {}, size_t pairwiseCandidates = 0,
      double pairwisePenalty = 0.0,
      InnerDiscretizerKind innerDiscretizerKind =
          InnerDiscretizerKind::Multivariate);

  /** Convenience overload: single-output / shared class count ``{numClasses}``. */
  ClassificationShapeGeneralizedTree(
      LearningCriterion criterion, size_t numClasses, size_t numPartitions,
      TreeBuildingParams outerParams = {},
      TreeBuildingParams innerParams = {1, 1e-7, 0, 32, 0.0},
      CoordinateDescentParams cdParams = {}, uint64_t random_state = 42,
      FeatureBaggingPickFn featureBagging = {}, size_t pairwiseCandidates = 0,
      double pairwisePenalty = 0.0,
      InnerDiscretizerKind innerDiscretizerKind =
          InnerDiscretizerKind::Multivariate)
      : ClassificationShapeGeneralizedTree(
            criterion, std::vector<size_t>{numClasses}, numPartitions,
            outerParams, innerParams, cdParams, random_state,
            std::move(featureBagging), pairwiseCandidates, pairwisePenalty,
            innerDiscretizerKind) {}

  ~ClassificationShapeGeneralizedTree() = default;

  ClassificationShapeGeneralizedTree(
      const ClassificationShapeGeneralizedTree &) = delete;
  ClassificationShapeGeneralizedTree &
  operator=(const ClassificationShapeGeneralizedTree &) = delete;
  ClassificationShapeGeneralizedTree(ClassificationShapeGeneralizedTree &&) noexcept =
      default;
  ClassificationShapeGeneralizedTree &
  operator=(ClassificationShapeGeneralizedTree &&) noexcept = default;

  /**
   * Fit the routing tree.
   *
   * @param X  (numFeatures, numSamples) column-major; one sample per column.
   *           Routing candidates are row indices ``0 .. numFeatures-1``.
   * @param y  (numOutputs, numSamples) integer class labels; output ``o`` has
   *           labels in ``[0, classesPerOutput[o])``. Single-output is
   *           ``n_rows == 1``.
   *
   * @param features  logical feature groups resolved in Python.
   *
   * @throws std::invalid_argument on shape / label-range mismatch.
   */
  void fit(const arma::fmat &X, const arma::Mat<size_t> &y,
           const arma::Row<float> &sampleWeights,
           const std::vector<FeatureInfo> &features);

  /**
   * Fit the routing tree directly on soft class probability targets.
   *
   * @param X       (numFeatures, numSamples) column-major; one sample per column.
   * @param yProbs  (sum(classesPerOutput), numSamples) column-major; column ``j``
   *                contains concatenated per-output probability distributions
   *                for sample ``j`` (non-negative, summing to 1 per output).
   * @param sampleWeights  length-numSamples per-sample weights.
   * @param features       logical feature groups resolved in Python.
   *
   * @throws std::invalid_argument on shape / probability-range mismatch.
   */
  void fit(const arma::fmat &X, const arma::mat &yProbs,
           const arma::Row<float> &sampleWeights,
           const std::vector<FeatureInfo> &features);

  /** Hard class predictions, shape (numOutputs, numSamples). */
  arma::Mat<size_t> predict(const arma::fmat &X) const;

  /**
   * Write hard class predictions directly into a contiguous buffer of
   * ``nOutputs_ * X.n_cols`` entries (sample-major: ``out[s * nOutputs + o]``,
   * matching F-contiguous ``(nOutputs, nSamples)`` and C-contiguous
   * ``(nSamples, nOutputs)``).
   */
  void predictInto(const arma::fmat &X, size_t *out) const;

  /**
   * Class probabilities: one ``(classesPerOutput[o], numSamples)`` matrix per
   * output. Single-output returns a length-1 vector.
   */
  std::vector<arma::fmat> predictProba(const arma::fmat &X) const;

  /**
   * Write class probabilities directly into pre-allocated per-output buffers
   * (each of length ``classesPerOutput_[o] * X.n_cols``, sample-major:
   * ``outPtrs[o][s * K_o + c]``).
   */
  void predictProbaInto(const arma::fmat &X,
                        const std::vector<double *> &outPtrs) const;

  /**
   * Recompute cached per-node argMax and normalized probability tables from
   * ``classCounts``, and recompile the flat inference plan. Call after fit
   * or after TAO updates leaf histograms / routers.
   */
  void refreshLeafCaches();

  /**
   * Per-node class histograms (also populated at internal nodes).
   * Shape: ``classCounts[node][output][class]``.
   */
  std::vector<std::vector<std::vector<double>>> classCounts;

  /** Per-output class counts (configured, or fit-resolved when available). */
  const std::vector<size_t> &numClasses() const {
    return classesPerOutput_.empty() ? numClasses_ : classesPerOutput_;
  }

  /** Fit-resolved per-output class counts (empty before ``fit``). */
  const std::vector<size_t> &classesPerOutput() const {
    return classesPerOutput_;
  }

private:
  /** Configured class counts from the ctor (length 1 or nOutputs). */
  std::vector<size_t> numClasses_;
  /** Resolved per-output class counts, set at ``fit`` (length ``nOutputs_``). */
  std::vector<size_t> classesPerOutput_;

  /** Flat per-node argMax class cache: ``leafArgMax_[nodeIdx * nOutputs_ + o]``. */
  std::vector<size_t> leafArgMax_;
  /** Flat per-output normalized probability cache: ``leafProba_[o][nodeIdx * K_o + c]``. */
  std::vector<std::vector<double>> leafProba_;

  /** Resolve ``classesPerOutput_`` from config and ``y``. */
  void resolveOutputLayout(size_t nOutputs);

  /** Summed Gini/entropy over per-output histograms. */
  double impurityForClassCounts(
      const std::vector<std::vector<double>> &classCounts) const;

  /** Empty nested histogram with the correct per-output lengths. */
  std::vector<std::vector<double>> makeEmptyHistogram() const;

  std::vector<std::vector<double>>
  fillLeafHistogram(ShapeFunctionNode &node,
                    const arma::Mat<size_t> &y) const;

  std::vector<std::vector<double>>
  fillLeafHistogram(ShapeFunctionNode &node, const arma::mat &yProbs,
                    const std::vector<size_t> &outputOffsets) const;

  template <typename TargetMat>
  void fitImpl(ShapeFunctionNode &root, const arma::fmat &X,
               const TargetMat &yTarget,
               const std::vector<size_t> &outputOffsets);
};
