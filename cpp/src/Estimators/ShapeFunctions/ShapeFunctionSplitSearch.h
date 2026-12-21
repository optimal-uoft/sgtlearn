#pragma once

/**
 * @file Estimators/ShapeFunctions/ShapeFunctionSplitSearch.h
 * @brief Shared helpers for per-node shape-function split search.
 */

#include "Estimators/ShapeFunctions/ShapeFunctionNode.h"
#include "Discretizers/InnerDiscretizerBase.h"
#include "Domain/LearningCriterion.h"
#include "algorithms/ShapeBranchingTypes.h"
#include "algorithms/ShapeGeneralizedTreeParams.h"

#include <armadillo>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <vector>

struct ShapeBranchAssignmentSearchResult {
  double regularizedGain = -std::numeric_limits<double>::infinity();
  size_t chosenK = 0;
  std::vector<size_t> assignments;
  std::vector<size_t> partitionSampleCounts;
  /** Classification: nested ``[partition][output][class]``. */
  std::vector<std::vector<std::vector<double>>> partitionClassCounts;
  /** Regression MSE: nested ``[partition][output][Σw·y, Σw·y²]``. */
  std::vector<std::vector<std::vector<double>>> partitionAggStats;
  std::vector<double> partitionWeights;
  /** Root-weight-normalized, output-averaged raw impurity decrease (W_node / W_root * ΔH). */
  double impurityDecrease = 0.0;
  double childImpurity = 0.0;
  bool found = false;
  /** Root meets occupied-branch count constraints, regardless of minimum gain. */
  bool rootFeasible = false;
};

struct ShapeBranchAssignmentSearch {
  /** Raw-impurity proxy, independent of whether growth can pay its costs. */
  ShapeBranchAssignmentSearchResult rawBest;
  /** Raw-positive candidates by actual occupied arity; costs may prevent growth. */
  std::vector<ShapeBranchAssignmentSearchResult> byArity;
};

struct ShapeBestBranchingState {
  double regularizedGain = -std::numeric_limits<double>::infinity();
  ShapeBranchingResult<std::vector<double>> branching;
  std::vector<double> binWeights;
  std::vector<std::vector<std::vector<double>>> nestedLeafStats;
  std::shared_ptr<const InnerDiscretizerBase> winningDiscretizer;
  /** Column indices into ``X`` used for routing at inference. */
  arma::uvec routingColumnIndices;
  std::vector<size_t> logicalFeatureIndices;
};

struct UnivariateProxy {
  size_t logicalIndex = 0;
  size_t numPartitions = 0;
  double childImpurity = 0.0;
  std::vector<size_t> partitions;
};

struct PairProxy {
  double score = 0.0;
  size_t first = 0;
  size_t second = 0;
};

void markShapeFunctionNodeAsLeaf(ShapeFunctionNode &node);

void fillSampleBinsFromDiscretizer(
    size_t xSubCols, const std::vector<std::vector<size_t>> &perBinCols,
    std::vector<size_t> &sampleBins);

arma::Row<float> subSampleWeights(const arma::Row<float> &weights,
                                  const arma::uvec &subIdx);

void applySharedShapeBranchingFields(
    ShapeBestBranchingState &best, const ShapeBranchAssignmentSearchResult &search,
    size_t featureIndex, size_t xSubCols,
    const std::vector<std::vector<size_t>> &perBinCols);

bool featureHasBetterShapeBranching(
    const ShapeBranchAssignmentSearchResult &search,
    ShapeBestBranchingState &best, size_t featureIndex, size_t xSubCols,
    const arma::uvec &routingColumnIndices,
    const std::shared_ptr<InnerDiscretizer<std::vector<double>>> &disc,
    const std::function<void(
        ShapeBestBranchingState &, const ShapeBranchAssignmentSearchResult &,
        const std::vector<std::vector<std::vector<double>>> &)> &
        applyTaskFields);

void retainShapeBranchingCandidates(
    const ShapeBranchAssignmentSearch &search,
    std::vector<ShapeBestBranchingState> &candidates,
    const std::vector<size_t> &logicalFeatures, size_t xSubCols,
    const arma::uvec &routingColumnIndices,
    const std::shared_ptr<InnerDiscretizer<std::vector<double>>> &disc,
    double pairwisePenalty,
    const std::function<void(
        ShapeBestBranchingState &, const ShapeBranchAssignmentSearchResult &,
        const std::vector<std::vector<std::vector<double>>> &)> &applyTaskFields);

/**
 * Search partition counts k in [2, min(numBins, treeNumPartitions)] on a trained
 * inner discretizer and retain the lowest raw child impurity at each actual
 * occupied arity. Return a raw-impurity proxy independently of growth costs.
 * parentImp and childImpurity average outputs; CD's objective remains unchanged.
 *
 * Leaf stats are nested ``[bin][output][*]`` (class counts or MSE moments).
 * Gini/entropy use classifier search; regression criteria retain regression search.
 */
ShapeBranchAssignmentSearch searchShapeBranchAssignmentFromDiscretizer(
    InnerDiscretizer<std::vector<double>> &disc, LearningCriterion criterion,
    double parentImp, size_t treeNumPartitions,
    const TreeBuildingParams &outerParams,
    const CoordinateDescentParams &cdParams,
    std::mt19937_64 &rng,
    const std::vector<size_t> &classesPerOutput = {}, size_t nOutputs = 1,
    const arma::Mat<float> *ysub = nullptr, const arma::Row<float> *wsub = nullptr,
    size_t xSubCols = 0, bool hasNanRoutingBin = true,
    double rootTotalWeight = 0.0);

std::vector<std::vector<size_t>>
routeSamplesToPartitions(const ShapeFunctionNode &parent);

std::vector<ShapeFunctionNode>
makeRoutedChildNodes(const ShapeFunctionNode &parent,
                     const std::vector<std::vector<size_t>> &buckets,
                     size_t treeNumPartitions);

/** Append one admissible univariate feature's partition proxy for pair screening. */
void appendUnivariateProxy(
    std::vector<UnivariateProxy> &proxies, size_t logicalIdx, size_t xSubCols,
    const InnerDiscretizer<std::vector<double>> &proxyDisc,
    const ShapeBranchAssignmentSearchResult &featureBest);

/**
 * Score all unordered pairs of univariate proxies with ``crossedImpurityFn(i, j)``
 * and return the top ``pairwiseCandidates`` pairs (tie-broken by feature indices).
 */
std::vector<PairProxy> selectTopPairProxies(
    std::vector<UnivariateProxy> &proxies, size_t pairwiseCandidates,
    const std::function<double(const UnivariateProxy &, const UnivariateProxy &)> &
        crossedImpurityFn);

/** Materialize ``RetainedPairCandidate`` metadata from selected ``PairProxy``s. */
std::vector<RetainedPairCandidate> buildRetainedPairCandidates(
    const std::vector<PairProxy> &retained,
    const std::vector<FeatureInfo> &features);

/**
 * Convert winning per-arity ``ShapeBestBranchingState``s into candidate
 * ``ShapeFunctionNode`` splits for ``OuterTreeBuilder``.
 */
std::vector<ShapeFunctionNode> materializeSplitCandidates(
    const ShapeFunctionNode &node,
    std::vector<ShapeBestBranchingState> &candidates,
    const std::vector<RetainedPairCandidate> &retainedPairCandidates,
    double outerEps, bool isClassification, bool keepRegressionLeafStats);
