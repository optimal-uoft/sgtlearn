#pragma once

/**
 * @file Estimators/ShapeGeneralizedTree.h
 * @brief Common fitted-tree storage, commit, and inference routing for
 *        shape-generalized estimators.
 */

#include "Domain/FeatureInfo.h"
#include "Domain/LearningCriterion.h"
#include "Estimators/ShapeFunctions/ShapeFunctionNode.h"
#include "algorithms/FeatureBagging.h"
#include "algorithms/OuterTreeBuilder.h"
#include "algorithms/ShapeGeneralizedTreeParams.h"

#include <algorithm>
#include <armadillo>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

/**
 * Shared base for classification and regression shape-generalized trees.
 *
 * Holds the outer node array, child index map, shared hyperparameters,
 * feature importance tracking, split commit helper, and leaf-routing walk.
 */
class ShapeGeneralizedTree {
public:
  virtual ~ShapeGeneralizedTree() = default;

  const std::vector<ShapeFunctionNode> &nodes() const { return nodes_; }
  const std::vector<std::vector<size_t>> &childIndices() const {
    return childIndices_;
  }
  std::vector<ShapeFunctionNode> &mutableNodes() { return nodes_; }
  std::vector<std::vector<size_t>> &mutableChildIndices() {
    return childIndices_;
  }

  size_t rootIndex() const { return rootIndex_; }
  size_t numLeaves() const;
  size_t numNodes() const;
  size_t depth() const;
  bool isFitted() const { return fitted_; }
  size_t nOutputs() const { return nOutputs_; }
  bool hasPairNodes() const;

  const arma::vec &featureImportance() const;
  virtual LearningCriterion criterion() const { return criterion_; }
  size_t numPartitions() const { return numPartitions_; }
  const TreeBuildingParams &outerParams() const { return outerParams_; }
  const TreeBuildingParams &innerParams() const { return innerParams_; }
  InnerDiscretizerKind innerDiscretizerKind() const {
    return innerDiscretizerKind_;
  }

  /**
   * Compile the cache-compact flat inference plan from ``nodes_`` and
   * ``childIndices_``. Must be called after fit and after any in-place
   * modification (e.g. TAO).
   */
  void compileInferencePlan();

protected:
  enum class FlatNodeKind : uint8_t {
    Leaf = 0,
    NumericBinary = 1,
    NumericMulti = 2,
    Categorical = 3,
    Pair = 4,
    Generic = 5
  };

  struct FlatInferenceNode {
    FlatNodeKind kind = FlatNodeKind::Leaf;
    uint32_t featureIdx = 0;
    uint32_t nanChild = 0;
    uint32_t dataOffset = 0;
    uint32_t dataCount = 0;
    uint32_t childOffset = 0;
    float threshold = 0.0f;
  };

  struct FlatCatCheck {
    uint32_t featureIdx = 0;
    uint32_t childNode = 0;
  };

  struct FlatPairNode {
    uint8_t isLeaf = 1;
    uint8_t isCategorical = 0;
    uint32_t rawFeature = 0;
    uint32_t left = 0;
    uint32_t childOrRight = 0;
    uint32_t missing = 0;
    uint32_t catOffset = 0;
    uint32_t catCount = 0;
    float threshold = 0.0f;
  };

  ShapeGeneralizedTree(
      LearningCriterion criterion, size_t numPartitions,
      TreeBuildingParams outerParams, TreeBuildingParams innerParams,
      CoordinateDescentParams cdParams, uint64_t random_state,
      FeatureBaggingPickFn featureBagging, size_t pairwiseCandidates,
      double pairwisePenalty,
      InnerDiscretizerKind innerDiscretizerKind =
          InnerDiscretizerKind::Multivariate);

  /** Commit an accepted outer split and push its child nodes onto ``nodes_``. */
  void commitSplitAndPushChildren(ShapeFunctionNode &parent,
                                  std::vector<ShapeFunctionNode> &children);

  /**
   * Shared fit preamble: validate X/y/weight shapes, store fit metadata, seed
   * RNG, reset node/importance buffers, and return the initialized root node.
   */
  ShapeFunctionNode prepareFitState(const arma::fmat &X, size_t yCols,
                                    size_t yRows,
                                    const arma::Row<float> &sampleWeights,
                                    const std::vector<FeatureInfo> &features,
                                    const char *caller);

  /** Draw candidate logical feature indices for the current node via feature bagging. */
  std::vector<size_t> sampleFeatureSubset();

  /** Clear transient fit indices, normalize importances, compile inference plan, and mark fitted. */
  void finalizeFit();

  /** Validate fitted tree invariants before prediction. */
  void validateFittedForPredict(const char *caller) const;

  /** Validate fitted tree and input feature count once up front before prediction. */
  void validateInputForPredict(const arma::fmat &X, const char *caller) const;

  /**
   * Fast-path walk from ``rootIndex_`` to leaf node index using the compiled
   * flat inference plan. Caller must have validated ``X`` via
   * ``validateInputForPredict``.
   */
  inline size_t routeSampleColToLeafIndex(const arma::fmat &X,
                                          const float *colPtr,
                                          arma::uword sampleCol,
                                          const char *caller) const {
    uint32_t idx = static_cast<uint32_t>(rootIndex_);
    const FlatInferenceNode *nodesPtr = flatNodes_.data();
    const float *threshPtr = flatThresholds_.data();
    const uint32_t *childPtr = flatChildNodes_.data();
    const FlatCatCheck *catPtr = flatCatChecks_.data();
    const FlatPairNode *pairPtr = flatPairNodes_.data();
    const uint32_t *pairCatPtr = flatPairCatFeatures_.data();

    while (true) {
      const FlatInferenceNode &fn = nodesPtr[idx];
      switch (fn.kind) {
      case FlatNodeKind::Leaf:
        return static_cast<size_t>(idx);
      case FlatNodeKind::NumericBinary: {
        const float v = colPtr[fn.featureIdx];
        if (!std::isfinite(v)) {
          idx = fn.nanChild;
        } else {
          idx = (v <= fn.threshold) ? fn.dataOffset : fn.dataCount;
        }
        break;
      }
      case FlatNodeKind::NumericMulti: {
        const float v = colPtr[fn.featureIdx];
        if (!std::isfinite(v)) {
          idx = fn.nanChild;
        } else {
          const float *th = threshPtr + fn.dataOffset;
          const uint32_t nT = fn.dataCount;
          uint32_t bin = 0;
          if (nT <= 12) {
            for (uint32_t i = 0; i < nT; ++i)
              bin += static_cast<uint32_t>(v > th[i]);
          } else {
            bin = static_cast<uint32_t>(std::lower_bound(th, th + nT, v) - th);
          }
          idx = childPtr[fn.childOffset + bin];
        }
        break;
      }
      case FlatNodeKind::Categorical: {
        uint32_t next = fn.nanChild;
        const FlatCatCheck *checks = catPtr + fn.dataOffset;
        const uint32_t count = fn.dataCount;
        for (uint32_t i = 0; i < count; ++i) {
          if (colPtr[checks[i].featureIdx] >= 0.5f) {
            next = checks[i].childNode;
            break;
          }
        }
        idx = next;
        break;
      }
      case FlatNodeKind::Pair: {
        uint32_t pIdx = fn.dataOffset;
        while (true) {
          const FlatPairNode &pn = pairPtr[pIdx];
          if (pn.isLeaf) {
            idx = pn.childOrRight;
            break;
          }
          if (pn.isCategorical) {
            bool anyActive = false;
            const uint32_t *catFeats = pairCatPtr + pn.catOffset;
            for (uint32_t i = 0; i < pn.catCount; ++i) {
              if (colPtr[catFeats[i]] >= 0.5f) {
                anyActive = true;
                break;
              }
            }
            if (!anyActive) {
              pIdx = pn.missing;
            } else {
              pIdx =
                  (colPtr[pn.rawFeature] >= 0.5f) ? pn.childOrRight : pn.left;
            }
          } else {
            const float v = colPtr[pn.rawFeature];
            if (!std::isfinite(v)) {
              pIdx = pn.missing;
            } else {
              pIdx = (v <= pn.threshold) ? pn.left : pn.childOrRight;
            }
          }
        }
        break;
      }
      case FlatNodeKind::Generic: {
        const size_t part = nodes_[idx].routeSampleToPartition(X, sampleCol);
        if (part >= childIndices_[idx].size())
          throw std::runtime_error(std::string(caller) +
                                   ": child partition out of range");
        const size_t next = childIndices_[idx][part];
        if (next >= nodes_.size())
          throw std::runtime_error(std::string(caller) +
                                   ": child node index out of range");
        idx = static_cast<uint32_t>(next);
        break;
      }
      }
    }
  }

  /** Walk from ``rootIndex_`` to a leaf node for sample column ``s``. */
  const ShapeFunctionNode &routeSampleToLeaf(const arma::fmat &X,
                                             arma::uword sampleCol,
                                             const char *caller) const;

  bool fitted_ = false;

  LearningCriterion criterion_;
  size_t numPartitions_;
  TreeBuildingParams outerParams_;
  TreeBuildingParams innerParams_;
  CoordinateDescentParams cdParams_;
  uint64_t random_state_;
  std::mt19937_64 rng_;
  FeatureBaggingPickFn featureBagging_;
  size_t pairwiseCandidates_ = 0;
  double pairwisePenalty_ = 0.0;
  InnerDiscretizerKind innerDiscretizerKind_ = InnerDiscretizerKind::Multivariate;
  std::vector<FeatureInfo> features_;
  OuterTreeBuilder outerTreeBuilder_;
  size_t nOutputs_ = 1;
  arma::Row<float> fitSampleWeights_;
  double rootTotalWeight_ = 0.0;

  std::vector<ShapeFunctionNode> nodes_;
  std::vector<std::vector<size_t>> childIndices_;
  size_t rootIndex_ = 0;

  std::vector<FlatInferenceNode> flatNodes_;
  std::vector<float> flatThresholds_;
  std::vector<uint32_t> flatChildNodes_;
  std::vector<FlatCatCheck> flatCatChecks_;
  std::vector<FlatPairNode> flatPairNodes_;
  std::vector<uint32_t> flatPairCatFeatures_;
  size_t maxRequiredFeatureIndex_ = 0;
  bool hasInternalNodes_ = false;

  arma::vec featureImportance_;
  arma::vec sumOfNodeImportancesByFeature_;
  double totalNodeImportanceSum_ = 0.0;
};
