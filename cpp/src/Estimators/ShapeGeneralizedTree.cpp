/**
 * @file Estimators/ShapeGeneralizedTree.cpp
 * @brief Shared tree construction, commit, and inference routing for
 *        shape-generalized estimators.
 */

#include "Estimators/ShapeGeneralizedTree.h"

#include "Discretizers/categorical/CategoricalDiscretizer.h"
#include "Discretizers/pair/PairDiscretizerBase.h"
#include "Discretizers/univariate/UnivariateDiscretizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

inline float doubleThresholdToFloat(double t) noexcept {
  if (std::isnan(t))
    return std::numeric_limits<float>::quiet_NaN();
  if (t >= static_cast<double>(std::numeric_limits<float>::max()))
    return std::numeric_limits<float>::infinity();
  if (t < static_cast<double>(std::numeric_limits<float>::lowest()))
    return -std::numeric_limits<float>::infinity();
  float f = static_cast<float>(t);
  if (static_cast<double>(f) > t)
    f = std::nextafter(f, -std::numeric_limits<float>::infinity());
  return f;
}

} // namespace

ShapeGeneralizedTree::ShapeGeneralizedTree(
    LearningCriterion criterion, size_t numPartitions,
    TreeBuildingParams outerParams, TreeBuildingParams innerParams,
    CoordinateDescentParams cdParams, uint64_t random_state,
    FeatureBaggingPickFn featureBagging, size_t pairwiseCandidates,
    double pairwisePenalty, InnerDiscretizerKind innerDiscretizerKind)
    : criterion_(criterion), numPartitions_(numPartitions),
      outerParams_(std::move(outerParams)),
      innerParams_(std::move(innerParams)), cdParams_(cdParams),
      random_state_(random_state), rng_(),
      featureBagging_(featureBagging
                          ? std::move(featureBagging)
                          : FeatureBaggingPickFn(pickAllFeatureIndices)),
      pairwiseCandidates_(pairwiseCandidates),
      pairwisePenalty_(pairwisePenalty),
      innerDiscretizerKind_(innerDiscretizerKind),
      outerTreeBuilder_(outerParams_) {
  if (numPartitions_ < 2)
    throw std::invalid_argument(
        "ShapeGeneralizedTree: numPartitions must be >= 2");
  if (!std::isfinite(outerParams_.minGainSplit) ||
      outerParams_.minGainSplit < 0.0)
    throw std::invalid_argument(
        "min_impurity_decrease must be finite and non-negative");
  if (!std::isfinite(outerParams_.branchingPenalty) ||
      outerParams_.branchingPenalty < 0.0)
    throw std::invalid_argument(
        "branching_penalty must be finite and non-negative");
  if (!std::isfinite(pairwisePenalty_) || pairwisePenalty_ < 0.0)
    throw std::invalid_argument(
        "pairwise_penalty must be finite and non-negative");
}

size_t ShapeGeneralizedTree::numLeaves() const {
  size_t c = 0;
  for (const auto &node : nodes_) {
    if (node.isLeaf)
      ++c;
  }
  return c;
}

size_t ShapeGeneralizedTree::numNodes() const { return nodes_.size(); }

size_t ShapeGeneralizedTree::depth() const {
  size_t maxDepth = 0;
  for (const auto &node : nodes_) {
    if (node.height > maxDepth)
      maxDepth = node.height;
  }
  return maxDepth;
}

bool ShapeGeneralizedTree::hasPairNodes() const {
  return std::any_of(nodes_.begin(), nodes_.end(),
                     [](const ShapeFunctionNode &node) {
                       return !node.isLeaf &&
                              node.logicalFeatureIndices.size() == 2;
                     });
}

const arma::vec &ShapeGeneralizedTree::featureImportance() const {
  if (!fitted_)
    throw std::logic_error(
        "ShapeGeneralizedTree::featureImportance: model is not fitted");
  return featureImportance_;
}

void ShapeGeneralizedTree::commitSplitAndPushChildren(
    ShapeFunctionNode &parent, std::vector<ShapeFunctionNode> &children) {
  const auto &logical = parent.logicalFeatureIndices;
  if (logical.size() == 2) {
    sumOfNodeImportancesByFeature_(logical[0]) += parent.informationGain / 2.0;
    sumOfNodeImportancesByFeature_(logical[1]) += parent.informationGain / 2.0;
  } else {
    sumOfNodeImportancesByFeature_(parent.splitFeatureIndex) +=
        parent.informationGain;
  }
  totalNodeImportanceSum_ += parent.informationGain;
  const size_t pid = parent.nodeIndex;
  const size_t numChildPartitions = parent.numPartitions;
  nodes_[pid] = std::move(parent);
  nodes_[pid].isLeaf = false;
  childIndices_[pid].assign(numChildPartitions, 0);
  for (size_t p = 0; p < numChildPartitions; ++p) {
    const size_t cid = nodes_.size();
    children[p].nodeIndex = cid;
    nodes_.push_back(children[p]);
    childIndices_.push_back({});
    childIndices_[pid][p] = cid;
  }
}

ShapeFunctionNode ShapeGeneralizedTree::prepareFitState(
    const arma::fmat &X, size_t yCols, size_t yRows,
    const arma::Row<float> &sampleWeights,
    const std::vector<FeatureInfo> &features, const char *caller) {
  if (X.n_cols != yCols)
    throw std::invalid_argument(std::string(caller) +
                                ": X.n_cols must match y.n_cols");
  if (yRows == 0)
    throw std::invalid_argument(
        std::string(caller) + ": y must have at least one output (row)");
  if (X.n_rows == 0)
    throw std::invalid_argument(
        std::string(caller) + ": X must have at least one feature (row)");
  const size_t n = X.n_cols;
  if (n == 0)
    throw std::invalid_argument(
        std::string(caller) + ": X must have at least one sample (column)");
  if (sampleWeights.n_elem != n)
    throw std::invalid_argument(
        std::string(caller) +
        ": sample_weights length must match number of samples");

  fitSampleWeights_ = sampleWeights;
  rootTotalWeight_ = 0.0;
  for (arma::uword i = 0; i < sampleWeights.n_elem; ++i)
    rootTotalWeight_ += static_cast<double>(sampleWeights(i));
  features_ = features;
  rng_.seed(static_cast<std::mt19937_64::result_type>(random_state_));

  nodes_.clear();
  childIndices_.clear();
  fitted_ = false;
  sumOfNodeImportancesByFeature_.zeros(features.size());
  totalNodeImportanceSum_ = 0.0;
  featureImportance_.reset();
  rootIndex_ = 0;

  ShapeFunctionNode root;
  root.height = 0;
  root.sampleIndices =
      arma::regspace<arma::uvec>(0, static_cast<arma::uword>(n - 1));
  root.nodeIndex = 0;
  root.numPartitions = numPartitions_;
  root.isLeaf = true;
  return root;
}

std::vector<size_t> ShapeGeneralizedTree::sampleFeatureSubset() {
  std::vector<size_t> featurePool(features_.size());
  std::iota(featurePool.begin(), featurePool.end(), 0);
  return featureBagging_(
      std::span<const size_t>(featurePool.data(), featurePool.size()), rng_);
}

void ShapeGeneralizedTree::compileInferencePlan() {
  flatNodes_.clear();
  flatThresholds_.clear();
  flatChildNodes_.clear();
  flatCatChecks_.clear();
  flatPairNodes_.clear();
  flatPairCatFeatures_.clear();
  maxRequiredFeatureIndex_ = 0;
  hasInternalNodes_ = false;

  const size_t nNodes = nodes_.size();
  if (nNodes == 0)
    return;

  flatNodes_.resize(nNodes);
  for (size_t i = 0; i < nNodes; ++i) {
    const ShapeFunctionNode &node = nodes_[i];
    FlatInferenceNode &fn = flatNodes_[i];
    if (node.isLeaf) {
      fn.kind = FlatNodeKind::Leaf;
      continue;
    }
    hasInternalNodes_ = true;

    if (!node.innerDiscretizer || node.binToPartition.empty() ||
        i >= childIndices_.size()) {
      fn.kind = FlatNodeKind::Generic;
      continue;
    }

    const auto &children = childIndices_[i];
    bool validChildren = true;
    const auto resolveChild = [&](size_t bin) -> uint32_t {
      if (bin >= node.binToPartition.size()) {
        validChildren = false;
        return 0;
      }
      const size_t part = node.binToPartition[bin];
      if (part >= children.size()) {
        validChildren = false;
        return 0;
      }
      const size_t child = children[part];
      if (child >= nNodes) {
        validChildren = false;
        return 0;
      }
      return static_cast<uint32_t>(child);
    };

    if (const auto *uni = dynamic_cast<const UnivariateThresholds *>(
            node.innerDiscretizer.get())) {
      const auto &thresholds = uni->thresholds();
      if (node.routingFeatures.size() == 1 && !thresholds.empty()) {
        const size_t feat = node.routingFeatures[0];
        const size_t nanBin =
            thresholds.size() < node.binToPartition.size()
                ? thresholds.size()
                : node.binToPartition.size() - 1;
        size_t nFinite = thresholds.size();
        if (std::isinf(thresholds.back()) && thresholds.back() > 0.0)
          --nFinite;

        if (nFinite == 0) {
          const uint32_t c0 = resolveChild(0);
          const uint32_t cNan = resolveChild(nanBin);
          if (validChildren) {
            fn.kind = FlatNodeKind::NumericBinary;
            fn.featureIdx = static_cast<uint32_t>(feat);
            fn.threshold = std::numeric_limits<float>::infinity();
            fn.dataOffset = c0;
            fn.dataCount = c0;
            fn.nanChild = cNan;
            maxRequiredFeatureIndex_ = std::max(maxRequiredFeatureIndex_, feat);
            continue;
          }
        } else if (nFinite == 1) {
          const uint32_t cLeft = resolveChild(0);
          const uint32_t cRight = resolveChild(1);
          const uint32_t cNan = resolveChild(nanBin);
          if (validChildren) {
            fn.kind = FlatNodeKind::NumericBinary;
            fn.featureIdx = static_cast<uint32_t>(feat);
            fn.threshold = doubleThresholdToFloat(thresholds[0]);
            fn.dataOffset = cLeft;
            fn.dataCount = cRight;
            fn.nanChild = cNan;
            maxRequiredFeatureIndex_ = std::max(maxRequiredFeatureIndex_, feat);
            continue;
          }
        } else {
          const size_t tStart = flatThresholds_.size();
          const size_t cStart = flatChildNodes_.size();
          const uint32_t cNan = resolveChild(nanBin);
          for (size_t b = 0; b <= nFinite; ++b) {
            const size_t binIdx =
                std::min(b, node.binToPartition.size() - 1);
            flatChildNodes_.push_back(resolveChild(binIdx));
          }
          if (validChildren) {
            for (size_t t = 0; t < nFinite; ++t)
              flatThresholds_.push_back(doubleThresholdToFloat(thresholds[t]));
            fn.kind = FlatNodeKind::NumericMulti;
            fn.featureIdx = static_cast<uint32_t>(feat);
            fn.dataOffset = static_cast<uint32_t>(tStart);
            fn.dataCount = static_cast<uint32_t>(nFinite);
            fn.childOffset = static_cast<uint32_t>(cStart);
            fn.nanChild = cNan;
            maxRequiredFeatureIndex_ = std::max(maxRequiredFeatureIndex_, feat);
            continue;
          }
          flatChildNodes_.resize(cStart);
        }
      }
    } else if (const auto *cat = dynamic_cast<const CategoricalRoutingInfo *>(
                   node.innerDiscretizer.get())) {
      const auto &featIndices = cat->categoricalFeatureIndices();
      if (featIndices.size() == node.routingFeatures.size() &&
          std::equal(featIndices.begin(), featIndices.end(),
                     node.routingFeatures.begin())) {
        const size_t checkStart = flatCatChecks_.size();
        const uint32_t cNan = resolveChild(cat->categoricalNanBinIndex());
        const uint32_t cDefault =
            resolveChild(cat->categoricalDefaultLeafBin());
        const auto steps = cat->categoricalRoutingChain();
        std::vector<size_t> seen;
        seen.reserve(steps.size());
        for (const auto &step : steps) {
          flatCatChecks_.push_back({static_cast<uint32_t>(step.splitFeature),
                                    resolveChild(step.activeLeafBin)});
          seen.push_back(step.splitFeature);
        }
        for (size_t f : featIndices) {
          if (std::find(seen.begin(), seen.end(), f) == seen.end())
            flatCatChecks_.push_back({static_cast<uint32_t>(f), cDefault});
        }
        if (validChildren) {
          fn.kind = FlatNodeKind::Categorical;
          fn.dataOffset = static_cast<uint32_t>(checkStart);
          fn.dataCount =
              static_cast<uint32_t>(flatCatChecks_.size() - checkStart);
          fn.nanChild = cNan;
          for (size_t f : featIndices)
            maxRequiredFeatureIndex_ = std::max(maxRequiredFeatureIndex_, f);
          continue;
        }
        flatCatChecks_.resize(checkStart);
      }
    } else if (const auto *pair = dynamic_cast<const PairDiscretizerMixin *>(
                   node.innerDiscretizer.get())) {
      const auto &tree = pair->routingTree();
      const auto &axes = pair->axes();
      if (!tree.empty()) {
        const size_t pairStart = flatPairNodes_.size();
        const size_t catFeatStart = flatPairCatFeatures_.size();
        std::array<uint32_t, 2> axisCatOffsets{0, 0};
        std::array<uint32_t, 2> axisCatCounts{0, 0};
        size_t pairMaxFeat = maxRequiredFeatureIndex_;
        for (size_t ax = 0; ax < 2; ++ax) {
          if (axes[ax].type == FeatureType::Categorical) {
            axisCatOffsets[ax] =
                static_cast<uint32_t>(flatPairCatFeatures_.size());
            axisCatCounts[ax] = static_cast<uint32_t>(axes[ax].indices.n_elem);
            for (size_t raw : axes[ax].indices) {
              flatPairCatFeatures_.push_back(static_cast<uint32_t>(raw));
              pairMaxFeat = std::max(pairMaxFeat, raw);
            }
          } else if (axes[ax].indices.n_elem > 0) {
            pairMaxFeat =
                std::max(pairMaxFeat, static_cast<size_t>(axes[ax].indices(0)));
          }
        }
        flatPairNodes_.resize(pairStart + tree.size());
        for (size_t pi = 0; pi < tree.size(); ++pi) {
          const PairRoutingTreeNode &inner = tree[pi];
          FlatPairNode &fpn = flatPairNodes_[pairStart + pi];
          if (inner.isLeaf) {
            fpn.isLeaf = 1;
            fpn.childOrRight = resolveChild(inner.bin);
          } else {
            if (inner.left >= tree.size() || inner.right >= tree.size() ||
                inner.missing >= tree.size() || inner.featurePosition >= 2) {
              validChildren = false;
              break;
            }
            fpn.isLeaf = 0;
            fpn.isCategorical =
                (inner.featureType == FeatureType::Categorical) ? 1 : 0;
            fpn.rawFeature = static_cast<uint32_t>(inner.rawFeature);
            fpn.left = static_cast<uint32_t>(pairStart + inner.left);
            fpn.childOrRight = static_cast<uint32_t>(pairStart + inner.right);
            fpn.missing = static_cast<uint32_t>(pairStart + inner.missing);
            fpn.catOffset = axisCatOffsets[inner.featurePosition];
            fpn.catCount = axisCatCounts[inner.featurePosition];
            fpn.threshold = doubleThresholdToFloat(inner.threshold);
            pairMaxFeat = std::max(pairMaxFeat, inner.rawFeature);
          }
        }
        if (validChildren) {
          fn.kind = FlatNodeKind::Pair;
          fn.dataOffset = static_cast<uint32_t>(pairStart);
          maxRequiredFeatureIndex_ = pairMaxFeat;
          continue;
        }
        flatPairNodes_.resize(pairStart);
        flatPairCatFeatures_.resize(catFeatStart);
      }
    }

    fn.kind = FlatNodeKind::Generic;
  }
}

void ShapeGeneralizedTree::finalizeFit() {
  for (auto &node : nodes_) {
    node.sampleIndices.set_size(0);
    node.sampleBins.clear();
  }
  featureImportance_.zeros(sumOfNodeImportancesByFeature_.n_elem);
  if (totalNodeImportanceSum_ > 0.0)
    featureImportance_ =
        sumOfNodeImportancesByFeature_ / totalNodeImportanceSum_;
  compileInferencePlan();
  fitted_ = true;
}

void ShapeGeneralizedTree::validateFittedForPredict(const char *caller) const {
  if (!fitted_)
    throw std::logic_error(std::string(caller) + ": model is not fitted");
  if (nodes_.empty())
    throw std::logic_error(std::string(caller) + ": empty tree");
  if (rootIndex_ >= nodes_.size())
    throw std::logic_error(std::string(caller) + ": invalid root index");
  if (childIndices_.size() != nodes_.size())
    throw std::logic_error(std::string(caller) +
                           ": childIndices/nodes size mismatch");
}

void ShapeGeneralizedTree::validateInputForPredict(const arma::fmat &X,
                                                   const char *caller) const {
  validateFittedForPredict(caller);
  if (X.n_cols > 0 && hasInternalNodes_ &&
      maxRequiredFeatureIndex_ >= static_cast<size_t>(X.n_rows))
    throw std::invalid_argument(
        std::string(caller) + ": routing feature index out of range for X");
}

const ShapeFunctionNode &
ShapeGeneralizedTree::routeSampleToLeaf(const arma::fmat &X,
                                        arma::uword sampleCol,
                                        const char *caller) const {
  if (sampleCol >= X.n_cols)
    throw std::invalid_argument(
        std::string(caller) + ": sample column out of range for X");
  if (hasInternalNodes_ &&
      maxRequiredFeatureIndex_ >= static_cast<size_t>(X.n_rows))
    throw std::invalid_argument(
        std::string(caller) + ": routing feature index out of range for X");
  if (flatNodes_.size() == nodes_.size()) {
    const size_t leafIdx =
        routeSampleColToLeafIndex(X, X.colptr(sampleCol), sampleCol, caller);
    return nodes_[leafIdx];
  }
  size_t idx = rootIndex_;
  while (true) {
    const auto &node = nodes_[idx];
    if (node.isLeaf)
      return node;
    const size_t part = node.routeSampleToPartition(X, sampleCol);
    if (part >= childIndices_[idx].size())
      throw std::runtime_error(std::string(caller) +
                               ": child partition out of range");
    idx = childIndices_[idx][part];
    if (idx >= nodes_.size())
      throw std::runtime_error(std::string(caller) +
                               ": child node index out of range");
  }
}
