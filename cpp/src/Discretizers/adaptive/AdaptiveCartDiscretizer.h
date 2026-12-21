#pragma once

/**
 * @file Discretizers/adaptive/AdaptiveCartDiscretizer.h
 * @brief DPDT/Literati-style joint best-first CART adaptive discretizer.
 *
 * Reuses the existing univariate ``Splitter`` classes (``GiniSplitter``,
 * ``EntropySplitter``, ``SquaredErrorSplitter``, ``AbsoluteErrorSplitter``)
 * and materializes one ``ThresholdUnivariateDiscretizer`` per active
 * continuous feature.
 */

#include "Discretizers/InnerDiscretizerBase.h"
#include "Discretizers/univariate/ThresholdUnivariateDiscretizer.h"
#include "Domain/FeatureInfo.h"
#include "Domain/LearningCriterion.h"
#include "Splitters/univariate/AbsoluteErrorSplitter.h"
#include "Splitters/univariate/EntropySplitter.h"
#include "Splitters/univariate/GiniSplitter.h"
#include "Splitters/univariate/SquaredErrorSplitter.h"
#include "algorithms/ShapeGeneralizedTreeParams.h"
#include "algorithms/missing_values.h"

#include <algorithm>
#include <armadillo>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

struct AdaptiveFeatureDiscretizer {
  size_t logicalFeature = 0;
  std::shared_ptr<InnerDiscretizer<std::vector<double>>> discretizer;
};

namespace adaptive_detail {

struct CandidateSplit {
  bool found = false;
  size_t logicalFeature = 0;
  size_t rawFeature = 0;
  double threshold = 0.0;
  double gain = -std::numeric_limits<double>::infinity();
  bool nanGoLeft = true;
};

struct AdaptiveNode {
  std::vector<size_t> samples;
  size_t depth = 0;
  size_t logicalFeature = 0;
  size_t rawFeature = 0;
  double threshold = 0.0;
  double gain = 0.0;
  bool nanGoLeft = true;
};

struct AdaptiveNodeLess {
  bool operator()(const AdaptiveNode &a, const AdaptiveNode &b) const {
    if (a.gain != b.gain)
      return a.gain < b.gain;
    if (a.logicalFeature != b.logicalFeature)
      return a.logicalFeature > b.logicalFeature;
    return a.threshold > b.threshold;
  }
};

template <typename SplitterT, typename Target>
SplitterT makeSplitter(arma::frowvec &xBuf, arma::frowvec &wBuf,
                       arma::Mat<Target> &yBuf,
                       const std::vector<size_t> &classesPerOutput) {
  if constexpr (std::is_same_v<Target, size_t> ||
                std::is_same_v<Target, double>) {
    return SplitterT(xBuf, wBuf, yBuf, classesPerOutput);
  } else {
    (void)classesPerOutput;
    return SplitterT(xBuf, wBuf, yBuf);
  }
}

template <typename SplitterT, typename Target>
bool evalOrderedBuffer(arma::frowvec &xBuf, arma::frowvec &wBuf,
                       arma::Mat<Target> &yBuf,
                       const std::vector<size_t> &classesPerOutput,
                       size_t minLeafSize, double nodeWeightRatio,
                       double &outThreshold, double &outGain,
                       bool &outPureNode) {
  SplitterT splitter = makeSplitter<SplitterT>(xBuf, wBuf, yBuf, classesPerOutput);
  UnivariateSplitCandidate cand = splitter.makeRoot();
  constexpr double kEps = std::numeric_limits<double>::epsilon();
  if (cand.score <= kEps) {
    outPureNode = true;
    return false;
  }
  if (!splitter.findBestSplit(cand, minLeafSize))
    return false;
  outThreshold = cand.threshold;
  outGain = nodeWeightRatio * cand.informationGain;
  return true;
}

template <typename SplitterT, typename Target>
CandidateSplit findBestNodeSplit(
    const std::vector<size_t> &samples,
    const std::vector<std::pair<size_t, size_t>> &continuousFeatures,
    const arma::fmat &X, const arma::Mat<Target> &y,
    const arma::Row<float> &weights,
    const std::vector<size_t> &classesPerOutput, size_t minLeafSize,
    double totalRootWeight) {
  CandidateSplit best;
  const size_t nNode = samples.size();
  if (nNode < 2 * minLeafSize || totalRootWeight <= 0.0)
    return best;

  const size_t yRows = static_cast<size_t>(y.n_rows);
  const bool hasWeights = weights.n_elem > 0;
  double nodeWeight = 0.0;
  for (size_t s : samples)
    nodeWeight += hasWeights
                      ? static_cast<double>(weights(static_cast<arma::uword>(s)))
                      : 1.0;
  if (nodeWeight <= 0.0)
    return best;
  const double weightRatio = nodeWeight / totalRootWeight;

  arma::frowvec rawVals(static_cast<arma::uword>(nNode));
  arma::frowvec xBuf(static_cast<arma::uword>(nNode));
  arma::frowvec wBuf(static_cast<arma::uword>(nNode));
  arma::Mat<Target> yBuf(static_cast<arma::uword>(yRows),
                         static_cast<arma::uword>(nNode));
  const size_t yColBytes = yRows * sizeof(Target);

  auto fillRow = [&](size_t dst, size_t sampleIdx, float xVal) {
    const arma::uword d = static_cast<arma::uword>(dst);
    const arma::uword s = static_cast<arma::uword>(sampleIdx);
    xBuf(d) = xVal;
    wBuf(d) = hasWeights ? weights(s) : 1.0f;
    std::memcpy(yBuf.colptr(d), y.colptr(s), yColBytes);
  };

  for (const auto &[logicalIdx, rawIdx] : continuousFeatures) {
    for (size_t i = 0; i < nNode; ++i)
      rawVals(static_cast<arma::uword>(i)) =
          X(static_cast<arma::uword>(rawIdx),
            static_cast<arma::uword>(samples[i]));

    const auto sorted = missing_values::sort_index_finite_first(rawVals);
    const size_t finiteCount = sorted.first_non_finite_index;
    if (finiteCount < 2)
      continue;

    const size_t nanCount = nNode - finiteCount;
    bool pureNode = false;

    auto consider = [&](double thresh, double gain, bool nanGoLeft) {
      if (!std::isfinite(gain) || !std::isfinite(thresh))
        return;
      if (!best.found || gain > best.gain) {
        best.found = true;
        best.logicalFeature = logicalIdx;
        best.rawFeature = rawIdx;
        best.threshold = thresh;
        best.gain = gain;
        best.nanGoLeft = nanGoLeft;
      }
    };

    if (nanCount == 0) {
      for (size_t i = 0; i < nNode; ++i) {
        const size_t pos = static_cast<size_t>(sorted.order(static_cast<arma::uword>(i)));
        fillRow(i, samples[pos], rawVals(static_cast<arma::uword>(pos)));
      }
      double thresh = 0.0;
      double gain = 0.0;
      if (evalOrderedBuffer<SplitterT>(xBuf, wBuf, yBuf, classesPerOutput,
                                       minLeafSize, weightRatio, thresh, gain,
                                       pureNode)) {
        consider(thresh, gain, /*nanGoLeft=*/true);
      }
      if (pureNode)
        return CandidateSplit{};
    } else {
      const float xMin =
          rawVals(sorted.order(static_cast<arma::uword>(0)));
      const float xMax =
          rawVals(sorted.order(static_cast<arma::uword>(finiteCount - 1)));
      if (!missing_values::is_distinct_split_value(xMin, xMax))
        continue;

      // Trial 1: route NaNs left by pinning them to xMin (never split between
      // NaNs and xMin since is_distinct_split_value(xMin, xMin) is false).
      for (size_t i = 0; i < nanCount; ++i) {
        const size_t pos = static_cast<size_t>(
            sorted.order(static_cast<arma::uword>(finiteCount + i)));
        fillRow(i, samples[pos], xMin);
      }
      for (size_t i = 0; i < finiteCount; ++i) {
        const size_t pos =
            static_cast<size_t>(sorted.order(static_cast<arma::uword>(i)));
        fillRow(nanCount + i, samples[pos],
                rawVals(static_cast<arma::uword>(pos)));
      }
      double thresh = 0.0;
      double gain = 0.0;
      if (evalOrderedBuffer<SplitterT>(xBuf, wBuf, yBuf, classesPerOutput,
                                       minLeafSize, weightRatio, thresh, gain,
                                       pureNode)) {
        consider(thresh, gain, /*nanGoLeft=*/true);
      }
      if (pureNode)
        return CandidateSplit{};

      // Trial 2: route NaNs right by pinning them to xMax.
      for (size_t i = 0; i < finiteCount; ++i) {
        const size_t pos =
            static_cast<size_t>(sorted.order(static_cast<arma::uword>(i)));
        fillRow(i, samples[pos], rawVals(static_cast<arma::uword>(pos)));
      }
      for (size_t i = 0; i < nanCount; ++i) {
        const size_t pos = static_cast<size_t>(
            sorted.order(static_cast<arma::uword>(finiteCount + i)));
        fillRow(finiteCount + i, samples[pos], xMax);
      }
      if (evalOrderedBuffer<SplitterT>(xBuf, wBuf, yBuf, classesPerOutput,
                                       minLeafSize, weightRatio, thresh, gain,
                                       pureNode)) {
        consider(thresh, gain, /*nanGoLeft=*/false);
      }
    }
  }
  return best;
}

template <typename SplitterT, typename Target>
std::vector<AdaptiveFeatureDiscretizer> runAdaptiveCart(
    const arma::fmat &X, const arma::Mat<Target> &y,
    const arma::Row<float> &weights, const std::vector<FeatureInfo> &features,
    const std::vector<size_t> &featureSubset,
    const TreeBuildingParams &innerParams,
    const std::vector<size_t> &classesPerOutput) {
  const size_t nSamples = static_cast<size_t>(X.n_cols);
  if (nSamples < 2 * innerParams.minLeafSize || nSamples == 0)
    return {};
  if (innerParams.maxLeafNodes == 1)
    return {};

  std::vector<std::pair<size_t, size_t>> continuousFeatures;
  continuousFeatures.reserve(featureSubset.size());
  for (size_t logicalIdx : featureSubset) {
    const FeatureInfo &fi = features.at(logicalIdx);
    if (fi.type == FeatureType::Continuous && fi.indices.n_elem > 0)
      continuousFeatures.emplace_back(logicalIdx,
                                      static_cast<size_t>(fi.indices(0)));
  }
  if (continuousFeatures.empty())
    return {};

  const bool hasWeights = weights.n_elem > 0;
  double totalRootWeight = 0.0;
  if (hasWeights) {
    for (arma::uword i = 0; i < weights.n_elem; ++i)
      totalRootWeight += static_cast<double>(weights(i));
  } else {
    totalRootWeight = static_cast<double>(nSamples);
  }
  if (totalRootWeight <= 0.0)
    return {};

  std::vector<size_t> rootSamples(nSamples);
  std::iota(rootSamples.begin(), rootSamples.end(), 0);

  constexpr double kEps = std::numeric_limits<double>::epsilon();
  std::priority_queue<AdaptiveNode, std::vector<AdaptiveNode>, AdaptiveNodeLess>
      pq;

  auto tryPush = [&](std::vector<size_t> samples, size_t depth) {
    if (innerParams.maxDepth != 0 && depth >= innerParams.maxDepth)
      return;
    const CandidateSplit cand = findBestNodeSplit<SplitterT>(
        samples, continuousFeatures, X, y, weights, classesPerOutput,
        innerParams.minLeafSize, totalRootWeight);
    if (!cand.found || cand.gain + kEps < innerParams.minGainSplit)
      return;
    pq.push(AdaptiveNode{
        .samples = std::move(samples),
        .depth = depth,
        .logicalFeature = cand.logicalFeature,
        .rawFeature = cand.rawFeature,
        .threshold = cand.threshold,
        .gain = cand.gain,
        .nanGoLeft = cand.nanGoLeft,
    });
  };

  tryPush(std::move(rootSamples), 0);

  struct FeatureThresholds {
    size_t rawFeature = 0;
    double rootThreshold = std::numeric_limits<double>::infinity();
    std::vector<double> thresholds;
  };
  std::map<size_t, FeatureThresholds> perFeature;

  size_t numLeaves = 1;
  while (!pq.empty() &&
         (innerParams.maxLeafNodes == 0 ||
          numLeaves < innerParams.maxLeafNodes)) {
    AdaptiveNode node = pq.top();
    pq.pop();
    if (node.gain + kEps < innerParams.minGainSplit)
      break;

    auto &ft = perFeature[node.logicalFeature];
    if (ft.thresholds.empty()) {
      ft.rawFeature = node.rawFeature;
      ft.rootThreshold = node.threshold;
    }
    ft.thresholds.push_back(node.threshold);

    std::vector<size_t> leftSamples;
    std::vector<size_t> rightSamples;
    leftSamples.reserve(node.samples.size());
    rightSamples.reserve(node.samples.size());
    for (size_t s : node.samples) {
      const float val = X(static_cast<arma::uword>(node.rawFeature),
                          static_cast<arma::uword>(s));
      const bool goLeft = missing_values::is_finite(val)
                              ? (static_cast<double>(val) <= node.threshold)
                              : node.nanGoLeft;
      if (goLeft)
        leftSamples.push_back(s);
      else
        rightSamples.push_back(s);
    }

    ++numLeaves;
    tryPush(std::move(leftSamples), node.depth + 1);
    tryPush(std::move(rightSamples), node.depth + 1);
  }

  std::vector<AdaptiveFeatureDiscretizer> result;
  result.reserve(perFeature.size());
  for (auto &[logicalIdx, ft] : perFeature) {
    std::sort(ft.thresholds.begin(), ft.thresholds.end());
    std::vector<double> uniqueThresholds;
    uniqueThresholds.reserve(ft.thresholds.size());
    double snappedRoot = ft.rootThreshold;
    for (double t : ft.thresholds) {
      if (!std::isfinite(t))
        continue;
      if (uniqueThresholds.empty() || t > uniqueThresholds.back() + 1e-12) {
        uniqueThresholds.push_back(t);
      } else if (std::fabs(t - ft.rootThreshold) <= 1e-12) {
        snappedRoot = uniqueThresholds.back();
      }
    }
    if (uniqueThresholds.empty())
      continue;
    auto disc = std::make_shared<ThresholdUnivariateDiscretizer>(
        ft.rawFeature, std::move(uniqueThresholds), snappedRoot, X, y, weights,
        classesPerOutput);
    result.push_back(AdaptiveFeatureDiscretizer{
        .logicalFeature = logicalIdx,
        .discretizer = std::move(disc),
    });
  }
  return result;
}

} // namespace adaptive_detail

inline std::vector<AdaptiveFeatureDiscretizer> buildAdaptiveDiscretizers(
    LearningCriterion criterion, const arma::fmat &X,
    const arma::Mat<size_t> &y, const arma::Row<float> &weights,
    const std::vector<FeatureInfo> &features,
    const std::vector<size_t> &featureSubset,
    const TreeBuildingParams &innerParams,
    const std::vector<size_t> &classesPerOutput) {
  if (criterion == LearningCriterion::Gini)
    return adaptive_detail::runAdaptiveCart<GiniSplitter>(
        X, y, weights, features, featureSubset, innerParams, classesPerOutput);
  if (criterion == LearningCriterion::Entropy)
    return adaptive_detail::runAdaptiveCart<EntropySplitter>(
        X, y, weights, features, featureSubset, innerParams, classesPerOutput);
  throw std::invalid_argument(
      "buildAdaptiveDiscretizers(classification): invalid criterion");
}

inline std::vector<AdaptiveFeatureDiscretizer> buildAdaptiveDiscretizers(
    LearningCriterion criterion, const arma::fmat &X,
    const arma::mat &yProbs, const arma::Row<float> &weights,
    const std::vector<FeatureInfo> &features,
    const std::vector<size_t> &featureSubset,
    const TreeBuildingParams &innerParams,
    const std::vector<size_t> &classesPerOutput) {
  if (criterion == LearningCriterion::Gini)
    return adaptive_detail::runAdaptiveCart<GiniSplitter>(
        X, yProbs, weights, features, featureSubset, innerParams,
        classesPerOutput);
  if (criterion == LearningCriterion::Entropy)
    return adaptive_detail::runAdaptiveCart<EntropySplitter>(
        X, yProbs, weights, features, featureSubset, innerParams,
        classesPerOutput);
  throw std::invalid_argument(
      "buildAdaptiveDiscretizers(classification probs): invalid criterion");
}

inline std::vector<AdaptiveFeatureDiscretizer> buildAdaptiveDiscretizers(
    LearningCriterion criterion, const arma::fmat &X,
    const arma::Mat<float> &y, const arma::Row<float> &weights,
    const std::vector<FeatureInfo> &features,
    const std::vector<size_t> &featureSubset,
    const TreeBuildingParams &innerParams) {
  if (criterion == LearningCriterion::SquaredError)
    return adaptive_detail::runAdaptiveCart<SquaredErrorSplitter>(
        X, y, weights, features, featureSubset, innerParams, {});
  if (criterion == LearningCriterion::AbsoluteError)
    return adaptive_detail::runAdaptiveCart<AbsoluteErrorSplitter>(
        X, y, weights, features, featureSubset, innerParams, {});
  throw std::invalid_argument(
      "buildAdaptiveDiscretizers(regression): invalid criterion");
}
