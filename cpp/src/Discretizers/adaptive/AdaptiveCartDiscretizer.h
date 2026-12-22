#pragma once

/**
 * @file Discretizers/adaptive/AdaptiveCartDiscretizer.h
 * @brief DPDT/Literati-style joint best-first CART adaptive discretizer.
 *
 * Pre-sorts all continuous features once at the root and maintains sorted
 * per-feature sample orders via O(n) partitioning on each split. Uses direct
 * flat-buffer scans for Gini, Entropy, and SquaredError (zero per-feature
 * target copies, zero per-feature Splitter/hash-map allocations, single-pass
 * missing-value evaluation) and reuses AbsoluteErrorSplitter for MAE.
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
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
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
  size_t featPos = 0;
  size_t logicalFeature = 0;
  size_t rawFeature = 0;
  double threshold = 0.0;
  double gain = -std::numeric_limits<double>::infinity();
  bool nanGoLeft = true;
};

struct AdaptiveNode {
  std::vector<std::vector<size_t>> finiteOrders;
  std::vector<std::vector<size_t>> nanOrders;
  size_t nNode = 0;
  size_t depth = 0;
  size_t featPos = 0;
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
double scoreFlat(const double *flat, double blockWeight, size_t nOutputs,
                 const std::vector<size_t> &classesPerOutput,
                 const std::vector<size_t> &outputOffsets) {
  if (blockWeight <= 0.0)
    return 0.0;
  if constexpr (std::is_same_v<SplitterT, GiniSplitter>) {
    double total = 0.0;
    for (size_t o = 0; o < nOutputs; ++o) {
      const size_t K = classesPerOutput[o];
      const double *ptr = flat + outputOffsets[o];
      double wSum = 0.0;
      double sumSq = 0.0;
      size_t nonzero = 0;
      for (size_t c = 0; c < K; ++c) {
        const double v = ptr[c];
        if (v > 0.0) {
          wSum += v;
          sumSq += v * v;
          ++nonzero;
        }
      }
      if (wSum > 0.0 && nonzero > 1) {
        const double g = 1.0 - sumSq / (wSum * wSum);
        total += g > 0.0 ? g : 0.0;
      }
    }
    return total;
  } else if constexpr (std::is_same_v<SplitterT, EntropySplitter>) {
    double total = 0.0;
    for (size_t o = 0; o < nOutputs; ++o) {
      const size_t K = classesPerOutput[o];
      const double *ptr = flat + outputOffsets[o];
      double wSum = 0.0;
      size_t nonzero = 0;
      for (size_t c = 0; c < K; ++c) {
        if (ptr[c] > 0.0) {
          wSum += ptr[c];
          ++nonzero;
        }
      }
      if (wSum > 0.0 && nonzero > 1) {
        const double invW = 1.0 / wSum;
        for (size_t c = 0; c < K; ++c) {
          const double v = ptr[c];
          if (v > 0.0) {
            const double p = v * invW;
            total -= p * std::log2(p);
          }
        }
      }
    }
    return total;
  } else {
    (void)classesPerOutput;
    (void)outputOffsets;
    double total = 0.0;
    const double invW = 1.0 / blockWeight;
    for (size_t o = 0; o < nOutputs; ++o) {
      const double sumY = flat[2 * o];
      const double sumY2 = flat[2 * o + 1];
      const double mean = sumY * invW;
      const double mse = sumY2 * invW - mean * mean;
      total += mse > 0.0 ? mse : 0.0;
    }
    return total;
  }
}

template <typename Target>
inline void accumSample(double *dst, const arma::Mat<Target> &y, size_t s,
                        double w, size_t nOutputs, size_t statWidth,
                        const std::vector<size_t> &outputOffsets) {
  if constexpr (std::is_same_v<Target, double>) {
    const double *pCol = y.colptr(static_cast<arma::uword>(s));
    for (size_t k = 0; k < statWidth; ++k)
      dst[k] += w * pCol[k];
  } else if constexpr (std::is_same_v<Target, size_t>) {
    const size_t *yCol = y.colptr(static_cast<arma::uword>(s));
    for (size_t o = 0; o < nOutputs; ++o)
      dst[outputOffsets[o] + yCol[o]] += w;
  } else {
    (void)statWidth;
    (void)outputOffsets;
    const float *yCol = y.colptr(static_cast<arma::uword>(s));
    for (size_t o = 0; o < nOutputs; ++o) {
      const double v = static_cast<double>(yCol[o]);
      dst[2 * o] += w * v;
      dst[2 * o + 1] += w * v * v;
    }
  }
}

template <typename Target>
inline void moveSamplePair(double *left, double *right,
                           const arma::Mat<Target> &y, size_t s, double w,
                           size_t nOutputs, size_t statWidth,
                           const std::vector<size_t> &outputOffsets) {
  if constexpr (std::is_same_v<Target, double>) {
    const double *pCol = y.colptr(static_cast<arma::uword>(s));
    for (size_t k = 0; k < statWidth; ++k) {
      const double wp = w * pCol[k];
      left[k] += wp;
      right[k] -= wp;
    }
  } else if constexpr (std::is_same_v<Target, size_t>) {
    const size_t *yCol = y.colptr(static_cast<arma::uword>(s));
    for (size_t o = 0; o < nOutputs; ++o) {
      const size_t idx = outputOffsets[o] + yCol[o];
      left[idx] += w;
      right[idx] -= w;
    }
  } else {
    (void)statWidth;
    (void)outputOffsets;
    const float *yCol = y.colptr(static_cast<arma::uword>(s));
    for (size_t o = 0; o < nOutputs; ++o) {
      const double v = static_cast<double>(yCol[o]);
      const double wy = w * v;
      const double wy2 = wy * v;
      left[2 * o] += wy;
      left[2 * o + 1] += wy2;
      right[2 * o] -= wy;
      right[2 * o + 1] -= wy2;
    }
  }
}

template <typename SplitterT, typename Target>
CandidateSplit findBestNodeSplitAdditive(
    const std::vector<std::vector<size_t>> &finiteOrders,
    const std::vector<std::vector<size_t>> &nanOrders, size_t nNode,
    const std::vector<std::pair<size_t, size_t>> &continuousFeatures,
    const arma::fmat &X, const arma::Mat<Target> &y,
    const arma::Row<float> &weights,
    const std::vector<size_t> &classesPerOutput,
    const std::vector<size_t> &outputOffsets, size_t nOutputs,
    size_t statWidth, size_t minLeafSize, double totalRootWeight,
    bool highDynamicRange) {
  CandidateSplit best;
  if (nNode < 2 * minLeafSize || totalRootWeight <= 0.0 ||
      continuousFeatures.empty())
    return best;

  const bool hasWeights = weights.n_elem > 0;
  const float *wPtr = hasWeights ? weights.memptr() : nullptr;

  // Compute node weight & parent sufficient statistics once for all features.
  std::vector<double> parentFlat(statWidth, 0.0);
  double nodeWeight = 0.0;
  const auto addOrderToParent = [&](const std::vector<size_t> &ord) {
    for (size_t s : ord) {
      const double w = hasWeights ? static_cast<double>(wPtr[s]) : 1.0;
      nodeWeight += w;
      accumSample(parentFlat.data(), y, s, w, nOutputs, statWidth,
                  outputOffsets);
    }
  };
  addOrderToParent(finiteOrders[0]);
  addOrderToParent(nanOrders[0]);
  if (nodeWeight <= 0.0)
    return best;

  constexpr double kEps = std::numeric_limits<double>::epsilon();
  const double parentScore = scoreFlat<SplitterT, Target>(
      parentFlat.data(), nodeWeight, nOutputs, classesPerOutput, outputOffsets);
  if (parentScore <= kEps)
    return best;

  const double weightRatio = nodeWeight / totalRootWeight;

  std::vector<double> leftFinite(statWidth);
  std::vector<double> rightFinite(statWidth);
  std::vector<double> nanFlat(statWidth);
  std::vector<double> tmpFlat(statWidth);
  std::vector<double> suffixFlat;
  std::vector<double> suffixW;

  const size_t nFeat = continuousFeatures.size();
  for (size_t f = 0; f < nFeat; ++f) {
    const auto &finite = finiteOrders[f];
    const auto &nans = nanOrders[f];
    const size_t finiteCount = finite.size();
    if (finiteCount < 2)
      continue;

    const auto [logicalIdx, rawIdx] = continuousFeatures[f];
    const arma::uword rIdx = static_cast<arma::uword>(rawIdx);
    const float xMin = X(rIdx, static_cast<arma::uword>(finite.front()));
    const float xMax = X(rIdx, static_cast<arma::uword>(finite.back()));
    if (!missing_values::is_distinct_split_value(xMin, xMax))
      continue;

    const size_t nanCount = nans.size();
    double nanWeight = 0.0;
    if (nanCount > 0) {
      std::fill(nanFlat.begin(), nanFlat.end(), 0.0);
      for (size_t s : nans) {
        const double w = hasWeights ? static_cast<double>(wPtr[s]) : 1.0;
        nanWeight += w;
        accumSample(nanFlat.data(), y, s, w, nOutputs, statWidth,
                    outputOffsets);
      }
    }

    const bool useSuffix = highDynamicRange;
    if (useSuffix) {
      suffixFlat.assign((finiteCount + 1) * statWidth, 0.0);
      suffixW.assign(finiteCount + 1, 0.0);
      for (size_t k = finiteCount; k > 0; --k) {
        const size_t s = finite[k - 1];
        const double w = hasWeights ? static_cast<double>(wPtr[s]) : 1.0;
        suffixW[k - 1] = suffixW[k] + w;
        double *dst = suffixFlat.data() + (k - 1) * statWidth;
        const double *src = suffixFlat.data() + k * statWidth;
        std::copy(src, src + statWidth, dst);
        accumSample(dst, y, s, w, nOutputs, statWidth, outputOffsets);
      }
    } else {
      if (nanCount == 0) {
        std::copy(parentFlat.begin(), parentFlat.end(), rightFinite.begin());
      } else {
        for (size_t k = 0; k < statWidth; ++k)
          rightFinite[k] = parentFlat[k] - nanFlat[k];
      }
    }
    std::fill(leftFinite.begin(), leftFinite.end(), 0.0);

    const double finiteTotalW = nodeWeight - nanWeight;
    double leftFiniteW = 0.0;

    bool foundT1 = false;
    double bestProxyT1 = -std::numeric_limits<double>::infinity();
    double bestThreshT1 = 0.0;

    bool foundT2 = false;
    double bestProxyT2 = -std::numeric_limits<double>::infinity();
    double bestThreshT2 = 0.0;

    float prevVal = X(rIdx, static_cast<arma::uword>(finite[0]));
    for (size_t i = 1; i < finiteCount; ++i) {
      const size_t prevSample = finite[i - 1];
      const double w = hasWeights ? static_cast<double>(wPtr[prevSample]) : 1.0;
      leftFiniteW += w;
      if (useSuffix) {
        accumSample(leftFinite.data(), y, prevSample, w, nOutputs, statWidth,
                    outputOffsets);
      } else {
        moveSamplePair(leftFinite.data(), rightFinite.data(), y, prevSample, w,
                       nOutputs, statWidth, outputOffsets);
      }

      const float currVal = X(rIdx, static_cast<arma::uword>(finite[i]));
      const bool distinct = missing_values::is_distinct_split_value(prevVal, currVal);
      const float splitPrev = prevVal;
      prevVal = currVal;
      if (!distinct)
        continue;

      const double rightFiniteW =
          useSuffix ? suffixW[i] : (finiteTotalW - leftFiniteW);
      const double *rPtr =
          useSuffix ? (suffixFlat.data() + i * statWidth) : rightFinite.data();

      if (nanCount == 0) {
        if (i < minLeafSize)
          continue;
        if (finiteCount - i < minLeafSize)
          break;
        const double lScore = scoreFlat<SplitterT, Target>(
            leftFinite.data(), leftFiniteW, nOutputs, classesPerOutput,
            outputOffsets);
        const double rScore = scoreFlat<SplitterT, Target>(
            rPtr, rightFiniteW, nOutputs, classesPerOutput, outputOffsets);
        const double proxy = -rightFiniteW * rScore - leftFiniteW * lScore;
        if (proxy > bestProxyT1) {
          foundT1 = true;
          bestProxyT1 = proxy;
          bestThreshT1 = missing_values::midpoint_threshold(splitPrev, currVal);
        }
      } else {
        // Trial 1: NaNs routed left (Nl = nanCount + i, Nr = finiteCount - i).
        if (nanCount + i >= minLeafSize && finiteCount - i >= minLeafSize) {
          for (size_t k = 0; k < statWidth; ++k)
            tmpFlat[k] = leftFinite[k] + nanFlat[k];
          const double wl = leftFiniteW + nanWeight;
          const double wr = rightFiniteW;
          const double lScore = scoreFlat<SplitterT, Target>(
              tmpFlat.data(), wl, nOutputs, classesPerOutput, outputOffsets);
          const double rScore = scoreFlat<SplitterT, Target>(
              rPtr, wr, nOutputs, classesPerOutput, outputOffsets);
          const double proxy = -wr * rScore - wl * lScore;
          if (proxy > bestProxyT1) {
            foundT1 = true;
            bestProxyT1 = proxy;
            bestThreshT1 = missing_values::midpoint_threshold(splitPrev, currVal);
          }
        }
        // Trial 2: NaNs routed right (Nl = i, Nr = finiteCount - i + nanCount).
        if (i >= minLeafSize && (finiteCount - i) + nanCount >= minLeafSize) {
          for (size_t k = 0; k < statWidth; ++k)
            tmpFlat[k] = rPtr[k] + nanFlat[k];
          const double wl = leftFiniteW;
          const double wr = rightFiniteW + nanWeight;
          const double lScore = scoreFlat<SplitterT, Target>(
              leftFinite.data(), wl, nOutputs, classesPerOutput, outputOffsets);
          const double rScore = scoreFlat<SplitterT, Target>(
              tmpFlat.data(), wr, nOutputs, classesPerOutput, outputOffsets);
          const double proxy = -wr * rScore - wl * lScore;
          if (proxy > bestProxyT2) {
            foundT2 = true;
            bestProxyT2 = proxy;
            bestThreshT2 = missing_values::midpoint_threshold(splitPrev, currVal);
          }
        }
      }
    }

    auto consider = [&](double thresh, double proxy, bool nanGoLeft) {
      const double gain = weightRatio * (parentScore + proxy / nodeWeight);
      if (!std::isfinite(gain) || !std::isfinite(thresh))
        return;
      if (!best.found || gain > best.gain) {
        best.found = true;
        best.featPos = f;
        best.logicalFeature = logicalIdx;
        best.rawFeature = rawIdx;
        best.threshold = thresh;
        best.gain = gain;
        best.nanGoLeft = nanGoLeft;
      }
    };
    if (foundT1)
      consider(bestThreshT1, bestProxyT1, /*nanGoLeft=*/true);
    if (foundT2)
      consider(bestThreshT2, bestProxyT2, /*nanGoLeft=*/false);
  }
  return best;
}

template <typename Target>
CandidateSplit findBestNodeSplitMae(
    const std::vector<std::vector<size_t>> &finiteOrders,
    const std::vector<std::vector<size_t>> &nanOrders, size_t nNode,
    const std::vector<std::pair<size_t, size_t>> &continuousFeatures,
    const arma::fmat &X, const arma::Mat<Target> &y,
    const arma::Row<float> &weights, size_t minLeafSize,
    double totalRootWeight) {
  CandidateSplit best;
  if (nNode < 2 * minLeafSize || totalRootWeight <= 0.0 ||
      continuousFeatures.empty())
    return best;

  const size_t yRows = static_cast<size_t>(y.n_rows);
  const bool hasWeights = weights.n_elem > 0;
  double nodeWeight = 0.0;
  for (size_t s : finiteOrders[0])
    nodeWeight += hasWeights
                      ? static_cast<double>(weights(static_cast<arma::uword>(s)))
                      : 1.0;
  for (size_t s : nanOrders[0])
    nodeWeight += hasWeights
                      ? static_cast<double>(weights(static_cast<arma::uword>(s)))
                      : 1.0;
  if (nodeWeight <= 0.0)
    return best;
  const double weightRatio = nodeWeight / totalRootWeight;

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

  auto evalBuf = [&](double &outThresh, double &outGain,
                     bool &outPure) -> bool {
    AbsoluteErrorSplitter splitter(xBuf, wBuf, yBuf);
    UnivariateSplitCandidate cand = splitter.makeRoot();
    constexpr double kEps = std::numeric_limits<double>::epsilon();
    if (cand.score <= kEps) {
      outPure = true;
      return false;
    }
    if (!splitter.findBestSplit(cand, minLeafSize))
      return false;
    outThresh = cand.threshold;
    outGain = weightRatio * cand.informationGain;
    return true;
  };

  for (size_t f = 0; f < continuousFeatures.size(); ++f) {
    const auto &finite = finiteOrders[f];
    const auto &nans = nanOrders[f];
    const size_t finiteCount = finite.size();
    if (finiteCount < 2)
      continue;

    const auto [logicalIdx, rawIdx] = continuousFeatures[f];
    const arma::uword rIdx = static_cast<arma::uword>(rawIdx);
    const size_t nanCount = nans.size();
    bool pureNode = false;

    auto consider = [&](double thresh, double gain, bool nanGoLeft) {
      if (!std::isfinite(gain) || !std::isfinite(thresh))
        return;
      if (!best.found || gain > best.gain) {
        best.found = true;
        best.featPos = f;
        best.logicalFeature = logicalIdx;
        best.rawFeature = rawIdx;
        best.threshold = thresh;
        best.gain = gain;
        best.nanGoLeft = nanGoLeft;
      }
    };

    if (nanCount == 0) {
      for (size_t i = 0; i < finiteCount; ++i) {
        const size_t s = finite[i];
        fillRow(i, s, X(rIdx, static_cast<arma::uword>(s)));
      }
      double thresh = 0.0, gain = 0.0;
      if (evalBuf(thresh, gain, pureNode))
        consider(thresh, gain, true);
      if (pureNode)
        return CandidateSplit{};
    } else {
      const float xMin = X(rIdx, static_cast<arma::uword>(finite.front()));
      const float xMax = X(rIdx, static_cast<arma::uword>(finite.back()));
      if (!missing_values::is_distinct_split_value(xMin, xMax))
        continue;

      for (size_t i = 0; i < nanCount; ++i)
        fillRow(i, nans[i], xMin);
      for (size_t i = 0; i < finiteCount; ++i) {
        const size_t s = finite[i];
        fillRow(nanCount + i, s, X(rIdx, static_cast<arma::uword>(s)));
      }
      double thresh = 0.0, gain = 0.0;
      if (evalBuf(thresh, gain, pureNode))
        consider(thresh, gain, true);
      if (pureNode)
        return CandidateSplit{};

      for (size_t i = 0; i < finiteCount; ++i) {
        const size_t s = finite[i];
        fillRow(i, s, X(rIdx, static_cast<arma::uword>(s)));
      }
      for (size_t i = 0; i < nanCount; ++i)
        fillRow(finiteCount + i, nans[i], xMax);
      if (evalBuf(thresh, gain, pureNode))
        consider(thresh, gain, false);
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
  double minPosW = std::numeric_limits<double>::infinity();
  double maxW = 0.0;
  if (hasWeights) {
    for (arma::uword i = 0; i < weights.n_elem; ++i) {
      const double w = static_cast<double>(weights(i));
      totalRootWeight += w;
      if (w > 0.0) {
        if (w < minPosW)
          minPosW = w;
        if (w > maxW)
          maxW = w;
      }
    }
  } else {
    totalRootWeight = static_cast<double>(nSamples);
    minPosW = 1.0;
    maxW = 1.0;
  }
  if (totalRootWeight <= 0.0)
    return {};
  const bool highDynamicRange =
      (maxW > 0.0 && std::isfinite(minPosW) && maxW > 1e6 * minPosW);

  const size_t nOutputs = std::is_same_v<Target, double>
                              ? classesPerOutput.size()
                              : static_cast<size_t>(y.n_rows);
  std::vector<size_t> outputOffsets;
  size_t statWidth = 0;
  if constexpr (std::is_same_v<Target, size_t> ||
                std::is_same_v<Target, double>) {
    outputOffsets.resize(nOutputs, 0);
    for (size_t o = 0; o < nOutputs; ++o) {
      outputOffsets[o] = statWidth;
      statWidth += classesPerOutput[o];
    }
  } else {
    statWidth = 2 * nOutputs;
  }

  // Pre-sort every continuous feature once at the root.
  const size_t nFeat = continuousFeatures.size();
  std::vector<std::vector<size_t>> rootFinite(nFeat);
  std::vector<std::vector<size_t>> rootNan(nFeat);
  arma::frowvec rawVals(static_cast<arma::uword>(nSamples));
  for (size_t f = 0; f < nFeat; ++f) {
    const arma::uword rawIdx =
        static_cast<arma::uword>(continuousFeatures[f].second);
    for (size_t s = 0; s < nSamples; ++s)
      rawVals(static_cast<arma::uword>(s)) =
          X(rawIdx, static_cast<arma::uword>(s));
    const auto sorted = missing_values::sort_index_finite_first(rawVals);
    const size_t finiteCount = sorted.first_non_finite_index;
    rootFinite[f].resize(finiteCount);
    for (size_t i = 0; i < finiteCount; ++i)
      rootFinite[f][i] =
          static_cast<size_t>(sorted.order(static_cast<arma::uword>(i)));
    const size_t nanCount = nSamples - finiteCount;
    rootNan[f].resize(nanCount);
    for (size_t i = 0; i < nanCount; ++i)
      rootNan[f][i] = static_cast<size_t>(
          sorted.order(static_cast<arma::uword>(finiteCount + i)));
  }

  constexpr double kEps = std::numeric_limits<double>::epsilon();
  std::vector<AdaptiveNode> heap;
  AdaptiveNodeLess cmp;

  auto tryPush = [&](std::vector<std::vector<size_t>> finiteOrders,
                     std::vector<std::vector<size_t>> nanOrders, size_t nNode,
                     size_t depth) {
    if (innerParams.maxDepth != 0 && depth >= innerParams.maxDepth)
      return;
    if (nNode < 2 * innerParams.minLeafSize)
      return;
    CandidateSplit cand;
    if constexpr (std::is_same_v<SplitterT, AbsoluteErrorSplitter>) {
      cand = findBestNodeSplitMae(finiteOrders, nanOrders, nNode,
                                  continuousFeatures, X, y, weights,
                                  innerParams.minLeafSize, totalRootWeight);
    } else {
      cand = findBestNodeSplitAdditive<SplitterT>(
          finiteOrders, nanOrders, nNode, continuousFeatures, X, y, weights,
          classesPerOutput, outputOffsets, nOutputs, statWidth,
          innerParams.minLeafSize, totalRootWeight, highDynamicRange);
    }
    if (!cand.found || cand.gain + kEps < innerParams.minGainSplit)
      return;
    heap.push_back(AdaptiveNode{
        .finiteOrders = std::move(finiteOrders),
        .nanOrders = std::move(nanOrders),
        .nNode = nNode,
        .depth = depth,
        .featPos = cand.featPos,
        .logicalFeature = cand.logicalFeature,
        .rawFeature = cand.rawFeature,
        .threshold = cand.threshold,
        .gain = cand.gain,
        .nanGoLeft = cand.nanGoLeft,
    });
    std::push_heap(heap.begin(), heap.end(), cmp);
  };

  tryPush(std::move(rootFinite), std::move(rootNan), nSamples, 0);

  struct FeatureThresholds {
    size_t rawFeature = 0;
    double rootThreshold = std::numeric_limits<double>::infinity();
    std::vector<double> thresholds;
  };
  std::map<size_t, FeatureThresholds> perFeature;

  std::vector<uint8_t> goLeftMask(nSamples, 0);
  size_t numLeaves = 1;
  while (!heap.empty() &&
         (innerParams.maxLeafNodes == 0 ||
          numLeaves < innerParams.maxLeafNodes)) {
    std::pop_heap(heap.begin(), heap.end(), cmp);
    AdaptiveNode node = std::move(heap.back());
    heap.pop_back();
    if (node.gain + kEps < innerParams.minGainSplit)
      break;

    auto &ft = perFeature[node.logicalFeature];
    if (ft.thresholds.empty()) {
      ft.rawFeature = node.rawFeature;
      ft.rootThreshold = node.threshold;
    }
    ft.thresholds.push_back(node.threshold);

    ++numLeaves;
    if (innerParams.maxLeafNodes != 0 && numLeaves >= innerParams.maxLeafNodes)
      break;
    if (innerParams.maxDepth != 0 && node.depth + 1 >= innerParams.maxDepth)
      continue;

    const arma::uword splitRaw = static_cast<arma::uword>(node.rawFeature);
    size_t leftCount = 0;
    size_t rightCount = 0;
    for (size_t s : node.finiteOrders[node.featPos]) {
      const float val = X(splitRaw, static_cast<arma::uword>(s));
      const uint8_t gl = (static_cast<double>(val) <= node.threshold) ? 1 : 0;
      goLeftMask[s] = gl;
      leftCount += gl;
      rightCount += (1 - gl);
    }
    const uint8_t nanGl = node.nanGoLeft ? 1 : 0;
    for (size_t s : node.nanOrders[node.featPos]) {
      goLeftMask[s] = nanGl;
      leftCount += nanGl;
      rightCount += (1 - nanGl);
    }

    const bool needLeft = leftCount >= 2 * innerParams.minLeafSize;
    const bool needRight = rightCount >= 2 * innerParams.minLeafSize;
    if (!needLeft && !needRight)
      continue;

    std::vector<std::vector<size_t>> leftFinite(needLeft ? nFeat : 0);
    std::vector<std::vector<size_t>> leftNan(needLeft ? nFeat : 0);
    std::vector<std::vector<size_t>> rightFinite(needRight ? nFeat : 0);
    std::vector<std::vector<size_t>> rightNan(needRight ? nFeat : 0);

    for (size_t f = 0; f < nFeat; ++f) {
      if (needLeft)
        leftFinite[f].reserve(
            std::min(leftCount, node.finiteOrders[f].size()));
      if (needRight)
        rightFinite[f].reserve(
            std::min(rightCount, node.finiteOrders[f].size()));
      for (size_t s : node.finiteOrders[f]) {
        if (goLeftMask[s]) {
          if (needLeft)
            leftFinite[f].push_back(s);
        } else {
          if (needRight)
            rightFinite[f].push_back(s);
        }
      }
      for (size_t s : node.nanOrders[f]) {
        if (goLeftMask[s]) {
          if (needLeft)
            leftNan[f].push_back(s);
        } else {
          if (needRight)
            rightNan[f].push_back(s);
        }
      }
    }

    if (needLeft)
      tryPush(std::move(leftFinite), std::move(leftNan), leftCount,
              node.depth + 1);
    if (needRight)
      tryPush(std::move(rightFinite), std::move(rightNan), rightCount,
              node.depth + 1);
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
