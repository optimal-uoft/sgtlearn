#include "Discretizers/pair/PairClassificationDiscretizer.h"

#include "Criterion.h"
#include "algorithms/missing_values.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>

PairClassificationDiscretizer::PairClassificationDiscretizer(
    LearningCriterion criterion, FeatureInfo first, FeatureInfo second)
    : PairDiscretizerMixin(criterion, std::move(first), std::move(second)) {}

double PairClassificationDiscretizer::impurity(
    const std::vector<std::vector<double>> &stats) const {
  if (criterion_ == LearningCriterion::Gini)
    return Criterion::gini(stats);
  if (criterion_ == LearningCriterion::Entropy)
    return Criterion::entropy(stats);
  throw std::invalid_argument("pair CART requires a classification criterion");
}

template <typename TargetMat>
PairSplit PairClassificationDiscretizer::bestSplitImpl(
    const PairBuildNode &node, const arma::fmat &X, const TargetMat &y,
    const std::vector<size_t> &classes,
    const std::vector<size_t> &outputOffsets, const arma::Row<float> &weights,
    size_t minLeafSize, double totalWeight) const {
  constexpr bool kIsSoft = std::is_same_v<TargetMat, arma::mat>;
  PairSplit best;
  double bestChildScore = std::numeric_limits<double>::infinity();

  const auto makeStats = [&y, &classes, &outputOffsets, &weights](
                             const std::vector<size_t> &samples) {
    std::vector<std::vector<double>> stats(classes.size());
    for (size_t o = 0; o < classes.size(); ++o)
      stats[o].assign(classes[o], 0.0);
    for (size_t sample : samples) {
      const double w = static_cast<double>(weights(sample));
      if constexpr (kIsSoft) {
        const double *pCol = y.colptr(static_cast<arma::uword>(sample));
        for (size_t o = 0; o < classes.size(); ++o) {
          const size_t K = classes[o];
          const double *pOut = pCol + outputOffsets[o];
          double *dst = stats[o].data();
          for (size_t c = 0; c < K; ++c)
            dst[c] += w * pOut[c];
        }
      } else {
        for (size_t o = 0; o < classes.size(); ++o)
          stats[o][y(o, sample)] += w;
      }
    }
    return stats;
  };
  const auto sumWeight = [&weights](const std::vector<size_t> &samples) {
    double total = 0.0;
    for (size_t sample : samples)
      total += static_cast<double>(weights(sample));
    return total;
  };

  for (size_t axis = 0; axis < 2; ++axis) {
    std::vector<size_t> valid;
    std::vector<size_t> missing;
    for (size_t sample : node.samples)
      (axisMissing(axis, X, sample) ? missing : valid).push_back(sample);

    const auto missingStats = makeStats(missing);
    const double missingWeight = sumWeight(missing);
    const double missingWeightedImp = missingWeight * impurity(missingStats);

    const size_t totalClasses =
        outputOffsets.empty() ? 0 : (outputOffsets.back() + classes.back());
    const auto scoreFlat = [&](const double *flat) -> double {
      double total = 0.0;
      const bool isGini = (criterion_ == LearningCriterion::Gini);
      for (size_t o = 0; o < classes.size(); ++o) {
        const size_t K = classes[o];
        const double *ptr = flat + outputOffsets[o];
        if (isGini) {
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
        } else {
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
      }
      return total;
    };

    if (axes_[axis].type == FeatureType::Categorical) {
      for (size_t rawFeature : axes_[axis].indices) {
        std::vector<size_t> left;
        std::vector<size_t> right;
        left.reserve(valid.size());
        right.reserve(valid.size());
        for (size_t sample : valid)
          (X(rawFeature, sample) >= 0.5F ? right : left).push_back(sample);
        if (left.size() < minLeafSize || right.size() < minLeafSize)
          continue;
        const double lw = sumWeight(left);
        const double rw = sumWeight(right);
        const double childScore =
            node.weight > 0.0
                ? (lw * impurity(makeStats(left)) +
                   rw * impurity(makeStats(right)) + missingWeightedImp) /
                      node.weight
                : 0.0;
        if (childScore >=
            bestChildScore - std::numeric_limits<double>::epsilon())
          continue;
        best.found = true;
        bestChildScore = childScore;
        best.featurePosition = axis;
        best.rawFeature = rawFeature;
        best.featureType = FeatureType::Categorical;
        best.threshold = 0.5;
        best.left = std::move(left);
        best.right = std::move(right);
        best.missing = missing;
        best.gain = totalWeight > 0.0
                        ? (node.weight / totalWeight) *
                              (node.impurity - childScore)
                        : 0.0;
      }
      continue;
    }

    const size_t rawFeature = axes_[axis].indices(0);
    std::vector<size_t> order = std::move(valid);
    std::stable_sort(order.begin(), order.end(),
                     [&X, rawFeature](size_t a, size_t b) {
                       return X(rawFeature, a) < X(rawFeature, b);
                     });

    std::vector<double> leftFlat(totalClasses, 0.0);
    std::vector<double> rightFlat(totalClasses, 0.0);
    double validWeight = 0.0;
    for (size_t sample : order) {
      const double w = static_cast<double>(weights(sample));
      validWeight += w;
      if constexpr (kIsSoft) {
        const double *pCol = y.colptr(static_cast<arma::uword>(sample));
        for (size_t k = 0; k < totalClasses; ++k)
          rightFlat[k] += w * pCol[k];
      } else {
        for (size_t o = 0; o < classes.size(); ++o)
          rightFlat[outputOffsets[o] + y(o, sample)] += w;
      }
    }

    double leftWeight = 0.0;
    size_t bestCut = 0;
    double bestCutThreshold = 0.0;

    for (size_t i = 1; i < order.size(); ++i) {
      const size_t moved = order[i - 1];
      const double w = static_cast<double>(weights(moved));
      leftWeight += w;
      if constexpr (kIsSoft) {
        const double *pCol = y.colptr(static_cast<arma::uword>(moved));
        for (size_t k = 0; k < totalClasses; ++k) {
          const double wp = w * pCol[k];
          leftFlat[k] += wp;
          rightFlat[k] -= wp;
          if (rightFlat[k] < 0.0)
            rightFlat[k] = 0.0;
        }
      } else {
        for (size_t o = 0; o < classes.size(); ++o) {
          const size_t idx = outputOffsets[o] + y(o, moved);
          leftFlat[idx] += w;
          rightFlat[idx] -= w;
          if (rightFlat[idx] < 0.0)
            rightFlat[idx] = 0.0;
        }
      }
      if (i < minLeafSize)
        continue;
      if (order.size() - i < minLeafSize)
        break;

      const float previous = X(rawFeature, order[i - 1]);
      const float current = X(rawFeature, order[i]);
      if (!missing_values::is_distinct_split_value(previous, current))
        continue;

      const double rightWeight = validWeight - leftWeight;
      const double childScore =
          node.weight > 0.0
              ? (leftWeight * scoreFlat(leftFlat.data()) +
                 rightWeight * scoreFlat(rightFlat.data()) +
                 missingWeightedImp) /
                    node.weight
              : 0.0;
      if (childScore >=
          bestChildScore - std::numeric_limits<double>::epsilon())
        continue;
      bestChildScore = childScore;
      bestCut = i;
      bestCutThreshold = missing_values::midpoint_threshold(previous, current);
    }

    if (bestCut > 0) {
      best.found = true;
      best.featurePosition = axis;
      best.rawFeature = rawFeature;
      best.featureType = FeatureType::Continuous;
      best.threshold = bestCutThreshold;
      best.left.assign(order.begin(), order.begin() + bestCut);
      best.right.assign(order.begin() + bestCut, order.end());
      best.missing = std::move(missing);
      best.gain = totalWeight > 0.0
                      ? (node.weight / totalWeight) *
                            (node.impurity - bestChildScore)
                      : 0.0;
    }
  }
  return best;
}

template <typename TargetMat>
void PairClassificationDiscretizer::trainImpl(
    const arma::fmat &X, arma::uvec &features, const TargetMat &y,
    const std::vector<size_t> &classes, size_t minLeafSize, double minGainSplit,
    size_t maxDepth, size_t maxLeafNodes,
    const arma::Row<float> &sampleWeights) {
  constexpr bool kIsSoft = std::is_same_v<TargetMat, arma::mat>;
  this->resetTrainedOutputs();
  std::vector<size_t> outputOffsets(classes.size(), 0);
  size_t totalClasses = 0;
  for (size_t o = 0; o < classes.size(); ++o) {
    outputOffsets[o] = totalClasses;
    totalClasses += classes[o];
  }
  if constexpr (kIsSoft) {
    if (y.n_cols != X.n_cols || classes.empty() || y.n_rows != totalClasses)
      throw std::invalid_argument("invalid pair CART probability training shapes");
  } else {
    if (y.n_cols != X.n_cols || classes.size() != y.n_rows)
      throw std::invalid_argument("invalid pair CART training shapes");
  }
  const arma::Row<float> weights = preparePairWeights(X, features, sampleWeights);

  const auto makeNode = [&y, &classes, &outputOffsets, &weights,
                         this](std::vector<size_t> samples, size_t depth) {
    PairBuildNode node;
    node.samples = std::move(samples);
    node.depth = depth;
    node.stats.resize(classes.size());
    for (size_t o = 0; o < classes.size(); ++o)
      node.stats[o].assign(classes[o], 0.0);
    for (size_t sample : node.samples) {
      const double w = static_cast<double>(weights(sample));
      node.weight += w;
      if constexpr (kIsSoft) {
        const double *pCol = y.colptr(static_cast<arma::uword>(sample));
        for (size_t o = 0; o < classes.size(); ++o) {
          const size_t K = classes[o];
          const double *pOut = pCol + outputOffsets[o];
          double *dst = node.stats[o].data();
          for (size_t c = 0; c < K; ++c)
            dst[c] += w * pOut[c];
        }
      } else {
        for (size_t o = 0; o < classes.size(); ++o)
          node.stats[o][y(o, sample)] += w;
      }
    }
    node.impurity = impurity(node.stats);
    return node;
  };

  buildPairTree(
      X.n_cols, minGainSplit, maxDepth, maxLeafNodes, makeNode,
      [&](const PairBuildNode &node, double totalWeight) {
        return bestSplitImpl(node, X, y, classes, outputOffsets, weights,
                             minLeafSize, totalWeight);
      },
      this->inSampleDiscretizations_, this->leafStats_, this->leafNumSamples_,
      this->leafNodeWeights_, this->numLeaves_);
  this->markTrained();
}

void PairClassificationDiscretizer::Train(
    const arma::fmat &X, arma::uvec &features, const arma::Mat<size_t> &y,
    const std::vector<size_t> &classes, size_t minLeafSize, double minGainSplit,
    size_t maxDepth, size_t maxLeafNodes,
    const arma::Row<float> &sampleWeights) {
  trainImpl(X, features, y, classes, minLeafSize, minGainSplit, maxDepth,
            maxLeafNodes, sampleWeights);
}

void PairClassificationDiscretizer::Train(
    const arma::fmat &X, arma::uvec &features, const arma::mat &yProbs,
    const std::vector<size_t> &classes, size_t minLeafSize, double minGainSplit,
    size_t maxDepth, size_t maxLeafNodes,
    const arma::Row<float> &sampleWeights) {
  trainImpl(X, features, yProbs, classes, minLeafSize, minGainSplit, maxDepth,
            maxLeafNodes, sampleWeights);
}
