#pragma once

/**
 * @file ClassificationSplitter.h
 * @brief Classification impurity splitter: per-interval weighted class count vectors and majority-vote prediction.
 */

#include <cmath>
#include <cstddef>
#include "Criterion.h"
#include "Splitter.h"
#include <armadillo>
#include <limits>
#include <stdexcept>
#include <vector>

/**
 * Multi-output classification splitter supporting both hard integer labels
 * (``arma::Mat<size_t>`` of shape ``(nOutputs, nSamples)``) and soft class
 * probabilities (``arma::mat`` of shape ``(sum(nClassesPerOutput), nSamples)``).
 * Per-interval stats are nested weighted class histograms
 * ``stats[output][class]``. Concrete subclasses sum the per-output impurity
 * across outputs. ``predict`` returns the per-output argmax.
 */
class ClassificationSplitter
    : public Splitter<std::vector<double>, std::vector<size_t>> {

public:
  ClassificationSplitter(arma::frowvec &X, arma::frowvec &sampleWeights,
                         const arma::Mat<size_t> &y,
                         const std::vector<size_t> &nClassesPerOutput)
      : Splitter(X, sampleWeights, nClassesPerOutput.size()), labels_(&y),
        probs_(nullptr), classesPerOutput(nClassesPerOutput),
        nOutputs_(nClassesPerOutput.size()) {
    initLayout();
  }

  ClassificationSplitter(arma::frowvec &X, arma::frowvec &sampleWeights,
                         const arma::mat &yProbs,
                         const std::vector<size_t> &nClassesPerOutput)
      : Splitter(X, sampleWeights, nClassesPerOutput.size()), labels_(nullptr),
        probs_(&yProbs), classesPerOutput(nClassesPerOutput),
        nOutputs_(nClassesPerOutput.size()) {
    initLayout();
    if (yProbs.n_rows != totalClasses_)
      throw std::invalid_argument(
          "ClassificationSplitter: yProbs.n_rows must equal sum(nClassesPerOutput)");
  }

  UnivariateSplitCandidate makeRoot() override {
    auto stats = makeEmptyStats();
    const size_t nCols =
        probs_ ? static_cast<size_t>(probs_->n_cols)
               : static_cast<size_t>(labels_->n_cols);
    if (nCols == 0)
      throw std::invalid_argument(
          "ClassificationSplitter::makeRoot: cannot split empty sample interval");
    if (probs_) {
      for (size_t idx = 0; idx < nCols; ++idx) {
        const double w = static_cast<double>(sampleWeights(idx));
        const double *pCol = probs_->colptr(static_cast<arma::uword>(idx));
        for (size_t o = 0; o < nOutputs_; ++o) {
          const size_t K = classesPerOutput[o];
          const double *pOut = pCol + outputOffsets_[o];
          double *dst = stats[o].data();
          for (size_t c = 0; c < K; ++c)
            dst[c] += w * pOut[c];
        }
      }
    } else {
      for (size_t idx = 0; idx < nCols; ++idx) {
        const double w = static_cast<double>(sampleWeights(idx));
        for (size_t o = 0; o < nOutputs_; ++o)
          stats[o][(*labels_)(static_cast<arma::uword>(o),
                              static_cast<arma::uword>(idx))] += w;
      }
    }

    splitStats[0][nCols - 1] = stats;

    UnivariateSplitCandidate root{.height = 0,
                        .start = 0,
                        .end = nCols - 1,
                        .score = score(stats, 0, nCols - 1),
                        .routingThreshold =
                            std::numeric_limits<double>::infinity()};
    fillIntervalMeta(root);
    return root;
  }
  ~ClassificationSplitter() override = default;

  std::vector<size_t> predict(const UnivariateSplitCandidate &split) override {
    const auto &v = getStats(split);
    std::vector<size_t> preds(nOutputs_, 0);
    for (size_t o = 0; o < nOutputs_; ++o)
      preds[o] = Criterion::argMax(v[o]);
    return preds;
  }

  double score(const std::vector<std::vector<double>> &stats, size_t l,
               size_t r) override = 0;

protected:
  const arma::Mat<size_t> *labels_;
  const arma::mat *probs_;
  std::vector<size_t> classesPerOutput;
  std::vector<size_t> outputOffsets_;
  size_t nOutputs_;
  size_t totalClasses_ = 0;
  bool highWeightDynamicRange_ = false;
  std::vector<double> leftFlatBuf_;
  std::vector<double> rightFlatBuf_;

  void initLayout() {
    outputOffsets_.resize(nOutputs_);
    totalClasses_ = 0;
    for (size_t o = 0; o < nOutputs_; ++o) {
      outputOffsets_[o] = totalClasses_;
      totalClasses_ += classesPerOutput[o];
    }
    double minPosW = std::numeric_limits<double>::infinity();
    double maxW = 0.0;
    for (arma::uword i = 0; i < sampleWeights.n_elem; ++i) {
      const double w = static_cast<double>(sampleWeights(i));
      if (w > 0.0) {
        if (w < minPosW)
          minPosW = w;
        if (w > maxW)
          maxW = w;
      }
    }
    highWeightDynamicRange_ =
        (maxW > 0.0 && std::isfinite(minPosW) && maxW > 1e6 * minPosW);
  }

  std::vector<std::vector<double>> makeEmptyStats() override {
    std::vector<std::vector<double>> stats(nOutputs_);
    for (size_t o = 0; o < nOutputs_; ++o)
      stats[o].assign(classesPerOutput[o], 0.0);
    return stats;
  }

  void moveSample(std::vector<std::vector<double>> &rightStats,
                  std::vector<std::vector<double>> &leftStats,
                  size_t idx) override {
    const double w = static_cast<double>(sampleWeights(idx));
    if (probs_) {
      const double *pCol = probs_->colptr(static_cast<arma::uword>(idx));
      for (size_t o = 0; o < nOutputs_; ++o) {
        const size_t K = classesPerOutput[o];
        const double *pOut = pCol + outputOffsets_[o];
        double *lDst = leftStats[o].data();
        double *rDst = rightStats[o].data();
        for (size_t c = 0; c < K; ++c) {
          const double wp = w * pOut[c];
          lDst[c] += wp;
          rDst[c] -= wp;
        }
      }
    } else {
      for (size_t o = 0; o < nOutputs_; ++o) {
        const size_t lab = (*labels_)(static_cast<arma::uword>(o),
                                      static_cast<arma::uword>(idx));
        leftStats[o][lab] += w;
        rightStats[o][lab] -= w;
      }
    }
  }

  /**
   * Cache-friendly, flat-buffer scan for Gini or Entropy avoiding per-sample
   * virtual calls and nested vector copies during candidate search.
   */
  template <bool IsGini>
  bool findBestSplitImpl(UnivariateSplitCandidate &split, size_t minLeafSize) {
    const size_t N = split.numSamples;
    const double W = split.nodeWeight;
    if (N < 2 * minLeafSize || W <= 0.0)
      return false;

    const auto &parentStats = getStats(split);
    leftFlatBuf_.assign(totalClasses_, 0.0);
    rightFlatBuf_.assign(totalClasses_, 0.0);
    std::vector<double> &leftFlat = leftFlatBuf_;
    std::vector<double> &rightFlat = rightFlatBuf_;

    const bool isSoft = (probs_ != nullptr);
    const float *xPtr = X.memptr();
    const float *wPtr = sampleWeights.memptr();

    // When sample weights span > 6 orders of magnitude, running subtraction
    // can suffer catastrophic cancellation in rightFlat and Wr. Precompute
    // exact suffix histograms and suffix weights in that case.
    std::vector<double> suffixFlat;
    std::vector<double> suffixWeights;
    const bool useSuffix = highWeightDynamicRange_;
    if (useSuffix) {
      suffixFlat.assign((N + 1) * totalClasses_, 0.0);
      suffixWeights.assign(N + 1, 0.0);
      for (size_t offset = N; offset > 0; --offset) {
        const size_t idx = split.start + offset - 1;
        const double w = static_cast<double>(wPtr[idx]);
        suffixWeights[offset - 1] = suffixWeights[offset] + w;
        double *dst = suffixFlat.data() + (offset - 1) * totalClasses_;
        const double *src = suffixFlat.data() + offset * totalClasses_;
        std::copy(src, src + totalClasses_, dst);
        if (isSoft) {
          const double *pCol = probs_->colptr(static_cast<arma::uword>(idx));
          for (size_t k = 0; k < totalClasses_; ++k)
            dst[k] += w * pCol[k];
        } else {
          for (size_t o = 0; o < nOutputs_; ++o) {
            const size_t flatIdx =
                outputOffsets_[o] +
                (*labels_)(static_cast<arma::uword>(o),
                           static_cast<arma::uword>(idx));
            dst[flatIdx] += w;
          }
        }
      }
    } else {
      for (size_t o = 0; o < nOutputs_; ++o) {
        const size_t K = classesPerOutput[o];
        const size_t off = outputOffsets_[o];
        const double *src = parentStats[o].data();
        for (size_t c = 0; c < K; ++c)
          rightFlat[off + c] = src[c];
      }
    }

    const auto scoreFlat = [&](const double *flat) -> double {
      double total = 0.0;
      for (size_t o = 0; o < nOutputs_; ++o) {
        const size_t K = classesPerOutput[o];
        const double *ptr = flat + outputOffsets_[o];
        if constexpr (IsGini) {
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

    double bestProxyImprovement = -std::numeric_limits<double>::infinity();
    double bestLeftScore = 0.0;
    double bestRightScore = 0.0;
    size_t bestSplitIdx = 0;
    bool found = false;

    double runningWl = 0.0;
    for (size_t i = split.start + 1; i <= split.end; ++i) {
      const float currValue = xPtr[i];
      if (!missing_values::is_finite(currValue))
        break;

      const size_t prevIdx = i - 1;
      const double w = static_cast<double>(wPtr[prevIdx]);
      runningWl += w;
      if (isSoft) {
        const double *pCol = probs_->colptr(static_cast<arma::uword>(prevIdx));
        if (useSuffix) {
          for (size_t k = 0; k < totalClasses_; ++k)
            leftFlat[k] += w * pCol[k];
        } else {
          for (size_t k = 0; k < totalClasses_; ++k) {
            const double wp = w * pCol[k];
            leftFlat[k] += wp;
            rightFlat[k] -= wp;
          }
        }
      } else {
        for (size_t o = 0; o < nOutputs_; ++o) {
          const size_t flatIdx =
              outputOffsets_[o] +
              (*labels_)(static_cast<arma::uword>(o),
                         static_cast<arma::uword>(prevIdx));
          leftFlat[flatIdx] += w;
          if (!useSuffix)
            rightFlat[flatIdx] -= w;
        }
      }

      const size_t Nl = i - split.start;
      const size_t Nr = split.end - i + 1;
      if (Nl < minLeafSize)
        continue;
      if (Nr < minLeafSize)
        break;

      const float prevValue = xPtr[prevIdx];
      if (!missing_values::is_finite(prevValue))
        throw std::runtime_error("NaN value passed to findBestSplit");
      if (!missing_values::is_distinct_split_value(prevValue, currValue))
        continue;

      const double Wl = useSuffix ? runningWl : intervalWeight(split.start, prevIdx);
      const double Wr = useSuffix ? suffixWeights[Nl] : intervalWeight(i, split.end);
      const double *rPtr =
          useSuffix ? (suffixFlat.data() + Nl * totalClasses_) : rightFlat.data();
      const double leftScore = scoreFlat(leftFlat.data());
      const double rightScore = scoreFlat(rPtr);
      const double proxyImprovement = -Wr * rightScore - Wl * leftScore;
      if (proxyImprovement <= bestProxyImprovement)
        continue;

      found = true;
      bestProxyImprovement = proxyImprovement;
      bestSplitIdx = i;
      bestLeftScore = leftScore;
      bestRightScore = rightScore;
    }

    if (!found)
      return false;

    const size_t i = bestSplitIdx;
    const size_t bestNl = i - split.start;
    const double Wl =
        useSuffix ? (suffixWeights[0] - suffixWeights[bestNl])
                  : intervalWeight(split.start, i - 1);
    const double Wr =
        useSuffix ? suffixWeights[bestNl] : intervalWeight(i, split.end);
    split.threshold = missing_values::midpoint_threshold(xPtr[i - 1], xPtr[i]);

    split.leftStart = split.start;
    split.leftEnd = i - 1;
    split.leftNumSamples = bestNl;
    split.leftWeight = Wl;
    split.leftScore = bestLeftScore;

    split.rightStart = i;
    split.rightEnd = split.end;
    split.rightNumSamples = split.end - i + 1;
    split.rightWeight = Wr;
    split.rightScore = bestRightScore;

    const double gain =
        split.score - (Wl / W * bestLeftScore + Wr / W * bestRightScore);
    const double weightScale =
        totalSampleWeight() > 0.0
            ? W / totalSampleWeight()
            : static_cast<double>(N) / static_cast<double>(X.n_cols);
    split.informationGain = weightScale * gain;

    // Accumulate winning child histograms directly (zero subtraction drift).
    auto leftNested = makeEmptyStats();
    auto rightNested = makeEmptyStats();
    const auto accumRange = [&](size_t from, size_t to,
                                std::vector<std::vector<double>> &dstNested) {
      if (isSoft) {
        for (size_t idx = from; idx <= to; ++idx) {
          const double w = static_cast<double>(wPtr[idx]);
          const double *pCol = probs_->colptr(static_cast<arma::uword>(idx));
          for (size_t o = 0; o < nOutputs_; ++o) {
            const size_t K = classesPerOutput[o];
            const double *pOut = pCol + outputOffsets_[o];
            double *dst = dstNested[o].data();
            for (size_t c = 0; c < K; ++c)
              dst[c] += w * pOut[c];
          }
        }
      } else {
        for (size_t idx = from; idx <= to; ++idx) {
          const double w = static_cast<double>(wPtr[idx]);
          for (size_t o = 0; o < nOutputs_; ++o)
            dstNested[o][(*labels_)(static_cast<arma::uword>(o),
                                    static_cast<arma::uword>(idx))] += w;
        }
      }
    };
    accumRange(split.leftStart, split.leftEnd, leftNested);
    accumRange(split.rightStart, split.rightEnd, rightNested);
    childrenSplitStats[split.start][split.end] = {std::move(leftNested),
                                                  std::move(rightNested)};
    return true;
  }
};
