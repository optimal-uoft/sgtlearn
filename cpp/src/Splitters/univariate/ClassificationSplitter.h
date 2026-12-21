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

  void initLayout() {
    outputOffsets_.resize(nOutputs_);
    totalClasses_ = 0;
    for (size_t o = 0; o < nOutputs_; ++o) {
      outputOffsets_[o] = totalClasses_;
      totalClasses_ += classesPerOutput[o];
    }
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
    std::vector<double> leftFlat(totalClasses_, 0.0);
    std::vector<double> rightFlat(totalClasses_, 0.0);
    for (size_t o = 0; o < nOutputs_; ++o) {
      const size_t K = classesPerOutput[o];
      const size_t off = outputOffsets_[o];
      const double *src = parentStats[o].data();
      for (size_t c = 0; c < K; ++c)
        rightFlat[off + c] = src[c];
    }

    const auto scoreFlat = [&](const std::vector<double> &flat) -> double {
      double total = 0.0;
      for (size_t o = 0; o < nOutputs_; ++o) {
        const size_t K = classesPerOutput[o];
        const double *ptr = flat.data() + outputOffsets_[o];
        if constexpr (IsGini) {
          double wSum = 0.0;
          for (size_t c = 0; c < K; ++c) {
            if (ptr[c] > 0.0)
              wSum += ptr[c];
          }
          if (wSum > 0.0) {
            const double invW = 1.0 / wSum;
            double sumP2 = 0.0;
            for (size_t c = 0; c < K; ++c) {
              const double v = ptr[c];
              if (v > 0.0) {
                const double p = v * invW;
                sumP2 += p * p;
              }
            }
            const double g = 1.0 - sumP2;
            total += g > 0.0 ? g : 0.0;
          }
        } else {
          double wSum = 0.0;
          for (size_t c = 0; c < K; ++c) {
            if (ptr[c] > 0.0)
              wSum += ptr[c];
          }
          if (wSum > 0.0) {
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

    std::vector<double> foundLeftFlat;
    std::vector<double> foundRightFlat;
    double bestProxyImprovement = -std::numeric_limits<double>::infinity();
    double bestLeftScore = 0.0;
    double bestRightScore = 0.0;
    size_t bestSplitIdx = 0;
    bool found = false;

    const bool isSoft = (probs_ != nullptr);
    const float *xPtr = X.memptr();
    const float *wPtr = sampleWeights.memptr();

    for (size_t i = split.start + 1; i <= split.end; ++i) {
      const float currValue = xPtr[i];
      if (!missing_values::is_finite(currValue))
        break;

      const size_t prevIdx = i - 1;
      const double w = static_cast<double>(wPtr[prevIdx]);
      if (isSoft) {
        const double *pCol = probs_->colptr(static_cast<arma::uword>(prevIdx));
        for (size_t k = 0; k < totalClasses_; ++k) {
          const double wp = w * pCol[k];
          leftFlat[k] += wp;
          rightFlat[k] -= wp;
        }
      } else {
        for (size_t o = 0; o < nOutputs_; ++o) {
          const size_t flatIdx =
              outputOffsets_[o] +
              (*labels_)(static_cast<arma::uword>(o),
                         static_cast<arma::uword>(prevIdx));
          leftFlat[flatIdx] += w;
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

      const double Wl = intervalWeight(split.start, prevIdx);
      const double Wr = intervalWeight(i, split.end);
      const double leftScore = scoreFlat(leftFlat);
      const double rightScore = scoreFlat(rightFlat);
      const double proxyImprovement = -Wr * rightScore - Wl * leftScore;
      if (proxyImprovement <= bestProxyImprovement)
        continue;

      found = true;
      bestProxyImprovement = proxyImprovement;
      bestSplitIdx = i;
      bestLeftScore = leftScore;
      bestRightScore = rightScore;
      foundLeftFlat = leftFlat;
      foundRightFlat = rightFlat;
    }

    if (!found)
      return false;

    const size_t i = bestSplitIdx;
    const double Wl = intervalWeight(split.start, i - 1);
    const double Wr = intervalWeight(i, split.end);
    split.threshold = missing_values::midpoint_threshold(xPtr[i - 1], xPtr[i]);

    split.leftStart = split.start;
    split.leftEnd = i - 1;
    split.leftNumSamples = i - split.start;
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

    std::vector<std::vector<double>> leftNested(nOutputs_);
    std::vector<std::vector<double>> rightNested(nOutputs_);
    for (size_t o = 0; o < nOutputs_; ++o) {
      const size_t K = classesPerOutput[o];
      const size_t off = outputOffsets_[o];
      leftNested[o].resize(K);
      rightNested[o].resize(K);
      for (size_t c = 0; c < K; ++c) {
        const double lv = foundLeftFlat[off + c];
        const double rv = foundRightFlat[off + c];
        leftNested[o][c] = lv > 0.0 ? lv : 0.0;
        rightNested[o][c] = rv > 0.0 ? rv : 0.0;
      }
    }
    childrenSplitStats[split.start][split.end] = {std::move(leftNested),
                                                  std::move(rightNested)};
    return true;
  }
};
