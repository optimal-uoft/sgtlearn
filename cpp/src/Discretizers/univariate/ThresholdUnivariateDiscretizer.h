#pragma once

/**
 * @file Discretizers/univariate/ThresholdUnivariateDiscretizer.h
 * @brief Univariate numeric discretizer constructed directly from pre-extracted
 *        sorted finite cut thresholds (reusing ``UnivariateDiscretizer``).
 */

#include "Discretizers/univariate/UnivariateDiscretizer.h"
#include "algorithms/missing_values.h"

#include <algorithm>
#include <armadillo>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

/**
 * Lightweight ``UnivariateDiscretizer`` populated from an externally supplied
 * sorted list of finite thresholds (e.g. extracted from a joint best-first
 * CART). Finite rows are binned via ``std::lower_bound``; non-finite rows go
 * to the trailing NaN routing bin (``index == numLeaves_``).
 */
class ThresholdUnivariateDiscretizer final
    : public UnivariateDiscretizer<std::vector<double>> {
public:
  /**
   * @tparam Target ``size_t`` for hard-label classification
   *                (``classesPerOutput`` non-empty), ``double`` for
   *                soft-probability classification (``y`` has shape
   *                ``(sum(classesPerOutput), nSamples)``), or ``float`` for
   *                regression.
   * @param featureIdx             raw feature row index in ``X``.
   * @param sortedFiniteThresholds strictly ascending finite cut thresholds.
   * @param rootThreshold          primary cut for ``rootBinAssignments``
   *                               (typically the feature's first/highest-gain split).
   */
  template <typename Target>
  ThresholdUnivariateDiscretizer(
      size_t featureIdx, std::vector<double> sortedFiniteThresholds,
      double rootThreshold, const arma::fmat &X, const arma::Mat<Target> &y,
      const arma::Row<float> &weights,
      const std::vector<size_t> &classesPerOutput = {})
      : rootThreshold_(rootThreshold) {
    if (featureIdx >= X.n_rows)
      throw std::invalid_argument(
          "ThresholdUnivariateDiscretizer: feature index out of range");
    if (y.n_cols != X.n_cols)
      throw std::invalid_argument(
          "ThresholdUnivariateDiscretizer: X/y column count mismatch");

    this->feature = featureIdx;
    thresholds_ = std::move(sortedFiniteThresholds);
    thresholds_.push_back(std::numeric_limits<double>::infinity());
    numLeaves_ = thresholds_.size();

    const size_t nSamples = static_cast<size_t>(X.n_cols);
    const size_t nOutputs =
        std::is_same_v<Target, double> ? classesPerOutput.size()
                                       : static_cast<size_t>(y.n_rows);
    std::vector<size_t> outputOffsets;
    if constexpr (std::is_same_v<Target, double>) {
      outputOffsets.resize(nOutputs);
      size_t totalClasses = 0;
      for (size_t o = 0; o < nOutputs; ++o) {
        outputOffsets[o] = totalClasses;
        totalClasses += classesPerOutput[o];
      }
      if (nOutputs == 0 || y.n_rows != totalClasses)
        throw std::invalid_argument(
            "ThresholdUnivariateDiscretizer: yProbs rows must equal "
            "sum(classesPerOutput)");
    }
    const bool hasWeights = weights.n_elem > 0;
    if (hasWeights && weights.n_elem != X.n_cols)
      throw std::invalid_argument(
          "ThresholdUnivariateDiscretizer: weights length must match X.n_cols");
    const size_t nanBin = numLeaves_;

    inSampleDiscretizations_.assign(numLeaves_ + 1, {});
    leafStats_.resize(numLeaves_ + 1);
    leafNodeWeights_.assign(numLeaves_ + 1, 0.0);
    leafNumSamples_.assign(numLeaves_ + 1, 0);
    for (size_t b = 0; b <= numLeaves_; ++b) {
      leafStats_[b].resize(nOutputs);
      for (size_t o = 0; o < nOutputs; ++o) {
        const size_t statLen =
            (std::is_same_v<Target, size_t> || std::is_same_v<Target, double>)
                ? classesPerOutput.at(o)
                : 2;
        leafStats_[b][o].assign(statLen, 0.0);
      }
    }

    const size_t nFiniteThresh = thresholds_.size() - 1;
    const double *thPtr = thresholds_.data();
    const float *wPtr = hasWeights ? weights.memptr() : nullptr;

    // Single pass: bin each sample and accumulate stats sequentially along y/w.
    for (size_t sample = 0; sample < nSamples; ++sample) {
      const arma::uword sCol = static_cast<arma::uword>(sample);
      const float val = X(static_cast<arma::uword>(featureIdx), sCol);
      size_t bin = nanBin;
      if (missing_values::is_finite(val)) {
        const double dv = static_cast<double>(val);
        if (nFiniteThresh <= 8) {
          bin = 0;
          for (size_t t = 0; t < nFiniteThresh; ++t)
            bin += (dv > thPtr[t]);
        } else {
          const auto it = std::lower_bound(
              thresholds_.begin(), thresholds_.end(), dv);
          bin = static_cast<size_t>(std::distance(thresholds_.begin(), it));
        }
      }
      inSampleDiscretizations_[bin].push_back(sample);
      ++leafNumSamples_[bin];
      const double w = hasWeights ? static_cast<double>(wPtr[sample]) : 1.0;
      leafNodeWeights_[bin] += w;
      if constexpr (std::is_same_v<Target, double>) {
        const double *pCol = y.colptr(sCol);
        for (size_t o = 0; o < nOutputs; ++o) {
          const size_t K = classesPerOutput[o];
          const double *pOut = pCol + outputOffsets[o];
          double *dst = leafStats_[bin][o].data();
          for (size_t c = 0; c < K; ++c)
            dst[c] += w * pOut[c];
        }
      } else if constexpr (std::is_same_v<Target, size_t>) {
        const size_t *yCol = y.colptr(sCol);
        for (size_t o = 0; o < nOutputs; ++o)
          leafStats_[bin][o][yCol[o]] += w;
      } else {
        const float *yCol = y.colptr(sCol);
        for (size_t o = 0; o < nOutputs; ++o) {
          const double value = static_cast<double>(yCol[o]);
          leafStats_[bin][o][0] += w * value;
          leafStats_[bin][o][1] += w * value * value;
        }
      }
    }
    markTrained();
  }

  std::vector<size_t>
  rootBinAssignments(size_t missingBranch = 0) const override {
    if (!std::isfinite(rootThreshold_) || numLeaves_ < 2)
      return {};
    std::vector<size_t> assignments;
    assignments.reserve(numLeaves_ + 1);
    for (size_t b = 0; b < numLeaves_; ++b)
      assignments.push_back(thresholds_[b] <= rootThreshold_ ? 0 : 1);
    assignments.push_back(missingBranch);
    return assignments;
  }

private:
  double rootThreshold_ = std::numeric_limits<double>::infinity();
};
