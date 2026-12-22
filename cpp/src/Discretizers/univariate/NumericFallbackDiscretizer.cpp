#include "Discretizers/univariate/NumericFallbackDiscretizer.h"

#include "BranchAssignmentObjectives/BranchAssignmentFactory.h"
#include "Discretizers/univariate/UnivariateDiscretizer.h"
#include "algorithms/missing_values.h"

#include <cmath>
#include <limits>
#include <type_traits>

namespace {

class NumericFallbackDiscretizer final
    : public UnivariateDiscretizer<std::vector<double>> {
public:
  template <typename Target>
  NumericFallbackDiscretizer(const arma::fmat &X, size_t feature,
                            const arma::Mat<Target> &y,
                            const arma::Row<float> &weights,
                            const std::vector<size_t> &classesPerOutput) {
    this->feature = feature;
    const auto sorted = missing_values::sort_index_finite_first(X.row(feature));
    const size_t finiteCount = sorted.first_non_finite_index;
    inSampleDiscretizations_.emplace_back();
    for (size_t i = 0; i < finiteCount; ++i) {
      const size_t sample = sorted.order(i);
      if (i > 0) {
        const float previous = X(feature, sorted.order(i - 1));
        const float current = X(feature, sample);
        // Match the inner splitter's adjacent-value tolerance and midpoint.
        if (missing_values::is_distinct_split_value(previous, current)) {
          thresholds_.push_back(
              missing_values::midpoint_threshold(previous, current));
          inSampleDiscretizations_.emplace_back();
        }
      }
      inSampleDiscretizations_.back().push_back(sample);
    }
    thresholds_.push_back(std::numeric_limits<double>::infinity());
    numLeaves_ = inSampleDiscretizations_.size();
    inSampleDiscretizations_.emplace_back();
    for (size_t i = finiteCount; i < sorted.order.n_elem; ++i)
      inSampleDiscretizations_.back().push_back(sorted.order(i));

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
    }

    leafStats_.resize(numLeaves_ + 1);
    leafNodeWeights_.assign(numLeaves_ + 1, 0.0);
    leafNumSamples_.resize(numLeaves_ + 1);
    const bool hasWeights = weights.n_elem > 0;
    for (size_t b = 0; b <= numLeaves_; ++b) {
      leafStats_[b].resize(nOutputs);
      for (size_t o = 0; o < nOutputs; ++o)
        leafStats_[b][o].assign(
            classesPerOutput.empty() ? 2 : classesPerOutput[o], 0.0);
      leafNumSamples_[b] = inSampleDiscretizations_[b].size();
      for (size_t sample : inSampleDiscretizations_[b]) {
        const double w =
            hasWeights ? static_cast<double>(weights(sample)) : 1.0;
        leafNodeWeights_[b] += w;
        if constexpr (std::is_same_v<Target, double>) {
          const double *pCol = y.colptr(static_cast<arma::uword>(sample));
          for (size_t o = 0; o < nOutputs; ++o) {
            const size_t K = classesPerOutput[o];
            const double *pOut = pCol + outputOffsets[o];
            double *dst = leafStats_[b][o].data();
            for (size_t c = 0; c < K; ++c)
              dst[c] += w * pOut[c];
          }
        } else {
          for (size_t o = 0; o < nOutputs; ++o) {
            if constexpr (std::is_same_v<Target, size_t>) {
              leafStats_[b][o][y(o, sample)] += w;
            } else {
              const double value = y(o, sample);
              leafStats_[b][o][0] += w * value;
              leafStats_[b][o][1] += w * value * value;
            }
          }
        }
      }
    }
    markTrained();
  }

  void keepThreshold(size_t cut) {
    const size_t finiteBins = numLeaves_;
    const bool numericSplit = cut > 0 && cut < finiteBins;
    const double threshold =
        numericSplit ? thresholds_[cut - 1] : thresholds_.back();
    auto samples = std::move(inSampleDiscretizations_);
    auto stats = std::move(leafStats_);
    auto weights = std::move(leafNodeWeights_);
    numLeaves_ = numericSplit ? 2 : 1;
    thresholds_ = numericSplit ? std::vector<double>{threshold, thresholds_.back()}
                              : std::vector<double>{threshold};
    inSampleDiscretizations_.assign(numLeaves_ + 1, {});
    leafStats_.assign(numLeaves_ + 1, stats.front());
    for (auto &bin : leafStats_)
      for (auto &output : bin)
        std::fill(output.begin(), output.end(), 0.0);
    leafNodeWeights_.assign(numLeaves_ + 1, 0.0);
    leafNumSamples_.assign(numLeaves_ + 1, 0);
    for (size_t b = 0; b <= finiteBins; ++b) {
      const size_t destination =
          b == finiteBins ? numLeaves_ : (numericSplit && b >= cut);
      auto &rows = inSampleDiscretizations_[destination];
      rows.insert(rows.end(), samples[b].begin(), samples[b].end());
      leafNumSamples_[destination] += samples[b].size();
      leafNodeWeights_[destination] += weights[b];
      for (size_t o = 0; o < stats[b].size(); ++o)
        for (size_t j = 0; j < stats[b][o].size(); ++j)
          leafStats_[destination][o][j] += stats[b][o][j];
    }
  }

  std::vector<size_t> rootBinAssignments(size_t missingBranch = 0) const override {
    return numLeaves_ == 2 ? std::vector<size_t>{0, 1, missingBranch}
                           : std::vector<size_t>{0, missingBranch};
  }
};

template <typename Target>
std::shared_ptr<InnerDiscretizer<std::vector<double>>> makeFallback(
    LearningCriterion criterion, const arma::fmat &X, size_t feature,
    const arma::Mat<Target> &y, const arma::Row<float> &weights,
    size_t minLeafSize, const std::vector<size_t> &classesPerOutput) {
  auto disc = std::make_shared<NumericFallbackDiscretizer>(
      X, feature, y, weights, classesPerOutput);
  const size_t finiteBins = disc->numLeaves();
  const size_t nOutputs =
      std::is_same_v<Target, double> ? classesPerOutput.size()
                                     : static_cast<size_t>(y.n_rows);
  if (criterion != LearningCriterion::AbsoluteError) {
    const auto &stats = disc->leafStats();
    const auto &weightsByBin = disc->leafNodeWeights();
    const auto &counts = disc->leafNumSamples();

    std::vector<size_t> outputOffsets(nOutputs, 0);
    size_t stride = 0;
    for (size_t o = 0; o < nOutputs; ++o) {
      outputOffsets[o] = stride;
      stride += classesPerOutput.empty() ? 2 : classesPerOutput[o];
    }

    // Flatten per-bin stats and build independent suffix sums in one flat
    // allocation (preserving exact numerical stability without heap churn).
    std::vector<double> binFlat((finiteBins + 1) * stride, 0.0);
    for (size_t b = 0; b <= finiteBins; ++b) {
      double *dst = binFlat.data() + b * stride;
      for (size_t o = 0; o < nOutputs; ++o) {
        const size_t len = stats[b][o].size();
        for (size_t j = 0; j < len; ++j)
          dst[outputOffsets[o] + j] = stats[b][o][j];
      }
    }
    const double *nanFlat = binFlat.data() + finiteBins * stride;
    const double nanWeight = weightsByBin.back();
    const size_t nanCount = counts.back();

    std::vector<double> suffixFlat((finiteBins + 1) * stride, 0.0);
    std::vector<double> suffixWeights(finiteBins + 1, 0.0);
    std::vector<size_t> suffixCounts(finiteBins + 1, 0);
    for (size_t b = finiteBins; b > 0; --b) {
      double *dst = suffixFlat.data() + (b - 1) * stride;
      const double *next = suffixFlat.data() + b * stride;
      const double *cur = binFlat.data() + (b - 1) * stride;
      for (size_t k = 0; k < stride; ++k)
        dst[k] = next[k] + cur[k];
      suffixWeights[b - 1] = suffixWeights[b] + weightsByBin[b - 1];
      suffixCounts[b - 1] = suffixCounts[b] + counts[b - 1];
    }

    const auto scorePart = [&](const double *flat, double partWeight) -> double {
      if (partWeight <= 0.0)
        return 0.0;
      if (criterion == LearningCriterion::Gini) {
        double total = 0.0;
        for (size_t o = 0; o < nOutputs; ++o) {
          const size_t K = classesPerOutput[o];
          const double *ptr = flat + outputOffsets[o];
          double wSum = 0.0, sumSq = 0.0;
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
      }
      if (criterion == LearningCriterion::Entropy) {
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
      }
      // SquaredError
      double total = 0.0;
      const double invW = 1.0 / partWeight;
      for (size_t o = 0; o < nOutputs; ++o) {
        const double sumY = flat[2 * o];
        const double sumY2 = flat[2 * o + 1];
        const double mean = sumY * invW;
        const double mse = sumY2 * invW - mean * mean;
        total += mse > 0.0 ? mse : 0.0;
      }
      return total;
    };

    const auto partFeasible = [minLeafSize](size_t c0, size_t c1) {
      return (c0 == 0 || c0 >= minLeafSize) && (c1 == 0 || c1 >= minLeafSize);
    };

    std::vector<double> leftFlat(stride, 0.0);
    std::vector<double> mergedFlat(stride, 0.0);
    double leftWeight = 0.0;
    size_t leftCount = 0;
    size_t bestCut = 0;
    double bestImpurity = std::numeric_limits<double>::infinity();

    for (size_t cut = 0; cut <= finiteBins; ++cut) {
      const double *rightFlat = suffixFlat.data() + cut * stride;
      const double rightWeight = suffixWeights[cut];
      const size_t rightCount = suffixCounts[cut];
      const double totalW = leftWeight + rightWeight + nanWeight;

      // missingBranch = 0 (merge NaNs into left)
      if (partFeasible(leftCount + nanCount, rightCount)) {
        const double w0 = leftWeight + nanWeight;
        const double w1 = rightWeight;
        const double *p0 = leftFlat.data();
        if (nanWeight > 0.0) {
          for (size_t k = 0; k < stride; ++k)
            mergedFlat[k] = leftFlat[k] + nanFlat[k];
          p0 = mergedFlat.data();
        }
        const double imp =
            totalW > 0.0
                ? (w0 * scorePart(p0, w0) + w1 * scorePart(rightFlat, w1)) / totalW
                : 0.0;
        if (std::isfinite(imp) && imp < bestImpurity) {
          bestImpurity = imp;
          bestCut = cut;
        }
      }
      // missingBranch = 1 (merge NaNs into right)
      if (partFeasible(leftCount, rightCount + nanCount)) {
        const double w0 = leftWeight;
        const double w1 = rightWeight + nanWeight;
        const double *p1 = rightFlat;
        if (nanWeight > 0.0) {
          for (size_t k = 0; k < stride; ++k)
            mergedFlat[k] = rightFlat[k] + nanFlat[k];
          p1 = mergedFlat.data();
        }
        const double imp =
            totalW > 0.0
                ? (w0 * scorePart(leftFlat.data(), w0) + w1 * scorePart(p1, w1)) /
                      totalW
                : 0.0;
        if (std::isfinite(imp) && imp < bestImpurity) {
          bestImpurity = imp;
          bestCut = cut;
        }
      }

      if (cut < finiteBins) {
        const double *cur = binFlat.data() + cut * stride;
        for (size_t k = 0; k < stride; ++k)
          leftFlat[k] += cur[k];
        leftWeight += weightsByBin[cut];
        leftCount += counts[cut];
      }
    }
    disc->keepThreshold(bestCut);
    return disc;
  }
  if constexpr (std::is_same_v<Target, float>) {
    size_t bestCut = 0;
    double bestImpurity = std::numeric_limits<double>::infinity();
    // Include finite-vs-missing alone; then test every legal finite threshold.
    for (size_t cut = 0; cut <= finiteBins; ++cut) {
      std::vector maeYs(3, std::vector<std::vector<float>>(nOutputs));
      std::vector<std::vector<float>> maeWeights(3);
      std::vector<double> compactWeights(3, 0.0);
      std::vector<size_t> compactCounts(3, 0);
      for (size_t b = 0; b <= finiteBins; ++b) {
        const size_t destination = b == finiteBins ? 2 : (b >= cut);
        for (size_t sample : disc->inSampleDiscretizations()[b]) {
          maeWeights[destination].push_back(weights(sample));
          compactWeights[destination] += weights(sample);
          ++compactCounts[destination];
          for (size_t o = 0; o < nOutputs; ++o)
            maeYs[destination][o].push_back(y(o, sample));
        }
      }
      std::vector<size_t> labels{0, 1, 0};
      for (size_t missingBranch = 0; missingBranch < 2; ++missingBranch) {
        labels.back() = missingBranch;
        // Rebuild from bins: subtracting a dominant bin can erase the remaining
        // partition mass even though its sorted target samples remain intact.
        // ponytail: sorting three compact bins per trial costs O(n² log n);
        // use range-median queries if missing-data MAE profiling warrants it.
        auto objective = makeBranchAssignment(
            criterion, labels, 2,
            compactWeights, compactCounts, &maeYs, &maeWeights);
        if (!objective->partitionCountsMeetMinLeaf(minLeafSize))
          continue;
        const double impurity = objective->objective();
        if (std::isfinite(impurity) && impurity < bestImpurity) {
          bestImpurity = impurity;
          bestCut = cut;
        }
      }
    }
    // Re-score the compact router through ordinary search/retention, so penalties,
    // epsilon, missing assignments, and pair proxies share the existing contract.
    disc->keepThreshold(bestCut);
    return disc;
  }
  throw std::invalid_argument(
      "makeNumericFallbackDiscretizer: AbsoluteError requires float regression targets");
}

} // namespace

std::shared_ptr<InnerDiscretizer<std::vector<double>>>
makeNumericFallbackDiscretizer(
    LearningCriterion criterion, const arma::fmat &X, size_t feature,
    const arma::Mat<size_t> &y, const arma::Row<float> &weights,
    size_t minLeafSize, const std::vector<size_t> &classesPerOutput) {
  return makeFallback(criterion, X, feature, y, weights, minLeafSize,
                      classesPerOutput);
}

std::shared_ptr<InnerDiscretizer<std::vector<double>>>
makeNumericFallbackDiscretizer(
    LearningCriterion criterion, const arma::fmat &X, size_t feature,
    const arma::mat &yProbs, const arma::Row<float> &weights,
    size_t minLeafSize, const std::vector<size_t> &classesPerOutput) {
  return makeFallback(criterion, X, feature, yProbs, weights, minLeafSize,
                      classesPerOutput);
}

std::shared_ptr<InnerDiscretizer<std::vector<double>>>
makeNumericFallbackDiscretizer(
    LearningCriterion criterion, const arma::fmat &X, size_t feature,
    const arma::Mat<float> &y, const arma::Row<float> &weights, size_t minLeafSize) {
  return makeFallback(criterion, X, feature, y, weights, minLeafSize, {});
}
