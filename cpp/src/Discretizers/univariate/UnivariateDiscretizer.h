#pragma once

/**
 * @file UnivariateDiscretizer.h
 * @brief Train a one-dimensional axis-aligned partition of the feature space and expose bins, thresholds, and leaf aggregates.
 */

#include <cstddef>
#include "Discretizers/InnerDiscretizerBase.h"
#include "Domain/UnivariateSplitCandidate.h"
#include "Splitters/univariate/Splitter.h"

#include <armadillo>
#include <map>
#include <tuple>
#include <vector>

/** Numeric univariate cut points; not part of the generic inner discretizer contract. */
class UnivariateThresholds {
public:
  virtual ~UnivariateThresholds() = default;
  virtual const std::vector<double> &thresholds() const = 0;
};

/**
 * @tparam StatsT leaf sufficient-statistic element type (weighted class counts, float sums, …).
 * @tparam PredictT leaf prediction type routed to downstream code.
 */
template <typename StatsT, typename PredictT = StatsT>
class UnivariateDiscretizer : public virtual InnerDiscretizer<StatsT>,
                              public UnivariateThresholds {
  enum class Step { Untrained, FitTree, LeavesProcessed };
  Step step = Step::Untrained;

public:
  size_t feature;

protected:
  std::vector<double> thresholds_;
  std::map<std::tuple<size_t, size_t>, UnivariateSplitCandidate> leaves;
  size_t rootLeftEnd_ = SIZE_MAX;

  /**
   * NaN bucket: conceptually the trailing bin (index ``numLeaves``) past the
   * ``+inf`` threshold, used to route non-finite feature values. The inner
   * tree / splitter is fit on finite values only; these aggregate the
   * non-finite training samples so callers can decide the NaN branch after
   * coordinate descent has run on the numeric bins.
   */
  std::vector<StatsT> nanStats_;
  size_t nanNumSamples_ = 0;
  double nanNodeWeight_ = 0.0;
  /** Training column indices (into the columns passed to ``Train``) of NaN rows. */
  std::vector<size_t> nanInSampleIndices_;

  static arma::frowvec sortedSampleWeights(const arma::uvec &sortedOrder,
                                           const arma::Row<float> &sampleWeights) {
    arma::frowvec w(sortedOrder.n_elem);
    if (sampleWeights.n_elem == 0) {
      w.ones();
      return w;
    }
    for (arma::uword i = 0; i < sortedOrder.n_elem; ++i) {
      const arma::uword idx = sortedOrder(i);
      if (idx >= sampleWeights.n_elem)
        throw std::invalid_argument(
            "sample_weights index out of range for training sample order");
      w(i) = sampleWeights(idx);
    }
    return w;
  }

  void processLeaves(arma::uvec sortedOrder,
                     Splitter<StatsT, PredictT> &splitter);

  void buildTree(Splitter<StatsT, PredictT> &splitter, size_t minLeafSize,
                 double minGainSplit, size_t maxDepth, size_t maxLeafNodes);

  void appendNanRoutingBin();

public:
  UnivariateDiscretizer() = default;

  /** Finite inner-tree leaf count (excludes the trailing NaN routing bin). */
  size_t numLeaves() const override { return this->numLeaves_; }

  /** Index of the NaN routing bin (always the trailing leaf-stats entry). */
  size_t nanBinIndex() const {
    this->ensureTrained();
    return this->leafStats_.size() - 1;
  }

  void transform(const arma::fmat &X, arma::Row<size_t> &binLoc) const override;

  /**
   * Route one sample's feature value(s) to an inner bin (univariate: uses
   * ``featureValues[0]`` against ``thresholds``; non-finite values map to the
   * trailing NaN bin).
   */
  size_t routeToBin(const std::vector<float> &featureValues) const override;

  const std::vector<double> &thresholds() const override { return thresholds_; }

  std::vector<size_t> rootBinAssignments(size_t missingBranch = 0) const override {
    if (rootLeftEnd_ == SIZE_MAX)
      return {};
    std::vector<size_t> assignments;
    for (const auto &[range, leaf] : leaves)
      assignments.push_back(leaf.end <= rootLeftEnd_ ? 0 : 1);
    assignments.push_back(missingBranch);
    return assignments;
  }

  ~UnivariateDiscretizer() override = default;
};

/** Empty when ``disc`` is not a numeric univariate discretizer. */
inline const std::vector<double> &
numericInnerThresholds(const InnerDiscretizerBase &disc) {
  static const std::vector<double> kEmpty;
  const auto *uni = dynamic_cast<const UnivariateThresholds *>(&disc);
  return uni ? uni->thresholds() : kEmpty;
}

#include "Discretizers/univariate/UnivariateDiscretizer.tpp"
