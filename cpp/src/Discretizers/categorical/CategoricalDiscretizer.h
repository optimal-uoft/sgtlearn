#pragma once

/**
 * @file CategoricalDiscretizer.h
 * @brief Train a one-hot categorical partition and expose bins, routing, and leaf aggregates.
 */

#include "Discretizers/InnerDiscretizerBase.h"

#include <armadillo>
#include <cstddef>
#include <vector>

template <typename StatsT, typename PredictT>
class CategoricalSplitter;

/** One-hot routing step in a categorical discretizer's decision chain. */
struct CategoricalRoutingStep {
  size_t splitFeature = 0;
  size_t activeLeafBin = 0;
};

/** Non-templated routing metadata interface for flat inference compilation. */
class CategoricalRoutingInfo {
public:
  virtual ~CategoricalRoutingInfo() = default;
  virtual const std::vector<size_t> &categoricalFeatureIndices() const = 0;
  virtual std::vector<CategoricalRoutingStep> categoricalRoutingChain() const = 0;
  virtual size_t categoricalDefaultLeafBin() const = 0;
  virtual size_t categoricalNanBinIndex() const = 0;
};

/**
 * @tparam StatsT per-leaf sufficient-statistic element type.
 * @tparam PredictT leaf prediction type routed to downstream code.
 */
template <typename StatsT, typename PredictT = StatsT>
class CategoricalDiscretizer : public virtual InnerDiscretizer<StatsT>,
                               public CategoricalRoutingInfo {
  enum class Step { Untrained, FitTree, LeavesProcessed };
  Step step = Step::Untrained;

public:
  /** Outer binary fallback; consider missing placement before leaf feasibility. */
  void trainFallback(const arma::fmat &X, const std::vector<size_t> &features,
                     CategoricalSplitter<StatsT, PredictT> &splitter,
                     size_t minLeafSize);

  void transform(const arma::fmat &X, arma::Row<size_t> &binLoc) const override;

  size_t routeToBin(const std::vector<float> &featureValues) const override;

  /** For each routing bin, column indices whose one-hot level routes there. */
  std::vector<std::vector<size_t>> categoriesPerBin() const;

  std::vector<size_t> rootBinAssignments(size_t missingBranch = 0) const override {
    if (routing_.empty() || routing_[0].isLeaf)
      return {};
    std::vector<size_t> assignments(this->leafStats_.size(), 0);
    assignments[routing_[0].activeLeafBin] = 1;
    assignments.back() = missingBranch;
    return assignments;
  }

  /** Index of the trailing NaN / catch-all routing bin. */
  size_t nanBinIndex() const {
    this->ensureTrained();
    return this->leafStats_.size() - 1;
  }

  const std::vector<size_t> &categoricalFeatureIndices() const override {
    return featureIndices_;
  }

  std::vector<CategoricalRoutingStep> categoricalRoutingChain() const override {
    this->ensureTrained();
    std::vector<CategoricalRoutingStep> steps;
    size_t nodeId = 0;
    while (nodeId < routing_.size() && !routing_[nodeId].isLeaf) {
      const RoutingNode &n = routing_[nodeId];
      steps.push_back({n.splitFeature, n.activeLeafBin});
      nodeId = n.inactiveChild;
    }
    return steps;
  }

  size_t categoricalDefaultLeafBin() const override {
    this->ensureTrained();
    size_t nodeId = 0;
    while (nodeId < routing_.size() && !routing_[nodeId].isLeaf)
      nodeId = routing_[nodeId].inactiveChild;
    return routing_[nodeId].leafBin;
  }

  size_t categoricalNanBinIndex() const override { return nanBinIndex(); }

protected:
  std::vector<size_t> featureIndices_;

  static arma::Row<float>
  normalizedSampleWeights(const arma::fmat &X,
                          const arma::Row<float> &sampleWeights) {
    if (sampleWeights.n_elem == 0) {
      arma::Row<float> w(X.n_cols);
      w.ones();
      return w;
    }
    if (sampleWeights.n_elem != X.n_cols)
      throw std::invalid_argument("sample_weights length must match X.n_cols");
    return sampleWeights;
  }

  static void validateFeatureIndices(const arma::fmat &X,
                                     const arma::uvec &featureIndices) {
    for (size_t f : featureIndices) {
      if (f >= X.n_rows)
        throw std::invalid_argument("feature index out of range for X");
    }
  }

  struct RoutingNode {
    bool isLeaf = true;
    size_t leafBin = 0;
    size_t splitFeature = 0;
    size_t inactiveChild = 0;
    size_t activeLeafBin = 0;
  };

  struct LeafRecord {
    std::vector<size_t> samples;
    size_t categoryFeature = SIZE_MAX;
  };

  std::vector<RoutingNode> routing_;
  std::vector<LeafRecord> leaves_;

  void buildTree(const arma::fmat &X,
                 CategoricalSplitter<StatsT, PredictT> &splitter,
                 size_t minLeafSize, double minGainSplit, size_t maxDepth,
                 size_t maxLeafNodes);

  void processLeaves(const arma::fmat &X,
                     CategoricalSplitter<StatsT, PredictT> &splitter);

  void appendNanRoutingBin(CategoricalSplitter<StatsT, PredictT> &splitter,
                           const std::vector<size_t> &samples);

  size_t routeOne(const arma::fmat &X, arma::uword col) const;

  static bool isActive(float v) { return v >= 0.5f; }

private:
  size_t appendLeaf(const std::vector<size_t> &samples, size_t categoryFeature);

  void finalizeNodeAsLeaf(const arma::fmat &X, size_t nodeId,
                          const std::vector<size_t> &samples,
                          const std::vector<size_t> &availableCategories);

  size_t dominantActiveCategory(const arma::fmat &X,
                                const std::vector<size_t> &samples,
                                const std::vector<size_t> &availableCategories) const;
};

#include "Discretizers/categorical/CategoricalDiscretizer.tpp"
