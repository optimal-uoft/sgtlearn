/**
 * @file Estimators/ShapeFunctions/ShapeFunctionSplitSearch.cpp
 */

#include <memory>
#include <utility>
#include <functional>
#include <cstddef>
#include "Estimators/ShapeFunctions/ShapeFunctionSplitSearch.h"

#include "BranchAssignmentObjectives/BranchAssignment.h"
#include "BranchAssignmentObjectives/BranchAssignmentFactory.h"
#include "BranchAssignmentObjectives/LeafAggregationBranchAssignment.h"
#include "BranchAssignmentObjectives/MaeBranchConfig.h"
#include "algorithms/BinPartitionAssignments.h"
#include "algorithms/CoordinateDescent.h"
#include "Discretizers/univariate/UnivariateDiscretizer.h"

#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <numeric>

namespace {

std::vector<std::vector<double>>
flattenNestedBinStats(const std::vector<std::vector<std::vector<double>>> &stats,
                      size_t &kmeansDimOut) {
  std::vector<std::vector<double>> flat(stats.size());
  kmeansDimOut = 0;
  for (size_t b = 0; b < stats.size(); ++b) {
    for (const auto &hist : stats[b])
      flat[b].insert(flat[b].end(), hist.begin(), hist.end());
    kmeansDimOut = std::max(kmeansDimOut, flat[b].size());
  }
  for (auto &row : flat) {
    if (row.size() < kmeansDimOut)
      row.resize(kmeansDimOut, 0.0);
  }
  return flat;
}

} // namespace

ShapeBranchAssignmentSearch searchShapeBranchAssignmentFromDiscretizer(
    InnerDiscretizer<std::vector<double>> &disc, LearningCriterion criterion,
    double parentImp, size_t treeNumPartitions,
    const TreeBuildingParams &outerParams,
    const CoordinateDescentParams &cdParams,
    std::mt19937_64 &rng,
    const std::vector<size_t> &classesPerOutput, size_t nOutputs,
    const arma::Mat<float> *ysub, const arma::Row<float> *wsub,
    size_t xSubCols, bool hasNanRoutingBin, double rootTotalWeight) {
  auto &stats = disc.leafStats();
  auto &weights = disc.leafNodeWeights();
  const auto &sizes = disc.leafNumSamples();
  const size_t numBins = stats.size();
  const double totalWeight = std::accumulate(weights.begin(), weights.end(), 0.0);
  const double weightDenom = rootTotalWeight > 0.0 ? rootTotalWeight : totalWeight;
  const double weightScale = weightDenom > 0.0 ? totalWeight / weightDenom : 0.0;
  constexpr double eps = std::numeric_limits<double>::epsilon();
  std::vector<std::vector<std::vector<float>>> maeLeafYsStorage;
  std::vector<std::vector<float>> maeLeafWsStorage;
  std::vector<std::vector<std::vector<float>>> *maeLeafYs = nullptr;
  std::vector<std::vector<float>> *maeLeafWs = nullptr;
  if (criterion == LearningCriterion::AbsoluteError) {
    if (!ysub || !wsub)
      throw std::invalid_argument(
          "searchShapeBranchAssignmentFromDiscretizer(AbsoluteError): ysub "
          "and wsub required");
    const size_t maeOutputs = std::max<size_t>(ysub->n_rows, 1);
    const auto &perBinCols = disc.inSampleDiscretizations();
    maeLeafYsStorage.assign(
        numBins,
        std::vector<std::vector<float>>(maeOutputs, std::vector<float>{}));
    maeLeafWsStorage.resize(numBins);
    for (size_t b = 0; b < numBins; ++b) {
      for (size_t colIdx : perBinCols[b]) {
        if (colIdx >= xSubCols)
          throw std::runtime_error(
              "searchShapeBranchAssignmentFromDiscretizer: discretizer sample "
              "index >= Xsub columns");
        for (size_t o = 0; o < maeOutputs; ++o)
          maeLeafYsStorage[b][o].push_back(
              (*ysub)(o, static_cast<arma::uword>(colIdx)));
        maeLeafWsStorage[b].push_back((*wsub)(colIdx));
      }
    }
    maeLeafYs = &maeLeafYsStorage;
    maeLeafWs = &maeLeafWsStorage;
  }

  ShapeBranchAssignmentSearch search;
  search.byArity.resize(std::min(numBins, treeNumPartitions) + 1);
  const auto makeObjective = [&](std::vector<size_t> &labels, size_t k) {
    if (criterion == LearningCriterion::AbsoluteError)
      return makeBranchAssignment(criterion, labels, k, weights, sizes,
                                  maeLeafYs, maeLeafWs);
    return makeBranchAssignment(criterion, labels, k, stats, weights, sizes,
                                classesPerOutput, nOutputs);
  };
  const auto occupiedCount = [&](const BranchAssignment &objective) {
    size_t occupied = 0;
    for (size_t count : objective.partitionSampleCounts()) {
      if (count == 0)
        continue;
      if (count < outerParams.minLeafSize)
        return size_t{0};
      ++occupied;
    }
    return occupied;
  };
  const auto consider = [&](BranchAssignment &objective) {
    const size_t occupied = occupiedCount(objective);
    if (occupied < 2)
      return;
    auto &result = search.byArity[occupied];
    const double impurity = objective.objective() / nOutputs;
    const double gain = weightScale * (parentImp - impurity);
    if (!std::isfinite(gain) || gain <= eps)
      return;
    if (result.found && impurity >= result.childImpurity)
      return;
    result.found = true;
    result.chosenK = occupied;
    result.assignments = objective.assignments;
    result.partitionSampleCounts = objective.partitionSampleCounts();
    result.impurityDecrease = gain;
    result.childImpurity = impurity;
  };

  // Check full-data completions without perturbing the live finite-bin search.
  const auto observe = [&](BranchAssignment &objective) {
    if (!hasNanRoutingBin || objective.assignments.back() < objective.numPartitions) {
      consider(objective);
      return;
    }
    // When the trailing NaN bin is empty (common no-NaN case), placing it in
    // any partition leaves all counts, weights, and impurities unchanged.
    if (sizes.back() == 0 && weights.back() == 0.0) {
      consider(objective);
      return;
    }
    auto labels = objective.assignments;
    labels.back() = 0;
    auto complete = makeObjective(labels, objective.numPartitions);
    for (size_t p = 0; p < objective.numPartitions; ++p) {
      complete->removeLeaf(numBins - 1);
      complete->addLeaf(numBins - 1, p);
      consider(*complete);
    }
  };

  std::vector<size_t> root;
  bool rootFeasible = false;
  double rootImpurity = std::numeric_limits<double>::infinity();
  for (size_t missingBranch = 0; missingBranch < 2; ++missingBranch) {
    auto labels = disc.rootBinAssignments(missingBranch);
    if (labels.empty())
      continue;
    auto objective = makeObjective(labels, 2);
    const double impurity = objective->objective();
    if (impurity < rootImpurity) {
      rootImpurity = impurity;
      root = labels;
    }
    rootFeasible |= occupiedCount(*objective) >= 2;
    consider(*objective);
  }

  // Only numeric bins have an ordering suitable for a secondary threshold scan.
  if (!rootFeasible && !numericInnerThresholds(disc).empty()) {
    const size_t finiteBins = numBins - 1;
    for (size_t cut = 1; cut < finiteBins; ++cut) {
      std::vector<size_t> labels(numBins, 1);
      std::fill(labels.begin(), labels.begin() + cut, 0);
      for (size_t missingBranch = 0; missingBranch < 2; ++missingBranch) {
        labels.back() = missingBranch;
        auto objective = makeObjective(labels, 2);
        consider(*objective);
      }
    }
  }

  size_t dim = 0;
  std::vector<std::vector<double>> flat;
  arma::mat means;
  arma::vec binWeights;
  if (criterion == LearningCriterion::SquaredError) {
    means.zeros(numBins, nOutputs);
    binWeights = arma::vec(weights);
    // Within-bin SSE is constant: clustering weighted means minimizes merged SSE.
    for (size_t b = 0; b < numBins; ++b)
      if (weights[b] > 0.0)
        for (size_t o = 0; o < nOutputs; ++o)
          means(b, o) = stats[b][o][0] / weights[b];
  } else if (criterion != LearningCriterion::AbsoluteError) {
    flat = flattenNestedBinStats(stats, dim);
  }
  for (size_t k = 2; k <= std::min(numBins, treeNumPartitions); ++k) {
    std::vector<size_t> labels;
    if (criterion == LearningCriterion::SquaredError)
      algorithms::initAssignmentsWeightedKMeans(means, binWeights, k, rng, labels);
    else if (criterion == LearningCriterion::AbsoluteError)
      algorithms::roundRobinBinAssignments(numBins, k, labels);
    else
      algorithms::seedBinAssignmentsKMeans(k, numBins, dim, flat, sizes,
                                           weights, rng, labels);
    auto objective = makeObjective(labels, k);
    observe(*objective); // Retain feasible secondary seeds independently of the root.
    if (!root.empty() && (criterion == LearningCriterion::AbsoluteError ||
                          rootImpurity <= objective->objective())) {
      labels = root;
      objective = makeObjective(labels, k);
    }
    if (criterion != LearningCriterion::AbsoluteError ||
        mae_branch_config::coordinateDescentEnabled())
      coordinateDescent(k, *objective, rng, cdParams.maxIters, cdParams.patience,
                         hasNanRoutingBin, observe);
  }

  for (auto &result : search.byArity) {
    if (!result.found)
      continue;
    result.rootFeasible = rootFeasible;
    // An unseen missing value follows the largest branch, as in finite-bin CD.
    if (hasNanRoutingBin && sizes.back() == 0)
      result.assignments.back() =
          missing_values::partition_with_max_count_min_index_tie(result.partitionSampleCounts);
    // Compact all result metadata together. Empty routing bins still need a label.
    std::vector<size_t> compact(result.partitionSampleCounts.size(), 0);
    size_t next = 0;
    for (size_t p = 0; p < compact.size(); ++p)
      if (result.partitionSampleCounts[p] > 0)
        compact[p] = next++;
    for (auto &label : result.assignments)
      label = compact[label];
    auto objective = makeObjective(result.assignments, result.chosenK);
    result.partitionSampleCounts = objective->partitionSampleCounts();
    if (const auto *aggregate =
            dynamic_cast<const LeafAggregationBranchAssignment *>(
                objective.get())) {
      if (criterion == LearningCriterion::SquaredError)
        result.partitionAggStats = aggregate->aggregatedPartitionStats();
      else
        result.partitionClassCounts = aggregate->aggregatedPartitionStats();
      result.partitionWeights = aggregate->aggregatedPartitionWeights();
    }
    result.childImpurity = objective->objective() / nOutputs;
    result.impurityDecrease = weightScale * (parentImp - result.childImpurity);
    result.regularizedGain = result.impurityDecrease - outerParams.minGainSplit -
        outerParams.branchingPenalty * static_cast<double>(result.chosenK - 2);
    result.found = std::isfinite(result.impurityDecrease) && result.impurityDecrease > eps;
  }
  search.rawBest.rootFeasible = rootFeasible;
  for (const auto &result : search.byArity) {
    if (!result.found)
      continue;
    if (!search.rawBest.found || result.childImpurity < search.rawBest.childImpurity)
      search.rawBest = result;
  }
  return search;
}

void markShapeFunctionNodeAsLeaf(ShapeFunctionNode &node) {
  node.isLeaf = true;
  node.informationGain = 0.0;
  node.regularizedGain = 0.0;
  node.splitFeatureIndex = 0;
  node.logicalFeatureIndices.clear();
  node.retainedPairCandidates.clear();
  node.innerDiscretizer.reset();
  node.sampleBins.clear();
  node.splitLeafStats.clear();
  node.splitClassCounts.clear();
  node.splitBinWeights.clear();
  node.binSampleCounts.clear();
}

void fillSampleBinsFromDiscretizer(
    size_t xSubCols, const std::vector<std::vector<size_t>> &perBinCols,
    std::vector<size_t> &sampleBins) {
  sampleBins.assign(xSubCols, 0);
  for (size_t b = 0; b < perBinCols.size(); ++b) {
    for (size_t colIdx : perBinCols[b]) {
      if (colIdx >= xSubCols)
        throw std::runtime_error(
            "fillSampleBinsFromDiscretizer: sample index >= Xsub columns");
      sampleBins[colIdx] = b;
    }
  }
}

arma::Row<float> subSampleWeights(const arma::Row<float> &weights,
                                  const arma::uvec &subIdx) {
  arma::Row<float> wsub(subIdx.n_elem);
  for (arma::uword j = 0; j < subIdx.n_elem; ++j)
    wsub(j) = weights(subIdx(j));
  return wsub;
}

void applySharedShapeBranchingFields(
    ShapeBestBranchingState &best, const ShapeBranchAssignmentSearchResult &search,
    size_t featureIndex, size_t xSubCols,
    const std::vector<std::vector<size_t>> &perBinCols) {
  best.regularizedGain = search.regularizedGain;
  best.branching.featureIndex = featureIndex;
  best.branching.binToPartition = search.assignments;
  best.branching.impurityDecrease = search.impurityDecrease;
  best.branching.numPartitionsUsed = search.chosenK;
  best.branching.partitionSampleCounts = search.partitionSampleCounts;
  fillSampleBinsFromDiscretizer(xSubCols, perBinCols, best.branching.sampleBins);
}

bool featureHasBetterShapeBranching(
    const ShapeBranchAssignmentSearchResult &search,
    ShapeBestBranchingState &best, size_t featureIndex, size_t xSubCols,
    const arma::uvec &routingColumnIndices,
    const std::shared_ptr<InnerDiscretizer<std::vector<double>>> &disc,
    const std::function<void(
        ShapeBestBranchingState &, const ShapeBranchAssignmentSearchResult &,
        const std::vector<std::vector<std::vector<double>>> &)> &
        applyTaskFields) {
  if (!search.found || search.assignments.empty())
    return false;
  if (!std::isfinite(search.regularizedGain) ||
      search.regularizedGain <= std::numeric_limits<double>::epsilon())
    return false;
  if (search.regularizedGain < best.regularizedGain ||
      (search.regularizedGain == best.regularizedGain &&
       search.chosenK >= best.branching.numPartitionsUsed))
    return false;

  applySharedShapeBranchingFields(best, search, featureIndex, xSubCols,
                                  disc->inSampleDiscretizations());
  best.branching.leafNumSamples = disc->leafNumSamples();
  best.binWeights.assign(disc->leafNodeWeights().begin(),
                         disc->leafNodeWeights().end());
  applyTaskFields(best, search, disc->leafStats());
  best.routingColumnIndices = routingColumnIndices;
  best.logicalFeatureIndices = {featureIndex};
  best.winningDiscretizer = disc;
  return true;
}

void retainShapeBranchingCandidates(
    const ShapeBranchAssignmentSearch &search,
    std::vector<ShapeBestBranchingState> &candidates,
    const std::vector<size_t> &logicalFeatures, size_t xSubCols,
    const arma::uvec &routingColumnIndices,
    const std::shared_ptr<InnerDiscretizer<std::vector<double>>> &disc,
    double pairwisePenalty,
    const std::function<void(
        ShapeBestBranchingState &, const ShapeBranchAssignmentSearchResult &,
        const std::vector<std::vector<std::vector<double>>> &)> &applyTaskFields) {
  for (const auto &entry : search.byArity) {
    if (!entry.found)
      continue;
    auto result = entry;
    result.regularizedGain -= pairwisePenalty;
    auto &best = candidates[result.chosenK];
    if (featureHasBetterShapeBranching(result, best, logicalFeatures.front(),
          xSubCols, routingColumnIndices, disc, applyTaskFields))
      best.logicalFeatureIndices = logicalFeatures;
  }
}

std::vector<std::vector<size_t>>
routeSamplesToPartitions(const ShapeFunctionNode &parent) {
  if (parent.sampleBins.size() != parent.sampleIndices.n_elem)
    throw std::runtime_error(
        "routeSamplesToPartitions: sampleBins length mismatch");

  const size_t numChildPartitions = parent.numPartitions;
  std::vector<std::vector<size_t>> buckets(numChildPartitions);
  for (arma::uword i = 0; i < parent.sampleIndices.n_elem; ++i) {
    const size_t si = static_cast<size_t>(parent.sampleIndices(i));
    const size_t bin = parent.sampleBins[static_cast<size_t>(i)];
    if (bin >= parent.binToPartition.size())
      throw std::runtime_error("routeSamplesToPartitions: bin id out of range");
    const size_t p = parent.binToPartition[bin];
    if (p >= numChildPartitions)
      throw std::runtime_error(
          "routeSamplesToPartitions: partition out of range");
    buckets[p].push_back(si);
  }
  return buckets;
}

std::vector<ShapeFunctionNode>
makeRoutedChildNodes(const ShapeFunctionNode &parent,
                     const std::vector<std::vector<size_t>> &buckets,
                     size_t treeNumPartitions) {
  std::vector<ShapeFunctionNode> children;
  children.reserve(buckets.size());
  for (const auto &bucket : buckets) {
    ShapeFunctionNode ch;
    ch.height = parent.height + 1;
    ch.sampleIndices = arma::conv_to<arma::uvec>::from(bucket);
    ch.numPartitions = treeNumPartitions;
    children.push_back(std::move(ch));
  }
  return children;
}

void appendUnivariateProxy(
    std::vector<UnivariateProxy> &proxies, size_t logicalIdx, size_t xSubCols,
    const InnerDiscretizer<std::vector<double>> &proxyDisc,
    const ShapeBranchAssignmentSearchResult &featureBest) {
  std::vector<size_t> partitions(xSubCols, 0);
  const auto &perBin = proxyDisc.inSampleDiscretizations();
  for (size_t bin = 0; bin < perBin.size(); ++bin)
    for (size_t sample : perBin[bin])
      partitions[sample] = featureBest.assignments[bin];
  proxies.push_back({logicalIdx, featureBest.chosenK, featureBest.childImpurity,
                     std::move(partitions)});
}

std::vector<PairProxy> selectTopPairProxies(
    std::vector<UnivariateProxy> &proxies, size_t pairwiseCandidates,
    const std::function<double(const UnivariateProxy &, const UnivariateProxy &)> &
        crossedImpurityFn) {
  std::sort(proxies.begin(), proxies.end(),
            [](const UnivariateProxy &a, const UnivariateProxy &b) {
              return a.logicalIndex < b.logicalIndex;
            });
  const auto proxyLess = [](const PairProxy &a, const PairProxy &b) {
    if (a.score != b.score)
      return a.score < b.score;
    if (a.first != b.first)
      return a.first < b.first;
    return a.second < b.second;
  };
  std::vector<PairProxy> retained;
  for (size_t i = 0; i + 1 < proxies.size(); ++i) {
    for (size_t j = i + 1; j < proxies.size(); ++j) {
      const double crossedImpurity = crossedImpurityFn(proxies[i], proxies[j]);
      retained.push_back(
          {crossedImpurity -
               std::min(proxies[i].childImpurity, proxies[j].childImpurity),
           proxies[i].logicalIndex, proxies[j].logicalIndex});
      std::sort(retained.begin(), retained.end(), proxyLess);
      if (retained.size() > pairwiseCandidates)
        retained.resize(pairwiseCandidates);
    }
  }
  return retained;
}

std::vector<RetainedPairCandidate> buildRetainedPairCandidates(
    const std::vector<PairProxy> &retained,
    const std::vector<FeatureInfo> &features) {
  std::vector<RetainedPairCandidate> out;
  out.reserve(retained.size());
  for (const PairProxy &pair : retained)
    out.push_back(
        {{pair.first, pair.second}, {features[pair.first], features[pair.second]}});
  return out;
}

std::vector<ShapeFunctionNode> materializeSplitCandidates(
    const ShapeFunctionNode &node,
    std::vector<ShapeBestBranchingState> &candidates,
    const std::vector<RetainedPairCandidate> &retainedPairCandidates,
    double outerEps, bool isClassification, bool keepRegressionLeafStats) {
  std::vector<ShapeFunctionNode> splits;
  for (auto &best : candidates) {
    if (!std::isfinite(best.regularizedGain) ||
        best.regularizedGain <= outerEps)
      continue;
    auto candidate = node;
    candidate.isLeaf = false;
    candidate.splitFeatureIndex = best.branching.featureIndex;
    candidate.logicalFeatureIndices = best.logicalFeatureIndices;
    candidate.retainedPairCandidates = retainedPairCandidates;
    candidate.routingFeatures.assign(best.routingColumnIndices.begin(),
                                     best.routingColumnIndices.end());
    candidate.innerDiscretizer = best.winningDiscretizer;
    candidate.binToPartition = std::move(best.branching.binToPartition);
    candidate.sampleBins = std::move(best.branching.sampleBins);
    if (isClassification) {
      candidate.splitClassCounts = std::move(best.nestedLeafStats);
      candidate.splitLeafStats.clear();
    } else if (keepRegressionLeafStats) {
      candidate.splitLeafStats = std::move(best.nestedLeafStats);
    } else {
      candidate.splitLeafStats.clear();
    }
    candidate.splitBinWeights = std::move(best.binWeights);
    candidate.binSampleCounts = std::move(best.branching.leafNumSamples);
    candidate.numPartitions = best.branching.numPartitionsUsed;
    candidate.informationGain = best.branching.impurityDecrease;
    candidate.regularizedGain = best.regularizedGain;

    splits.push_back(std::move(candidate));
  }
  return splits;
}
