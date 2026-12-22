/**
 * @file Estimators/RegressionShapeGeneralizedTree.cpp
 * @brief Training, child partitioning, and prediction for the regression
 *        shape-generalized tree. Per-node inner fit: discretize -> search
 *        partition counts k in [2, numPartitions] -> k-means / root-split seed
 *        plus coordinate descent (MSE), or root / round-robin seeds without
 *        coordinate descent unless SGTLEARN_MAE_CD=1 (MAE) -> record best
 *        branch per arity.
 */

#include <memory>
#include <utility>
#include <cstdint>
#include <cstddef>
#include "Estimators/RegressionShapeGeneralizedTree.h"

#include "Criterion.h"
#include "Discretizers/pair/PairRegressionDiscretizer.h"
#include "Discretizers/adaptive/AdaptiveCartDiscretizer.h"
#include "Discretizers/factories/DiscretizerFactories.h"
#include "Discretizers/univariate/NumericFallbackDiscretizer.h"
#include "Discretizers/RegressionDiscretizer.h"
#include "Discretizers/categorical/CategoricalRegressionDiscretizer.h"
#include "Estimators/ShapeFunctions/ShapeFunctionSplitSearch.h"
#include <algorithm>
#include <armadillo>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

double weightedMeanFromAggregates(double sumWY, double sumW) {
  return sumW > 0.0 ? sumWY / sumW : 0.0;
}

struct PartitionMoments {
  // Per-output aggregates; sumWY[o], sumWY2[o]. sumW is shared across outputs.
  std::vector<double> sumWY;
  std::vector<double> sumWY2;
  double sumW = 0.0;
};

PartitionMoments aggregatePartitionFromBins(
    const std::vector<std::vector<std::vector<double>>> &binStats,
    const std::vector<double> &binWeights,
    const std::vector<size_t> &binToPartition, size_t partition,
    size_t nOutputs) {
  PartitionMoments out;
  out.sumWY.assign(nOutputs, 0.0);
  out.sumWY2.assign(nOutputs, 0.0);
  for (size_t b = 0; b < binStats.size(); ++b) {
    if (binToPartition[b] != partition)
      continue;
    for (size_t o = 0; o < nOutputs; ++o) {
      if (o < binStats[b].size() && binStats[b][o].size() >= 2) {
        out.sumWY[o] += binStats[b][o][0];
        out.sumWY2[o] += binStats[b][o][1];
      }
    }
    if (b < binWeights.size())
      out.sumW += binWeights[b];
  }
  return out;
}

double crossedRegressionImpurity(
    const std::vector<size_t> &firstPartitions, size_t firstK,
    const std::vector<size_t> &secondPartitions, size_t secondK,
    const arma::Mat<float> &y, const arma::Row<float> &weights,
    LearningCriterion criterion, size_t nOutputs) {
  const size_t numCells = firstK * secondK;
  std::vector<double> cellWeights(numCells, 0.0);
  double totalWeight = 0.0;
  for (size_t sample = 0; sample < firstPartitions.size(); ++sample) {
    const size_t cell = firstPartitions[sample] * secondK + secondPartitions[sample];
    const double w = weights(sample);
    cellWeights[cell] += w;
    totalWeight += w;
  }
  if (totalWeight <= 0.0)
    return 0.0;

  if (criterion == LearningCriterion::SquaredError) {
    std::vector<std::vector<std::vector<double>>> stats(
        numCells, std::vector<std::vector<double>>(nOutputs,
                                                    std::vector<double>(2, 0.0)));
    for (size_t sample = 0; sample < firstPartitions.size(); ++sample) {
      const size_t cell = firstPartitions[sample] * secondK + secondPartitions[sample];
      const double w = weights(sample);
      for (size_t o = 0; o < nOutputs; ++o) {
        const double value = y(o, sample);
        stats[cell][o][0] += w * value;
        stats[cell][o][1] += w * value * value;
      }
    }
    double result = 0.0;
    for (size_t cell = 0; cell < numCells; ++cell)
      result += cellWeights[cell] / totalWeight *
                Criterion::squaredError(stats[cell], cellWeights[cell]);
    return result / nOutputs;
  }

  std::vector<std::vector<std::vector<float>>> cellYs(
      numCells, std::vector<std::vector<float>>(nOutputs));
  std::vector<std::vector<float>> cellWs(numCells);
  for (size_t sample = 0; sample < firstPartitions.size(); ++sample) {
    const size_t cell = firstPartitions[sample] * secondK + secondPartitions[sample];
    cellWs[cell].push_back(weights(sample));
    for (size_t o = 0; o < nOutputs; ++o)
      cellYs[cell][o].push_back(y(o, sample));
  }
  double result = 0.0;
  for (size_t cell = 0; cell < numCells; ++cell) {
    double cellImpurity = 0.0;
    for (size_t o = 0; o < nOutputs; ++o)
      cellImpurity += Criterion::absoluteError(cellYs[cell][o], cellWs[cell]).mae;
    result += cellWeights[cell] / totalWeight * cellImpurity;
  }
  return result / nOutputs;
}

} // namespace

RegressionShapeGeneralizedTree::RegressionShapeGeneralizedTree(
    LearningCriterion criterion, size_t numPartitions,
    TreeBuildingParams outerParams, TreeBuildingParams innerParams,
    CoordinateDescentParams cdParams, uint64_t random_state,
    FeatureBaggingPickFn featureBagging, size_t pairwiseCandidates,
    double pairwisePenalty, InnerDiscretizerKind innerDiscretizerKind)
    : ShapeGeneralizedTree(criterion, numPartitions, std::move(outerParams),
                           std::move(innerParams), cdParams, random_state,
                           std::move(featureBagging), pairwiseCandidates,
                           pairwisePenalty, innerDiscretizerKind) {
  if (criterion != LearningCriterion::SquaredError &&
      criterion != LearningCriterion::AbsoluteError)
    throw std::invalid_argument(
        "RegressionShapeGeneralizedTree: criterion must be SquaredError or "
        "AbsoluteError");
}



double RegressionShapeGeneralizedTree::impurityAtNode(
    const arma::Mat<float> &y, const ShapeFunctionNode &node) const {
  if (criterion_ == LearningCriterion::SquaredError) {
    const auto st = aggregateYSquaredStats(node, y);
    double totalWeight = 0.0;
    for (arma::uword i = 0; i < node.sampleIndices.n_elem; ++i) {
      const size_t si = static_cast<size_t>(node.sampleIndices(i));
      totalWeight += static_cast<double>(fitSampleWeights_(si));
    }
    return Criterion::squaredError(st, totalWeight) / nOutputs_;
  }
  if (criterion_ != LearningCriterion::AbsoluteError)
    throw std::invalid_argument(
        "RegressionShapeGeneralizedTree::impurityAtNode: invalid criterion");

  // Outer MAE averages per-output errors about each weighted median.
  double total = 0.0;
  for (size_t o = 0; o < nOutputs_; ++o) {
    std::vector<float> ys;
    std::vector<float> ws;
    ys.reserve(node.sampleIndices.n_elem);
    ws.reserve(node.sampleIndices.n_elem);
    for (arma::uword i = 0; i < node.sampleIndices.n_elem; ++i) {
      const size_t si = static_cast<size_t>(node.sampleIndices(i));
      ys.push_back(y(static_cast<arma::uword>(o), static_cast<arma::uword>(si)));
      ws.push_back(static_cast<float>(fitSampleWeights_(si)));
    }
    total += Criterion::absoluteError(ys, ws).mae;
  }
  return total / nOutputs_;
}

std::vector<std::vector<double>> RegressionShapeGeneralizedTree::aggregateYSquaredStats(
    const ShapeFunctionNode &node, const arma::Mat<float> &y) const {
  std::vector<std::vector<double>> st(nOutputs_, std::vector<double>(2, 0.0));
  for (arma::uword i = 0; i < node.sampleIndices.n_elem; ++i) {
    const size_t si = static_cast<size_t>(node.sampleIndices(i));
    const double w = static_cast<double>(fitSampleWeights_(si));
    for (size_t o = 0; o < nOutputs_; ++o) {
      const double v =
          static_cast<double>(y(static_cast<arma::uword>(o), static_cast<arma::uword>(si)));
      st[o][0] += w * v;
      st[o][1] += w * v * v;
    }
  }
  return st;
}


void RegressionShapeGeneralizedTree::fit(
    const arma::fmat &X, const arma::Mat<float> &y,
    const arma::Row<float> &sampleWeights,
    const std::vector<FeatureInfo> &features) {
  constexpr const char *kCaller = "RegressionShapeGeneralizedTree::fit";
  ShapeFunctionNode root = prepareFitState(
      X, y.n_cols, y.n_rows, sampleWeights, features, kCaller);

  nOutputs_ = static_cast<size_t>(y.n_rows);
  const size_t n = X.n_cols;

  leafRegressionStats.clear();
  leafNumSamples.clear();
  leafPredictions_.clear();

  if (criterion_ == LearningCriterion::SquaredError) {
    const std::vector<std::vector<double>> st = aggregateYSquaredStats(root, y);
    const double rootWeight = rootTotalWeight_;
    std::vector<float> statsF(2 * nOutputs_, 0.0f);
    std::vector<double> preds(nOutputs_, 0.0);
    for (size_t o = 0; o < nOutputs_; ++o) {
      statsF[2 * o] = static_cast<float>(st[o][0]);
      statsF[2 * o + 1] = static_cast<float>(st[o][1]);
      preds[o] = weightedMeanFromAggregates(st[o][0], rootWeight);
    }
    leafRegressionStats.push_back(std::move(statsF));
    leafNumSamples.push_back(n);
    leafPredictions_.push_back(std::move(preds));
    root.score = Criterion::squaredError(st, rootWeight) / nOutputs_;
  } else {
    leafRegressionStats.push_back({});
    leafNumSamples.push_back(n);
    double scoreSum = 0.0;
    std::vector<double> preds(nOutputs_, 0.0);
    for (size_t o = 0; o < nOutputs_; ++o) {
      std::vector<float> ys;
      std::vector<float> ws;
      ys.reserve(n);
      ws.reserve(n);
      for (arma::uword i = 0; i < root.sampleIndices.n_elem; ++i) {
        const size_t si = static_cast<size_t>(root.sampleIndices(i));
        ys.push_back(y(static_cast<arma::uword>(o), static_cast<arma::uword>(si)));
        ws.push_back(static_cast<float>(fitSampleWeights_(si)));
      }
      const auto ae = Criterion::absoluteError(ys, ws);
      scoreSum += ae.mae;
      preds[o] = ae.median;
    }
    leafPredictions_.push_back(std::move(preds));
    root.score = scoreSum / nOutputs_;
  }
  nodes_.push_back(root);
  childIndices_.emplace_back();

  const auto findBestSplit =
      [this, &X, &y](ShapeFunctionNode &node,
                     size_t minLeaf, size_t maxPartitions) -> std::vector<ShapeFunctionNode> {
        const size_t ns = node.sampleIndices.n_elem;
        node.score = impurityAtNode(y, node);

        if (ns < 2 * minLeaf) {
          markShapeFunctionNodeAsLeaf(node);
          return {};
        }

        const double parentImp = node.score;
        if (parentImp <= 0.0) {
          markShapeFunctionNodeAsLeaf(node);
          return {};
        }

        const arma::uvec &subIdx = node.sampleIndices;
        const bool isRoot = (node.nodeIndex == 0 && subIdx.n_elem == X.n_cols);
        arma::fmat XsubStorage;
        arma::Mat<float> ysubStorage;
        arma::Row<float> wsubStorage;
        if (!isRoot) {
          XsubStorage = X.cols(subIdx);
          ysubStorage = y.cols(subIdx);
          wsubStorage = subSampleWeights(fitSampleWeights_, subIdx);
        }
        const arma::fmat &Xsub = isRoot ? X : XsubStorage;
        const arma::Mat<float> &ysub = isRoot ? y : ysubStorage;
        const arma::Row<float> &wsub = isRoot ? fitSampleWeights_ : wsubStorage;
        const std::vector<size_t> featureSubset = sampleFeatureSubset();

        const size_t xSubCols = static_cast<size_t>(Xsub.n_cols);
        std::vector<ShapeBestBranchingState> candidates(maxPartitions + 1);
        std::vector<UnivariateProxy> univariateProxies;
        std::vector<RetainedPairCandidate> retainedPairCandidates;

        const auto applyTaskFields =
            [this](ShapeBestBranchingState &state,
                   const ShapeBranchAssignmentSearchResult &search,
                   const std::vector<std::vector<std::vector<double>>> &leafStats) {
              (void)search;
              if (criterion_ == LearningCriterion::SquaredError)
                state.nestedLeafStats = leafStats;
              else
                state.nestedLeafStats.clear();
            };

        std::unordered_map<
            size_t, std::shared_ptr<InnerDiscretizer<std::vector<double>>>>
            adaptiveDiscs;
        if (innerDiscretizerKind_ == InnerDiscretizerKind::Multivariate) {
          for (auto &entry : buildAdaptiveDiscretizers(
                   criterion_, Xsub, ysub, wsub, features_, featureSubset,
                   innerParams_)) {
            adaptiveDiscs.emplace(entry.logicalFeature,
                                  std::move(entry.discretizer));
          }
        }
        const bool adaptiveHasAny = !adaptiveDiscs.empty();

        for (size_t fi = 0; fi < featureSubset.size(); ++fi) {
          const size_t logicalIdx = featureSubset[fi];
          const FeatureInfo &feature = features_[logicalIdx];

          bool usedAdaptiveFallback = false;
          std::shared_ptr<InnerDiscretizer<std::vector<double>>> disc;
          if (feature.type == FeatureType::Continuous &&
              innerDiscretizerKind_ == InnerDiscretizerKind::Multivariate) {
            auto it = adaptiveDiscs.find(logicalIdx);
            if (it != adaptiveDiscs.end()) {
              disc = it->second;
            } else if (!adaptiveHasAny) {
              disc = makeNumericFallbackDiscretizer(
                  criterion_, Xsub, feature.indices(0), ysub, wsub,
                  outerParams_.minLeafSize);
              usedAdaptiveFallback = true;
            } else {
              continue;
            }
          } else {
            std::shared_ptr<RegressionDiscretizer> uniDisc =
                makeRegressionDiscretizer(criterion_, feature);
            trainRegressionDiscretizer(
                *uniDisc, feature, Xsub, ysub, innerParams_.minLeafSize,
                innerParams_.minGainSplit, innerParams_.maxDepth,
                innerParams_.maxLeafNodes, wsub);
            disc = std::move(uniDisc);
          }
          if (!disc || !disc->isTrained())
            continue;

          auto featureSearch =
              searchShapeBranchAssignmentFromDiscretizer(
                  *disc, criterion_, parentImp, maxPartitions, outerParams_,
                  cdParams_, rng_,
                  /*classesPerOutput=*/{}, nOutputs_,
                  criterion_ == LearningCriterion::AbsoluteError ? &ysub
                                                                 : nullptr,
                  criterion_ == LearningCriterion::AbsoluteError ? &wsub
                                                                   : nullptr,
                  xSubCols, true, rootTotalWeight_);
          retainShapeBranchingCandidates(featureSearch, candidates, {logicalIdx},
              xSubCols, feature.indices, disc, 0.0, applyTaskFields);
          auto featureBest = featureSearch.rawBest;
          std::shared_ptr<InnerDiscretizer<std::vector<double>>> proxyDisc = disc;
          const bool numericMissing =
              feature.type == FeatureType::Continuous &&
              !disc->leafNumSamples().empty() &&
              disc->leafNumSamples().back() > 0;
          if (!usedAdaptiveFallback &&
              (!featureBest.rootFeasible ||
               (feature.type == FeatureType::Continuous &&
                (innerParams_.minLeafSize > outerParams_.minLeafSize ||
                 numericMissing)))) {
            // A finite inner optimum under an equal or looser minimum is also
            // outer-optimal when outer-feasible: it minimizes over a superset.
            // Otherwise retain an independent stump with faithful routing.
            std::shared_ptr<InnerDiscretizer<std::vector<double>>> fallback;
            if (feature.type == FeatureType::Continuous) {
              fallback = makeNumericFallbackDiscretizer(criterion_, Xsub,
                  feature.indices(0), ysub, wsub, outerParams_.minLeafSize);
            } else {
              auto stump = std::make_shared<CategoricalRegressionDiscretizer>(criterion_);
              const std::vector<size_t> categories(feature.indices.begin(), feature.indices.end());
              CategoricalRegressionSplitter splitter(Xsub, wsub, ysub, categories, criterion_);
              stump->trainFallback(Xsub, categories, splitter, outerParams_.minLeafSize);
              fallback = std::move(stump);
            }
            CoordinateDescentParams noRefinement = cdParams_;
            noRefinement.maxIters = 0;
            auto fallbackRng = rng_;
            auto fallbackSearch = searchShapeBranchAssignmentFromDiscretizer(
                *fallback, criterion_, parentImp, 2, outerParams_, noRefinement,
                feature.type == FeatureType::Continuous ? fallbackRng : rng_,
                {}, nOutputs_,
                criterion_ == LearningCriterion::AbsoluteError ? &ysub : nullptr,
                criterion_ == LearningCriterion::AbsoluteError ? &wsub : nullptr,
                xSubCols, true, rootTotalWeight_);
            retainShapeBranchingCandidates(fallbackSearch, candidates, {logicalIdx},
                xSubCols, feature.indices, fallback, 0.0, applyTaskFields);
            const auto &fallbackBest = fallbackSearch.rawBest;
            if (fallbackBest.found &&
                (!featureBest.found || fallbackBest.childImpurity < featureBest.childImpurity ||
                 (fallbackBest.childImpurity == featureBest.childImpurity &&
                  fallbackBest.chosenK < featureBest.chosenK))) {
              featureBest = fallbackBest;
              proxyDisc = fallback;
            }
          }
          if (!featureBest.found)
            continue;

          if (pairwiseCandidates_ > 0)
            appendUnivariateProxy(univariateProxies, logicalIdx, xSubCols,
                                  *proxyDisc, featureBest);
        }

        if (pairwiseCandidates_ > 0 && univariateProxies.size() >= 2) {
          const auto retained = selectTopPairProxies(
              univariateProxies, pairwiseCandidates_,
              [&](const UnivariateProxy &a, const UnivariateProxy &b) {
                return crossedRegressionImpurity(
                    a.partitions, a.numPartitions, b.partitions, b.numPartitions,
                    ysub, wsub, criterion_, nOutputs_);
              });

          retainedPairCandidates =
              buildRetainedPairCandidates(retained, features_);

          for (const PairProxy &pair : retained) {
            const FeatureInfo &first = features_[pair.first];
            const FeatureInfo &second = features_[pair.second];
            arma::uvec rawFeatures = arma::join_cols(first.indices, second.indices);
            auto pairDisc = std::make_shared<PairRegressionDiscretizer>(
                criterion_, first, second);
            pairDisc->Train(
                Xsub, rawFeatures, ysub, innerParams_.minLeafSize,
                innerParams_.minGainSplit, innerParams_.maxDepth,
                innerParams_.maxLeafNodes, wsub);
            if (pairDisc->numLeaves() < 2)
              continue;
            auto pairSearch =
                searchShapeBranchAssignmentFromDiscretizer(
                    *pairDisc, criterion_, parentImp, maxPartitions, outerParams_,
                    cdParams_, rng_,
                    /*classesPerOutput=*/{}, nOutputs_,
                    criterion_ == LearningCriterion::AbsoluteError ? &ysub : nullptr,
                    criterion_ == LearningCriterion::AbsoluteError ? &wsub : nullptr,
                    xSubCols, /*hasNanRoutingBin=*/false, rootTotalWeight_);
            retainShapeBranchingCandidates(pairSearch, candidates,
                {pair.first, pair.second}, xSubCols, rawFeatures, pairDisc,
                pairwisePenalty_, applyTaskFields);
          }
        }

        return materializeSplitCandidates(
            node, candidates, retainedPairCandidates, outerTreeBuilder_.eps,
            /*isClassification=*/false,
            /*keepRegressionLeafStats=*/criterion_ == LearningCriterion::SquaredError);
      };

  const auto makeChildren =
      [this, &y](const ShapeFunctionNode &parent)
          -> std::vector<ShapeFunctionNode> {
        const auto buckets = routeSamplesToPartitions(parent);
        auto children =
            makeRoutedChildNodes(parent, buckets, numPartitions_);

        if (criterion_ == LearningCriterion::SquaredError) {
          if (parent.splitLeafStats.size() != parent.splitBinWeights.size())
            throw std::runtime_error(
                "RegressionShapeGeneralizedTree::fit: splitBinWeights / "
                "splitLeafStats size mismatch");

          for (size_t p = 0; p < children.size(); ++p) {
            const PartitionMoments moments = aggregatePartitionFromBins(
                parent.splitLeafStats, parent.splitBinWeights,
                parent.binToPartition, p, nOutputs_);
            std::vector<std::vector<double>> aggMoments(nOutputs_);
            std::vector<float> aggF(2 * nOutputs_, 0.0f);
            std::vector<double> preds(nOutputs_, 0.0);
            for (size_t o = 0; o < nOutputs_; ++o) {
              aggMoments[o] = {moments.sumWY[o], moments.sumWY2[o]};
              aggF[2 * o] = static_cast<float>(moments.sumWY[o]);
              aggF[2 * o + 1] = static_cast<float>(moments.sumWY2[o]);
              preds[o] = weightedMeanFromAggregates(moments.sumWY[o],
                                                    moments.sumW);
            }
            children[p].score =
                Criterion::squaredError(aggMoments, moments.sumW) / nOutputs_;
            children[p].isLeaf = true;
            leafRegressionStats.push_back(std::move(aggF));
            leafNumSamples.push_back(children[p].sampleIndices.n_elem);
            leafPredictions_.push_back(std::move(preds));
          }
        } else {
          for (size_t p = 0; p < children.size(); ++p) {
            double scoreSum = 0.0;
            std::vector<double> preds(nOutputs_, 0.0);
            for (size_t o = 0; o < nOutputs_; ++o) {
              std::vector<float> ys;
              std::vector<float> ws;
              ys.reserve(children[p].sampleIndices.n_elem);
              ws.reserve(children[p].sampleIndices.n_elem);
              for (arma::uword j = 0; j < children[p].sampleIndices.n_elem;
                   ++j) {
                const size_t si =
                    static_cast<size_t>(children[p].sampleIndices(j));
                ys.push_back(
                    y(static_cast<arma::uword>(o), static_cast<arma::uword>(si)));
                ws.push_back(static_cast<float>(fitSampleWeights_(si)));
              }
              const auto ae = Criterion::absoluteError(ys, ws);
              scoreSum += ae.mae;
              preds[o] = ae.median;
            }
            children[p].score = scoreSum / nOutputs_;
            children[p].isLeaf = true;
            leafRegressionStats.push_back({});
            leafNumSamples.push_back(children[p].sampleIndices.n_elem);
            leafPredictions_.push_back(std::move(preds));
          }
        }

        return children;
      };

  outerTreeBuilder_.buildTree(
      nodes_[0], findBestSplit, makeChildren,
      [this](ShapeFunctionNode &parent,
             std::vector<ShapeFunctionNode> &children) {
        commitSplitAndPushChildren(parent, children);
      });

  finalizeFit();
  refreshLeafCaches();
}

void RegressionShapeGeneralizedTree::refreshLeafCaches() {
  const size_t nNodes = nodes_.size();
  flatLeafPredictions_.assign(nNodes * nOutputs_, 0.0);
  for (size_t ni = 0; ni < nNodes && ni < leafPredictions_.size(); ++ni) {
    const auto &pred = leafPredictions_[ni];
    for (size_t o = 0; o < nOutputs_ && o < pred.size(); ++o)
      flatLeafPredictions_[ni * nOutputs_ + o] = pred[o];
  }
}

void RegressionShapeGeneralizedTree::predictInto(const arma::fmat &X,
                                                 double *out) const {
  constexpr const char *kCaller = "RegressionShapeGeneralizedTree::predict";
  validateInputForPredict(X, kCaller);
  if (leafPredictions_.size() != nodes_.size())
    throw std::logic_error(
        "RegressionShapeGeneralizedTree::predict: leafPredictions/nodes size "
        "mismatch");

  const size_t n_samples = X.n_cols;
  if (n_samples == 0)
    return;

  const double *predPtr = flatLeafPredictions_.data();
  if (nOutputs_ == 1) {
    for (size_t s = 0; s < n_samples; ++s) {
      const arma::uword col = static_cast<arma::uword>(s);
      const size_t leafIdx =
          routeSampleColToLeafIndex(X, X.colptr(col), col, kCaller);
      out[s] = predPtr[leafIdx];
    }
  } else {
    const size_t nOut = nOutputs_;
    const size_t rowBytes = nOut * sizeof(double);
    for (size_t s = 0; s < n_samples; ++s) {
      const arma::uword col = static_cast<arma::uword>(s);
      const size_t leafIdx =
          routeSampleColToLeafIndex(X, X.colptr(col), col, kCaller);
      std::memcpy(out + s * nOut, predPtr + leafIdx * nOut, rowBytes);
    }
  }
}

arma::Mat<double>
RegressionShapeGeneralizedTree::predict(const arma::fmat &X) const {
  constexpr const char *kCaller = "RegressionShapeGeneralizedTree::predict";
  validateInputForPredict(X, kCaller);

  arma::Mat<double> yhat(nOutputs_, X.n_cols);
  predictInto(X, yhat.memptr());
  return yhat;
}
