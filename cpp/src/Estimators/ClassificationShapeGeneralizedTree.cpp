/**
 * @file Estimators/ClassificationShapeGeneralizedTree.cpp
 * @brief Training, child partitioning, and prediction for the classification
 *        shape-generalized tree. Per-node inner fit: discretize -> search
 *        partition counts k in [2, numPartitions] (construct_mapping) ->
 *        coordinate descent -> record best branch.
 */

#include <memory>
#include <utility>
#include <cstdint>
#include <cstddef>
#include "Estimators/ClassificationShapeGeneralizedTree.h"

#include "Criterion.h"
#include "Discretizers/ClassificationDiscretizer.h"
#include "Discretizers/adaptive/AdaptiveCartDiscretizer.h"
#include "Discretizers/categorical/CategoricalClassificationDiscretizer.h"
#include "Discretizers/pair/PairClassificationDiscretizer.h"
#include "Discretizers/factories/DiscretizerFactories.h"
#include "Discretizers/univariate/NumericFallbackDiscretizer.h"
#include "Estimators/ShapeFunctions/ShapeFunctionSplitSearch.h"

#include <algorithm>
#include <armadillo>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

ClassificationShapeGeneralizedTree::ClassificationShapeGeneralizedTree(
    LearningCriterion criterion, std::vector<size_t> numClasses,
    size_t numPartitions, TreeBuildingParams outerParams,
    TreeBuildingParams innerParams, CoordinateDescentParams cdParams,
    uint64_t random_state, FeatureBaggingPickFn featureBagging,
    size_t pairwiseCandidates, double pairwisePenalty,
    InnerDiscretizerKind innerDiscretizerKind)
    : ShapeGeneralizedTree(criterion, numPartitions, std::move(outerParams),
                           std::move(innerParams), cdParams, random_state,
                           std::move(featureBagging), pairwiseCandidates,
                           pairwisePenalty, innerDiscretizerKind),
      numClasses_(std::move(numClasses)) {
  if (criterion != LearningCriterion::Entropy &&
      criterion != LearningCriterion::Gini)
    throw std::invalid_argument(
        "ClassificationShapeGeneralizedTree: criterion must be Entropy or "
        "Gini");
  if (numClasses_.empty())
    throw std::invalid_argument(
        "ClassificationShapeGeneralizedTree: numClasses must be non-empty");
  for (size_t nc : numClasses_)
    if (nc < 2)
      throw std::invalid_argument(
          "ClassificationShapeGeneralizedTree: each output must have >= 2 "
          "classes");
}

void ClassificationShapeGeneralizedTree::resolveOutputLayout(size_t nOutputs) {
  nOutputs_ = nOutputs;
  if (numClasses_.size() == 1)
    classesPerOutput_.assign(nOutputs_, numClasses_[0]);
  else if (numClasses_.size() == nOutputs_)
    classesPerOutput_ = numClasses_;
  else
    throw std::invalid_argument(
        "ClassificationShapeGeneralizedTree::fit: numClasses length must be 1 "
        "or match y.n_rows");
}

std::vector<std::vector<double>>
ClassificationShapeGeneralizedTree::makeEmptyHistogram() const {
  std::vector<std::vector<double>> hist(nOutputs_);
  for (size_t o = 0; o < nOutputs_; ++o)
    hist[o].assign(classesPerOutput_[o], 0.0);
  return hist;
}

double ClassificationShapeGeneralizedTree::impurityForClassCounts(
    const std::vector<std::vector<double>> &classCounts) const {
  if (criterion_ == LearningCriterion::Gini)
    return Criterion::gini(classCounts) / nOutputs_;
  if (criterion_ == LearningCriterion::Entropy)
    return Criterion::entropy(classCounts) / nOutputs_;
  throw std::runtime_error("ClassificationShapeGeneralizedTree::"
                           "impurityForClassCounts: invalid criterion");
}

std::vector<std::vector<double>>
ClassificationShapeGeneralizedTree::fillLeafHistogram(
    ShapeFunctionNode &node, const arma::Mat<size_t> &y) const {
  auto counts = makeEmptyHistogram();
  for (arma::uword i = 0; i < node.sampleIndices.n_elem; ++i) {
    const size_t si = static_cast<size_t>(node.sampleIndices(i));
    const double w = static_cast<double>(fitSampleWeights_(si));
    for (size_t o = 0; o < nOutputs_; ++o) {
      const size_t lab =
          y(static_cast<arma::uword>(o), static_cast<arma::uword>(si));
      if (lab >= classesPerOutput_[o])
        throw std::invalid_argument(
            "ClassificationShapeGeneralizedTree::fit: class label out of "
            "range");
      counts[o][lab] += w;
    }
  }
  return counts;
}

std::vector<std::vector<double>>
ClassificationShapeGeneralizedTree::fillLeafHistogram(
    ShapeFunctionNode &node, const arma::mat &yProbs,
    const std::vector<size_t> &outputOffsets) const {
  auto counts = makeEmptyHistogram();
  for (arma::uword i = 0; i < node.sampleIndices.n_elem; ++i) {
    const size_t si = static_cast<size_t>(node.sampleIndices(i));
    const double w = static_cast<double>(fitSampleWeights_(si));
    const double *pCol = yProbs.colptr(static_cast<arma::uword>(si));
    for (size_t o = 0; o < nOutputs_; ++o) {
      const size_t K = classesPerOutput_[o];
      const double *pOut = pCol + outputOffsets[o];
      double *dst = counts[o].data();
      for (size_t c = 0; c < K; ++c)
        dst[c] += w * pOut[c];
    }
  }
  return counts;
}

void ClassificationShapeGeneralizedTree::fit(
    const arma::fmat &X, const arma::Mat<size_t> &y,
    const arma::Row<float> &sampleWeights,
    const std::vector<FeatureInfo> &features) {
  constexpr const char *kCaller = "ClassificationShapeGeneralizedTree::fit";
  ShapeFunctionNode root = prepareFitState(
      X, y.n_cols, y.n_rows, sampleWeights, features, kCaller);

  resolveOutputLayout(static_cast<size_t>(y.n_rows));

  for (arma::uword o = 0; o < y.n_rows; ++o)
    for (arma::uword j = 0; j < y.n_cols; ++j)
      if (y(o, j) >= classesPerOutput_[o])
        throw std::invalid_argument(
            "ClassificationShapeGeneralizedTree::fit: label >= numClasses");

  fitImpl(root, X, y, {});
}

void ClassificationShapeGeneralizedTree::fit(
    const arma::fmat &X, const arma::mat &yProbs,
    const arma::Row<float> &sampleWeights,
    const std::vector<FeatureInfo> &features) {
  constexpr const char *kCaller = "ClassificationShapeGeneralizedTree::fit";
  const size_t nOutputs = numClasses_.size();
  ShapeFunctionNode root = prepareFitState(
      X, yProbs.n_cols, nOutputs, sampleWeights, features, kCaller);

  resolveOutputLayout(nOutputs);

  std::vector<size_t> outputOffsets(nOutputs_, 0);
  size_t totalClasses = 0;
  for (size_t o = 0; o < nOutputs_; ++o) {
    outputOffsets[o] = totalClasses;
    totalClasses += classesPerOutput_[o];
  }
  if (yProbs.n_rows != totalClasses)
    throw std::invalid_argument(
        "ClassificationShapeGeneralizedTree::fit: yProbs.n_rows must equal "
        "sum(numClasses)");

  for (arma::uword j = 0; j < yProbs.n_cols; ++j) {
    const double *pCol = yProbs.colptr(j);
    for (size_t o = 0; o < nOutputs_; ++o) {
      const size_t K = classesPerOutput_[o];
      const double *pOut = pCol + outputOffsets[o];
      double rowSum = 0.0;
      for (size_t c = 0; c < K; ++c) {
        const double v = pOut[c];
        if (!std::isfinite(v) || v < 0.0)
          throw std::invalid_argument(
              "ClassificationShapeGeneralizedTree::fit: yProbs must be finite "
              "and non-negative");
        rowSum += v;
      }
      if (std::fabs(rowSum - 1.0) > 1e-4)
        throw std::invalid_argument(
            "ClassificationShapeGeneralizedTree::fit: each output row of "
            "yProbs must sum to 1");
    }
  }

  fitImpl(root, X, yProbs, outputOffsets);
}

template <typename TargetMat>
void ClassificationShapeGeneralizedTree::fitImpl(
    ShapeFunctionNode &root, const arma::fmat &X, const TargetMat &yTarget,
    const std::vector<size_t> &outputOffsets) {
  constexpr bool kIsSoft = std::is_same_v<TargetMat, arma::mat>;

  classCounts.clear();
  if constexpr (kIsSoft)
    classCounts.push_back(fillLeafHistogram(root, yTarget, outputOffsets));
  else
    classCounts.push_back(fillLeafHistogram(root, yTarget));
  root.score = impurityForClassCounts(classCounts[root.nodeIndex]);
  nodes_.push_back(root);
  childIndices_.emplace_back();

  const auto findBestSplit =
      [this, &X, &yTarget, &outputOffsets](
          ShapeFunctionNode &node, size_t minLeaf,
          size_t maxPartitions) -> std::vector<ShapeFunctionNode> {
        const size_t ns = node.sampleIndices.n_elem;
        node.score = impurityForClassCounts(classCounts[node.nodeIndex]);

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
        TargetMat ysubStorage;
        arma::Row<float> wsubStorage;
        if (!isRoot) {
          XsubStorage = X.cols(subIdx);
          ysubStorage = yTarget.cols(subIdx);
          wsubStorage = subSampleWeights(fitSampleWeights_, subIdx);
        }
        const arma::fmat &Xsub = isRoot ? X : XsubStorage;
        const TargetMat &ysub = isRoot ? yTarget : ysubStorage;
        const arma::Row<float> &wsub = isRoot ? fitSampleWeights_ : wsubStorage;
        const std::vector<size_t> featureSubset = sampleFeatureSubset();

        const size_t xSubCols = static_cast<size_t>(Xsub.n_cols);
        std::vector<ShapeBestBranchingState> candidates(maxPartitions + 1);

        std::vector<UnivariateProxy> univariateProxies;
        std::vector<RetainedPairCandidate> retainedPairCandidates;

        const auto applyTaskFields =
            [](ShapeBestBranchingState &state,
               const ShapeBranchAssignmentSearchResult &search,
               const std::vector<std::vector<std::vector<double>>> &leafStats) {
              (void)search;
              state.nestedLeafStats = leafStats;
            };

        std::unordered_map<
            size_t, std::shared_ptr<InnerDiscretizer<std::vector<double>>>>
            adaptiveDiscs;
        if (innerDiscretizerKind_ == InnerDiscretizerKind::Multivariate) {
          for (auto &entry : buildAdaptiveDiscretizers(
                   criterion_, Xsub, ysub, wsub, features_, featureSubset,
                   innerParams_, classesPerOutput_)) {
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
                  outerParams_.minLeafSize, classesPerOutput_);
              usedAdaptiveFallback = true;
            } else {
              continue;
            }
          } else {
            std::shared_ptr<ClassificationDiscretizer> uniDisc =
                makeClassificationDiscretizer(criterion_, feature);
            trainClassificationDiscretizer(
                *uniDisc, feature, Xsub, ysub, classesPerOutput_,
                innerParams_.minLeafSize, innerParams_.minGainSplit,
                innerParams_.maxDepth, innerParams_.maxLeafNodes, wsub);
            disc = std::move(uniDisc);
          }
          if (!disc || !disc->isTrained())
            continue; // An all-missing numeric feature has no finite inner tree.
          auto featureSearch =
              searchShapeBranchAssignmentFromDiscretizer(
                  *disc, criterion_, parentImp, maxPartitions, outerParams_,
                  cdParams_, rng_,
                  classesPerOutput_, nOutputs_,
                  nullptr, nullptr, 0, true, rootTotalWeight_);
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
                  feature.indices(0), ysub, wsub, outerParams_.minLeafSize,
                  classesPerOutput_);
            } else {
              auto stump = std::make_shared<CategoricalClassificationDiscretizer>(criterion_);
              const std::vector<size_t> categories(feature.indices.begin(), feature.indices.end());
              CategoricalClassificationSplitter splitter(
                  Xsub, wsub, ysub, classesPerOutput_, categories, criterion_);
              stump->trainFallback(Xsub, categories, splitter, outerParams_.minLeafSize);
              fallback = std::move(stump);
            }
            CoordinateDescentParams noRefinement = cdParams_;
            noRefinement.maxIters = 0;
            auto fallbackRng = rng_;
            auto fallbackSearch = searchShapeBranchAssignmentFromDiscretizer(
                *fallback, criterion_, parentImp, 2, outerParams_, noRefinement,
                feature.type == FeatureType::Continuous ? fallbackRng : rng_,
                classesPerOutput_, nOutputs_,
                nullptr, nullptr, 0, true, rootTotalWeight_);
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
          if (!featureBest.found) {
            continue;
          }

          if (pairwiseCandidates_ > 0)
            appendUnivariateProxy(univariateProxies, logicalIdx, xSubCols,
                                  *proxyDisc, featureBest);
        }

        if (pairwiseCandidates_ > 0 && univariateProxies.size() >= 2) {
          const double totalWeight = arma::accu(wsub);
          const auto retained = selectTopPairProxies(
              univariateProxies, pairwiseCandidates_,
              [&](const UnivariateProxy &a, const UnivariateProxy &b) {
                const size_t numCells = a.numPartitions * b.numPartitions;
                auto crossed = std::vector<std::vector<std::vector<double>>>(
                    numCells, makeEmptyHistogram());
                std::vector<double> crossedWeights(numCells, 0.0);
                for (size_t sample = 0; sample < xSubCols; ++sample) {
                  const size_t cell =
                      a.partitions[sample] * b.numPartitions +
                      b.partitions[sample];
                  const double w = static_cast<double>(wsub(sample));
                  crossedWeights[cell] += w;
                  if constexpr (kIsSoft) {
                    const double *pCol =
                        ysub.colptr(static_cast<arma::uword>(sample));
                    for (size_t o = 0; o < nOutputs_; ++o) {
                      const size_t K = classesPerOutput_[o];
                      const double *pOut = pCol + outputOffsets[o];
                      double *dst = crossed[cell][o].data();
                      for (size_t c = 0; c < K; ++c)
                        dst[c] += w * pOut[c];
                    }
                  } else {
                    for (size_t o = 0; o < nOutputs_; ++o)
                      crossed[cell][o][ysub(o, sample)] += w;
                  }
                }
                double crossedImpurity = 0.0;
                for (size_t cell = 0; cell < crossed.size(); ++cell)
                  if (totalWeight > 0.0)
                    crossedImpurity += crossedWeights[cell] / totalWeight *
                                       impurityForClassCounts(crossed[cell]);
                return crossedImpurity;
              });

          retainedPairCandidates =
              buildRetainedPairCandidates(retained, features_);

          for (const PairProxy &pair : retained) {
            const FeatureInfo &first = features_[pair.first];
            const FeatureInfo &second = features_[pair.second];
            arma::uvec rawFeatures = arma::join_cols(first.indices, second.indices);
            auto pairDisc = std::make_shared<PairClassificationDiscretizer>(
                criterion_, first, second);
            pairDisc->Train(
                Xsub, rawFeatures, ysub, classesPerOutput_,
                innerParams_.minLeafSize, innerParams_.minGainSplit,
                innerParams_.maxDepth, innerParams_.maxLeafNodes, wsub);
            if (pairDisc->numLeaves() < 2)
              continue;
            auto pairSearch =
                searchShapeBranchAssignmentFromDiscretizer(
                    *pairDisc, criterion_, parentImp, maxPartitions,
                    outerParams_, cdParams_, rng_,
                    classesPerOutput_, nOutputs_,
                    nullptr, nullptr, 0, /*hasNanRoutingBin=*/false,
                    rootTotalWeight_);
            retainShapeBranchingCandidates(pairSearch, candidates,
                {pair.first, pair.second}, xSubCols, rawFeatures, pairDisc,
                pairwisePenalty_, applyTaskFields);
          }
        }

        return materializeSplitCandidates(
            node, candidates, retainedPairCandidates, outerTreeBuilder_.eps,
            /*isClassification=*/true, /*keepRegressionLeafStats=*/false);
      };

  const auto makeChildren =
      [this](const ShapeFunctionNode &parent)
          -> std::vector<ShapeFunctionNode> {
        const auto buckets = routeSamplesToPartitions(parent);
        const auto &binStats = parent.splitClassCounts;
        if (binStats.size() != parent.binToPartition.size())
          throw std::runtime_error(
              "ClassificationShapeGeneralizedTree::fit: splitClassCounts / "
              "binToPartition size mismatch");

        auto children =
            makeRoutedChildNodes(parent, buckets, numPartitions_);
        for (size_t p = 0; p < children.size(); ++p) {
          auto childClassCounts = makeEmptyHistogram();
          for (size_t b = 0; b < binStats.size(); ++b) {
            if (parent.binToPartition[b] != p)
              continue;
            const auto &sb = binStats[b];
            for (size_t o = 0; o < nOutputs_ && o < sb.size(); ++o) {
              for (size_t c = 0; c < classesPerOutput_[o] && c < sb[o].size();
                   ++c)
                childClassCounts[o][c] += sb[o][c];
            }
          }
          children[p].score = impurityForClassCounts(childClassCounts);
          children[p].isLeaf = true;
          classCounts.push_back(std::move(childClassCounts));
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

void ClassificationShapeGeneralizedTree::refreshLeafCaches() {
  const size_t nNodes = nodes_.size();
  leafArgMax_.assign(nNodes * nOutputs_, 0);
  leafProba_.resize(nOutputs_);
  for (size_t o = 0; o < nOutputs_; ++o)
    leafProba_[o].assign(nNodes * classesPerOutput_[o], 0.0);

  for (size_t ni = 0; ni < nNodes && ni < classCounts.size(); ++ni) {
    const auto &h = classCounts[ni];
    for (size_t o = 0; o < nOutputs_ && o < h.size(); ++o) {
      const auto &counts = h[o];
      if (!counts.empty())
        leafArgMax_[ni * nOutputs_ + o] = Criterion::argMax(counts);
      const size_t K = classesPerOutput_[o];
      double *dst = leafProba_[o].data() + ni * K;
      const double uniform = K > 0 ? 1.0 / static_cast<double>(K) : 0.0;
      double sum = 0.0;
      for (size_t c = 0; c < K; ++c)
        sum += (c < counts.size()) ? counts[c] : 0.0;
      if (sum <= 0.0) {
        std::fill(dst, dst + K, uniform);
      } else {
        for (size_t c = 0; c < K; ++c) {
          const double cnt = (c < counts.size()) ? counts[c] : 0.0;
          dst[c] = cnt / sum;
        }
      }
    }
  }
}

void ClassificationShapeGeneralizedTree::predictInto(const arma::fmat &X,
                                                     size_t *out) const {
  constexpr const char *kCaller =
      "ClassificationShapeGeneralizedTree::predict";
  validateInputForPredict(X, kCaller);

  const size_t n_samples = X.n_cols;
  if (n_samples == 0)
    return;

  const size_t *argMaxPtr = leafArgMax_.data();
  if (nOutputs_ == 1) {
    for (size_t s = 0; s < n_samples; ++s) {
      const arma::uword col = static_cast<arma::uword>(s);
      const size_t leafIdx =
          routeSampleColToLeafIndex(X, X.colptr(col), col, kCaller);
      out[s] = argMaxPtr[leafIdx];
    }
  } else {
    const size_t nOut = nOutputs_;
    const size_t rowBytes = nOut * sizeof(size_t);
    for (size_t s = 0; s < n_samples; ++s) {
      const arma::uword col = static_cast<arma::uword>(s);
      const size_t leafIdx =
          routeSampleColToLeafIndex(X, X.colptr(col), col, kCaller);
      std::memcpy(out + s * nOut, argMaxPtr + leafIdx * nOut, rowBytes);
    }
  }
}

arma::Mat<size_t>
ClassificationShapeGeneralizedTree::predict(const arma::fmat &X) const {
  constexpr const char *kCaller =
      "ClassificationShapeGeneralizedTree::predict";
  validateInputForPredict(X, kCaller);

  arma::Mat<size_t> yhat(nOutputs_, X.n_cols);
  predictInto(X, yhat.memptr());
  return yhat;
}

void ClassificationShapeGeneralizedTree::predictProbaInto(
    const arma::fmat &X, const std::vector<double *> &outPtrs) const {
  constexpr const char *kCaller =
      "ClassificationShapeGeneralizedTree::predictProba";
  validateInputForPredict(X, kCaller);
  if (outPtrs.size() != nOutputs_)
    throw std::invalid_argument(
        "ClassificationShapeGeneralizedTree::predictProbaInto: output buffer "
        "count mismatch");

  const size_t n_samples = X.n_cols;
  if (n_samples == 0)
    return;

  if (nOutputs_ == 1) {
    const size_t K = classesPerOutput_[0];
    const size_t rowBytes = K * sizeof(double);
    const double *probaTable = leafProba_[0].data();
    double *dst = outPtrs[0];
    if (K == 2) {
      for (size_t s = 0; s < n_samples; ++s) {
        const arma::uword col = static_cast<arma::uword>(s);
        const size_t leafIdx =
            routeSampleColToLeafIndex(X, X.colptr(col), col, kCaller);
        const double *src = probaTable + leafIdx * 2;
        dst[s * 2] = src[0];
        dst[s * 2 + 1] = src[1];
      }
    } else {
      for (size_t s = 0; s < n_samples; ++s) {
        const arma::uword col = static_cast<arma::uword>(s);
        const size_t leafIdx =
            routeSampleColToLeafIndex(X, X.colptr(col), col, kCaller);
        std::memcpy(dst + s * K, probaTable + leafIdx * K, rowBytes);
      }
    }
  } else {
    const size_t nOut = nOutputs_;
    for (size_t s = 0; s < n_samples; ++s) {
      const arma::uword col = static_cast<arma::uword>(s);
      const size_t leafIdx =
          routeSampleColToLeafIndex(X, X.colptr(col), col, kCaller);
      for (size_t o = 0; o < nOut; ++o) {
        const size_t K = classesPerOutput_[o];
        std::memcpy(outPtrs[o] + s * K,
                    leafProba_[o].data() + leafIdx * K, K * sizeof(double));
      }
    }
  }
}

std::vector<arma::fmat>
ClassificationShapeGeneralizedTree::predictProba(const arma::fmat &X) const {
  constexpr const char *kCaller =
      "ClassificationShapeGeneralizedTree::predictProba";
  validateInputForPredict(X, kCaller);

  const size_t n_samples = X.n_cols;
  std::vector<arma::fmat> probas;
  probas.reserve(nOutputs_);
  for (size_t o = 0; o < nOutputs_; ++o)
    probas.emplace_back(classesPerOutput_[o], n_samples);
  for (size_t s = 0; s < n_samples; ++s) {
    const arma::uword col = static_cast<arma::uword>(s);
    const size_t leafIdx =
        routeSampleColToLeafIndex(X, X.colptr(col), col, kCaller);
    for (size_t o = 0; o < nOutputs_; ++o) {
      const size_t K = classesPerOutput_[o];
      const double *src = leafProba_[o].data() + leafIdx * K;
      float *dst = probas[o].colptr(col);
      for (size_t c = 0; c < K; ++c)
        dst[c] = static_cast<float>(src[c]);
    }
  }
  return probas;
}
