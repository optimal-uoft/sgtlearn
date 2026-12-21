/**
 * @file test_adaptive_discretizer.cpp
 * @brief Catch2 tests for ThresholdUnivariateDiscretizer, AdaptiveCartDiscretizer,
 *        and ShapeGeneralizedTree with InnerDiscretizerKind::Multivariate.
 */

#include "Discretizers/adaptive/AdaptiveCartDiscretizer.h"
#include "Discretizers/univariate/ThresholdUnivariateDiscretizer.h"
#include "Estimators/ClassificationShapeGeneralizedTree.h"
#include "Estimators/RegressionShapeGeneralizedTree.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <armadillo>
#include <cmath>
#include <limits>
#include <vector>

using Catch::Matchers::WithinAbs;

namespace {

std::vector<FeatureInfo> continuousFeatures(size_t nFeatures) {
  std::vector<FeatureInfo> out;
  out.reserve(nFeatures);
  for (size_t i = 0; i < nFeatures; ++i) {
    FeatureInfo fi;
    fi.type = FeatureType::Continuous;
    fi.indices = arma::uvec{static_cast<arma::uword>(i)};
    out.push_back(std::move(fi));
  }
  return out;
}

arma::Row<float> unitWeights(size_t n) {
  arma::Row<float> w(n);
  w.ones();
  return w;
}

} // namespace

TEST_CASE("ThresholdUnivariateDiscretizer bins finite and NaN samples with weights") {
  const float kNaN = std::numeric_limits<float>::quiet_NaN();
  arma::fmat X(1, 6);
  X(0, 0) = 1.0f;
  X(0, 1) = 2.0f;
  X(0, 2) = 3.0f;
  X(0, 3) = 4.0f;
  X(0, 4) = kNaN;
  X(0, 5) = 5.0f;

  arma::Mat<size_t> y(1, 6);
  y = {0, 0, 1, 1, 1, 0};

  arma::Row<float> w = {1.0f, 2.0f, 1.0f, 3.0f, 0.5f, 1.0f};

  ThresholdUnivariateDiscretizer disc(0, {2.5, 4.5}, 2.5, X, y, w, {2});
  REQUIRE(disc.isTrained());
  REQUIRE(disc.numLeaves() == 3);
  REQUIRE(disc.nanBinIndex() == 3);
  REQUIRE(disc.thresholds().size() == 3);
  REQUIRE(std::isinf(disc.thresholds().back()));

  REQUIRE(disc.leafNumSamples() == std::vector<size_t>{2, 2, 1, 1});
  REQUIRE_THAT(disc.leafNodeWeights()[0], WithinAbs(3.0, 1e-6));
  REQUIRE_THAT(disc.leafNodeWeights()[1], WithinAbs(4.0, 1e-6));
  REQUIRE_THAT(disc.leafNodeWeights()[2], WithinAbs(1.0, 1e-6));
  REQUIRE_THAT(disc.leafNodeWeights()[3], WithinAbs(0.5, 1e-6));

  REQUIRE(disc.routeToBin({1.5f}) == 0);
  REQUIRE(disc.routeToBin({2.5f}) == 0);
  REQUIRE(disc.routeToBin({3.0f}) == 1);
  REQUIRE(disc.routeToBin({5.0f}) == 2);
  REQUIRE(disc.routeToBin({kNaN}) == 3);

  REQUIRE(disc.rootBinAssignments(0) == std::vector<size_t>{0, 1, 1, 0});
  REQUIRE(disc.rootBinAssignments(1) == std::vector<size_t>{0, 1, 1, 1});
}

TEST_CASE("AdaptiveCartDiscretizer supports Gini and Entropy classification") {
  // Feature 0 cleanly separates classes at x0 = 0; Feature 1 is constant noise.
  arma::fmat X(2, 8);
  arma::Mat<size_t> y(1, 8);
  for (size_t i = 0; i < 8; ++i) {
    X(0, i) = static_cast<float>(i) - 3.5f;
    X(1, i) = 1.0f;
    y(0, i) = i < 4 ? 0 : 1;
  }
  const auto features = continuousFeatures(2);
  const auto w = unitWeights(8);
  TreeBuildingParams inner;
  inner.minLeafSize = 1;
  inner.minGainSplit = 1e-7;
  inner.maxLeafNodes = 4;

  for (LearningCriterion crit :
       {LearningCriterion::Gini, LearningCriterion::Entropy}) {
    auto discs = buildAdaptiveDiscretizers(crit, X, y, w, features, {0, 1},
                                           inner, {2});
    REQUIRE(discs.size() == 1);
    REQUIRE(discs[0].logicalFeature == 0);
    const auto &th = numericInnerThresholds(*discs[0].discretizer);
    REQUIRE(th.size() == 2); // 1 finite threshold + inf
    REQUIRE_THAT(th[0], WithinAbs(0.0, 1e-5));
  }
}

TEST_CASE("AdaptiveCartDiscretizer supports SquaredError and AbsoluteError regression") {
  // Piecewise constant target along feature 0, noise along feature 1.
  arma::fmat X(2, 12);
  arma::Mat<float> y(1, 12);
  for (size_t i = 0; i < 12; ++i) {
    X(0, i) = static_cast<float>(i);
    X(1, i) = static_cast<float>(i % 2);
    if (i < 4)
      y(0, i) = 0.0f;
    else if (i < 8)
      y(0, i) = 10.0f;
    else
      y(0, i) = 20.0f;
  }
  const auto features = continuousFeatures(2);
  const auto w = unitWeights(12);
  TreeBuildingParams inner;
  inner.minLeafSize = 2;
  inner.minGainSplit = 1e-7;
  inner.maxLeafNodes = 3;

  for (LearningCriterion crit :
       {LearningCriterion::SquaredError, LearningCriterion::AbsoluteError}) {
    auto discs =
        buildAdaptiveDiscretizers(crit, X, y, w, features, {0, 1}, inner);
    REQUIRE(discs.size() == 1);
    REQUIRE(discs[0].logicalFeature == 0);
    const auto &th = numericInnerThresholds(*discs[0].discretizer);
    REQUIRE(th.size() == 3); // 2 finite thresholds + inf
    REQUIRE_THAT(th[0], WithinAbs(3.5, 1e-5));
    REQUIRE_THAT(th[1], WithinAbs(7.5, 1e-5));
  }
}

TEST_CASE("AdaptiveCartDiscretizer respects sample weights") {
  // Two competing splits on x0: cut at 1.5 (separates sample 0-1) vs 3.5 (4-5).
  // Heavy weight on samples 4-5 forces the single allowed split to be at 3.5.
  arma::fmat X(1, 6);
  arma::Mat<float> y(1, 6);
  for (size_t i = 0; i < 6; ++i)
    X(0, i) = static_cast<float>(i);
  y = {0.0f, 0.0f, 5.0f, 5.0f, 10.0f, 10.0f};
  arma::Row<float> w = {1.0f, 1.0f, 1.0f, 1.0f, 100.0f, 100.0f};

  TreeBuildingParams inner;
  inner.minLeafSize = 1;
  inner.minGainSplit = 1e-7;
  inner.maxLeafNodes = 2; // 1 split only

  auto discs = buildAdaptiveDiscretizers(LearningCriterion::SquaredError, X, y,
                                         w, continuousFeatures(1), {0}, inner);
  REQUIRE(discs.size() == 1);
  const auto &th = numericInnerThresholds(*discs[0].discretizer);
  REQUIRE(th.size() == 2);
  REQUIRE_THAT(th[0], WithinAbs(3.5, 1e-5));
}

TEST_CASE("AdaptiveCartDiscretizer handles NaNs and routes them to trailing NaN bin") {
  const float kNaN = std::numeric_limits<float>::quiet_NaN();
  arma::fmat X(1, 10);
  arma::Mat<size_t> y(1, 10);
  for (size_t i = 0; i < 4; ++i) {
    X(0, i) = static_cast<float>(i);
    y(0, i) = 0;
  }
  for (size_t i = 4; i < 8; ++i) {
    X(0, i) = static_cast<float>(i + 10);
    y(0, i) = 1;
  }
  X(0, 8) = kNaN;
  y(0, 8) = 1;
  X(0, 9) = kNaN;
  y(0, 9) = 1;

  TreeBuildingParams inner;
  inner.minLeafSize = 1;
  inner.minGainSplit = 1e-7;
  inner.maxLeafNodes = 3;

  auto discs = buildAdaptiveDiscretizers(LearningCriterion::Gini, X, y,
                                         unitWeights(10), continuousFeatures(1),
                                         {0}, inner, {2});
  REQUIRE(discs.size() == 1);
  REQUIRE(discs[0].discretizer->leafNumSamples().back() == 2);
  const auto &th = numericInnerThresholds(*discs[0].discretizer);
  REQUIRE(th.size() == 2);
  REQUIRE(th[0] > 3.0);
  REQUIRE(th[0] < 14.0);
}

TEST_CASE("AdaptiveCartDiscretizer deduplicates identical thresholds across branches") {
  // XOR on (x0, x1): root splits x0 at 0.5, then BOTH left and right children
  // split x1 at 0.5 -> x1 should have exactly ONE deduplicated threshold 0.5.
  arma::fmat X(2, 8);
  arma::Mat<size_t> y(1, 8);
  const float x0s[8] = {0.f, 0.f, 0.f, 0.f, 1.f, 1.f, 1.f, 1.f};
  const float x1s[8] = {0.f, 0.f, 1.f, 1.f, 0.f, 0.f, 1.f, 1.f};
  // Slightly tilt class balance on x0 so root prefers x0 first, or either order
  // will still split the second feature identically on both branches.
  const size_t ys[8] = {0, 0, 1, 1, 1, 1, 0, 0};
  for (size_t i = 0; i < 8; ++i) {
    X(0, i) = x0s[i];
    X(1, i) = x1s[i];
    y(0, i) = ys[i];
  }
  // Add 2 extra points with x0=0, x1=0, y=0 so root has strictly positive gain on x0.
  arma::fmat X2(2, 10);
  arma::Mat<size_t> y2(1, 10);
  X2.cols(0, 7) = X;
  y2.cols(0, 7) = y;
  X2(0, 8) = 0.f;
  X2(1, 8) = 0.f;
  y2(0, 8) = 0;
  X2(0, 9) = 0.f;
  X2(1, 9) = 0.f;
  y2(0, 9) = 0;

  TreeBuildingParams inner;
  inner.minLeafSize = 1;
  inner.minGainSplit = 1e-7;
  inner.maxLeafNodes = 4;

  auto discs = buildAdaptiveDiscretizers(LearningCriterion::Gini, X2, y2,
                                         unitWeights(10), continuousFeatures(2),
                                         {0, 1}, inner, {2});
  REQUIRE(discs.size() == 2);
  for (const auto &entry : discs) {
    const auto &th = numericInnerThresholds(*entry.discretizer);
    REQUIRE(th.size() == 2); // 1 unique finite threshold (0.5) + inf
    REQUIRE_THAT(th[0], WithinAbs(0.5, 1e-5));
  }
}

TEST_CASE("AdaptiveCartDiscretizer respects maxLeafNodes budget and multi-output") {
  // 2-output regression where output 0 depends on x0 and output 1 depends on x1.
  arma::fmat X(2, 16);
  arma::Mat<float> y(2, 16);
  for (size_t i = 0; i < 16; ++i) {
    X(0, i) = static_cast<float>(i % 4);
    X(1, i) = static_cast<float>(i / 4);
    y(0, i) = X(0, i) * 3.0f;
    y(1, i) = X(1, i) * 5.0f;
  }

  TreeBuildingParams inner;
  inner.minLeafSize = 1;
  inner.minGainSplit = 1e-7;
  inner.maxLeafNodes = 4; // at most 3 splits total across both features

  auto discs = buildAdaptiveDiscretizers(LearningCriterion::SquaredError, X, y,
                                         unitWeights(16), continuousFeatures(2),
                                         {0, 1}, inner);
  REQUIRE(!discs.empty());
  size_t totalFiniteThresholds = 0;
  for (const auto &entry : discs) {
    const auto &th = numericInnerThresholds(*entry.discretizer);
    REQUIRE(th.size() >= 2);
    totalFiniteThresholds += (th.size() - 1);
  }
  REQUIRE(totalFiniteThresholds <= 3);
}

TEST_CASE("ClassificationShapeGeneralizedTree and RegressionShapeGeneralizedTree fit with Multivariate discretizer") {
  arma::fmat X(2, 16);
  arma::Mat<size_t> yClf(1, 16);
  arma::Mat<float> yReg(1, 16);
  for (size_t i = 0; i < 16; ++i) {
    const float x0 = static_cast<float>(i % 4);
    const float x1 = static_cast<float>(i / 4);
    X(0, i) = x0;
    X(1, i) = x1;
    // Non-monotonic in x0: class 1 in middle (x0 == 1 or 2), class 0 at edges
    yClf(0, i) = (x0 >= 1.0f && x0 <= 2.0f) ? 1 : 0;
    yReg(0, i) = (x0 >= 1.0f && x0 <= 2.0f) ? 10.0f : 0.0f;
  }
  const auto features = continuousFeatures(2);
  const auto w = unitWeights(16);

  // Verify C++ defaults: Multivariate discretizer and 32 inner max leaf nodes.
  ClassificationShapeGeneralizedTree defaultClf(LearningCriterion::Gini, 2, 2);
  REQUIRE(defaultClf.innerDiscretizerKind() == InnerDiscretizerKind::Multivariate);
  REQUIRE(defaultClf.innerParams().maxLeafNodes == 32);

  RegressionShapeGeneralizedTree defaultReg(LearningCriterion::SquaredError, 2);
  REQUIRE(defaultReg.innerDiscretizerKind() == InnerDiscretizerKind::Multivariate);
  REQUIRE(defaultReg.innerParams().maxLeafNodes == 32);

  TreeBuildingParams outer;
  outer.minLeafSize = 1;
  outer.maxDepth = 2;
  TreeBuildingParams inner;
  inner.minLeafSize = 1;
  inner.maxLeafNodes = 8;

  ClassificationShapeGeneralizedTree clf(
      LearningCriterion::Gini, 2, /*numPartitions=*/3, outer, inner, {}, 42, {},
      0, 0.0, InnerDiscretizerKind::Multivariate);
  clf.fit(X, yClf, w, features);
  REQUIRE(clf.isFitted());
  REQUIRE(clf.innerDiscretizerKind() == InnerDiscretizerKind::Multivariate);
  const auto clfPreds = clf.predict(X);
  for (size_t i = 0; i < 16; ++i)
    REQUIRE(clfPreds(0, i) == yClf(0, i));

  RegressionShapeGeneralizedTree reg(
      LearningCriterion::SquaredError, /*numPartitions=*/3, outer, inner, {},
      42, {}, 0, 0.0, InnerDiscretizerKind::Multivariate);
  reg.fit(X, yReg, w, features);
  REQUIRE(reg.isFitted());
  REQUIRE(reg.innerDiscretizerKind() == InnerDiscretizerKind::Multivariate);
  const auto regPreds = reg.predict(X);
  for (size_t i = 0; i < 16; ++i)
    REQUIRE_THAT(regPreds(0, i), WithinAbs(yReg(0, i), 1e-4));
}

TEST_CASE("ClassificationShapeGeneralizedTree soft probabilities match one-hot and learn soft targets") {
  arma::fmat X(2, 16);
  arma::Mat<size_t> yHard(1, 16);
  arma::mat yOneHot(2, 16, arma::fill::zeros);
  arma::mat ySoft(3, 16, arma::fill::zeros);
  for (size_t i = 0; i < 16; ++i) {
    const float x0 = static_cast<float>(i % 4);
    const float x1 = static_cast<float>(i / 4);
    X(0, i) = x0;
    X(1, i) = x1;
    const size_t c = (x0 >= 1.0f && x0 <= 2.0f) ? 1 : 0;
    yHard(0, i) = c;
    yOneHot(c, i) = 1.0;

    if (x0 < 1.5f) {
      ySoft(0, i) = 0.7;
      ySoft(1, i) = 0.2;
      ySoft(2, i) = 0.1;
    } else {
      ySoft(0, i) = 0.1;
      ySoft(1, i) = 0.3;
      ySoft(2, i) = 0.6;
    }
  }
  const auto features = continuousFeatures(2);
  const auto w = unitWeights(16);

  TreeBuildingParams outer;
  outer.minLeafSize = 1;
  outer.maxDepth = 2;
  TreeBuildingParams inner;
  inner.minLeafSize = 1;
  inner.maxLeafNodes = 8;

  for (auto discKind :
       {InnerDiscretizerKind::Multivariate, InnerDiscretizerKind::Univariate}) {
    for (auto crit : {LearningCriterion::Gini, LearningCriterion::Entropy}) {
      ClassificationShapeGeneralizedTree hardTree(
          crit, 2, 3, outer, inner, {}, 42, {}, 0, 0.0, discKind);
      ClassificationShapeGeneralizedTree oneHotTree(
          crit, 2, 3, outer, inner, {}, 42, {}, 0, 0.0, discKind);
      hardTree.fit(X, yHard, w, features);
      oneHotTree.fit(X, yOneHot, w, features);
      REQUIRE(oneHotTree.numLeaves() == hardTree.numLeaves());
      const auto pHard = hardTree.predictProba(X)[0];
      const auto pOneHot = oneHotTree.predictProba(X)[0];
      for (arma::uword col = 0; col < X.n_cols; ++col)
        for (arma::uword row = 0; row < 2; ++row)
          REQUIRE_THAT(pOneHot(row, col), WithinAbs(pHard(row, col), 1e-6f));
    }
  }

  // Fit on genuinely soft 3-class distributions.
  ClassificationShapeGeneralizedTree softTree(
      LearningCriterion::Entropy, 3, 2, outer, inner, {}, 42, {}, 0, 0.0,
      InnerDiscretizerKind::Multivariate);
  softTree.fit(X, ySoft, w, features);
  const auto probs = softTree.predictProba(X)[0];
  for (arma::uword col = 0; col < X.n_cols; ++col) {
    for (arma::uword c = 0; c < 3; ++c)
      REQUIRE_THAT(probs(c, col), WithinAbs(static_cast<float>(ySoft(c, col)), 1e-5f));
  }
}
