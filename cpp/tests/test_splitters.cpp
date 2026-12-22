/**
 * @file test_splitters.cpp
 * @brief Catch2 tests for univariate splitters (Gini, entropy, MSE, MAE, gain/hessian).
 */

#include <Splitters/univariate/AbsoluteErrorSplitter.h>
#include <Criterion.h>
#include <Splitters/univariate/EntropySplitter.h>
#include <Splitters/univariate/GiniSplitter.h>
#include <Splitters/univariate/SquaredErrorSplitter.h>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <armadillo>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

using Catch::Matchers::WithinAbs;

namespace {

constexpr double kEps = 1e-6;

arma::frowvec unitWeights(size_t n) {
  arma::frowvec w(n);
  w.ones();
  return w;
}

double brute_mae(const std::vector<float> &vals) {
  if (vals.empty()) {
    return 0.0;
  }
  std::vector<double> sorted(vals.begin(), vals.end());
  std::sort(sorted.begin(), sorted.end());
  const int n = static_cast<int>(sorted.size());
  double med;
  if (n % 2 == 1) {
    med = sorted[static_cast<size_t>(n / 2)];
  } else {
    med = 0.5 * (sorted[static_cast<size_t>(n / 2 - 1)] +
                 sorted[static_cast<size_t>(n / 2)]);
  }
  double s = 0.0;
  for (double x : sorted) {
    s += std::fabs(x - med);
  }
  return s / static_cast<double>(n);
}

} // namespace

TEST_CASE("GiniSplitter score and makeRoot / predict") {
  arma::frowvec X{{1.F, 2.F, 3.F}};
  arma::Mat<size_t> y(1, 3);
  y(0, 0) = 0;
  y(0, 1) = 1;
  y(0, 2) = 1;
  arma::frowvec w = unitWeights(3);

  GiniSplitter splitter(X, w, y, {2});
  UnivariateSplitCandidate root = splitter.makeRoot();
  REQUIRE(root.start == 0);
  REQUIRE(root.end == 2);
  REQUIRE(root.numSamples == 3);
  REQUIRE_THAT(root.nodeWeight, WithinAbs(3.0, kEps));
  REQUIRE_THAT(root.score, WithinAbs(1.0 - (1.0 / 9.0 + 4.0 / 9.0), kEps));
  REQUIRE(splitter.predict(root)[0] == 1);

  std::vector<std::vector<double>> pure{{5, 0}};
  REQUIRE_THAT(splitter.score(pure, 0, 4), WithinAbs(0.0, kEps));

  std::vector<std::vector<double>> fifty_fifty{{2, 2}};
  REQUIRE_THAT(splitter.score(fifty_fifty, 0, 3), WithinAbs(0.5, kEps));
}

TEST_CASE("GiniSplitter respects sample_weights in aggregates") {
  arma::frowvec X{{1.F, 2.F, 3.F}};
  arma::Mat<size_t> y(1, 3);
  y.fill(0);
  y(0, 2) = 1;
  arma::frowvec w{{2.F, 1.F, 1.F}};

  GiniSplitter splitter(X, w, y, {2});
  UnivariateSplitCandidate root = splitter.makeRoot();
  REQUIRE_THAT(root.nodeWeight, WithinAbs(4.0, kEps));
  const auto &stats = splitter.getStats(root);
  REQUIRE_THAT(stats[0][0], WithinAbs(3.0, kEps));
  REQUIRE_THAT(stats[0][1], WithinAbs(1.0, kEps));
}

TEST_CASE("EntropySplitter score") {
  arma::frowvec X(1);
  X(0) = 1.F;
  arma::Mat<size_t> y(1, 1);
  y(0, 0) = 0;
  arma::frowvec w = unitWeights(1);

  EntropySplitter splitter(X, w, y, {2});
  std::vector<std::vector<double>> uniform2{{2, 2}};
  REQUIRE_THAT(splitter.score(uniform2, 0, 3), WithinAbs(1.0, kEps));

  std::vector<std::vector<double>> pure{{4, 0}};
  REQUIRE_THAT(splitter.score(pure, 0, 3), WithinAbs(0.0, kEps));

  EntropySplitter splitter3(X, w, y, {3});
  std::vector<std::vector<double>> three_way{{1, 1, 1}};
  const double expected = std::log2(3.0);
  REQUIRE_THAT(splitter3.score(three_way, 0, 2), WithinAbs(expected, 1e-5));
}

TEST_CASE("SquaredErrorSplitter makeRoot predict and score") {
  arma::frowvec X{{1.F, 2.F, 3.F}};
  arma::Mat<float> y(1, 3);
  y(0, 0) = 1.F;
  y(0, 1) = 2.F;
  y(0, 2) = 3.F;
  arma::frowvec w = unitWeights(3);

  SquaredErrorSplitter splitter(X, w, y);
  UnivariateSplitCandidate root = splitter.makeRoot();
  REQUIRE_THAT(splitter.predict(root)[0], WithinAbs(2.F, 1e-5f));
  // Weighted MSE for y in {1,2,3}: ((1-2)^2 + 0 + (3-2)^2) / 3 = 2/3
  const double expectedMse = 2.0 / 3.0;
  REQUIRE_THAT(root.score, WithinAbs(expectedMse, kEps));
  REQUIRE(root.numSamples == 3);
  REQUIRE_THAT(root.nodeWeight, WithinAbs(3.0, kEps));

  std::vector<std::vector<double>> stats{{{6.0, 14.0}}};
  REQUIRE_THAT(splitter.score(stats, 0, 2), WithinAbs(expectedMse, kEps));
  std::vector<std::vector<double>> one_point{{{3.0, 9.0}}};
  REQUIRE_THAT(splitter.score(one_point, 0, 0), WithinAbs(0.0, kEps));
}

TEST_CASE("SquaredErrorSplitter weighted MSE") {
  arma::frowvec X{{1.F, 2.F}};
  arma::Mat<float> y(1, 2);
  y(0, 0) = 0.F;
  y(0, 1) = 2.F;
  arma::frowvec w{{1.F, 3.F}};

  SquaredErrorSplitter splitter(X, w, y);
  UnivariateSplitCandidate root = splitter.makeRoot();
  REQUIRE_THAT(root.nodeWeight, WithinAbs(4.0, kEps));
  REQUIRE_THAT(splitter.predict(root)[0], WithinAbs(1.5F, 1e-5f));
}

TEST_CASE("AbsoluteErrorSplitter predict and score match brute-force MAE") {
  arma::frowvec X{{0.F, 1.F, 2.F, 3.F, 4.F}};
  arma::Mat<float> y(1, 5);
  y.row(0) = arma::Row<float>{{3.F, 1.F, 4.F, 1.F, 5.F}};
  arma::frowvec w = unitWeights(5);

  AbsoluteErrorSplitter splitter(X, w, y);
  UnivariateSplitCandidate root = splitter.makeRoot();
  std::vector<float> vals{{3.F, 1.F, 4.F, 1.F, 5.F}};
  const double expected_mae = brute_mae(vals);
  REQUIRE_THAT(splitter.predict(root)[0], WithinAbs(3.0, 1e-4));
  REQUIRE_THAT(splitter.score({}, 0, 4), WithinAbs(expected_mae, 1e-4));
  REQUIRE(root.numSamples == 5);
}

TEST_CASE("AbsoluteErrorSplitter weighted score matches Criterion::absoluteError") {
  arma::frowvec X{{0.F, 1.F, 2.F, 3.F}};
  arma::Mat<float> y(1, 4);
  y.row(0) = arma::Row<float>{{1.F, 5.F, 2.F, 8.F}};
  arma::frowvec w{{1.F, 2.F, 3.F, 4.F}};

  AbsoluteErrorSplitter splitter(X, w, y);
  UnivariateSplitCandidate root = splitter.makeRoot();
  std::vector<float> ys{{1.F, 5.F, 2.F, 8.F}};
  std::vector<float> ws{{1.F, 2.F, 3.F, 4.F}};
  const auto ref = Criterion::absoluteError(ys, ws);
  REQUIRE_THAT(splitter.score({}, 0, 3), WithinAbs(ref.mae, 1e-5));
  REQUIRE_THAT(splitter.predict(root)[0], WithinAbs(ref.median, 1e-5));
}

TEST_CASE("GiniSplitter findBestSplit separates two pure class blocks") {
  arma::frowvec X{{1.F, 2.F, 3.F, 10.F, 11.F, 12.F}};
  arma::Mat<size_t> y(1, 6);
  for (int i = 0; i < 3; ++i) {
    y(0, i) = 0;
  }
  for (int i = 3; i < 6; ++i) {
    y(0, i) = 1;
  }
  arma::frowvec w = unitWeights(6);

  GiniSplitter splitter(X, w, y, {2});
  UnivariateSplitCandidate root = splitter.makeRoot();
  const bool found = splitter.findBestSplit(root, 2);
  REQUIRE(found);
  REQUIRE(root.leftStart == 0);
  REQUIRE(root.leftEnd == 2);
  REQUIRE(root.rightStart == 3);
  REQUIRE(root.rightEnd == 5);
  REQUIRE(root.leftNumSamples == 3);
  REQUIRE(root.rightNumSamples == 3);
  REQUIRE_THAT(root.leftWeight, WithinAbs(3.0, kEps));
  REQUIRE_THAT(root.rightWeight, WithinAbs(3.0, kEps));
  REQUIRE(root.informationGain > 0.0);

  auto children = splitter.makeChildren(root);
  REQUIRE(children.size() == 2);
  UnivariateSplitCandidate left = children[1];
  UnivariateSplitCandidate right = children[0];
  REQUIRE(splitter.predict(left)[0] == 0);
  REQUIRE(splitter.predict(right)[0] == 1);
}

TEST_CASE("Splitter findBestSplit returns false when leaf too small") {
  arma::frowvec X{{1.F, 2.F, 3.F}};
  arma::Mat<size_t> y(1, 3);
  y.fill(0);
  arma::frowvec w = unitWeights(3);

  GiniSplitter splitter(X, w, y, {1});
  UnivariateSplitCandidate root = splitter.makeRoot();
  REQUIRE_FALSE(splitter.findBestSplit(root, 2));
}

TEST_CASE("GiniSplitter and EntropySplitter soft probabilities match one-hot hard labels") {
  arma::frowvec X{{1.F, 2.F, 3.F, 4.F, 5.F, 6.F}};
  arma::Mat<size_t> y(2, 6);
  y(0, 0) = 0; y(0, 1) = 0; y(0, 2) = 1; y(0, 3) = 1; y(0, 4) = 1; y(0, 5) = 0;
  y(1, 0) = 0; y(1, 1) = 1; y(1, 2) = 2; y(1, 3) = 2; y(1, 4) = 2; y(1, 5) = 1;
  arma::frowvec w{{1.F, 2.F, 0.5F, 1.5F, 3.F, 0.75F}};
  const std::vector<size_t> classes{2, 3};

  arma::mat yProbs(5, 6, arma::fill::zeros);
  for (arma::uword i = 0; i < 6; ++i) {
    yProbs(y(0, i), i) = 1.0;
    yProbs(2 + y(1, i), i) = 1.0;
  }

  {
    GiniSplitter hard(X, w, y, classes);
    GiniSplitter soft(X, w, yProbs, classes);
    auto rH = hard.makeRoot();
    auto rS = soft.makeRoot();
    REQUIRE_THAT(rS.score, WithinAbs(rH.score, 1e-12));
    REQUIRE(hard.findBestSplit(rH, 2) == soft.findBestSplit(rS, 2));
    REQUIRE_THAT(rS.threshold, WithinAbs(rH.threshold, 1e-12));
    REQUIRE_THAT(rS.informationGain, WithinAbs(rH.informationGain, 1e-12));
  }
  {
    EntropySplitter hard(X, w, y, classes);
    EntropySplitter soft(X, w, yProbs, classes);
    auto rH = hard.makeRoot();
    auto rS = soft.makeRoot();
    REQUIRE_THAT(rS.score, WithinAbs(rH.score, 1e-12));
    REQUIRE(hard.findBestSplit(rH, 2) == soft.findBestSplit(rS, 2));
    REQUIRE_THAT(rS.threshold, WithinAbs(rH.threshold, 1e-12));
    REQUIRE_THAT(rS.informationGain, WithinAbs(rH.informationGain, 1e-12));
  }
}

TEST_CASE("GiniSplitter and EntropySplitter exact impurities on soft probabilities") {
  arma::frowvec X{{1.F, 2.F, 10.F, 11.F}};
  // Left block: [0.8, 0.2], [0.8, 0.2] -> avg [0.8, 0.2]
  // Right block: [0.1, 0.9], [0.1, 0.9] -> avg [0.1, 0.9]
  // Root avg: [0.45, 0.55]
  arma::mat yProbs(2, 4);
  yProbs(0, 0) = 0.8; yProbs(1, 0) = 0.2;
  yProbs(0, 1) = 0.8; yProbs(1, 1) = 0.2;
  yProbs(0, 2) = 0.1; yProbs(1, 2) = 0.9;
  yProbs(0, 3) = 0.1; yProbs(1, 3) = 0.9;
  arma::frowvec w = unitWeights(4);

  const double expectedRootGini = 1.0 - (0.45 * 0.45 + 0.55 * 0.55);
  const double expectedLeftGini = 1.0 - (0.8 * 0.8 + 0.2 * 0.2);
  const double expectedRightGini = 1.0 - (0.1 * 0.1 + 0.9 * 0.9);
  const double expectedGiniGain =
      expectedRootGini - 0.5 * (expectedLeftGini + expectedRightGini);

  GiniSplitter gs(X, w, yProbs, {2});
  auto gRoot = gs.makeRoot();
  REQUIRE_THAT(gRoot.score, WithinAbs(expectedRootGini, 1e-12));
  REQUIRE(gs.findBestSplit(gRoot, 1));
  REQUIRE_THAT(gRoot.threshold, WithinAbs(6.0, 1e-6));
  REQUIRE_THAT(gRoot.leftScore, WithinAbs(expectedLeftGini, 1e-12));
  REQUIRE_THAT(gRoot.rightScore, WithinAbs(expectedRightGini, 1e-12));
  REQUIRE_THAT(gRoot.informationGain, WithinAbs(expectedGiniGain, 1e-12));

  auto binEntropy = [](double p) {
    return -(p * std::log2(p) + (1.0 - p) * std::log2(1.0 - p));
  };
  const double expectedRootH = binEntropy(0.45);
  const double expectedLeftH = binEntropy(0.8);
  const double expectedRightH = binEntropy(0.1);
  const double expectedHGain =
      expectedRootH - 0.5 * (expectedLeftH + expectedRightH);

  EntropySplitter es(X, w, yProbs, {2});
  auto eRoot = es.makeRoot();
  REQUIRE_THAT(eRoot.score, WithinAbs(expectedRootH, 1e-12));
  REQUIRE(es.findBestSplit(eRoot, 1));
  REQUIRE_THAT(eRoot.threshold, WithinAbs(6.0, 1e-6));
  REQUIRE_THAT(eRoot.leftScore, WithinAbs(expectedLeftH, 1e-12));
  REQUIRE_THAT(eRoot.rightScore, WithinAbs(expectedRightH, 1e-12));
  REQUIRE_THAT(eRoot.informationGain, WithinAbs(expectedHGain, 1e-12));
}

TEST_CASE("ClassificationSplitter handles empty input, pure n=49, and extreme weight range") {
  // Empty input must not underflow nCols - 1 in makeRoot().
  arma::frowvec emptyX;
  arma::frowvec emptyW;
  arma::Mat<size_t> emptyY(1, 0);
  GiniSplitter emptySplitter(emptyX, emptyW, emptyY, {2});
  REQUIRE_THROWS_AS(emptySplitter.makeRoot(), std::invalid_argument);

  // Pure block of size 49 (where 49 * (1.0 / 49.0) != 1.0 in IEEE-754) must
  // score exact 0.0 for both Gini and Entropy.
  arma::frowvec x49(49, arma::fill::zeros);
  arma::frowvec w49 = unitWeights(49);
  arma::Mat<size_t> y49(1, 49, arma::fill::zeros);
  GiniSplitter g49(x49, w49, y49, {2});
  EntropySplitter e49(x49, w49, y49, {2});
  REQUIRE(g49.makeRoot().score == 0.0);
  REQUIRE(e49.makeRoot().score == 0.0);

  // Extreme weight dynamic range (1e15 vs 1.0) must not lose the right-side
  // split or corrupt right-child histograms via subtraction drift.
  arma::frowvec xExt{{0.F, 1.F, 2.F, 3.F}};
  arma::frowvec wExt{{1e15F, 1.F, 1.F, 1.F}};
  arma::mat pExt(2, 4);
  pExt(0, 0) = 1.0; pExt(1, 0) = 0.0;
  pExt(0, 1) = 1.0; pExt(1, 1) = 0.0;
  pExt(0, 2) = 0.0; pExt(1, 2) = 1.0;
  pExt(0, 3) = 0.0; pExt(1, 3) = 1.0;
  GiniSplitter gExt(xExt, wExt, pExt, {2});
  auto extRoot = gExt.makeRoot();
  REQUIRE(gExt.findBestSplit(extRoot, 1));
  REQUIRE_THAT(extRoot.threshold, WithinAbs(1.5, 1e-6));
  REQUIRE(extRoot.leftScore == 0.0);
  REQUIRE(extRoot.rightScore == 0.0);
}
