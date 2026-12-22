/**
 * @file UnivariateClassificationDiscretizer.cpp
 * @brief Explicit template instantiations for Gini and entropy classification discretizers.
 */

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include "algorithms/missing_values.h"
#include "Discretizers/univariate/UnivariateClassificationDiscretizer.h"
#include "Splitters/univariate/EntropySplitter.h"

template <TClassificationSplitter Tsplitter>
void UnivariateClassificationDiscretizer<Tsplitter>::Train(
    const arma::fmat &X, arma::uvec &features, const arma::Mat<size_t> &y,
    const std::vector<size_t> &nClassesPerOutput, size_t minLeafSize,
    double minGainSplit, size_t maxDepth, size_t maxLeafNodes,
    const arma::Row<float> &sampleWeights) {
  if (features.empty())
    throw std::invalid_argument("features must be non-empty");
  if (y.n_cols != X.n_cols)
    throw std::invalid_argument("y columns must equal X.n_cols");
  if (sampleWeights.n_elem != 0 && sampleWeights.n_elem != X.n_cols)
    throw std::invalid_argument("sampleWeights length must equal X.n_cols");
  if (features(0) >= X.n_rows)
    throw std::invalid_argument("features(0) must be < X.n_rows");
  const size_t nOutputs = static_cast<size_t>(y.n_rows);
  if (nClassesPerOutput.size() != nOutputs)
    throw std::invalid_argument(
        "nClassesPerOutput length must equal y.n_rows");
  feature = features(0);
  const arma::frowvec featRow = X.row(feature);
  const auto sort = missing_values::sort_index_finite_first(featRow);
  const arma::uword n_finite =
      static_cast<arma::uword>(sort.first_non_finite_index);

  // NaN bucket: aggregate the non-finite tail (nested per-output weighted
  // class counts). The inner tree below is fit on finite values only, so the
  // splitter operates on N_numeric = N - N_nan samples and min_samples_leaf
  // applies to numerics.
  this->nanStats_.assign(nOutputs, std::vector<double>{});
  for (size_t o = 0; o < nOutputs; ++o)
    this->nanStats_[o].assign(nClassesPerOutput[o], 0.0);
  this->nanNumSamples_ = 0;
  this->nanNodeWeight_ = 0.0;
  this->nanInSampleIndices_.clear();
  for (arma::uword i = n_finite; i < X.n_cols; ++i) {
    const arma::uword idx = sort.order(i);
    const double w =
        sampleWeights.n_elem == 0 ? 1.0 : static_cast<double>(sampleWeights(idx));
    for (size_t o = 0; o < nOutputs; ++o)
      this->nanStats_[o][y(o, idx)] += w;
    this->nanNodeWeight_ += w;
    ++this->nanNumSamples_;
    this->nanInSampleIndices_.push_back(static_cast<size_t>(idx));
  }

  if (n_finite == 0) {
    this->resetTrainedOutputs();
    return;
  }
  const arma::uvec finiteOrder =
      n_finite == X.n_cols ? sort.order : sort.order.subvec(0, n_finite - 1);
  arma::Mat<size_t> sortedY(nOutputs, n_finite);
  for (arma::uword i = 0; i < n_finite; ++i)
    for (size_t o = 0; o < nOutputs; ++o)
      sortedY(o, i) = y(o, finiteOrder(i));
  arma::frowvec sortedX(n_finite);
  for (arma::uword i = 0; i < n_finite; ++i)
    sortedX(i) = featRow(finiteOrder(i));
  arma::frowvec sortedWeights =
      this->sortedSampleWeights(finiteOrder, sampleWeights);

  Tsplitter splitter(sortedX, sortedWeights, sortedY, nClassesPerOutput);
  this->buildTree(splitter, minLeafSize, minGainSplit, maxDepth, maxLeafNodes);
  this->processLeaves(finiteOrder, splitter);
}

template <TClassificationSplitter Tsplitter>
void UnivariateClassificationDiscretizer<Tsplitter>::Train(
    const arma::fmat &X, arma::uvec &features, const arma::mat &yProbs,
    const std::vector<size_t> &nClassesPerOutput, size_t minLeafSize,
    double minGainSplit, size_t maxDepth, size_t maxLeafNodes,
    const arma::Row<float> &sampleWeights) {
  if (features.empty())
    throw std::invalid_argument("features must be non-empty");
  if (yProbs.n_cols != X.n_cols)
    throw std::invalid_argument("yProbs columns must equal X.n_cols");
  if (sampleWeights.n_elem != 0 && sampleWeights.n_elem != X.n_cols)
    throw std::invalid_argument("sampleWeights length must equal X.n_cols");
  if (features(0) >= X.n_rows)
    throw std::invalid_argument("features(0) must be < X.n_rows");
  const size_t nOutputs = nClassesPerOutput.size();
  std::vector<size_t> outputOffsets(nOutputs, 0);
  size_t totalClasses = 0;
  for (size_t o = 0; o < nOutputs; ++o) {
    outputOffsets[o] = totalClasses;
    totalClasses += nClassesPerOutput[o];
  }
  if (nOutputs == 0 || yProbs.n_rows != totalClasses)
    throw std::invalid_argument(
        "yProbs rows must equal sum(nClassesPerOutput)");

  feature = features(0);
  const arma::frowvec featRow = X.row(feature);
  const auto sort = missing_values::sort_index_finite_first(featRow);
  const arma::uword n_finite =
      static_cast<arma::uword>(sort.first_non_finite_index);

  this->nanStats_.assign(nOutputs, std::vector<double>{});
  for (size_t o = 0; o < nOutputs; ++o)
    this->nanStats_[o].assign(nClassesPerOutput[o], 0.0);
  this->nanNumSamples_ = 0;
  this->nanNodeWeight_ = 0.0;
  this->nanInSampleIndices_.clear();
  for (arma::uword i = n_finite; i < X.n_cols; ++i) {
    const arma::uword idx = sort.order(i);
    const double w =
        sampleWeights.n_elem == 0 ? 1.0 : static_cast<double>(sampleWeights(idx));
    const double *pCol = yProbs.colptr(idx);
    for (size_t o = 0; o < nOutputs; ++o) {
      const size_t K = nClassesPerOutput[o];
      const double *pOut = pCol + outputOffsets[o];
      double *dst = this->nanStats_[o].data();
      for (size_t c = 0; c < K; ++c)
        dst[c] += w * pOut[c];
    }
    this->nanNodeWeight_ += w;
    ++this->nanNumSamples_;
    this->nanInSampleIndices_.push_back(static_cast<size_t>(idx));
  }

  if (n_finite == 0) {
    this->resetTrainedOutputs();
    return;
  }
  const arma::uvec finiteOrder =
      n_finite == X.n_cols ? sort.order : sort.order.subvec(0, n_finite - 1);
  arma::mat sortedYProbs(totalClasses, n_finite);
  const size_t colBytes = totalClasses * sizeof(double);
  for (arma::uword i = 0; i < n_finite; ++i)
    std::memcpy(sortedYProbs.colptr(i), yProbs.colptr(finiteOrder(i)), colBytes);
  arma::frowvec sortedX(n_finite);
  for (arma::uword i = 0; i < n_finite; ++i)
    sortedX(i) = featRow(finiteOrder(i));
  arma::frowvec sortedWeights =
      this->sortedSampleWeights(finiteOrder, sampleWeights);

  Tsplitter splitter(sortedX, sortedWeights, sortedYProbs, nClassesPerOutput);
  this->buildTree(splitter, minLeafSize, minGainSplit, maxDepth, maxLeafNodes);
  this->processLeaves(finiteOrder, splitter);
}

template class UnivariateClassificationDiscretizer<GiniSplitter>;
template class UnivariateClassificationDiscretizer<EntropySplitter>;
