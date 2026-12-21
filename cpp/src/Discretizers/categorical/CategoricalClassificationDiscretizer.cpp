/**
 * @file Discretizers/categorical/CategoricalClassificationDiscretizer.cpp
 */

#include <cstddef>
#include "Discretizers/categorical/CategoricalClassificationDiscretizer.h"

#include <stdexcept>

void CategoricalClassificationDiscretizer::Train(
    const arma::fmat &X, arma::uvec &features, const arma::Mat<size_t> &y,
    const std::vector<size_t> &nClassesPerOutput, size_t minLeafSize,
    double minGainSplit, size_t maxDepth, size_t maxLeafNodes,
    const arma::Row<float> &sampleWeights) {
  if (y.n_cols != X.n_cols)
    throw std::invalid_argument("y columns must equal X.n_cols");
  if (nClassesPerOutput.size() != y.n_rows)
    throw std::invalid_argument(
        "nClassesPerOutput length must equal y.n_rows");
  for (size_t nc : nClassesPerOutput) {
    if (nc < 2)
      throw std::invalid_argument("numClasses must be >= 2");
  }
  validateFeatureIndices(X, features);
  featureIndices_.assign(features.begin(), features.end());
  const arma::Row<float> w = normalizedSampleWeights(X, sampleWeights);

  CategoricalClassificationSplitter splitter(X, w, y, nClassesPerOutput,
                                             featureIndices_, criterion_);
  buildTree(X, splitter, minLeafSize, minGainSplit, maxDepth, maxLeafNodes);
  processLeaves(X, splitter);
}

void CategoricalClassificationDiscretizer::Train(
    const arma::fmat &X, arma::uvec &features, const arma::mat &yProbs,
    const std::vector<size_t> &nClassesPerOutput, size_t minLeafSize,
    double minGainSplit, size_t maxDepth, size_t maxLeafNodes,
    const arma::Row<float> &sampleWeights) {
  if (yProbs.n_cols != X.n_cols)
    throw std::invalid_argument("yProbs columns must equal X.n_cols");
  size_t totalClasses = 0;
  for (size_t nc : nClassesPerOutput) {
    if (nc < 2)
      throw std::invalid_argument("numClasses must be >= 2");
    totalClasses += nc;
  }
  if (nClassesPerOutput.empty() || yProbs.n_rows != totalClasses)
    throw std::invalid_argument(
        "yProbs rows must equal sum(nClassesPerOutput)");
  validateFeatureIndices(X, features);
  featureIndices_.assign(features.begin(), features.end());
  const arma::Row<float> w = normalizedSampleWeights(X, sampleWeights);

  CategoricalClassificationSplitter splitter(X, w, yProbs, nClassesPerOutput,
                                             featureIndices_, criterion_);
  buildTree(X, splitter, minLeafSize, minGainSplit, maxDepth, maxLeafNodes);
  processLeaves(X, splitter);
}
