/**
 * @file Discretizers/categorical/CategoricalRegressionDiscretizer.cpp
 */

#include <cstddef>
#include "Discretizers/categorical/CategoricalRegressionDiscretizer.h"

#include <stdexcept>

void CategoricalRegressionDiscretizer::Train(
    const arma::fmat &X, arma::uvec &features, const arma::Mat<float> &y,
    size_t minLeafSize, double minGainSplit, size_t maxDepth, size_t maxLeafNodes,
    const arma::Row<float> &sampleWeights) {
  if (y.n_cols != X.n_cols)
    throw std::invalid_argument("y columns must equal X.n_cols");
  validateFeatureIndices(X, features);
  featureIndices_.assign(features.begin(), features.end());
  const arma::Row<float> w = normalizedSampleWeights(X, sampleWeights);

  CategoricalRegressionSplitter splitter(X, w, y, featureIndices_, criterion_);
  buildTree(X, splitter, minLeafSize, minGainSplit, maxDepth, maxLeafNodes);
  processLeaves(X, splitter);
}
