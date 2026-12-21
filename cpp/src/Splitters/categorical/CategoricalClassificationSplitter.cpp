/**
 * @file CategoricalClassificationSplitter.cpp
 */

#include <cstddef>
#include "Splitters/categorical/CategoricalClassificationSplitter.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>

std::vector<std::vector<double>> CategoricalClassificationSplitter::classCounts(
    const std::vector<size_t> &samples) const {
  std::vector<std::vector<double>> counts(nOutputs_);
  for (size_t o = 0; o < nOutputs_; ++o)
    counts[o].assign(classesPerOutput_[o], 0.0);
  if (yProbs_) {
    for (size_t i : samples) {
      const double w = static_cast<double>(sampleWeights(i));
      const double *pCol = yProbs_->colptr(static_cast<arma::uword>(i));
      for (size_t o = 0; o < nOutputs_; ++o) {
        const size_t K = classesPerOutput_[o];
        const double *pOut = pCol + outputOffsets_[o];
        double *dst = counts[o].data();
        for (size_t c = 0; c < K; ++c)
          dst[c] += w * pOut[c];
      }
    }
  } else {
    for (size_t i : samples) {
      const double w = static_cast<double>(sampleWeights(i));
      for (size_t o = 0; o < nOutputs_; ++o)
        counts[o][(*y_)(o, i)] += w;
    }
  }
  return counts;
}

double CategoricalClassificationSplitter::score(
    const std::vector<size_t> &samples) {
  const double wTot = totalWeight(samples);
  if (wTot <= 0.0)
    return 0.0;
  const auto counts = classCounts(samples);
  switch (criterion_) {
  case LearningCriterion::Gini:
    return Criterion::gini(counts);
  case LearningCriterion::Entropy:
    return Criterion::entropy(counts);
  default:
    throw std::invalid_argument(
        "CategoricalClassificationSplitter requires Gini or Entropy");
  }
}

std::vector<std::vector<double>>
CategoricalClassificationSplitter::statsForSamples(
    const std::vector<size_t> &samples) {
  return classCounts(samples);
}

std::vector<size_t> CategoricalClassificationSplitter::predict(
    const std::vector<size_t> &samples) {
  const auto counts = classCounts(samples);
  std::vector<size_t> preds(nOutputs_, 0);
  for (size_t o = 0; o < nOutputs_; ++o)
    preds[o] = Criterion::argMax(counts[o]);
  return preds;
}
