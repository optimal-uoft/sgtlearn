#pragma once

/**
 * @file ShapeBranchingTypes.h
 * @brief Result struct for inner branching (axis + thresholds + bin-to-partition map).
 */

#include <cstddef>
#include <vector>

/**
 * Payload from one inner branch attempt at a node: chosen feature, inner
 * thresholds, bin-to-partition map after coordinate descent, and training
 * routing metadata.
 */
template <typename LeafStat> struct ShapeBranchingResult {
  size_t featureIndex = 0;
  std::vector<size_t> binToPartition;
  /** parentImpurity - weightedChildImpurity */
  double impurityDecrease = 0.0;
  /**
   * For each column of the subsampled X matrix (same order as the node's
   * sampleIndices): inner discretizer bin index. Matches
   * InnerDiscretizer::inSampleDiscretizations.
   */
  std::vector<size_t> sampleBins;
  /** Per inner bin: unweighted sample count ``N`` (for ``min_samples_leaf`` checks). */
  std::vector<size_t> leafNumSamples;
  /** Fan-out chosen for this split (``2`` .. ``numPartitions`` cap). */
  size_t numPartitionsUsed = 0;
  /** Unweighted sample count per child partition after coordinate descent. */
  std::vector<size_t> partitionSampleCounts;
};
