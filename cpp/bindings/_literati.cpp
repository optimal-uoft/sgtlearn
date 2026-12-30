// Adaptive Literati arbitrary-depth ordered-shape kernel. The presort, Gini sweep, and
// best-first CART policy are adapted from BSD-3-Clause DPDTreeEstimator
// (KohlerHECTOR/DPDTreeEstimator, b747222), without linking its source.

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace {

constexpr double kFeatureThreshold = 1e-7;
constexpr std::size_t kRetainedOrderEntryLimit = 8'000'000;
constexpr std::size_t kRetainedOrderSetLimit = 256;
// rows * work-unit thresholds above which a call goes to the worker pool.
constexpr std::size_t kParallelSplitWork = 16'000;      // best_split feature sweeps
constexpr std::size_t kParallelCandidateWork = 1'500;   // depth > 1 candidate batches (with rollouts)
constexpr std::size_t kParallelFeatureWork = 24'000;    // partition_orders / filter_orders / stable_split

using FeatureOrders = std::vector<std::vector<std::int32_t>>;

struct Split {
    int feature = -1;
    double threshold = 0.0;
    double improvement = -std::numeric_limits<double>::infinity();
};

bool split_admitted(const Split& split) {
    return split.feature >= 0 && split.improvement + 1e-12 >= 0.0;
}

enum class Criterion : std::uint8_t {
    SquaredError,
    Misclassification,
    LogLoss,
};

struct Tree {
    double cost = 0.0;
    double prediction = 0.0;
    std::vector<double> predictions;  // populated only when n_outputs_ > 1
    int feature = -1;
    std::vector<double> thresholds;
    std::vector<std::uint8_t> split;
    std::vector<Tree> children;
    std::size_t sample_count = 0;
};

struct FlatNode {
    double threshold_or_pred = 0.0;
    std::int32_t feature = -1;
    std::uint32_t n_thresholds = 0;
    std::uint32_t child[2] = {0, 0};
    std::uint32_t thresh_offset = 0;
    std::uint32_t pred_offset = 0;  // multi-output leaf offset into FlatTree::leaf_preds
};

struct FlatTree {
    std::vector<FlatNode> nodes;
    std::vector<double> thresholds;
    std::vector<double> leaf_probs;
    std::vector<double> leaf_preds;  // flat [n_leaves * n_outputs_] when n_outputs_ > 1
    std::uint32_t max_thresholds = 0;

    void clear() noexcept {
        nodes.clear();
        thresholds.clear();
        leaf_probs.clear();
        leaf_preds.clear();
        max_thresholds = 0;
    }
};

struct NodeExportStats {
    double impurity = 0.0;
    std::vector<double> class_counts;            // clf: flat [total_classes_]
    std::vector<std::size_t> bin_sample_counts;  // internal: [n_bins]
    std::vector<double> bin_class_counts;        // internal + clf: flat [n_bins * total_classes_]
    std::vector<double> bin_sum_y;               // internal + reg: flat [n_bins * n_outputs_]
    std::vector<double> bin_sum_y_sq;            // internal + reg: flat [n_bins * n_outputs_]
};

struct SquaredError {
    std::size_t size = 0;
    long double origin = 0.0;
    long double mean_offset = 0.0;
    long double loss = 0.0;

    void add(double value) {
        if (size == 0) {
            origin = value;
            size = 1;
            return;
        }
        const long double delta = (value - origin) - mean_offset;
        ++size;
        const long double step = delta / size;
        mean_offset += step;
        loss += delta * (delta - step);
    }

    double mean() const { return static_cast<double>(origin + mean_offset); }

    double squared_error() const {
        if (size <= 1) return 0.0;
        const long double rounding = (static_cast<long double>(mean()) - origin) - mean_offset;
        return static_cast<double>(loss + rounding * (rounding * size));
    }
};

struct CartRollout {
    double cost = 0.0;
    bool complete = false;
    bool legal = false;
    bool aborted = false;
};

struct DatasetKey;
using KeyPtr = std::shared_ptr<const DatasetKey>;  // a cache key built once

struct CartCacheWrite {
    int depth = 0;
    double dual = 0.0;
    double heuristic = 0.0;
    KeyPtr key;
    std::size_t size = 0;
    bool solved = false;
    std::shared_ptr<const Tree> optimal_action;
    Split root_split;  // populated when a depth >= 1 split was computed
};

struct HistoryPoint {
    std::size_t iteration = 0;
    double dual = 0.0;
    double primal = 0.0;
    double time = 0.0;
};

struct alignas(64) CartTransaction {
    std::vector<CartCacheWrite> writes;
    std::size_t complete_rollouts = 0;
    std::size_t hybrid_rollouts = 0;
    std::size_t cache_hits = 0;
    std::size_t data_solution_cache_hits = 0;
    std::size_t shape_solution_cache_hits = 0;
    double heuristic_time = 0.0;
    bool detached = false;
    bool aborted = false;
};

// Candidate thresholds are immutable and shared by every ordered refinement
// for one feature. Shapes eagerly retain only side summaries; child row views
// are materialized when the commit action is selected.
struct BinRegStat {
    long double origin = 0.0L;
    long double mean_offset = 0.0L;
    long double loss = 0.0L;
};

struct FeatureContext {
    int feature = -1;
    std::vector<double> thresholds;
    std::shared_ptr<const std::vector<std::int32_t>> parent_ids;
    std::vector<std::uint32_t> bins;
    std::vector<std::size_t> bin_sizes;
    std::vector<int> bin_counts;            // hard clf: flat [n_bins * total_classes_]
    std::vector<double> bin_prob_sums;      // soft y_probs: flat [n_bins * total_classes_]
    std::vector<double> bin_irr_entropy;    // soft y_probs: [n_bins]
    std::vector<BinRegStat> bin_stats;      // reg: flat [n_bins * n_outputs_] (size from bin_sizes)
    std::shared_ptr<const FeatureOrders> orders;
};

struct SideSummary {
    std::size_t size = 0;
    double leaf_error = 0.0;
    double prediction = 0.0;
    std::vector<double> predictions;  // populated only when n_outputs_ > 1
};

struct Shape {
    std::shared_ptr<const FeatureContext> context;
    std::vector<std::uint8_t> split;
    std::vector<int> change_points;
    SideSummary left, right;
};

// Live AO* states use typed integer handles rather than pointers. Slots are
// reclaimed as soon as equality pruning removes an action; cache entries never
// contain one of these handles.
constexpr std::uint32_t kInvalidSlot = std::numeric_limits<std::uint32_t>::max();
struct DataId { std::uint32_t slot = kInvalidSlot; };
struct ShapeId { std::uint32_t slot = kInvalidSlot; };
struct CommitId { std::uint32_t slot = kInvalidSlot; };

enum class AoKind : std::uint8_t { none, data, shape, commit };
struct AoRef {
    AoKind kind = AoKind::none;
    std::uint32_t slot = kInvalidSlot;
};

struct ShapeEdge {
    ShapeId child;
    bool active = true;
};

struct AoDataState {
    std::shared_ptr<const std::vector<std::int32_t>> ids;
    KeyPtr key;  // null when the cache is off
    std::shared_ptr<const FeatureOrders> orders;
    int depth = 0;
    AoRef parent;
    double leaf_error = 0.0;
    double leaf_prediction = 0.0;
    std::vector<double> leaf_predictions;  // populated only when n_outputs_ > 1
    double dual = 0.0;
    double primal = 0.0;
    double heuristic = 0.0;
    double cache_floor = 0.0;
    bool expanded = false;
    bool solved = false;
    bool cart_complete = false;
    bool cart_legal = false;
    bool cart_completed = false;
    double cart_cost = std::numeric_limits<double>::infinity();
    bool contexts_ready = false;
    bool has_cached_root_split = false;
    Split cached_root_split;
    std::vector<std::shared_ptr<const FeatureContext>> contexts;
    std::vector<ShapeEdge> actions;
    ShapeId best_shape;
    std::shared_ptr<const Tree> cached_solution;
};

struct AoShapeState {
    Shape shape;
    KeyPtr parent_key;
    int depth = 0;
    AoRef parent;
    double dual = 0.0;
    double primal = 0.0;
    double heuristic = 0.0;
    double commit_heuristic = 0.0;
    std::size_t cache_version = 0;
    double cache_floor = 0.0;
    bool expanded = false;
    bool solved = false;
    CommitId commit;
    bool commit_active = false;
    std::vector<ShapeEdge> refinements;
    ShapeId best_refinement;
    bool best_is_commit = true;
    std::shared_ptr<const Tree> cached_solution;
};

struct AoCommitState {
    Shape shape;
    int child_depth = 0;
    ShapeId parent;
    double dual = 0.0;
    double primal = 0.0;
    double heuristic = 0.0;
    bool expanded = false;
    bool solved = false;
    bool choose_left_next = true;
    DataId left, right;
};

struct CacheEntry {
    double dual = 0.0;
    double heuristic = 0.0;
    bool solved = false;
    double primal = std::numeric_limits<double>::infinity();
    std::shared_ptr<const Tree> optimal_action;
    Split root_split;  // populated when a depth >= 1 rollout computed best_split
};

struct DatasetKey {
    static constexpr std::size_t kInlineWords = 8;  // 512 samples inline (0 heap alloc)
    std::uint64_t inline_words[kInlineWords]{};
    std::vector<std::uint64_t> heap_words;
    std::size_t n_words = 0;
    std::size_t hash = 0;

    bool uses_inline() const noexcept { return n_words <= kInlineWords; }
    const std::uint64_t* words() const noexcept {
        return uses_inline() ? inline_words : heap_words.data();
    }
    bool operator==(const DatasetKey& other) const noexcept {
        if (hash != other.hash || n_words != other.n_words) return false;
        return std::memcmp(words(), other.words(), n_words * sizeof(std::uint64_t)) == 0;
    }
};

struct DatasetKeyHash {
    std::size_t operator()(const DatasetKey& key) const { return key.hash; }
};

struct ShapeSwitchpointKey {
    std::uint64_t mask = 0;
    std::vector<int> overflow;  // populated only when n_bins > 64

    bool operator==(const ShapeSwitchpointKey& other) const {
        return mask == other.mask && overflow == other.overflow;
    }
};

struct ShapeSwitchpointKeyHash {
    std::size_t operator()(const ShapeSwitchpointKey& key) const noexcept {
        if (key.overflow.empty()) return std::hash<std::uint64_t>{}(key.mask);
        std::size_t h = 0x9e3779b97f4a7c15ULL;
        for (int p : key.overflow) {
            h ^= std::hash<int>{}(p) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return h;
    }
};

inline ShapeSwitchpointKey make_switchpoint_key(const std::vector<int>& change_points,
                                                std::size_t n_bins) {
    ShapeSwitchpointKey key;
    if (n_bins <= 64) {
        std::uint64_t mask = 0;
        for (int p : change_points) mask |= (std::uint64_t{1} << static_cast<unsigned>(p));
        key.mask = mask;
    } else {
        key.overflow = change_points;
    }
    return key;
}

// Multi-level Data state cache: depth -> dataset_size -> dataset_bitmap.
// Stores both unsolved (dual, heuristic) bounds and solved (primal, optimal_action)
// immutable Tree solutions. Outer depth levels are lazily allocated on first store.
// All peek* methods are strictly const and thread-safe for concurrent reads.
class SubproblemCache {
public:
    void reset(int max_depth, std::size_t n_samples, bool enabled) {
        levels_.clear();
        enabled_ = enabled;
        n_samples_ = n_samples;
        hits_ = stores_ = 0;
        if (enabled && max_depth >= 0) {
            levels_.resize(static_cast<std::size_t>(max_depth) + 1);
        }
    }

    void clear() noexcept {
        levels_.clear();
        levels_.shrink_to_fit();
    }

    // Keyed variants: `key` is make_key(ids) for a sample set of `size` members.
    const CacheEntry* peek_key_ptr(const DatasetKey& key, std::size_t size, int depth) const {
        if (!enabled_ || depth < 0 || static_cast<std::size_t>(depth) >= levels_.size())
            return nullptr;
        const auto& by_size = levels_[static_cast<std::size_t>(depth)];
        if (size >= by_size.size()) return nullptr;
        const auto& bucket = by_size[size];
        if (bucket.empty()) return nullptr;
        const auto found = bucket.find(key);
        if (found == bucket.end()) return nullptr;
        return &found->second;
    }

    const CacheEntry* lookup_key_ptr(const DatasetKey& key, std::size_t size, int depth) {
        const CacheEntry* entry = peek_key_ptr(key, size, depth);
        if (entry) ++hits_;
        return entry;
    }

    void record_hits(std::size_t count) { hits_ += count; }

    bool store_cart_if_absent_key(const DatasetKey& key, std::size_t size,
                                  int depth, double dual, double heuristic,
                                  const Split& root_split = {}) {
        if (!enabled_ || depth < 0 || static_cast<std::size_t>(depth) >= levels_.size()
            || size > n_samples_) return false;
        auto& bucket = ensure_bucket(depth, size);
        if (bucket.find(key) != bucket.end()) return false;
        bucket.emplace(key, CacheEntry{dual, heuristic, false,
                                       std::numeric_limits<double>::infinity(), {}, root_split});
        ++stores_;
        return true;
    }

    DatasetKey make_key(const std::int32_t* ids, std::size_t count, std::size_t n_samples) const {
        DatasetKey key;
        const std::size_t n_words = (n_samples + 63) / 64;
        key.n_words = n_words;
        std::uint64_t* w = nullptr;
        if (n_words <= DatasetKey::kInlineWords) {
            std::memset(key.inline_words, 0, n_words * sizeof(std::uint64_t));
            w = key.inline_words;
        } else {
            key.heap_words.assign(n_words, 0);
            w = key.heap_words.data();
        }
        for (std::size_t i = 0; i < count; ++i) {
            const auto index = static_cast<std::size_t>(ids[i]);
            w[index >> 6] |= std::uint64_t{1} << (index & 63U);
        }
        std::size_t h = 0;
        for (std::size_t i = 0; i < n_words; ++i) {
            h ^= std::hash<std::uint64_t>{}(
                w[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
        }
        key.hash = h;
        return key;
    }

    DatasetKey make_key(const std::vector<std::int32_t>& ids, std::size_t n_samples) const {
        return make_key(ids.data(), ids.size(), n_samples);
    }

    bool store_search_key(const DatasetKey& key, std::size_t size,
                          int depth, double dual, double heuristic) {
        if (!enabled_ || depth < 0 || static_cast<std::size_t>(depth) >= levels_.size()
            || size > n_samples_) return false;
        auto& bucket = ensure_bucket(depth, size);
        const auto found = bucket.find(key);
        if (found == bucket.end()) {
            bucket.emplace(key, CacheEntry{dual, heuristic, false,
                                           std::numeric_limits<double>::infinity(), {}});
            ++stores_;
            return true;
        }
        if (found->second.solved) return false;
        const double old_dual = found->second.dual;
        const double old_heuristic = found->second.heuristic;
        found->second.dual = std::max(old_dual, dual);
        found->second.heuristic = heuristic;
        if (found->second.dual != old_dual || old_heuristic != heuristic) ++stores_;
        return found->second.dual != old_dual || old_heuristic != heuristic;
    }

    bool store_solved_key(const DatasetKey& key, std::size_t size, int depth,
                          double primal, double heuristic,
                          std::shared_ptr<const Tree> optimal_action) {
        if (!enabled_ || depth < 0 || static_cast<std::size_t>(depth) >= levels_.size()
            || size > n_samples_ || !optimal_action) return false;
        auto& bucket = ensure_bucket(depth, size);
        const auto found = bucket.find(key);
        if (found == bucket.end()) {
            bucket.emplace(key, CacheEntry{primal, heuristic, true, primal,
                                           std::move(optimal_action)});
            ++stores_;
            return true;
        }
        if (found->second.solved) return false;
        found->second.dual = primal;
        found->second.heuristic = heuristic;
        found->second.solved = true;
        found->second.primal = primal;
        found->second.optimal_action = std::move(optimal_action);
        ++stores_;
        return true;
    }

    std::size_t hits() const { return hits_; }
    std::size_t stores() const { return stores_; }

private:
    using Bucket = std::unordered_map<DatasetKey, CacheEntry, DatasetKeyHash>;

    Bucket& ensure_bucket(int depth, std::size_t size) {
        auto& by_size = levels_[static_cast<std::size_t>(depth)];
        if (by_size.empty()) by_size.resize(n_samples_ + 1);
        return by_size[size];
    }

    // levels_[depth][dataset_size] -> unordered_map<DatasetKey, CacheEntry>
    std::vector<std::vector<Bucket>> levels_;
    bool enabled_ = false;
    std::size_t n_samples_ = 0;
    std::size_t hits_ = 0;
    std::size_t stores_ = 0;
};

// Multi-level Shape function state cache:
//   depth -> dataset_size -> feature -> dataset_bitmap -> switchpoint_set.
// Outer levels are lazily allocated on first store so memory stays tiny.
// peek() is strictly const and thread-safe for concurrent reads inside parallel_for.
class ShapeStateCache {
public:
    void reset(int max_depth, std::size_t n_samples, std::size_t n_features, bool enabled) {
        levels_.clear();
        enabled_ = enabled;
        n_samples_ = n_samples;
        n_features_ = n_features;
        if (enabled && max_depth >= 0) {
            levels_.resize(static_cast<std::size_t>(max_depth) + 1);
        }
    }

    void clear() noexcept {
        levels_.clear();
        levels_.shrink_to_fit();
    }

    std::optional<CacheEntry> peek(int depth, std::size_t size, int feature,
                                   const DatasetKey& dataset_key,
                                   const ShapeSwitchpointKey& sp_key) const {
        if (!enabled_ || depth < 0 || static_cast<std::size_t>(depth) >= levels_.size())
            return std::nullopt;
        const auto& by_size = levels_[static_cast<std::size_t>(depth)];
        if (size >= by_size.size()) return std::nullopt;
        const auto& by_feature = by_size[size];
        if (feature < 0 || static_cast<std::size_t>(feature) >= by_feature.size())
            return std::nullopt;
        const auto& by_dataset = by_feature[static_cast<std::size_t>(feature)];
        if (by_dataset.empty()) return std::nullopt;
        const auto ds_it = by_dataset.find(dataset_key);
        if (ds_it == by_dataset.end()) return std::nullopt;
        const auto sp_it = ds_it->second.find(sp_key);
        if (sp_it == ds_it->second.end()) return std::nullopt;
        return sp_it->second;
    }

    bool store_solved(int depth, std::size_t size, int feature,
                      const DatasetKey& dataset_key, const ShapeSwitchpointKey& sp_key,
                      double primal, double heuristic,
                      std::shared_ptr<const Tree> optimal_action) {
        if (!enabled_ || depth < 0 || static_cast<std::size_t>(depth) >= levels_.size()
            || size > n_samples_ || feature < 0
            || static_cast<std::size_t>(feature) >= n_features_
            || !optimal_action) return false;
        auto& sp_map = ensure_dataset_map(depth, size, feature)[dataset_key];
        const auto found = sp_map.find(sp_key);
        if (found == sp_map.end()) {
            sp_map.emplace(sp_key, CacheEntry{primal, heuristic, true, primal,
                                              std::move(optimal_action)});
            return true;
        }
        if (found->second.solved) return false;
        found->second.dual = primal;
        found->second.heuristic = heuristic;
        found->second.solved = true;
        found->second.primal = primal;
        found->second.optimal_action = std::move(optimal_action);
        return true;
    }

private:
    using SwitchpointMap = std::unordered_map<ShapeSwitchpointKey, CacheEntry, ShapeSwitchpointKeyHash>;
    using DatasetMap = std::unordered_map<DatasetKey, SwitchpointMap, DatasetKeyHash>;

    DatasetMap& ensure_dataset_map(int depth, std::size_t size, int feature) {
        auto& by_size = levels_[static_cast<std::size_t>(depth)];
        if (by_size.empty()) by_size.resize(n_samples_ + 1);
        auto& by_feature = by_size[size];
        if (by_feature.empty()) by_feature.resize(n_features_);
        return by_feature[static_cast<std::size_t>(feature)];
    }

    // levels_[depth][dataset_size][feature] -> unordered_map<DatasetKey, unordered_map<ShapeSwitchpointKey, CacheEntry>>
    std::vector<std::vector<std::vector<DatasetMap>>> levels_;
    bool enabled_ = false;
    std::size_t n_samples_ = 0;
    std::size_t n_features_ = 0;
};

inline double xlogx(double x) noexcept {
    return x > 0.0 ? x * std::log(x) : 0.0;
}

static constexpr std::size_t sat_mul(std::size_t a, std::size_t b) noexcept {
    return (a == 0 || b == 0) ? 0
        : (a > std::numeric_limits<std::size_t>::max() / b
               ? std::numeric_limits<std::size_t>::max()
               : a * b);
}

template <typename T>
std::int32_t majority_range(const T* counts, std::size_t k) {
    std::int32_t label = 0;
    for (std::size_t c = 1; c < k; ++c)
        if (counts[c] > counts[label]) label = static_cast<std::int32_t>(c);
    return label;
}

class WorkerRuntime {
public:
    // Lock-free epoch-gated pool with zero per-call heap allocations.
    // epoch_and_workers_ packs [48-bit epoch | 16-bit active_workers]:
    //   even epoch -> idle (call_ is owned exclusively by the caller)
    //   odd  epoch -> active (call_ is immutable; workers CAS active_workers+1 to enter)
    // Once call_.done == count, the caller advances epoch to even (closing the gate) and waits
    // only for workers that actually entered consume() — never for sleeping/unscheduled workers.
    static constexpr std::size_t kChunksPerWorker = 4;
    static constexpr int kSpinIters = 16'384;
    static constexpr std::size_t kMaxSpinners = 7;

    explicit WorkerRuntime(std::size_t thread_count)
        : worker_count_(thread_count > 1 ? thread_count - 1 : 0) {
        workers_.reserve(worker_count_);
        try {
            for (std::size_t index = 0; index < worker_count_; ++index)
                workers_.emplace_back([this] { worker_loop(); });
        } catch (...) {
            shutdown();
            throw;
        }
    }

    ~WorkerRuntime() { shutdown(); }

    WorkerRuntime(const WorkerRuntime&) = delete;
    WorkerRuntime& operator=(const WorkerRuntime&) = delete;

    bool parallel() const noexcept { return worker_count_ > 0 && consuming_ != this; }

    template <class Task>
    void parallel_for(std::size_t count, Task&& task,
                      std::size_t max_workers = std::numeric_limits<std::size_t>::max()) {
        if (count == 0) return;
        if (!parallel() || count == 1 || max_workers == 0) {
            for (std::size_t index = 0; index < count; ++index) task(index);
            return;
        }
        using DecayTask = std::remove_reference_t<Task>;
        void* const ctx = static_cast<void*>(std::addressof(task));
        auto thunk = [](void* ptr, std::size_t index) {
            (*static_cast<DecayTask*>(ptr))(index);
        };
        parallel_for_impl(count, ctx, thunk, max_workers);
    }

private:
    static inline void cpu_relax() noexcept {
#if defined(_MSC_VER)
        YieldProcessor();
#elif defined(__aarch64__) || defined(__arm64__)
        asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }

    struct alignas(64) CallState {
        void (*fn)(void*, std::size_t) = nullptr;
        void* ctx = nullptr;
        std::size_t count = 0;
        std::size_t chunk = 1;
        alignas(64) std::atomic<std::size_t> next{0};
        alignas(64) std::atomic<std::size_t> done{0};
        std::atomic<bool> failed{false};
        std::exception_ptr error;
        std::mutex error_mutex;
    };

    class ConsumptionGuard {
    public:
        explicit ConsumptionGuard(const WorkerRuntime* runtime) noexcept
            : previous_(consuming_) { consuming_ = runtime; }
        ~ConsumptionGuard() noexcept { consuming_ = previous_; }

    private:
        const WorkerRuntime* previous_;
    };

    void shutdown() noexcept {
        {
            std::lock_guard<std::mutex> lock(sleep_mutex_);
            stopping_.store(true, std::memory_order_seq_cst);
        }
        sleep_cv_.notify_all();
        for (auto& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
    }

    void parallel_for_impl(std::size_t count, void* ctx, void (*fn)(void*, std::size_t),
                           std::size_t max_workers) {
        const std::size_t target_workers = std::min({worker_count_, count - 1, max_workers});
        call_.fn = fn;
        call_.ctx = ctx;
        call_.count = count;
        call_.chunk = std::max<std::size_t>(
            1, count / (kChunksPerWorker * (target_workers + 1)));
        call_.next.store(0, std::memory_order_relaxed);
        call_.done.store(0, std::memory_order_relaxed);
        call_.failed.store(false, std::memory_order_relaxed);
        call_.error = nullptr;

        const std::uint64_t active_epoch = (++generation_ << 1) | 1ULL;
        epoch_and_workers_.store(active_epoch << 16, std::memory_order_seq_cst);

        const std::size_t sleeping = sleeping_count_.load(std::memory_order_seq_cst);
        const std::size_t awake = worker_count_ > sleeping ? worker_count_ - sleeping : 0;
        if (target_workers > awake) {
            const std::size_t to_wake = std::min(sleeping, target_workers - awake);
            std::lock_guard<std::mutex> lock(sleep_mutex_);
            if (to_wake >= sleeping) {
                sleep_cv_.notify_all();
            } else {
                for (std::size_t i = 0; i < to_wake; ++i) sleep_cv_.notify_one();
            }
        }

        consume();

        int spin = 0;
        while (call_.done.load(std::memory_order_acquire) < count) {
            if (++spin < 4096) cpu_relax();
            else std::this_thread::yield();
        }

        // Advance epoch from odd (2g+1) to even (2g+2), closing the gate to late workers.
        epoch_and_workers_.fetch_add(1ULL << 16, std::memory_order_acq_rel);

        // Wait for any workers that already entered consume() to exit before reusing/destroying call_.
        spin = 0;
        while ((epoch_and_workers_.load(std::memory_order_acquire) & 0xFFFFULL) != 0) {
            if (++spin < 4096) cpu_relax();
            else std::this_thread::yield();
        }

        if (call_.failed.load(std::memory_order_acquire)) {
            std::exception_ptr err = std::move(call_.error);
            call_.error = nullptr;
            std::rethrow_exception(err);
        }
    }

    void consume() {
        ConsumptionGuard guard(this);
        const std::size_t count = call_.count;
        const std::size_t chunk = call_.chunk;
        void (*const fn)(void*, std::size_t) = call_.fn;
        void* const ctx = call_.ctx;
        while (true) {
            const std::size_t begin = call_.next.fetch_add(chunk, std::memory_order_relaxed);
            if (begin >= count) break;
            const std::size_t end = std::min(count, begin + chunk);
            if (!call_.failed.load(std::memory_order_relaxed)) {
                try {
                    for (std::size_t index = begin; index < end; ++index) fn(ctx, index);
                } catch (...) {
                    if (!call_.failed.exchange(true, std::memory_order_acq_rel)) {
                        std::lock_guard<std::mutex> lock(call_.error_mutex);
                        call_.error = std::current_exception();
                    }
                }
            }
            call_.done.fetch_add(end - begin, std::memory_order_release);
        }
    }

    bool try_enter_and_consume(std::uint64_t& seen_epoch) {
        std::uint64_t state = epoch_and_workers_.load(std::memory_order_acquire);
        while (((state >> 16) & 1ULL) == 1ULL && (state >> 16) != seen_epoch) {
            if (epoch_and_workers_.compare_exchange_weak(
                    state, state + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                seen_epoch = state >> 16;
                consume();
                epoch_and_workers_.fetch_sub(1, std::memory_order_release);
                return true;
            }
        }
        return false;
    }

    void worker_loop() {
        std::uint64_t seen_epoch = 0;
        while (true) {
            if (try_enter_and_consume(seen_epoch)) continue;
            if (stopping_.load(std::memory_order_acquire)) return;

            bool got_work = false;
            if (spinners_.fetch_add(1, std::memory_order_relaxed) < kMaxSpinners) {
                for (int spin = 0; spin < kSpinIters; ++spin) {
                    const std::uint64_t e = epoch_and_workers_.load(std::memory_order_acquire) >> 16;
                    if (((e & 1ULL) == 1ULL && e != seen_epoch)
                        || stopping_.load(std::memory_order_acquire)) {
                        got_work = true;
                        break;
                    }
                    cpu_relax();
                }
            }
            spinners_.fetch_sub(1, std::memory_order_relaxed);
            if (got_work) continue;

            std::unique_lock<std::mutex> lock(sleep_mutex_);
            sleeping_count_.fetch_add(1, std::memory_order_seq_cst);
            sleep_cv_.wait(lock, [this, seen_epoch] {
                if (stopping_.load(std::memory_order_seq_cst)) return true;
                const std::uint64_t e = epoch_and_workers_.load(std::memory_order_seq_cst) >> 16;
                return (e & 1ULL) == 1ULL && e != seen_epoch;
            });
            sleeping_count_.fetch_sub(1, std::memory_order_relaxed);
            if (stopping_.load(std::memory_order_acquire)) return;
        }
    }

    std::size_t worker_count_ = 0;
    std::vector<std::thread> workers_;
    CallState call_;
    alignas(64) std::atomic<std::uint64_t> epoch_and_workers_{0};
    std::uint64_t generation_ = 0;
    alignas(64) std::atomic<std::size_t> spinners_{0};
    std::atomic<std::size_t> sleeping_count_{0};
    std::atomic<bool> stopping_{false};
    std::mutex sleep_mutex_;
    std::condition_variable sleep_cv_;
    static thread_local const WorkerRuntime* consuming_;
};

thread_local const WorkerRuntime* WorkerRuntime::consuming_ = nullptr;

class LeafEngine {
public:
    void fit(const py::array_t<double, py::array::c_style>& X,
             const py::array_t<double, py::array::c_style>& y, bool regression,
             int max_depth, double lambda, double alpha, int max_order,
             const std::vector<int>& candidate_counts, double time_limit_seconds, bool use_cache,
             int max_iter, bool terminated_by_memory, std::int64_t memory_byte_limit,
             const std::vector<std::string>& feature_names, int n_jobs,
             bool univariate_discretizer = false,
             const std::string& criterion = "",
             const std::vector<int>& n_classes_per_output = {},
             bool y_is_probs = false) {
        const auto fit_started = std::chrono::steady_clock::now();
        const auto x_info = X.request();
        const auto y_info = y.request();
        if (x_info.ndim != 2 || (y_info.ndim != 1 && y_info.ndim != 2)
            || x_info.shape[0] != y_info.shape[0]
            || x_info.shape[0] == 0 || x_info.shape[0] > std::numeric_limits<std::int32_t>::max())
            throw std::invalid_argument("invalid training dimensions");
        if (y_info.ndim == 2 && y_info.shape[1] < 1)
            throw std::invalid_argument("y must have at least one column");
        if (max_depth < 0 || max_order < 1 || candidate_counts.empty()
            || std::any_of(candidate_counts.begin(), candidate_counts.end(), [](int value) { return value < 1; })
            || !std::isfinite(lambda) || lambda < 0.0
            || !std::isfinite(alpha) || alpha < 0.0
            || !std::isfinite(time_limit_seconds) || time_limit_seconds <= 0.0
            || max_iter < -1 || n_jobs == 0 || n_jobs < -1)
            throw std::invalid_argument("invalid native training options");

        // Validate criterion and y_is_probs before mutating model state.
        Criterion new_criterion = Criterion::Misclassification;
        if (regression) {
            if (!criterion.empty() && criterion != "squared_error")
                throw std::invalid_argument("unsupported regression criterion: " + criterion);
            if (y_is_probs)
                throw std::invalid_argument("y_is_probs is not valid for regression");
            if (!n_classes_per_output.empty())
                throw std::invalid_argument("n_classes_per_output must be empty for regression");
            new_criterion = Criterion::SquaredError;
        } else {
            if (criterion.empty() || criterion == "misclassification") {
                new_criterion = Criterion::Misclassification;
            } else if (criterion == "log_loss") {
                new_criterion = Criterion::LogLoss;
            } else {
                throw std::invalid_argument("unsupported classification criterion: " + criterion);
            }
            if (y_is_probs && new_criterion != Criterion::LogLoss)
                throw std::invalid_argument("y_is_probs is only valid when criterion == 'log_loss'");
        }

        const auto n_rows = static_cast<std::size_t>(x_info.shape[0]);
        const auto n_feats = static_cast<std::size_t>(x_info.shape[1]);
        if (feature_names.size() != n_feats)
            throw std::invalid_argument("feature names must match the feature count");

        std::size_t new_n_outputs = 1;
        std::size_t new_total_classes = 0;
        std::vector<std::size_t> new_k_per_output;
        std::vector<std::size_t> new_offsets;
        std::vector<double> new_targets;
        std::vector<std::int32_t> new_y;
        std::vector<double> new_y_probs;
        std::vector<double> new_sample_irr;
        std::vector<double> new_xlogx_lut;
        std::vector<double> new_xlogx_diff_lut;
        double new_root_irr = 0.0;

        if (y_is_probs) {
            if (y_info.ndim != 2)
                throw std::invalid_argument("y must be 2-D when y_is_probs is true");
            if (n_classes_per_output.empty())
                throw std::invalid_argument("n_classes_per_output is required when y_is_probs is true");
            new_n_outputs = n_classes_per_output.size();
            new_k_per_output.reserve(new_n_outputs);
            new_offsets.reserve(new_n_outputs + 1);
            new_offsets.push_back(0);
            for (const int k : n_classes_per_output) {
                if (k < 2)
                    throw std::invalid_argument("each entry of n_classes_per_output must be >= 2 when y_is_probs is true");
                const auto ku = static_cast<std::size_t>(k);
                new_k_per_output.push_back(ku);
                new_total_classes += ku;
                new_offsets.push_back(new_total_classes);
            }
            if (static_cast<std::size_t>(y_info.shape[1]) != new_total_classes)
                throw std::invalid_argument("sum of n_classes_per_output must equal y.shape[1]");

            const auto y2 = y.unchecked<2>();
            new_y_probs.resize(n_rows * new_total_classes);
            new_sample_irr.assign(n_rows, 0.0);
            const double inv_m = 1.0 / static_cast<double>(new_n_outputs);
            for (std::size_t row = 0; row < n_rows; ++row) {
                const auto r = static_cast<py::ssize_t>(row);
                double row_h = 0.0;
                for (std::size_t o = 0; o < new_n_outputs; ++o) {
                    const std::size_t off = new_offsets[o];
                    const std::size_t k = new_k_per_output[o];
                    double row_sum = 0.0;
                    for (std::size_t c = 0; c < k; ++c) {
                        const double p = y2(r, static_cast<py::ssize_t>(off + c));
                        if (!std::isfinite(p) || p < 0.0)
                            throw std::invalid_argument("y_probs must contain finite non-negative values");
                        new_y_probs[row * new_total_classes + off + c] = p;
                        row_sum += p;
                    }
                    if (!std::isfinite(row_sum) || std::abs(row_sum - 1.0) > 1e-4)
                        throw std::invalid_argument("each output row of y_probs must sum to 1 (within 1e-4)");
                    if (std::abs(row_sum - 1.0) > 1e-15) {
                        const double inv_sum = 1.0 / row_sum;
                        for (std::size_t c = 0; c < k; ++c)
                            new_y_probs[row * new_total_classes + off + c] *= inv_sum;
                    }
                    double out_h = 0.0;
                    for (std::size_t c = 0; c < k; ++c) {
                        const double p = new_y_probs[row * new_total_classes + off + c];
                        if (p > 0.0) out_h -= p * std::log(p);
                    }
                    row_h += out_h;
                }
                const double h_i = row_h * inv_m;
                new_sample_irr[row] = h_i;
                new_root_irr += h_i;
            }
        } else if (regression) {
            new_n_outputs = (y_info.ndim == 1) ? 1 : static_cast<std::size_t>(y_info.shape[1]);
            new_targets.resize(n_rows * new_n_outputs);
            std::vector<SquaredError> target_stats(new_n_outputs);
            if (y_info.ndim == 1) {
                const auto labels = y.unchecked<1>();
                for (std::size_t row = 0; row < n_rows; ++row) {
                    const double target = labels(static_cast<py::ssize_t>(row));
                    if (!std::isfinite(target))
                        throw std::invalid_argument("y must contain only finite values");
                    new_targets[row] = target;
                    target_stats[0].add(target);
                }
            } else {
                const auto labels = y.unchecked<2>();
                for (std::size_t row = 0; row < n_rows; ++row) {
                    const auto r = static_cast<py::ssize_t>(row);
                    for (std::size_t o = 0; o < new_n_outputs; ++o) {
                        const double target = labels(r, static_cast<py::ssize_t>(o));
                        if (!std::isfinite(target))
                            throw std::invalid_argument("y must contain only finite values");
                        new_targets[row * new_n_outputs + o] = target;
                        target_stats[o].add(target);
                    }
                }
            }
            for (std::size_t o = 0; o < new_n_outputs; ++o) {
                if (!std::isfinite(target_stats[o].squared_error()))
                    throw std::invalid_argument("squared error exceeds the supported numeric range");
            }
        } else {
            new_n_outputs = (y_info.ndim == 1) ? 1 : static_cast<std::size_t>(y_info.shape[1]);
            const bool has_explicit_k = !n_classes_per_output.empty();
            if (has_explicit_k) {
                if (n_classes_per_output.size() != new_n_outputs)
                    throw std::invalid_argument("n_classes_per_output length must match the number of outputs");
                new_k_per_output.reserve(new_n_outputs);
                for (const int k : n_classes_per_output) {
                    if (k < 1)
                        throw std::invalid_argument("each entry of n_classes_per_output must be >= 1");
                    new_k_per_output.push_back(static_cast<std::size_t>(k));
                }
            } else {
                new_k_per_output.assign(new_n_outputs, 0);
            }
            new_y.resize(n_rows * new_n_outputs);
            auto validate_label = [&](double target, std::size_t o) -> std::int32_t {
                if (!std::isfinite(target))
                    throw std::invalid_argument("y must contain only finite values");
                if (target < 0.0 || std::trunc(target) != target)
                    throw std::invalid_argument("y must contain dense non-negative class IDs");
                if (has_explicit_k) {
                    if (target >= static_cast<double>(new_k_per_output[o]))
                        throw std::invalid_argument("y contains class ID >= n_classes_per_output");
                } else {
                    if (target >= static_cast<double>(n_rows))
                        throw std::invalid_argument("y must contain dense non-negative class IDs");
                    new_k_per_output[o] = std::max(
                        new_k_per_output[o], static_cast<std::size_t>(target) + 1);
                }
                return static_cast<std::int32_t>(target);
            };
            if (y_info.ndim == 1) {
                const auto labels = y.unchecked<1>();
                for (std::size_t row = 0; row < n_rows; ++row)
                    new_y[row] = validate_label(labels(static_cast<py::ssize_t>(row)), 0);
            } else {
                const auto labels = y.unchecked<2>();
                for (std::size_t row = 0; row < n_rows; ++row) {
                    const auto r = static_cast<py::ssize_t>(row);
                    for (std::size_t o = 0; o < new_n_outputs; ++o)
                        new_y[row * new_n_outputs + o] =
                            validate_label(labels(r, static_cast<py::ssize_t>(o)), o);
                }
            }
            new_offsets.reserve(new_n_outputs + 1);
            new_offsets.push_back(0);
            for (const std::size_t k : new_k_per_output) {
                new_total_classes += k;
                new_offsets.push_back(new_total_classes);
            }
        }

        const auto x = X.unchecked<2>();
        std::vector<double> new_xt(n_rows * n_feats, 0.0);
        for (std::size_t row = 0; row < n_rows; ++row) {
            const auto r = static_cast<py::ssize_t>(row);
            for (std::size_t feature = 0; feature < n_feats; ++feature) {
                const double value = x(r, static_cast<py::ssize_t>(feature));
                if (!std::isfinite(value))
                    throw std::invalid_argument("X must contain only finite values");
                new_xt[feature * n_rows + row] = value;
            }
        }

        if (new_criterion == Criterion::LogLoss) {
            new_xlogx_lut.resize(n_rows + 1);
            new_xlogx_lut[0] = 0.0;
            for (std::size_t k = 1; k <= n_rows; ++k)
                new_xlogx_lut[k] = static_cast<double>(k) * std::log(static_cast<double>(k));
            new_xlogx_diff_lut.resize(n_rows);
            for (std::size_t k = 0; k < n_rows; ++k)
                new_xlogx_diff_lut[k] = new_xlogx_lut[k + 1] - new_xlogx_lut[k];
        }

        // Pre-offset multi-output hard class IDs so all flat [total_classes_] loops
        // skip loading output_offsets_[o] and adding it per sample.
        if (!regression && !y_is_probs && new_n_outputs > 1) {
            for (std::size_t row = 0; row < n_rows; ++row) {
                std::int32_t* yr = new_y.data() + row * new_n_outputs;
                for (std::size_t o = 0; o < new_n_outputs; ++o)
                    yr[o] += static_cast<std::int32_t>(new_offsets[o]);
            }
        }

        // Commit validated inputs.
        n_samples_ = n_rows;
        n_features_ = n_feats;
        xt_ = std::move(new_xt);
        regression_ = regression;
        criterion_ = new_criterion;
        y_is_probs_ = y_is_probs;
        n_outputs_ = new_n_outputs;
        inv_n_outputs_ = 1.0 / static_cast<double>(n_outputs_);
        total_classes_ = new_total_classes;
        n_classes_per_output_ = std::move(new_k_per_output);
        output_offsets_ = std::move(new_offsets);
        n_classes_ = (!regression_ && !n_classes_per_output_.empty())
            ? n_classes_per_output_[0] : 0;
        y_ = std::move(new_y);
        targets_ = std::move(new_targets);
        y_probs_ = std::move(new_y_probs);
        sample_irr_entropy_ = std::move(new_sample_irr);
        xlogx_lut_ = std::move(new_xlogx_lut);
        xlogx_diff_lut_ = std::move(new_xlogx_diff_lut);
        root_irr_entropy_ = new_root_irr;
        lambda_ = lambda;
        alpha_ = alpha;
        time_limit_seconds_ = time_limit_seconds;
        use_cache_ = use_cache;
        univariate_discretizer_ = univariate_discretizer;
        max_depth_ = max_depth;
        candidate_counts_ = candidate_counts;
        max_order_ = max_order;
        max_iter_ = max_iter;
        iterations_run_ = 0;
        history_.clear();
        terminated_by_memory_ = terminated_by_memory;
        cancellation_requested_.store(terminated_by_memory, std::memory_order_relaxed);
        memory_stop_requested_.store(terminated_by_memory, std::memory_order_relaxed);
        memory_byte_limit_ = memory_byte_limit;
        feature_names_ = feature_names;
        preprocessing_time_ = postprocessing_time_ = cart_heuristic_time_ = 0.0;
        cart_reconstructions_ = complete_cart_rollouts_ = hybrid_cart_rollouts_ = 0;
        cache_hits_ = cache_stores_ = 0;
        data_solution_cache_hits_ = shape_solution_cache_hits_ = 0;
        parallel_candidate_batches_started_ = parallel_candidate_batches_published_ = 0;
        retained_order_entries_ = 0;
        retained_order_sets_ = 0;
        const std::size_t available_threads = n_jobs == -1
            ? std::max(1U, std::thread::hardware_concurrency())
            : static_cast<std::size_t>(n_jobs);
        const std::size_t thread_count = std::max<std::size_t>(1, available_threads);
        predict_threads_ = thread_count;

        // Everything reachable from here owns native copies; Python may run while fit blocks.
        py::gil_scoped_release release;
        WorkerRuntime runtime(thread_count);
        worker_runtime_ = &runtime;
        try {
            cache_.reset(max_depth_, n_samples_, use_cache_);
            shape_cache_.reset(max_depth_, n_samples_, n_features_, use_cache_ && max_order_ > 1);
            presort();
            std::vector<std::int32_t> root(n_samples_);
            for (std::size_t row = 0; row < n_samples_; ++row)
                root[row] = static_cast<std::int32_t>(row);
            preprocessing_time_ = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - fit_started).count();
            search_started_ = std::chrono::steady_clock::now();
            using Clock = std::chrono::steady_clock;
            const std::chrono::duration<double> limit(time_limit_seconds_);
            search_deadline_ = limit < Clock::time_point::max() - search_started_
                ? search_started_ + std::chrono::duration_cast<Clock::duration>(limit)
                : Clock::time_point::max();
            const DataId root_id = solve_ao(root, max_depth);
            search_time_ = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - search_started_).count();
            {
                const auto& root_node = data(root_id);
                root_cart_completed_ = root_node.cart_completed;
                primal_ = root_node.primal;
                dual_ = root_node.dual;
                solved_ = root_node.solved;
            }
            const auto postprocess_started = std::chrono::steady_clock::now();
            tree_ = reconstruct_ao_data(root_id);
            if (tree_.cost != primal_)
                throw std::logic_error("reconstructed incumbent changed the certified objective");
            const auto export_index = compute_export_stats(root);
            compile_flat_tree(tree_, export_index);
            cache_hits_ = cache_.hits();
            cache_stores_ = cache_.stores();
            postprocessing_time_ = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - postprocess_started).count();
            release_training_memory();
            terminated_by_memory_ = memory_stop_requested_.load(std::memory_order_relaxed);
            fit_time_ = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - fit_started).count();
            fitted_ = true;
        } catch (...) {
            export_stats_.clear();
            release_training_memory();
            worker_runtime_ = nullptr;
            throw;
        }
        worker_runtime_ = nullptr;
    }

    py::array_t<double> predict(const py::array_t<double, py::array::c_style>& X,
                                bool check_finite = true) const {
        return predict_impl<double>(X, check_finite);
    }

    py::array_t<py::ssize_t> predict_class_indices(
        const py::array_t<double, py::array::c_style>& X,
        bool check_finite = true) const {
        require_fitted();
        if (regression_)
            throw std::invalid_argument("predict_class_indices is only available for classifiers");
        return predict_impl<py::ssize_t>(X, check_finite);
    }

    py::object predict_proba(
        const py::array_t<double, py::array::c_style>& X,
        bool check_finite = true) const {
        require_fitted();
        if (regression_)
            throw std::invalid_argument("predict_proba is only available for classifiers");
        if (X.ndim() != 2 || static_cast<std::size_t>(X.shape(1)) != n_features_)
            throw std::invalid_argument("X has invalid prediction dimensions");
        const py::ssize_t n_rows_s = X.shape(0);
        const auto n_rows = static_cast<std::size_t>(n_rows_s);
        const double* x_ptr = X.data();
        std::atomic<bool> non_finite{false};
        const bool all_single_cut = flat_tree_.max_thresholds <= 1;
        auto run_and_check = [&](auto&& fn) {
            auto run_chunk = [&](std::size_t begin, std::size_t end) {
                if (check_finite) {
                    if (all_single_cut) fn(std::true_type{}, std::true_type{}, begin, end);
                    else fn(std::false_type{}, std::true_type{}, begin, end);
                } else {
                    if (all_single_cut) fn(std::true_type{}, std::false_type{}, begin, end);
                    else fn(std::false_type{}, std::false_type{}, begin, end);
                }
            };
            dispatch_predict_chunks(n_rows, run_chunk);
            if (check_finite && non_finite.load(std::memory_order_relaxed))
                throw std::invalid_argument("X must contain only finite values");
        };
        if (n_outputs_ == 1) {
            py::array_t<double> result({n_rows_s, static_cast<py::ssize_t>(n_classes_)});
            double* out_ptr = result.mutable_data();
            run_and_check([&](auto single, auto finite, std::size_t begin, std::size_t end) {
                predict_proba_chunk<decltype(single)::value, decltype(finite)::value>(
                    x_ptr, out_ptr, begin, end, non_finite);
            });
            return result;
        }
        py::list results;
        std::vector<double*> out_ptrs(n_outputs_);
        for (std::size_t o = 0; o < n_outputs_; ++o) {
            py::array_t<double> arr({n_rows_s, static_cast<py::ssize_t>(n_classes_per_output_[o])});
            out_ptrs[o] = arr.mutable_data();
            results.append(std::move(arr));
        }
        run_and_check([&](auto single, auto finite, std::size_t begin, std::size_t end) {
            predict_proba_multi_chunk<decltype(single)::value, decltype(finite)::value>(
                x_ptr, out_ptrs.data(), begin, end, non_finite);
        });
        return results;
    }

    py::list export_tree() const {
        require_fitted();
        py::list result;
        int next_id = 0;
        append_tree(tree_, py::none(), py::none(), 0, next_id, result);
        return result;
    }

    py::dict tree_export() const {
        require_fitted();
        py::dict out;
        out["num_partitions"] = static_cast<std::size_t>(2);
        out["num_nodes"] = export_stats_.size();
        out["root_index"] = static_cast<std::size_t>(0);
        out["num_outputs"] = n_outputs_;
        if (regression_) {
            out["criterion"] = "squared_error";
        } else if (criterion_ == Criterion::LogLoss) {
            out["criterion"] = "log_loss";
        } else {
            out["criterion"] = "misclassification";
        }
        out["input_dtype"] = "float64";
        if (!regression_) {
            py::list num_classes;
            py::list classes_per_output;
            for (const std::size_t k : n_classes_per_output_) {
                num_classes.append(k);
                classes_per_output.append(k);
            }
            out["num_classes"] = num_classes;
            out["classes_per_output"] = classes_per_output;
        }
        py::list nodes;
        std::size_t next_id = 0;
        append_tree_export(tree_, 0, next_id, nodes);
        out["nodes"] = nodes;
        return out;
    }

    double primal() const { require_fitted(); return primal_ + root_irr_entropy_; }
    double dual() const { require_fitted(); return dual_ + root_irr_entropy_; }
    int depth() const { require_fitted(); return tree_depth(tree_); }
    int n_leaves() const { require_fitted(); return leaf_count(tree_); }
    bool solved() const { require_fitted(); return solved_; }
    std::size_t cache_hits() const { require_fitted(); return cache_hits_; }
    std::size_t cache_stores() const { require_fitted(); return cache_stores_; }
    std::size_t data_solution_cache_hits() const {
        require_fitted(); return data_solution_cache_hits_;
    }
    std::size_t shape_solution_cache_hits() const {
        require_fitted(); return shape_solution_cache_hits_;
    }
    bool root_cart_completed() const { require_fitted(); return root_cart_completed_; }
    std::size_t cart_reconstructions() const { require_fitted(); return cart_reconstructions_; }
    std::size_t complete_cart_rollouts() const { require_fitted(); return complete_cart_rollouts_; }
    std::size_t hybrid_cart_rollouts() const { require_fitted(); return hybrid_cart_rollouts_; }
    std::size_t parallel_candidate_batches_started() const {
        require_fitted(); return parallel_candidate_batches_started_;
    }
    std::size_t parallel_candidate_batches_published() const {
        require_fitted(); return parallel_candidate_batches_published_;
    }
    double search_time() const { require_fitted(); return search_time_; }
    double fit_time() const { require_fitted(); return fit_time_; }
    double preprocessing_time() const { require_fitted(); return preprocessing_time_; }
    double postprocessing_time() const { require_fitted(); return postprocessing_time_; }
    double cart_heuristic_time() const { require_fitted(); return cart_heuristic_time_; }
    std::size_t iterations_run() const { require_fitted(); return iterations_run_; }
    bool terminated_by_memory() const { require_fitted(); return terminated_by_memory_; }
    // The history as one (rows, 4) float64 array [iteration, dual, primal, time].
    py::array_t<double> history_array() const {
        require_fitted();
        py::array_t<double> result({static_cast<py::ssize_t>(history_.size()), py::ssize_t{4}});
        auto out = result.mutable_unchecked<2>();
        for (std::size_t row = 0; row < history_.size(); ++row) {
            const auto r = static_cast<py::ssize_t>(row);
            out(r, 0) = static_cast<double>(history_[row].iteration);
            out(r, 1) = history_[row].dual + root_irr_entropy_;
            out(r, 2) = history_[row].primal + root_irr_entropy_;
            out(r, 3) = history_[row].time;
        }
        return result;
    }

private:
    std::uint32_t compile_flat_node(
        const Tree& node,
        const std::unordered_map<const Tree*, std::size_t>& export_index) {
        if (node.feature < 0 || node.children.empty()) {
            const auto idx = static_cast<std::uint32_t>(flat_tree_.nodes.size());
            FlatNode flat;
            flat.threshold_or_pred = node.prediction;
            flat.feature = -1;
            flat.n_thresholds = 0;
            if (n_outputs_ > 1) {
                flat.pred_offset = static_cast<std::uint32_t>(flat_tree_.leaf_preds.size());
                if (node.predictions.size() == n_outputs_) {
                    flat_tree_.leaf_preds.insert(
                        flat_tree_.leaf_preds.end(),
                        node.predictions.begin(), node.predictions.end());
                } else {
                    flat_tree_.leaf_preds.resize(flat_tree_.leaf_preds.size() + n_outputs_, 0.0);
                }
            }
            if (!regression_ && total_classes_ > 0) {
                flat.thresh_offset = static_cast<std::uint32_t>(flat_tree_.leaf_probs.size());
                const auto it = export_index.find(&node);
                const std::vector<double>* counts =
                    (it != export_index.end()) ? &export_stats_[it->second].class_counts : nullptr;
                for (std::size_t o = 0; o < n_outputs_; ++o) {
                    const std::size_t off = output_offsets_[o];
                    const std::size_t k = n_classes_per_output_[o];
                    double total = 0.0;
                    if (counts && counts->size() == total_classes_) {
                        for (std::size_t c = 0; c < k; ++c) total += (*counts)[off + c];
                    }
                    if (total > 0.0) {
                        for (std::size_t c = 0; c < k; ++c)
                            flat_tree_.leaf_probs.push_back((*counts)[off + c] / total);
                    } else {
                        const double pred_val = (n_outputs_ == 1)
                            ? node.prediction
                            : (node.predictions.size() == n_outputs_ ? node.predictions[o] : -1.0);
                        const bool valid_pred = pred_val >= 0.0 && static_cast<std::size_t>(pred_val) < k;
                        const std::size_t pred = valid_pred ? static_cast<std::size_t>(pred_val) : k;
                        for (std::size_t c = 0; c < k; ++c) {
                            flat_tree_.leaf_probs.push_back(
                                valid_pred ? (c == pred ? 1.0 : 0.0) : (1.0 / static_cast<double>(k)));
                        }
                    }
                }
            }
            flat_tree_.nodes.push_back(flat);
            return idx;
        }
        std::vector<double> active;
        active.reserve(node.thresholds.size());
        for (std::size_t i = 0; i < node.thresholds.size(); ++i) {
            if (node.split[i] != node.split[i + 1]) {
                active.push_back(node.thresholds[i]);
            }
        }
        const std::uint8_t split0 = node.split.empty() ? 1U : (node.split[0] & 1U);
        if (active.empty()) {
            return compile_flat_node(node.children[split0 ? 0 : 1], export_index);
        }
        const auto idx = static_cast<std::uint32_t>(flat_tree_.nodes.size());
        FlatNode flat;
        flat.feature = node.feature;
        flat.n_thresholds = static_cast<std::uint32_t>(active.size());
        if (active.size() == 1) {
            flat.threshold_or_pred = active[0];
        } else {
            flat.thresh_offset = static_cast<std::uint32_t>(flat_tree_.thresholds.size());
            flat_tree_.thresholds.insert(
                flat_tree_.thresholds.end(), active.begin(), active.end());
        }
        if (flat.n_thresholds > flat_tree_.max_thresholds) {
            flat_tree_.max_thresholds = flat.n_thresholds;
        }
        flat_tree_.nodes.push_back(flat);
        const std::uint32_t left_idx = compile_flat_node(node.children[0], export_index);
        const std::uint32_t right_idx = compile_flat_node(node.children[1], export_index);
        flat_tree_.nodes[idx].child[0] = split0 ? left_idx : right_idx;
        flat_tree_.nodes[idx].child[1] = split0 ? right_idx : left_idx;
        return idx;
    }

    void compile_flat_tree(
        const Tree& root,
        const std::unordered_map<const Tree*, std::size_t>& export_index) {
        flat_tree_.clear();
        compile_flat_node(root, export_index);
    }

    std::unordered_map<const Tree*, std::size_t> compute_export_stats(
        const std::vector<std::int32_t>& root_rows) {
        export_stats_.clear();
        std::unordered_map<const Tree*, std::size_t> export_index;
        compute_export_stats_node(tree_, root_rows, export_index);
        return export_index;
    }

    void compute_export_stats_node(
        const Tree& node,
        const std::vector<std::int32_t>& rows,
        std::unordered_map<const Tree*, std::size_t>& export_index) {
        const std::size_t idx = export_stats_.size();
        export_index.emplace(&node, idx);
        export_stats_.emplace_back();

        const std::size_t n = rows.size();
        const std::size_t M = n_outputs_;
        if (!regression_) {
            std::vector<double> counts(total_classes_, 0.0);
            if (y_is_probs_) {
                for (const std::int32_t row : rows) {
                    const double* pr = y_probs_.data() + static_cast<std::size_t>(row) * total_classes_;
                    for (std::size_t k = 0; k < total_classes_; ++k) counts[k] += pr[k];
                }
            } else {
                for (const std::int32_t row : rows) {
                    const auto r = static_cast<std::size_t>(row);
                    for (std::size_t o = 0; o < M; ++o) {
                        counts[static_cast<std::size_t>(y_[r * M + o])] += 1.0;
                    }
                }
            }
            if (n == 0) {
                export_stats_[idx].impurity = 0.0;
            } else if (criterion_ == Criterion::LogLoss) {
                double sum_phi = 0.0;
                for (const double c : counts) sum_phi += xlogx(c);
                const double h_ce_avg = xlogx(static_cast<double>(n)) - sum_phi * inv_n_outputs_;
                export_stats_[idx].impurity = std::max(0.0, h_ce_avg / static_cast<double>(n));
            } else {
                double err = 0.0;
                for (std::size_t o = 0; o < M; ++o) {
                    const std::size_t off = output_offsets_[o];
                    const std::size_t k = n_classes_per_output_[o];
                    double max_c = 0.0;
                    for (std::size_t c = 0; c < k; ++c) {
                        if (counts[off + c] > max_c) max_c = counts[off + c];
                    }
                    err += 1.0 - max_c / static_cast<double>(n);
                }
                export_stats_[idx].impurity = err * inv_n_outputs_;
            }
            export_stats_[idx].class_counts = std::move(counts);
        } else {
            std::vector<SquaredError> se(M);
            for (const std::int32_t row : rows) {
                const auto r = static_cast<std::size_t>(row);
                for (std::size_t o = 0; o < M; ++o)
                    se[o].add(targets_[r * M + o]);
            }
            if (n == 0) {
                export_stats_[idx].impurity = 0.0;
            } else {
                double sum_mse = 0.0;
                for (std::size_t o = 0; o < M; ++o)
                    sum_mse += se[o].squared_error() / static_cast<double>(n);
                export_stats_[idx].impurity = sum_mse * inv_n_outputs_;
            }
        }

        if (node.children.empty()) return;

        const std::size_t n_bins = node.thresholds.size() + 1;
        std::vector<std::size_t> bin_sample_counts(n_bins, 0);
        std::vector<double> bin_class_counts;
        std::vector<double> bin_sum_y;
        std::vector<double> bin_sum_y_sq;
        if (!regression_) {
            bin_class_counts.assign(n_bins * total_classes_, 0.0);
        } else {
            bin_sum_y.assign(n_bins * M, 0.0);
            bin_sum_y_sq.assign(n_bins * M, 0.0);
        }

        std::vector<std::int32_t> left_rows;
        std::vector<std::int32_t> right_rows;
        left_rows.reserve(node.children[0].sample_count);
        right_rows.reserve(node.children[1].sample_count);

        const std::size_t feat_offset = static_cast<std::size_t>(node.feature) * n_samples_;
        for (const std::int32_t row : rows) {
            const auto r = static_cast<std::size_t>(row);
            const double val = xt_[feat_offset + r];
            const std::size_t bin = static_cast<std::size_t>(
                std::lower_bound(node.thresholds.begin(), node.thresholds.end(), val)
                - node.thresholds.begin());
            ++bin_sample_counts[bin];
            if (!regression_) {
                double* dst = bin_class_counts.data() + bin * total_classes_;
                if (y_is_probs_) {
                    const double* pr = y_probs_.data() + r * total_classes_;
                    for (std::size_t k = 0; k < total_classes_; ++k) dst[k] += pr[k];
                } else {
                    for (std::size_t o = 0; o < M; ++o) {
                        dst[static_cast<std::size_t>(y_[r * M + o])] += 1.0;
                    }
                }
            } else {
                const std::size_t base = bin * M;
                for (std::size_t o = 0; o < M; ++o) {
                    const double target = targets_[r * M + o];
                    bin_sum_y[base + o] += target;
                    bin_sum_y_sq[base + o] += target * target;
                }
            }
            const bool go_left = (bin < node.split.size()) ? (node.split[bin] != 0) : true;
            (go_left ? left_rows : right_rows).push_back(row);
        }

        export_stats_[idx].bin_sample_counts = std::move(bin_sample_counts);
        if (!regression_) {
            export_stats_[idx].bin_class_counts = std::move(bin_class_counts);
        } else {
            export_stats_[idx].bin_sum_y = std::move(bin_sum_y);
            export_stats_[idx].bin_sum_y_sq = std::move(bin_sum_y_sq);
        }

        compute_export_stats_node(node.children[0], left_rows, export_index);
        compute_export_stats_node(node.children[1], right_rows, export_index);
    }

    void release_training_memory() noexcept {
        clear_ao();
        ao_data_.shrink_to_fit();
        ao_shapes_.shrink_to_fit();
        ao_commits_.shrink_to_fit();
        free_data_slots_.shrink_to_fit();
        free_shape_slots_.shrink_to_fit();
        free_commit_slots_.shrink_to_fit();
        xt_.clear();
        xt_.shrink_to_fit();
        y_.clear();
        y_.shrink_to_fit();
        targets_.clear();
        targets_.shrink_to_fit();
        y_probs_.clear();
        y_probs_.shrink_to_fit();
        sample_irr_entropy_.clear();
        sample_irr_entropy_.shrink_to_fit();
        xlogx_lut_.clear();
        xlogx_lut_.shrink_to_fit();
        xlogx_diff_lut_.clear();
        xlogx_diff_lut_.shrink_to_fit();
        order_.reset();
        cache_.clear();
        shape_cache_.clear();
    }

    template <typename ChunkFn>
    void dispatch_predict_chunks(std::size_t n_rows, ChunkFn&& run_chunk) const {
        if (n_rows == 0)
            return;
        py::gil_scoped_release release;
        constexpr std::size_t kParallelPredictRows = 65536;
        if (n_rows >= kParallelPredictRows && predict_threads_ > 1) {
            const std::size_t n_threads = std::min(predict_threads_, n_rows / 16384);
            const std::size_t chunk = (n_rows + n_threads - 1) / n_threads;
            struct ThreadGuard {
                std::vector<std::thread> threads;
                ~ThreadGuard() {
                    for (auto& th : threads) {
                        if (th.joinable()) th.join();
                    }
                }
            } guard;
            guard.threads.reserve(n_threads - 1);
            for (std::size_t t = 0; t + 1 < n_threads; ++t) {
                const std::size_t begin = t * chunk;
                const std::size_t end = std::min(n_rows, begin + chunk);
                if (begin >= end) break;
                guard.threads.emplace_back([&, begin, end] { run_chunk(begin, end); });
            }
            const std::size_t last_begin = (n_threads - 1) * chunk;
            if (last_begin < n_rows) run_chunk(last_begin, n_rows);
        } else {
            run_chunk(0, n_rows);
        }
    }

    template <bool AllSingleCut>
    inline std::uint32_t route_flat_row(
        const double* __restrict row_ptr,
        const FlatNode* __restrict nodes,
        const double* __restrict thresh) const noexcept {
        std::uint32_t idx = 0;
        if constexpr (AllSingleCut) {
            while (nodes[idx].feature >= 0) {
                const FlatNode& node = nodes[idx];
                idx = node.child[row_ptr[node.feature] > node.threshold_or_pred];
            }
        } else {
            while (nodes[idx].feature >= 0) {
                const FlatNode& node = nodes[idx];
                const double val = row_ptr[node.feature];
                const std::uint32_t k = node.n_thresholds;
                std::size_t bin;
                if (k == 1) {
                    bin = static_cast<std::size_t>(val > node.threshold_or_pred);
                } else if (k <= 8) {
                    const double* __restrict t = thresh + node.thresh_offset;
                    bin = 0;
                    for (std::uint32_t i = 0; i < k; ++i) bin += (val > t[i]);
                } else {
                    const double* __restrict t = thresh + node.thresh_offset;
                    bin = static_cast<std::size_t>(std::lower_bound(t, t + k, val) - t);
                }
                idx = node.child[bin & 1U];
            }
        }
        return idx;
    }

    template <bool AllSingleCut, bool CheckFinite, typename OutT>
    void predict_chunk(const double* __restrict x_ptr, OutT* __restrict out_ptr,
                       std::size_t row_begin, std::size_t row_end,
                       std::atomic<bool>& non_finite) const {
        const std::size_t nf = n_features_;
        const std::size_t M = n_outputs_;
        const FlatNode* __restrict nodes = flat_tree_.nodes.data();
        const double* __restrict thresh = flat_tree_.thresholds.data();
        if (M == 1) {
            for (std::size_t row = row_begin; row < row_end; ++row) {
                const double* __restrict row_ptr = x_ptr + row * nf;
                if constexpr (CheckFinite) {
                    if ((row & 255U) == 0 && non_finite.load(std::memory_order_relaxed))
                        return;
                    for (std::size_t feature = 0; feature < nf; ++feature) {
                        if (!std::isfinite(row_ptr[feature])) {
                            non_finite.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
                const std::uint32_t idx = route_flat_row<AllSingleCut>(row_ptr, nodes, thresh);
                out_ptr[row] = static_cast<OutT>(nodes[idx].threshold_or_pred);
            }
            return;
        }
        const double* __restrict preds = flat_tree_.leaf_preds.data();
        for (std::size_t row = row_begin; row < row_end; ++row) {
            const double* __restrict row_ptr = x_ptr + row * nf;
            if constexpr (CheckFinite) {
                if ((row & 255U) == 0 && non_finite.load(std::memory_order_relaxed))
                    return;
                for (std::size_t feature = 0; feature < nf; ++feature) {
                    if (!std::isfinite(row_ptr[feature])) {
                        non_finite.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            }
            const std::uint32_t idx = route_flat_row<AllSingleCut>(row_ptr, nodes, thresh);
            const double* __restrict src = preds + nodes[idx].pred_offset;
            OutT* __restrict dst = out_ptr + row * M;
            for (std::size_t o = 0; o < M; ++o) dst[o] = static_cast<OutT>(src[o]);
        }
    }

    template <bool AllSingleCut, bool CheckFinite>
    void predict_proba_chunk(const double* __restrict x_ptr, double* __restrict out_ptr,
                             std::size_t row_begin, std::size_t row_end,
                             std::atomic<bool>& non_finite) const {
        const std::size_t nf = n_features_;
        const std::size_t nc = n_classes_;
        const FlatNode* __restrict nodes = flat_tree_.nodes.data();
        const double* __restrict thresh = flat_tree_.thresholds.data();
        const double* __restrict probs = flat_tree_.leaf_probs.data();
        if (nc == 2) {
            for (std::size_t row = row_begin; row < row_end; ++row) {
                const double* __restrict row_ptr = x_ptr + row * nf;
                if constexpr (CheckFinite) {
                    if ((row & 255U) == 0 && non_finite.load(std::memory_order_relaxed))
                        return;
                    for (std::size_t feature = 0; feature < nf; ++feature) {
                        if (!std::isfinite(row_ptr[feature])) {
                            non_finite.store(true, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
                const std::uint32_t idx = route_flat_row<AllSingleCut>(row_ptr, nodes, thresh);
                const double* __restrict leaf_p = probs + nodes[idx].thresh_offset;
                double* __restrict dst = out_ptr + row * 2;
                dst[0] = leaf_p[0];
                dst[1] = leaf_p[1];
            }
            return;
        }
        const std::size_t row_bytes = nc * sizeof(double);
        for (std::size_t row = row_begin; row < row_end; ++row) {
            const double* __restrict row_ptr = x_ptr + row * nf;
            if constexpr (CheckFinite) {
                if ((row & 255U) == 0 && non_finite.load(std::memory_order_relaxed))
                    return;
                for (std::size_t feature = 0; feature < nf; ++feature) {
                    if (!std::isfinite(row_ptr[feature])) {
                        non_finite.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            }
            const std::uint32_t idx = route_flat_row<AllSingleCut>(row_ptr, nodes, thresh);
            std::memcpy(out_ptr + row * nc, probs + nodes[idx].thresh_offset, row_bytes);
        }
    }

    template <bool AllSingleCut, bool CheckFinite>
    void predict_proba_multi_chunk(const double* __restrict x_ptr,
                                   double* const* __restrict out_ptrs,
                                   std::size_t row_begin, std::size_t row_end,
                                   std::atomic<bool>& non_finite) const {
        const std::size_t nf = n_features_;
        const std::size_t M = n_outputs_;
        const FlatNode* __restrict nodes = flat_tree_.nodes.data();
        const double* __restrict thresh = flat_tree_.thresholds.data();
        const double* __restrict probs = flat_tree_.leaf_probs.data();
        const std::size_t* __restrict offsets = output_offsets_.data();
        const std::size_t* __restrict ks = n_classes_per_output_.data();
        for (std::size_t row = row_begin; row < row_end; ++row) {
            const double* __restrict row_ptr = x_ptr + row * nf;
            if constexpr (CheckFinite) {
                if ((row & 255U) == 0 && non_finite.load(std::memory_order_relaxed))
                    return;
                for (std::size_t feature = 0; feature < nf; ++feature) {
                    if (!std::isfinite(row_ptr[feature])) {
                        non_finite.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            }
            const std::uint32_t idx = route_flat_row<AllSingleCut>(row_ptr, nodes, thresh);
            const double* __restrict leaf_p = probs + nodes[idx].thresh_offset;
            for (std::size_t o = 0; o < M; ++o) {
                const std::size_t k = ks[o];
                std::memcpy(out_ptrs[o] + row * k, leaf_p + offsets[o], k * sizeof(double));
            }
        }
    }

    template <typename OutT>
    py::array_t<OutT> predict_impl(const py::array_t<double, py::array::c_style>& X,
                                   bool check_finite) const {
        require_fitted();
        if (X.ndim() != 2 || static_cast<std::size_t>(X.shape(1)) != n_features_)
            throw std::invalid_argument("X has invalid prediction dimensions");
        const py::ssize_t n_rows_s = X.shape(0);
        const auto n_rows = static_cast<std::size_t>(n_rows_s);
        const double* x_ptr = X.data();
        py::array_t<OutT> result = (n_outputs_ == 1)
            ? py::array_t<OutT>(n_rows_s)
            : py::array_t<OutT>({n_rows_s, static_cast<py::ssize_t>(n_outputs_)});
        OutT* out_ptr = result.mutable_data();
        std::atomic<bool> non_finite{false};
        const bool all_single_cut = flat_tree_.max_thresholds <= 1;
        auto run_chunk = [&](std::size_t begin, std::size_t end) {
            if (check_finite) {
                if (all_single_cut)
                    predict_chunk<true, true>(x_ptr, out_ptr, begin, end, non_finite);
                else
                    predict_chunk<false, true>(x_ptr, out_ptr, begin, end, non_finite);
            } else {
                if (all_single_cut)
                    predict_chunk<true, false>(x_ptr, out_ptr, begin, end, non_finite);
                else
                    predict_chunk<false, false>(x_ptr, out_ptr, begin, end, non_finite);
            }
        };
        dispatch_predict_chunks(n_rows, run_chunk);
        if (check_finite && non_finite.load(std::memory_order_relaxed))
            throw std::invalid_argument("X must contain only finite values");
        return result;
    }

    const double* col_ptr(std::size_t feature) const {
        return xt_.data() + feature * n_samples_;
    }

    double value(std::size_t row, std::size_t feature) const {
        return xt_[feature * n_samples_ + row];
    }

    void presort() {
        auto orders = std::make_shared<FeatureOrders>(
            n_features_, std::vector<std::int32_t>(n_samples_));
        auto sort_feature = [this, &orders](std::size_t feature) {
            auto& ids = (*orders)[feature];
            for (std::size_t row = 0; row < n_samples_; ++row)
                ids[row] = static_cast<std::int32_t>(row);
            const double* col = col_ptr(feature);
            std::sort(ids.begin(), ids.end(), [col](std::int32_t a, std::int32_t b) {
                const double left = col[a];
                const double right = col[b];
                return left == right ? a < b : left < right;
            });
        };
        if (worker_runtime_ && worker_runtime_->parallel() && n_features_ >= 2
            && n_samples_ * n_features_ >= kParallelFeatureWork) {
            worker_runtime_->parallel_for(n_features_, sort_feature);
        } else {
            for (std::size_t feature = 0; feature < n_features_; ++feature) sort_feature(feature);
        }
        order_ = std::move(orders);
    }

    inline double excess_kl_from_sums(std::size_t m, double sum_phi, double irr_h) const noexcept {
        if (m <= 1) return 0.0;
        const double raw = xlogx_lut_[m] - sum_phi * inv_n_outputs_ - irr_h;
        return raw < 1e-13 ? 0.0 : raw;
    }

    inline double excess_kl_from_int_counts(std::size_t m, const int* counts, double& sum_phi_out) const noexcept {
        if (m <= 1) {
            sum_phi_out = 0.0;
            return 0.0;
        }
        const double* lut = xlogx_lut_.data();
        const std::size_t total_C = total_classes_;
        double sum_phi = 0.0;
        for (std::size_t k = 0; k < total_C; ++k) {
            sum_phi += lut[static_cast<std::size_t>(counts[k])];
        }
        sum_phi_out = sum_phi;
        const double raw = lut[m] - sum_phi * inv_n_outputs_;
        return raw < 1e-13 ? 0.0 : raw;
    }

    inline double excess_kl_from_probs(std::size_t m, const double* probs, double irr_h, double& sum_phi_out) const noexcept {
        if (m <= 1) {
            sum_phi_out = 0.0;
            return 0.0;
        }
        double sum_phi = 0.0;
        for (std::size_t k = 0; k < total_classes_; ++k) sum_phi += xlogx(probs[k]);
        sum_phi_out = sum_phi;
        const double raw = xlogx_lut_[m] - sum_phi * inv_n_outputs_ - irr_h;
        return raw < 1e-13 ? 0.0 : raw;
    }

    template <typename T>
    inline void fill_majority_predictions(const T* totals, double& pred_out,
                                          std::vector<double>& preds_out) const {
        if (n_outputs_ == 1) {
            pred_out = static_cast<double>(majority_range(totals, n_classes_));
            preds_out.clear();
            return;
        }
        preds_out.resize(n_outputs_);
        for (std::size_t o = 0; o < n_outputs_; ++o) {
            preds_out[o] = static_cast<double>(
                majority_range(totals + output_offsets_[o], n_classes_per_output_[o]));
        }
        pred_out = preds_out[0];
    }

    inline void finalize_hard_classification_side(
        std::size_t m, const int* counts, double& pred_out,
        std::vector<double>& preds_out, double& cost_out, double& sum_phi_out) const {
        if (n_outputs_ == 1) {
            const auto label = majority_range(counts, n_classes_);
            pred_out = static_cast<double>(label);
            preds_out.clear();
            if (criterion_ == Criterion::LogLoss) {
                cost_out = excess_kl_from_int_counts(m, counts, sum_phi_out);
            } else {
                cost_out = static_cast<double>(m - static_cast<std::size_t>(counts[label]));
            }
            return;
        }
        preds_out.resize(n_outputs_);
        if (criterion_ == Criterion::LogLoss) {
            fill_majority_predictions(counts, pred_out, preds_out);
            cost_out = excess_kl_from_int_counts(m, counts, sum_phi_out);
            return;
        }
        double total_err = 0.0;
        for (std::size_t o = 0; o < n_outputs_; ++o) {
            const std::size_t off = output_offsets_[o];
            const auto label = majority_range(counts + off, n_classes_per_output_[o]);
            preds_out[o] = static_cast<double>(label);
            total_err += static_cast<double>(m - static_cast<std::size_t>(counts[off + label]));
        }
        pred_out = preds_out[0];
        cost_out = total_err * inv_n_outputs_;
    }

    bool feature_is_eligible(const std::vector<std::int32_t>& order,
                             std::size_t feature) const {
        return order.size() >= 2
            && value(static_cast<std::size_t>(order.back()), feature)
                > value(static_cast<std::size_t>(order.front()), feature)
                    + kFeatureThreshold;
    }

    static inline Split best_of_splits(const Split* results, std::size_t count) {
        Split best;
        for (std::size_t i = 0; i < count; ++i)
            if (results[i].improvement > best.improvement) best = results[i];
        return best;
    }

    static inline std::size_t compact_by_tag(
        const std::int32_t* __restrict src, std::size_t len,
        const std::uint8_t* __restrict side, std::uint8_t tag,
        std::int32_t* __restrict dst) {
        std::size_t k = 0;
        for (std::size_t i = 0; i < len; ++i) {
            const std::int32_t a = src[i];
            dst[k] = a;
            k += (side[a] == tag);
        }
        return k;
    }

    static inline std::size_t compact_by_mask(
        const std::int32_t* __restrict src, std::size_t len,
        const std::uint8_t* __restrict mask,
        std::int32_t* __restrict dst) {
        std::size_t k = 0;
        for (std::size_t i = 0; i < len; ++i) {
            const std::int32_t a = src[i];
            dst[k] = a;
            k += (mask[a] != 0);
        }
        return k;
    }

    template <class CheckStop>
    bool sweep_regression_impl(const std::int32_t* list, std::size_t len,
                               std::size_t feature, std::size_t nids, double root_size,
                               Split& best, CheckStop& check_stop,
                               const std::pair<long double, long double>* precomputed = nullptr) const {
        if (len < 2) return true;
        const double* column = col_ptr(feature);
        const double* targets = targets_.data();
        long double origin = 0.0, total = 0.0;
        if (precomputed) {
            origin = precomputed->first;
            total = precomputed->second;
        } else {
            bool varying = false;
            origin = targets[list[0]];
            for (std::size_t base = 1; base < len; base += 256) {
                if (base > 1 && check_stop()) return false;
                const std::size_t end = std::min(len, base + 256);
                for (std::size_t index = base; index < end; ++index) {
                    const double val = targets[list[index]];
                    varying |= (val != origin);
                    total += val - origin;
                }
            }
            if (!varying) return true;
        }

        long double left_sum = targets[list[0]] - origin;
        double low = column[list[0]];
        const double d_nids = static_cast<double>(nids);
        const double d_total = static_cast<double>(total);
        double reg_thresh = best.improvement > 0.0
            ? (best.improvement * root_size * d_nids) * (1.0 - 1e-11)
            : 0.0;
        for (std::size_t base = 1; base < len; base += 256) {
            if (base > 1 && check_stop()) return false;
            const std::size_t end = std::min(len, base + 256);
            for (std::size_t index = base; index < end; ++index) {
                const std::int32_t id = list[index];
                const double high = column[id];
                if (high > low + kFeatureThreshold) {
                    const std::size_t left_size = index;
                    const std::size_t right_size = nids - left_size;
                    const double d_left = static_cast<double>(left_size);
                    const double d_right = static_cast<double>(right_size);
                    const double num = static_cast<double>(left_sum) * d_nids - d_total * d_left;
                    if (!(num * num < reg_thresh * (d_left * d_right))) {
                        const long double mean_gap = left_sum / left_size
                            - (total - left_sum) / right_size;
                        const double gain = static_cast<double>(mean_gap
                            * (mean_gap * (static_cast<long double>(left_size) / root_size)
                               * (static_cast<long double>(right_size) / nids)));
                        if (gain > best.improvement) {
                            double threshold = (low + high) * 0.5;
                            if (!std::isfinite(threshold) || threshold == high) threshold = low;
                            best = {static_cast<int>(feature), threshold, gain};
                            if (gain > 0.0)
                                reg_thresh = (gain * root_size * d_nids) * (1.0 - 1e-11);
                        }
                    }
                }
                left_sum += targets[id] - origin;
                low = high;
            }
        }
        return true;
    }

    template <bool Binary, class CheckStop>
    bool sweep_gini_impl(const std::int32_t* list, std::size_t len,
                         std::size_t feature, std::size_t nids, double root_size,
                         const std::vector<int>& parent_counts, std::int64_t parent_sq,
                         double parent_impurity, std::vector<int>& left_counts,
                         Split& best, CheckStop& check_stop) const {
        if (len < 2) return true;
        const double* column = col_ptr(feature);
        const std::int32_t* y = y_.data();
        const double scale = static_cast<double>(nids) / root_size;
        const double d_nids = static_cast<double>(nids);
        const double base_score = d_nids * (1.0 - parent_impurity);
        double score_thresh = best.improvement > -std::numeric_limits<double>::infinity()
            ? (best.improvement * root_size + base_score) * (1.0 - 1e-11)
            : 0.0;
        if (score_thresh < 0.0) score_thresh = 0.0;

        auto eval_cut = [&](std::size_t left_size, std::size_t right_size,
                            std::int64_t sum_left, std::int64_t sum_right,
                            double low, double high) {
            const double d_left = static_cast<double>(left_size);
            const double d_right = static_cast<double>(right_size);
            const double lhs = static_cast<double>(sum_left) * d_right
                + static_cast<double>(sum_right) * d_left;
            if (!(lhs < score_thresh * (d_left * d_right))) {
                const double gini_left = 1.0 - static_cast<double>(sum_left) / (d_left * d_left);
                const double gini_right = 1.0 - static_cast<double>(sum_right) / (d_right * d_right);
                const double improvement = scale
                    * (parent_impurity - (d_left / d_nids) * gini_left
                       - (d_right / d_nids) * gini_right);
                if (improvement > best.improvement) {
                    double threshold = (low + high) * 0.5;
                    if (!std::isfinite(threshold) || threshold == high) threshold = low;
                    best = {static_cast<int>(feature), threshold, improvement};
                    const double next_thresh = (improvement * root_size + base_score) * (1.0 - 1e-11);
                    if (next_thresh > score_thresh) score_thresh = next_thresh;
                }
            }
        };

        if constexpr (Binary) {
            const std::int64_t p1 = parent_counts[1];
            std::int64_t l1 = y[list[0]];
            double low = column[list[0]];
            for (std::size_t base = 1; base < len; base += 256) {
                if (base > 1 && check_stop()) return false;
                const std::size_t end = std::min(len, base + 256);
                for (std::size_t index = base; index < end; ++index) {
                    const std::int32_t id = list[index];
                    const double high = column[id];
                    if (high > low + kFeatureThreshold) {
                        const std::size_t left_size = index;
                        const std::size_t right_size = nids - left_size;
                        const std::int64_t l0 = static_cast<std::int64_t>(left_size) - l1;
                        const std::int64_t r1 = p1 - l1;
                        const std::int64_t r0 = static_cast<std::int64_t>(right_size) - r1;
                        eval_cut(left_size, right_size,
                                 l0 * l0 + l1 * l1, r0 * r0 + r1 * r1, low, high);
                    }
                    l1 += y[id];
                    low = high;
                }
            }
            return true;
        } else {
            // Read-only parent_counts: no right_counts copy and zero writes to rc.
            left_counts.assign(parent_counts.size(), 0);
            int* __restrict lc = left_counts.data();
            const int* __restrict pc = parent_counts.data();
            std::int64_t sum_left = 0, sum_right = parent_sq;
            const std::int32_t id0 = list[0];
            const auto label0 = static_cast<std::size_t>(y[id0]);
            const std::int64_t p0 = pc[label0];
            sum_left += 1;
            sum_right += 1 - 2 * p0;
            lc[label0] = 1;
            double low = column[id0];
            for (std::size_t base = 1; base < len; base += 256) {
                if (base > 1 && check_stop()) return false;
                const std::size_t end = std::min(len, base + 256);
                for (std::size_t index = base; index < end; ++index) {
                    const std::int32_t id = list[index];
                    const double high = column[id];
                    if (high > low + kFeatureThreshold) {
                        eval_cut(index, nids - index, sum_left, sum_right, low, high);
                    }
                    const auto label = static_cast<std::size_t>(y[id]);
                    const std::int64_t l = lc[label];
                    const std::int64_t step = 2 * l + 1;
                    sum_left += step;
                    sum_right += step - 2 * static_cast<std::int64_t>(pc[label]);
                    lc[label] = static_cast<int>(l + 1);
                    low = high;
                }
            }
            return true;
        }
    }

    // FixedM > 0 keeps orig/tot/left in stack arrays (register codegen for M=2,3,4);
    // FixedM == 0 handles arbitrary dynamic M via thread_local tl_left.
    template <std::size_t FixedM, class CheckStop>
    bool sweep_regression_multi_t(
        const std::int32_t* __restrict list, std::size_t len,
        std::size_t feature, std::size_t nids, double root_size,
        const double* __restrict origins, const double* __restrict totals,
        Split& best, CheckStop& check_stop) const {
        const std::size_t M = FixedM > 0 ? FixedM : n_outputs_;
        const double* __restrict column = col_ptr(feature);
        const double* __restrict targets = targets_.data();
        thread_local std::vector<double> tl_left;
        double s_orig[FixedM > 0 ? FixedM : 1]{};
        double s_tot[FixedM > 0 ? FixedM : 1]{};
        double s_left[FixedM > 0 ? FixedM : 1]{};
        const double* __restrict orig = FixedM > 0 ? s_orig : origins;
        const double* __restrict tot = FixedM > 0 ? s_tot : totals;
        double* __restrict left = nullptr;
        if constexpr (FixedM > 0) {
            for (std::size_t o = 0; o < FixedM; ++o) {
                s_orig[o] = origins[o];
                s_tot[o] = totals[o];
            }
            left = s_left;
        } else {
            tl_left.resize(M);
            left = tl_left.data();
        }
        const double* row0 = targets + static_cast<std::size_t>(list[0]) * M;
        double max_abs_tot = 0.0;
        for (std::size_t o = 0; o < M; ++o) {
            left[o] = row0[o] - orig[o];
            max_abs_tot = std::max(max_abs_tot, std::abs(tot[o]));
        }
        double low = column[list[0]];
        const double d_nids = static_cast<double>(nids);
        const double inv_nids = 1.0 / d_nids;
        const double inv_root = 1.0 / root_size;
        const double d_M = FixedM > 0 ? static_cast<double>(FixedM) : static_cast<double>(M);
        const double inv_M = FixedM > 0 ? (1.0 / static_cast<double>(FixedM)) : inv_n_outputs_;
        double reg_thresh = best.improvement > 0.0
            ? (best.improvement * d_M * root_size * d_nids) * (1.0 - 1e-11)
            : 0.0;
        const bool use_fast_filter = (max_abs_tot * d_nids < 1e140) && (reg_thresh < 1e140);
        for (std::size_t base = 1; base < len; base += 256) {
            if (base > 1 && check_stop()) return false;
            const std::size_t end = std::min(len, base + 256);
            for (std::size_t index = base; index < end; ++index) {
                const std::int32_t id = list[index];
                const double high = column[id];
                if (high > low + kFeatureThreshold) {
                    const double d_left = static_cast<double>(index);
                    const double d_right = d_nids - d_left;
                    bool pass = true;
                    if (use_fast_filter) {
                        double sum_num_sq = 0.0;
                        for (std::size_t o = 0; o < M; ++o) {
                            const double num = left[o] * d_nids - tot[o] * d_left;
                            sum_num_sq += num * num;
                        }
                        pass = !(sum_num_sq < reg_thresh * (d_left * d_right));
                    }
                    if (pass) {
                        const double inv_l = 1.0 / d_left;
                        const double inv_r = 1.0 / d_right;
                        double sum_gap_sq = 0.0;
                        for (std::size_t o = 0; o < M; ++o) {
                            const double ls = left[o];
                            const double gap = ls * inv_l - (tot[o] - ls) * inv_r;
                            sum_gap_sq += gap * gap;
                        }
                        const double gain = sum_gap_sq * inv_M
                            * (d_left * inv_root) * (d_right * inv_nids);
                        if (gain > best.improvement) {
                            double threshold = (low + high) * 0.5;
                            if (!std::isfinite(threshold) || threshold == high) threshold = low;
                            best = {static_cast<int>(feature), threshold, gain};
                            if (gain > 0.0)
                                reg_thresh = (gain * d_M * root_size * d_nids) * (1.0 - 1e-11);
                        }
                    }
                }
                const double* t_row = targets + static_cast<std::size_t>(id) * M;
                for (std::size_t o = 0; o < M; ++o) left[o] += t_row[o] - orig[o];
                low = high;
            }
        }
        return true;
    }

    template <class CheckStop>
    bool sweep_regression_multi_impl(
        const std::int32_t* __restrict list, std::size_t len,
        std::size_t feature, std::size_t nids, double root_size,
        const double* __restrict origins, const double* __restrict totals,
        Split& best, CheckStop& check_stop) const {
        if (len < 2) return true;
        switch (n_outputs_) {
            case 2: return sweep_regression_multi_t<2>(list, len, feature, nids, root_size, origins, totals, best, check_stop);
            case 3: return sweep_regression_multi_t<3>(list, len, feature, nids, root_size, origins, totals, best, check_stop);
            case 4: return sweep_regression_multi_t<4>(list, len, feature, nids, root_size, origins, totals, best, check_stop);
            default: return sweep_regression_multi_t<0>(list, len, feature, nids, root_size, origins, totals, best, check_stop);
        }
    }

    template <class CheckStop>
    bool sweep_gini_multi_impl(
        const std::int32_t* list, std::size_t len,
        std::size_t feature, std::size_t nids, double root_size,
        const std::vector<int>& parent_counts, std::int64_t parent_sq,
        double parent_impurity, std::vector<int>& left_counts,
        Split& best, CheckStop& check_stop) const {
        if (len < 2) return true;
        const std::size_t M = n_outputs_;
        const double d_M = static_cast<double>(M);
        const double inv_M = inv_n_outputs_;
        const double* column = col_ptr(feature);
        const std::int32_t* y = y_.data();
        const double d_nids = static_cast<double>(nids);
        const double scale = d_nids / root_size;
        const double base_score = d_M * d_nids * (1.0 - parent_impurity);
        double score_thresh = best.improvement > -std::numeric_limits<double>::infinity()
            ? (best.improvement * root_size * d_M + base_score) * (1.0 - 1e-11)
            : 0.0;
        if (score_thresh < 0.0) score_thresh = 0.0;

        // Read-only parent_counts + pre-offset y_: zero right_counts copy/writes.
        left_counts.assign(total_classes_, 0);
        int* __restrict lc = left_counts.data();
        const int* __restrict pc = parent_counts.data();
        std::int64_t sum_left = 0, sum_right = parent_sq;

        auto step_sample = [&](std::int32_t id) {
            const std::int32_t* yr = y + static_cast<std::size_t>(id) * M;
            for (std::size_t o = 0; o < M; ++o) {
                const auto k = static_cast<std::size_t>(yr[o]);
                const std::int64_t l = lc[k];
                const std::int64_t step = 2 * l + 1;
                sum_left += step;
                sum_right += step - 2 * static_cast<std::int64_t>(pc[k]);
                lc[k] = static_cast<int>(l + 1);
            }
        };

        step_sample(list[0]);
        double low = column[list[0]];
        for (std::size_t base = 1; base < len; base += 256) {
            if (base > 1 && check_stop()) return false;
            const std::size_t end = std::min(len, base + 256);
            for (std::size_t index = base; index < end; ++index) {
                const std::int32_t id = list[index];
                const double high = column[id];
                if (high > low + kFeatureThreshold) {
                    const double d_left = static_cast<double>(index);
                    const double d_right = d_nids - d_left;
                    const double lhs = static_cast<double>(sum_left) * d_right
                        + static_cast<double>(sum_right) * d_left;
                    if (!(lhs < score_thresh * (d_left * d_right))) {
                        const double gini_left = 1.0 - static_cast<double>(sum_left) * inv_M / (d_left * d_left);
                        const double gini_right = 1.0 - static_cast<double>(sum_right) * inv_M / (d_right * d_right);
                        const double improvement = scale
                            * (parent_impurity - (d_left / d_nids) * gini_left
                               - (d_right / d_nids) * gini_right);
                        if (improvement > best.improvement) {
                            double threshold = (low + high) * 0.5;
                            if (!std::isfinite(threshold) || threshold == high) threshold = low;
                            best = {static_cast<int>(feature), threshold, improvement};
                            const double next_thresh = (improvement * root_size * d_M + base_score) * (1.0 - 1e-11);
                            if (next_thresh > score_thresh) score_thresh = next_thresh;
                        }
                    }
                }
                step_sample(id);
                low = high;
            }
        }
        return true;
    }

    template <class CheckStop>
    bool sweep_entropy_impl(
        const std::int32_t* list, std::size_t len,
        std::size_t feature, std::size_t nids,
        const std::vector<int>& parent_counts,
        const std::vector<double>* parent_probs,
        double parent_sum_phi,
        std::vector<int>& left_counts,
        Split& best, CheckStop& check_stop) const {
        if (len < 2) return true;
        if (!y_is_probs_ && n_outputs_ == 1 && n_classes_ <= 1) return true;
        const std::size_t M = n_outputs_;
        const double d_M = static_cast<double>(M);
        const double inv_M = inv_n_outputs_;
        const double* __restrict column = col_ptr(feature);
        const double* __restrict lut = xlogx_lut_.data();
        const double* __restrict diff_lut = xlogx_diff_lut_.data();
        const double parent_n_phi = lut[nids];
        const double min_gain = std::max(best.improvement, 1e-14);
        double best_score = (std::isfinite(best.improvement)
            ? (min_gain - parent_n_phi) * d_M + parent_sum_phi
            : (1e-14 - parent_n_phi) * d_M + parent_sum_phi);
        double score_gate = best_score - 1e-9 * std::max(1.0, std::abs(best_score));

        auto try_update = [&](double score, double low, double high) {
            const double gain = (score - parent_sum_phi) * inv_M + parent_n_phi;
            if (gain > best.improvement && gain > 1e-14) {
                double threshold = (low + high) * 0.5;
                if (!std::isfinite(threshold) || threshold == high) threshold = low;
                best = {static_cast<int>(feature), threshold, gain};
                best_score = score;
                score_gate = best_score - 1e-9 * std::max(1.0, std::abs(best_score));
            }
        };

        // Specialization 1: single-output binary hard labels (0 std::log calls, zero drift).
        if (!y_is_probs_ && M == 1 && n_classes_ == 2) {
            const std::int32_t* __restrict y = y_.data();
            const std::int64_t p1 = parent_counts[1];
            std::int64_t l1 = y[list[0]];
            double low = column[list[0]];
            double exact_gate = best_score - 1e-12 * std::max(1.0, std::abs(best_score));
            for (std::size_t base = 1; base < len; base += 256) {
                if (base > 1 && check_stop()) return false;
                const std::size_t end = std::min(len, base + 256);
                for (std::size_t index = base; index < end; ++index) {
                    const std::int32_t id = list[index];
                    const double high = column[id];
                    if (high > low + kFeatureThreshold) {
                        const std::size_t left_size = index;
                        const std::size_t right_size = nids - left_size;
                        const auto l0 = static_cast<std::size_t>(static_cast<std::int64_t>(left_size) - l1);
                        const auto r1 = static_cast<std::size_t>(p1 - l1);
                        const auto r0 = right_size - r1;
                        const double score =
                            (lut[l0] + lut[static_cast<std::size_t>(l1)] + lut[r0] + lut[r1])
                            - (lut[left_size] + lut[right_size]);
                        if (score >= exact_gate) {
                            const double prev = best_score;
                            try_update(score, low, high);
                            if (best_score != prev)
                                exact_gate = best_score - 1e-12 * std::max(1.0, std::abs(best_score));
                        }
                    }
                    l1 += y[id];
                    low = high;
                }
            }
            return true;
        }

        // Specialization 2: single-output multiclass hard labels
        // (read-only parent_counts, xlogx_diff_lut_, branchless resync every 256 rows).
        if (!y_is_probs_ && M == 1) {
            const std::int32_t* __restrict y = y_.data();
            const std::size_t C = n_classes_;
            left_counts.assign(C, 0);
            int* __restrict lc = left_counts.data();
            const int* __restrict pc = parent_counts.data();
            const auto lbl0 = static_cast<std::size_t>(y[list[0]]);
            const auto cr0 = static_cast<std::size_t>(pc[lbl0]);
            double sum_left = diff_lut[0];
            double sum_right = parent_sum_phi - diff_lut[cr0 - 1];
            lc[lbl0] = 1;
            double low = column[list[0]];
            auto resync = [&] {
                // Bounded drift resync (branchless since lut[0] == 0.0).
                double exact_sl = 0.0, exact_sr = 0.0;
                for (std::size_t c = 0; c < C; ++c) {
                    const auto l = static_cast<std::size_t>(lc[c]);
                    exact_sl += lut[l];
                    exact_sr += lut[static_cast<std::size_t>(pc[c]) - l];
                }
                sum_left = exact_sl;
                sum_right = exact_sr;
            };
            for (std::size_t base = 1; base < len; base += 256) {
                if (base > 1) {
                    if (check_stop()) return false;
                    resync();
                }
                const std::size_t end = std::min(len, base + 256);
                for (std::size_t index = base; index < end; ++index) {
                    const std::int32_t id = list[index];
                    const double high = column[id];
                    if (high > low + kFeatureThreshold) {
                        const std::size_t left_size = index;
                        const std::size_t right_size = nids - left_size;
                        const double n_term = lut[left_size] + lut[right_size];
                        const double approx_score = (sum_left + sum_right) - n_term;
                        if (approx_score >= score_gate) {
                            resync();
                            try_update((sum_left + sum_right) - n_term, low, high);
                        }
                    }
                    const auto lbl = static_cast<std::size_t>(y[id]);
                    const auto cl = static_cast<std::size_t>(lc[lbl]);
                    const auto cr = static_cast<std::size_t>(pc[lbl]) - cl;
                    sum_left += diff_lut[cl];
                    sum_right -= diff_lut[cr - 1];
                    lc[lbl] = static_cast<int>(cl + 1);
                    low = high;
                }
            }
            return true;
        }

        // Specialization 3: multi-output hard labels
        // (read-only parent_counts, pre-offset y_, xlogx_diff_lut_, branchless resync every 256 rows).
        if (!y_is_probs_) {
            const std::int32_t* __restrict y = y_.data();
            const std::size_t total_C = total_classes_;
            left_counts.assign(total_C, 0);
            int* __restrict lc = left_counts.data();
            const int* __restrict pc = parent_counts.data();
            double sum_left = 0.0;
            double sum_right = parent_sum_phi;
            auto resync = [&] {
                double exact_sl = 0.0, exact_sr = 0.0;
                for (std::size_t k = 0; k < total_C; ++k) {
                    const auto l = static_cast<std::size_t>(lc[k]);
                    exact_sl += lut[l];
                    exact_sr += lut[static_cast<std::size_t>(pc[k]) - l];
                }
                sum_left = exact_sl;
                sum_right = exact_sr;
            };
            auto step_mo = [&](std::int32_t id) {
                const std::int32_t* yr = y + static_cast<std::size_t>(id) * M;
                for (std::size_t o = 0; o < M; ++o) {
                    const auto k = static_cast<std::size_t>(yr[o]);
                    const auto cl = static_cast<std::size_t>(lc[k]);
                    const auto cr = static_cast<std::size_t>(pc[k]) - cl;
                    sum_left += diff_lut[cl];
                    sum_right -= diff_lut[cr - 1];
                    lc[k] = static_cast<int>(cl + 1);
                }
            };
            step_mo(list[0]);
            double low = column[list[0]];
            for (std::size_t base = 1; base < len; base += 256) {
                if (base > 1) {
                    if (check_stop()) return false;
                    resync();
                }
                const std::size_t end = std::min(len, base + 256);
                for (std::size_t index = base; index < end; ++index) {
                    const std::int32_t id = list[index];
                    const double high = column[id];
                    if (high > low + kFeatureThreshold) {
                        const std::size_t left_size = index;
                        const std::size_t right_size = nids - left_size;
                        const double n_term = d_M * (lut[left_size] + lut[right_size]);
                        const double approx_score = (sum_left + sum_right) - n_term;
                        if (approx_score >= score_gate) {
                            resync();
                            try_update((sum_left + sum_right) - n_term, low, high);
                        }
                    }
                    step_mo(id);
                    low = high;
                }
            }
            return true;
        }

        // Specialization 4: single-output binary soft y_probs with block convex secant pruning.
        if (M == 1 && n_classes_ == 2) {
            constexpr std::size_t kBlock = 16;
            const double* __restrict yp = y_probs_.data();
            const double p0_parent = (*parent_probs)[0];
            const double p1_parent = (*parent_probs)[1];
            double a1 = yp[static_cast<std::size_t>(list[0]) * 2 + 1];
            double a0 = 1.0 - a1;
            double low_start = column[list[0]];
            bool have_ga = false;
            double ga0 = 0.0, ga1 = 0.0;
            for (std::size_t base = 1; base < len; base += kBlock) {
                if ((base & 255U) == 1 && base > 1 && check_stop()) return false;
                const std::size_t end = std::min(len, base + kBlock);
                double b1 = a1;
                double low = low_start;
                bool any_cut = false;
                for (std::size_t index = base; index < end; ++index) {
                    const std::int32_t id = list[index];
                    const double high = column[id];
                    any_cut |= (high > low + kFeatureThreshold);
                    b1 += yp[static_cast<std::size_t>(id) * 2 + 1];
                    low = high;
                }
                const double b0 = static_cast<double>(end) - b1;
                if (any_cut) {
                    if (!have_ga) {
                        ga0 = xlogx(a0) + xlogx(p0_parent - a0);
                        ga1 = xlogx(a1) + xlogx(p1_parent - a1);
                        have_ga = true;
                    }
                    const double gb0 = xlogx(b0) + xlogx(p0_parent - b0);
                    const double gb1 = xlogx(b1) + xlogx(p1_parent - b1);
                    const double u_s0 = std::max(ga0, gb0) + std::max(ga1, gb1);
                    const std::size_t half = nids / 2;
                    const std::size_t l_mid = std::clamp(half, base, end - 1);
                    const double min_n_term = lut[l_mid] + lut[nids - l_mid];
                    const double block_eps = 1e-10 * std::max(1.0, std::abs(u_s0) + parent_n_phi);
                    if (u_s0 - min_n_term >= score_gate - block_eps) {
                        const double span0 = b0 - a0;
                        const double span1 = b1 - a1;
                        const double slope0 = span0 > 1e-12 ? (gb0 - ga0) / span0 : 0.0;
                        const double slope1 = span1 > 1e-12 ? (gb1 - ga1) / span1 : 0.0;
                        const double base0 = span0 > 1e-12 ? ga0 : std::max(ga0, gb0);
                        const double base1 = span1 > 1e-12 ? ga1 : std::max(ga1, gb1);
                        double l1 = a1;
                        double llow = low_start;
                        for (std::size_t index = base; index < end; ++index) {
                            const std::int32_t id = list[index];
                            const double high = column[id];
                            if (high > llow + kFeatureThreshold) {
                                const double l0 = static_cast<double>(index) - l1;
                                const double n_term = lut[index] + lut[nids - index];
                                const double ub = (base0 + slope0 * (l0 - a0))
                                    + (base1 + slope1 * (l1 - a1)) - n_term;
                                if (ub >= score_gate - block_eps) {
                                    const double r1 = p1_parent - l1;
                                    const double r0 = static_cast<double>(nids - index) - r1;
                                    const double score =
                                        (xlogx(l0) + xlogx(l1) + xlogx(r0) + xlogx(r1)) - n_term;
                                    if (score >= score_gate) try_update(score, llow, high);
                                }
                            }
                            l1 += yp[static_cast<std::size_t>(id) * 2 + 1];
                            llow = high;
                        }
                    }
                    ga0 = gb0;
                    ga1 = gb1;
                } else {
                    have_ga = false;
                }
                a0 = b0;
                a1 = b1;
                low_start = low;
            }
            return true;
        }

        // Specialization 5: general soft y_probs with stack buffer (total_C <= 64)
        // and block convex secant upper-bound pruning.
        constexpr std::size_t kBlock = 16;
        constexpr std::size_t kStackC = 64;
        const std::size_t total_C = total_classes_;
        const double* __restrict yp = y_probs_.data();
        const double* __restrict pp = parent_probs->data();
        double s_a[kStackC], s_b[kStackC], s_l[kStackC], s_ga[kStackC], s_gb[kStackC], s_ub_base[kStackC], s_slope[kStackC];
        thread_local std::vector<double> tl_a, tl_b, tl_l, tl_ga, tl_gb, tl_ub_base, tl_slope;
        double* __restrict a = s_a;
        double* __restrict b = s_b;
        double* __restrict lp = s_l;
        double* __restrict ga = s_ga;
        double* __restrict gb = s_gb;
        double* __restrict ub_base = s_ub_base;
        double* __restrict slope = s_slope;
        if (total_C > kStackC) {
            tl_a.resize(total_C); tl_b.resize(total_C); tl_l.resize(total_C);
            tl_ga.resize(total_C); tl_gb.resize(total_C);
            tl_ub_base.resize(total_C); tl_slope.resize(total_C);
            a = tl_a.data(); b = tl_b.data(); lp = tl_l.data();
            ga = tl_ga.data(); gb = tl_gb.data();
            ub_base = tl_ub_base.data(); slope = tl_slope.data();
        }
        const double* row0 = yp + static_cast<std::size_t>(list[0]) * total_C;
        for (std::size_t k = 0; k < total_C; ++k) a[k] = row0[k];
        double low_start = column[list[0]];
        bool have_ga = false;
        const std::size_t half = nids / 2;
        for (std::size_t base = 1; base < len; base += kBlock) {
            if ((base & 255U) == 1 && base > 1 && check_stop()) return false;
            const std::size_t end = std::min(len, base + kBlock);
            for (std::size_t k = 0; k < total_C; ++k) b[k] = a[k];
            double low = low_start;
            bool any_cut = false;
            for (std::size_t index = base; index < end; ++index) {
                const std::int32_t id = list[index];
                const double high = column[id];
                any_cut |= (high > low + kFeatureThreshold);
                const double* row = yp + static_cast<std::size_t>(id) * total_C;
                for (std::size_t k = 0; k < total_C; ++k) b[k] += row[k];
                low = high;
            }
            if (any_cut) {
                if (!have_ga) {
                    for (std::size_t k = 0; k < total_C; ++k)
                        ga[k] = xlogx(a[k]) + xlogx(pp[k] - a[k]);
                    have_ga = true;
                }
                double u_s0 = 0.0;
                for (std::size_t k = 0; k < total_C; ++k) {
                    gb[k] = xlogx(b[k]) + xlogx(pp[k] - b[k]);
                    u_s0 += std::max(ga[k], gb[k]);
                }
                const std::size_t l_mid = std::clamp(half, base, end - 1);
                const double min_n_term = d_M * (lut[l_mid] + lut[nids - l_mid]);
                const double block_eps = 1e-10 * std::max(1.0, std::abs(u_s0) + d_M * parent_n_phi);
                if (u_s0 - min_n_term >= score_gate - block_eps) {
                    for (std::size_t k = 0; k < total_C; ++k) {
                        const double span = b[k] - a[k];
                        if (span > 1e-12) {
                            slope[k] = (gb[k] - ga[k]) / span;
                            ub_base[k] = ga[k];
                        } else {
                            slope[k] = 0.0;
                            ub_base[k] = std::max(ga[k], gb[k]);
                        }
                        lp[k] = a[k];
                    }
                    double llow = low_start;
                    for (std::size_t index = base; index < end; ++index) {
                        const std::int32_t id = list[index];
                        const double high = column[id];
                        if (high > llow + kFeatureThreshold) {
                            const double n_term = d_M * (lut[index] + lut[nids - index]);
                            double ub_s0 = 0.0;
                            for (std::size_t k = 0; k < total_C; ++k)
                                ub_s0 += ub_base[k] + slope[k] * (lp[k] - a[k]);
                            if (ub_s0 - n_term >= score_gate - block_eps) {
                                double s0 = 0.0;
                                for (std::size_t k = 0; k < total_C; ++k) {
                                    const double lk = lp[k];
                                    s0 += xlogx(lk) + xlogx(pp[k] - lk);
                                }
                                const double score = s0 - n_term;
                                if (score >= score_gate) try_update(score, llow, high);
                            }
                        }
                        const double* row = yp + static_cast<std::size_t>(id) * total_C;
                        for (std::size_t k = 0; k < total_C; ++k) lp[k] += row[k];
                        llow = high;
                    }
                }
                for (std::size_t k = 0; k < total_C; ++k) ga[k] = gb[k];
            } else {
                have_ga = false;
            }
            for (std::size_t k = 0; k < total_C; ++k) a[k] = b[k];
            low_start = low;
        }
        return true;
    }

    inline std::size_t row_work_factor() const noexcept {
        if (regression_) return n_outputs_;
        if (y_is_probs_) return std::max<std::size_t>(1, total_classes_);
        return n_outputs_;
    }

    // One feature's Gini, entropy, or regression sweep over `list[0..len)` (nids = member count).
    // check_stop() is evaluated once per 256-element block; returns false when aborting.
    template <class CheckStop>
    bool sweep_any(const std::int32_t* list, std::size_t len,
                   std::size_t feature, std::size_t nids, double root_size,
                   const std::vector<int>& parent_counts, std::int64_t parent_sq,
                   double parent_impurity, std::vector<int>& left_counts,
                   Split& best, CheckStop&& check_stop,
                   const std::pair<long double, long double>* precomputed_reg = nullptr,
                   const double* precomputed_reg_origins = nullptr,
                   const double* precomputed_reg_totals = nullptr,
                   const std::vector<double>* parent_probs = nullptr,
                   double parent_sum_phi = 0.0) const {
        if (regression_) {
            if (n_outputs_ == 1) {
                return sweep_regression_impl(list, len, feature, nids, root_size, best, check_stop, precomputed_reg);
            }
            return sweep_regression_multi_impl(list, len, feature, nids, root_size,
                                               precomputed_reg_origins, precomputed_reg_totals, best, check_stop);
        }
        if (criterion_ == Criterion::LogLoss) {
            return sweep_entropy_impl(list, len, feature, nids, parent_counts, parent_probs,
                                      parent_sum_phi, left_counts, best, check_stop);
        }
        if (n_outputs_ > 1) {
            return sweep_gini_multi_impl(list, len, feature, nids, root_size, parent_counts,
                                         parent_sq, parent_impurity, left_counts, best, check_stop);
        }
        if (n_classes_ <= 1) return true;
        if (n_classes_ == 2) {
            return sweep_gini_impl<true>(list, len, feature, nids, root_size, parent_counts, parent_sq, parent_impurity, left_counts, best, check_stop);
        }
        return sweep_gini_impl<false>(list, len, feature, nids, root_size, parent_counts, parent_sq, parent_impurity, left_counts, best, check_stop);
    }

    struct NodeStats {
        std::vector<int> counts;
        std::vector<double> prob_sums;  // populated only when y_is_probs_
        double sum_phi = 0.0;
        double irr_entropy = 0.0;
        long double reg_origin = 0.0L;
        long double reg_total = 0.0L;
        std::vector<double> reg_origins;  // SoA: populated only when regression_ && n_outputs_ > 1
        std::vector<double> reg_totals;   // SoA: populated only when regression_ && n_outputs_ > 1
        bool reg_varying = false;
        double leaf_cost = 0.0;
        double leaf_prediction = 0.0;
        std::vector<double> leaf_predictions;  // populated only when n_outputs_ > 1
        std::size_t sample_count = 0;
    };

    // [SPEED-6] + [BOUND-1] Reusable per-depth flat presorted feature buffers and
    // sufficient-statistic frames for CART rollouts (cart_guidance_impl & deterministic_cart).
    struct RolloutWorkBuf {
        std::vector<std::vector<std::int32_t>> levels;
        std::vector<std::vector<std::size_t>> live_feats;
        std::vector<std::vector<std::int32_t>> left_ids;
        std::vector<std::vector<std::int32_t>> right_ids;
        std::vector<std::vector<int>> right_counts;
        std::vector<std::vector<double>> right_prob_sums;
        std::vector<double> right_irr;
        std::vector<NodeStats> stats;
        std::vector<std::uint8_t> side_tag;
        std::uint8_t side_gen = 0;

        void ensure_depth(std::size_t d) {
            if (levels.size() <= d) {
                const std::size_t n = d + 1;
                levels.resize(n);
                live_feats.resize(n);
                left_ids.resize(n);
                right_ids.resize(n);
                right_counts.resize(n);
                right_prob_sums.resize(n);
                right_irr.resize(n, 0.0);
                stats.resize(n);
            }
        }

        std::uint8_t next_tag(std::size_t n_samples) {
            if (side_tag.size() < n_samples) {
                side_tag.assign(n_samples, 0);
                side_gen = 1;
                return 1;
            }
            if (++side_gen == 0) {
                std::fill(side_tag.begin(), side_tag.end(), 0);
                side_gen = 1;
            }
            return side_gen;
        }
    };

    // ext_mask: with filtered_orders, sweep those (parent) orders restricted to ext_mask members.
    void fill_counts(const std::int32_t* ids, std::size_t m, std::vector<int>& out) const {
        if (regression_ || y_is_probs_) {
            out.clear();
            return;
        }
        if (n_outputs_ == 1 && n_classes_ == 2) {
            out.resize(2);
            const std::int32_t* y = y_.data();
            int c1 = 0;
            for (std::size_t i = 0; i < m; ++i) c1 += y[ids[i]];
            out[0] = static_cast<int>(m) - c1;
            out[1] = c1;
            return;
        }
        out.assign(total_classes_, 0);
        const std::int32_t* y = y_.data();
        const std::size_t M = n_outputs_;
        if (M == 1) {
            for (std::size_t i = 0; i < m; ++i) ++out[static_cast<std::size_t>(y[ids[i]])];
            return;
        }
        for (std::size_t i = 0; i < m; ++i) {
            const std::int32_t* yr = y + static_cast<std::size_t>(ids[i]) * M;
            for (std::size_t o = 0; o < M; ++o)
                ++out[static_cast<std::size_t>(yr[o])];
        }
    }

    void fill_counts(const std::vector<std::int32_t>& ids, std::vector<int>& out) const {
        fill_counts(ids.data(), ids.size(), out);
    }

    double gini_from_counts(const std::vector<int>& counts, std::size_t m, std::int64_t& sq_out) const {
        if (m == 0) {
            sq_out = 0;
            return 0.0;
        }
        std::int64_t sq = 0;
        for (const int c : counts) sq += static_cast<std::int64_t>(c) * c;
        sq_out = sq;
        return 1.0 - static_cast<double>(sq) * inv_n_outputs_ / (static_cast<double>(m) * m);
    }

    void finalize_classification_stats(NodeStats& st, std::size_t m) const {
        st.sample_count = m;
        if (m == 0) {
            st.leaf_prediction = 0.0;
            st.leaf_predictions.clear();
            st.leaf_cost = 0.0;
            st.sum_phi = 0.0;
            return;
        }
        if (y_is_probs_) {
            st.leaf_cost = excess_kl_from_probs(m, st.prob_sums.data(), st.irr_entropy, st.sum_phi);
            fill_majority_predictions(st.prob_sums.data(), st.leaf_prediction, st.leaf_predictions);
            return;
        }
        if (n_outputs_ == 1 && n_classes_ == 2) {
            const int label = st.counts[1] > st.counts[0] ? 1 : 0;
            st.leaf_prediction = static_cast<double>(label);
            st.leaf_predictions.clear();
            if (criterion_ == Criterion::LogLoss) {
                st.leaf_cost = excess_kl_from_int_counts(m, st.counts.data(), st.sum_phi);
            } else {
                st.leaf_cost = static_cast<double>(m - static_cast<std::size_t>(st.counts[label]));
            }
            return;
        }
        finalize_hard_classification_side(
            m, st.counts.data(), st.leaf_prediction, st.leaf_predictions, st.leaf_cost, st.sum_phi);
    }

    void compute_node_stats(const std::int32_t* ids, std::size_t m, NodeStats& st) const {
        st.sample_count = m;
        if (regression_) {
            st.counts.clear();
            st.prob_sums.clear();
            if (m == 0) {
                st.reg_origin = 0.0L;
                st.reg_total = 0.0L;
                st.reg_origins.clear();
                st.reg_totals.clear();
                st.reg_varying = false;
                st.leaf_prediction = 0.0;
                st.leaf_predictions.clear();
                st.leaf_cost = 0.0;
                return;
            }
            const double* targets = targets_.data();
            const std::size_t M = n_outputs_;
            if (M == 1) {
                st.reg_origins.clear();
                st.reg_totals.clear();
                st.leaf_predictions.clear();
                const double origin = targets[ids[0]];
                long double sum_offset = 0.0L;
                bool varying = false;
                for (std::size_t i = 1; i < m; ++i) {
                    const double val = targets[ids[i]];
                    varying |= (val != origin);
                    sum_offset += val - origin;
                }
                st.reg_origin = origin;
                st.reg_total = sum_offset;
                st.reg_varying = varying;
                if (!varying) {
                    st.leaf_prediction = origin;
                    st.leaf_cost = 0.0;
                    return;
                }
                const long double mean_offset = sum_offset / static_cast<long double>(m);
                long double loss = 0.0L;
                for (std::size_t i = 0; i < m; ++i) {
                    const long double d = (targets[ids[i]] - origin) - mean_offset;
                    loss += d * d;
                }
                const double mean = static_cast<double>(origin + mean_offset);
                const long double rounding = (static_cast<long double>(mean) - origin) - mean_offset;
                st.leaf_prediction = mean;
                st.leaf_cost = static_cast<double>(loss + rounding * (rounding * m));
                return;
            }
            // Row-outer / output-inner matches AoS targets_ layout and fills SoA reg_origins/reg_totals.
            st.reg_origins.resize(M);
            st.reg_totals.assign(M, 0.0);
            st.leaf_predictions.resize(M);
            thread_local std::vector<long double> tl_mean_off, tl_loss;
            tl_mean_off.resize(M);
            tl_loss.assign(M, 0.0L);
            const double* row0 = targets + static_cast<std::size_t>(ids[0]) * M;
            for (std::size_t o = 0; o < M; ++o) st.reg_origins[o] = row0[o];
            bool any_varying = false;
            for (std::size_t i = 1; i < m; ++i) {
                const double* row = targets + static_cast<std::size_t>(ids[i]) * M;
                for (std::size_t o = 0; o < M; ++o) {
                    const double d = row[o] - st.reg_origins[o];
                    any_varying |= (d != 0.0);
                    st.reg_totals[o] += d;
                }
            }
            st.reg_varying = any_varying;
            if (!any_varying) {
                for (std::size_t o = 0; o < M; ++o) st.leaf_predictions[o] = st.reg_origins[o];
                st.leaf_prediction = st.leaf_predictions[0];
                st.leaf_cost = 0.0;
                return;
            }
            const long double inv_m = 1.0L / static_cast<long double>(m);
            for (std::size_t o = 0; o < M; ++o)
                tl_mean_off[o] = static_cast<long double>(st.reg_totals[o]) * inv_m;
            for (std::size_t i = 0; i < m; ++i) {
                const double* row = targets + static_cast<std::size_t>(ids[i]) * M;
                for (std::size_t o = 0; o < M; ++o) {
                    const long double d = (row[o] - st.reg_origins[o]) - tl_mean_off[o];
                    tl_loss[o] += d * d;
                }
            }
            double total_loss = 0.0;
            for (std::size_t o = 0; o < M; ++o) {
                const double mean = static_cast<double>(st.reg_origins[o] + tl_mean_off[o]);
                const long double rounding = (static_cast<long double>(mean) - st.reg_origins[o]) - tl_mean_off[o];
                st.leaf_predictions[o] = mean;
                total_loss += static_cast<double>(tl_loss[o] + rounding * (rounding * m));
            }
            st.leaf_prediction = st.leaf_predictions[0];
            st.leaf_cost = total_loss * inv_n_outputs_;
        } else if (y_is_probs_) {
            st.counts.clear();
            st.prob_sums.assign(total_classes_, 0.0);
            double irr = 0.0;
            const double* yp = y_probs_.data();
            const double* hi = sample_irr_entropy_.data();
            double* dst = st.prob_sums.data();
            for (std::size_t i = 0; i < m; ++i) {
                const auto r = static_cast<std::size_t>(ids[i]);
                const double* src = yp + r * total_classes_;
                for (std::size_t k = 0; k < total_classes_; ++k) dst[k] += src[k];
                irr += hi[r];
            }
            st.irr_entropy = irr;
            finalize_classification_stats(st, m);
        } else {
            fill_counts(ids, m, st.counts);
            finalize_classification_stats(st, m);
        }
    }

    // Partition `ids[0..m)` into `wb.left_ids[next_level]` and `wb.right_ids[next_level]`
    // preserving relative order, and for classification also accumulate left/right counts/probs.
    // For y_is_probs_, BOTH left and right sums/irr_entropy are accumulated directly (no subtraction)
    // to guarantee bit-exact equality with compute_node_stats and materialize_commit.
    bool partition_rollout(RolloutWorkBuf& wb, std::size_t next_level,
                           const std::int32_t* ids, std::size_t m, const Split& split,
                           const NodeStats& parent_stats,
                           std::size_t& nl_out, std::size_t& nr_out,
                           std::vector<int>& left_counts_out, std::vector<int>& right_counts_out,
                           bool poll_search) {
        wb.ensure_depth(next_level);
        auto& lvec = wb.left_ids[next_level];
        auto& rvec = wb.right_ids[next_level];
        if (lvec.size() < m) lvec.resize(m);
        if (rvec.size() < m) rvec.resize(m);
        std::int32_t* __restrict ldst = lvec.data();
        std::int32_t* __restrict rdst = rvec.data();
        const double* col = col_ptr(static_cast<std::size_t>(split.feature));
        const double threshold = split.threshold;
        std::size_t nl = 0, nr = 0;
        if (regression_) {
            for (std::size_t i = 0; i < m; ++i) {
                if (poll_search && (i & 255U) == 0 && i > 0
                    && (deadline_expired() || memory_limit_exceeded())) {
                    return false;
                }
                const std::int32_t id = ids[i];
                if (col[id] <= threshold) ldst[nl++] = id;
                else rdst[nr++] = id;
            }
        } else if (y_is_probs_) {
            const std::size_t total_C = total_classes_;
            const double* yp = y_probs_.data();
            const double* hi = sample_irr_entropy_.data();
            auto& lp_vec = wb.stats[next_level].prob_sums;
            auto& rp_vec = wb.right_prob_sums[next_level];
            lp_vec.assign(total_C, 0.0);
            rp_vec.assign(total_C, 0.0);
            double* __restrict lp = lp_vec.data();
            double* __restrict rp = rp_vec.data();
            double l_irr = 0.0, r_irr = 0.0;
            for (std::size_t i = 0; i < m; ++i) {
                if (poll_search && (i & 255U) == 0 && i > 0
                    && (deadline_expired() || memory_limit_exceeded())) {
                    return false;
                }
                const std::int32_t id = ids[i];
                const auto r = static_cast<std::size_t>(id);
                const double* src = yp + r * total_C;
                if (col[id] <= threshold) {
                    ldst[nl++] = id;
                    for (std::size_t k = 0; k < total_C; ++k) lp[k] += src[k];
                    l_irr += hi[r];
                } else {
                    rdst[nr++] = id;
                    for (std::size_t k = 0; k < total_C; ++k) rp[k] += src[k];
                    r_irr += hi[r];
                }
            }
            wb.stats[next_level].irr_entropy = l_irr;
            wb.right_irr[next_level] = r_irr;
        } else if (n_outputs_ == 1 && n_classes_ == 2) {
            const std::int32_t* y = y_.data();
            int lc1 = 0;
            for (std::size_t i = 0; i < m; ++i) {
                if (poll_search && (i & 255U) == 0 && i > 0
                    && (deadline_expired() || memory_limit_exceeded())) {
                    return false;
                }
                const std::int32_t id = ids[i];
                if (col[id] <= threshold) {
                    ldst[nl++] = id;
                    lc1 += y[id];
                } else {
                    rdst[nr++] = id;
                }
            }
            left_counts_out.resize(2);
            right_counts_out.resize(2);
            const int lc0 = static_cast<int>(nl) - lc1;
            left_counts_out[0] = lc0;
            left_counts_out[1] = lc1;
            right_counts_out[0] = parent_stats.counts[0] - lc0;
            right_counts_out[1] = parent_stats.counts[1] - lc1;
        } else {
            const std::int32_t* y = y_.data();
            const std::size_t M = n_outputs_;
            const std::size_t total_C = total_classes_;
            left_counts_out.assign(total_C, 0);
            for (std::size_t i = 0; i < m; ++i) {
                if (poll_search && (i & 255U) == 0 && i > 0
                    && (deadline_expired() || memory_limit_exceeded())) {
                    return false;
                }
                const std::int32_t id = ids[i];
                if (col[id] <= threshold) {
                    ldst[nl++] = id;
                    if (M == 1) {
                        ++left_counts_out[static_cast<std::size_t>(y[id])];
                    } else {
                        const std::int32_t* yr = y + static_cast<std::size_t>(id) * M;
                        for (std::size_t o = 0; o < M; ++o)
                            ++left_counts_out[static_cast<std::size_t>(yr[o])];
                    }
                } else {
                    rdst[nr++] = id;
                }
            }
            right_counts_out.resize(total_C);
            for (std::size_t k = 0; k < total_C; ++k) {
                right_counts_out[k] = parent_stats.counts[k] - left_counts_out[k];
            }
        }
        nl_out = nl;
        nr_out = nr;
        return true;
    }

    // [SPEED-6] Materialize compact per-feature sorted lists into wb.levels[dst_level]
    // (stride = m + 1 per feature, indexed by f * stride so parallel writes are race-free)
    // from a FeatureOrders source (local_orders, ro_parent_orders, or global order_).
    std::size_t materialize_from_orders(
        RolloutWorkBuf& wb, const FeatureOrders& src_orders,
        const std::int32_t* ids, std::size_t m, std::size_t dst_level,
        bool poll_search, bool* aborted) {
        if (aborted) *aborted = false;
        if (m < 2 || n_features_ == 0) return 0;
        wb.ensure_depth(dst_level);
        auto& out_buf = wb.levels[dst_level];
        auto& out_feats = wb.live_feats[dst_level];
        const std::size_t stride = m + 1;
        const std::size_t needed = n_features_ * stride;
        if (out_buf.size() < needed) out_buf.resize(needed);
        if (out_feats.size() < n_features_) out_feats.resize(n_features_);

        std::uint8_t tag = 0;
        std::uint8_t* side = nullptr;
        auto ensure_side_tag = [&] {
            if (!side) {
                tag = wb.next_tag(n_samples_);
                side = wb.side_tag.data();
                for (std::size_t i = 0; i < m; ++i) side[ids[i]] = tag;
            }
        };

        std::int32_t* out_ptr = out_buf.data();
        std::size_t* feats_ptr = out_feats.data();
        std::size_t out_live = 0;
        std::size_t work = 0;
        const bool small_ids = (m <= 128);
        for (std::size_t f = 0; f < n_features_; ++f) {
            const auto& fo = src_orders[f];
            const std::size_t len = fo.size();
            if (len < 2) continue;
            const double* col = col_ptr(f);
            if (col[fo.back()] <= col[fo.front()] + kFeatureThreshold) continue;

            std::int32_t* __restrict dst = out_ptr + f * stride;
            if (small_ids && len > m * 8) {
                double lo = col[ids[0]], hi = lo;
                for (std::size_t i = 1; i < m; ++i) {
                    const double v = col[ids[i]];
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                if (hi <= lo + kFeatureThreshold) continue;
                work += m;
                if (poll_search && work >= 256) {
                    work &= 255U;
                    if (deadline_expired() || memory_limit_exceeded()) {
                        if (aborted) *aborted = true;
                        return 0;
                    }
                }
                std::memcpy(dst, ids, m * sizeof(std::int32_t));
                std::sort(dst, dst + m, [col](std::int32_t a, std::int32_t b) {
                    const double la = col[a];
                    const double rb = col[b];
                    return la == rb ? a < b : la < rb;
                });
                feats_ptr[out_live++] = f;
            } else {
                ensure_side_tag();
                work += len;
                if (poll_search && work >= 256) {
                    work &= 255U;
                    if (deadline_expired() || memory_limit_exceeded()) {
                        if (aborted) *aborted = true;
                        return 0;
                    }
                }
                compact_by_tag(fo.data(), len, side, tag, dst);
                if (col[dst[m - 1]] > col[dst[0]] + kFeatureThreshold) {
                    feats_ptr[out_live++] = f;
                }
            }
        }
        return out_live;
    }

    // [SPEED-6] Fused parallel materialize + root best_split from FeatureOrders into wb.levels[0]
    // (stride = m + 1 per feature). Keeps each compacted feature slice hot in L1 for its sweep.
    Split materialize_and_best_split_from_orders(
        RolloutWorkBuf& wb, const FeatureOrders& src_orders,
        const std::int32_t* ids, std::size_t m, double root_size,
        const NodeStats& stats, bool poll_search, bool* aborted,
        std::size_t& live_out) {
        if (aborted) *aborted = false;
        live_out = 0;
        if (m < 2 || n_features_ == 0) return {};
        if (regression_ ? !stats.reg_varying : stats.leaf_cost == 0.0) return {};
        if (poll_search && (deadline_expired() || memory_limit_exceeded())) {
            if (aborted) *aborted = true;
            return {};
        }
        const std::size_t split_work = sat_mul(sat_mul(m, n_features_), row_work_factor());
        if (!worker_runtime_ || !worker_runtime_->parallel() || n_features_ < 2
            || split_work < kParallelSplitWork) {
            live_out = materialize_from_orders(wb, src_orders, ids, m, 0, poll_search, aborted);
            if (aborted && *aborted) return {};
            return best_split_flat(
                wb.levels[0].data(), wb.live_feats[0].data(),
                live_out, m, root_size, stats, poll_search, aborted);
        }

        wb.ensure_depth(0);
        auto& out_buf = wb.levels[0];
        auto& out_feats = wb.live_feats[0];
        const std::size_t stride = m + 1;
        const std::size_t needed = n_features_ * stride;
        if (out_buf.size() < needed) out_buf.resize(needed);
        if (out_feats.size() < n_features_) out_feats.resize(n_features_);

        const std::uint8_t tag = wb.next_tag(n_samples_);
        std::uint8_t* __restrict side = wb.side_tag.data();
        for (std::size_t i = 0; i < m; ++i) side[ids[i]] = tag;

        const std::pair<long double, long double> reg_stats{stats.reg_origin, stats.reg_total};
        const std::pair<long double, long double>* reg_ptr = (regression_ && n_outputs_ == 1) ? &reg_stats : nullptr;
        const double* reg_orig_ptr = (regression_ && n_outputs_ > 1) ? stats.reg_origins.data() : nullptr;
        const double* reg_tot_ptr = (regression_ && n_outputs_ > 1) ? stats.reg_totals.data() : nullptr;
        const std::vector<double>* prob_ptr = y_is_probs_ ? &stats.prob_sums : nullptr;
        std::int64_t parent_sq = 0;
        const double parent_impurity = (!regression_ && criterion_ == Criterion::Misclassification)
            ? gini_from_counts(stats.counts, m, parent_sq) : 0.0;
        const double parent_sum_phi = stats.sum_phi;

        std::atomic<bool> cancelled{false};
        thread_local std::vector<Split> tl_results;
        tl_results.resize(n_features_);
        Split* const results_ptr = tl_results.data();
        std::int32_t* const out_ptr = out_buf.data();
        const std::uint8_t* const side_ptr = side;
        const bool small_ids = (m <= 128);

        // Encode dead features as Split::feature == -2 (avoids false sharing on 1-byte tl_live).
        auto evaluate = [&](std::size_t f) {
            results_ptr[f] = {-2, 0.0, -std::numeric_limits<double>::infinity()};
            if (cancelled.load(std::memory_order_relaxed)) return;
            const auto& fo = src_orders[f];
            const std::size_t len = fo.size();
            if (len < 2) return;
            const double* col = col_ptr(f);
            if (col[fo.back()] <= col[fo.front()] + kFeatureThreshold) return;
            std::int32_t* __restrict dst = out_ptr + f * stride;
            if (small_ids && len > m * 8) {
                double lo = col[ids[0]], hi = lo;
                for (std::size_t i = 1; i < m; ++i) {
                    const double v = col[ids[i]];
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                if (hi <= lo + kFeatureThreshold) return;
                std::memcpy(dst, ids, m * sizeof(std::int32_t));
                std::sort(dst, dst + m, [col](std::int32_t a, std::int32_t b) {
                    const double la = col[a];
                    const double rb = col[b];
                    return la == rb ? a < b : la < rb;
                });
            } else {
                compact_by_tag(fo.data(), len, side_ptr, tag, dst);
                if (col[dst[m - 1]] <= col[dst[0]] + kFeatureThreshold) return;
            }
            results_ptr[f] = best_split_for_feature(
                dst, m, m, root_size, stats.counts, parent_sq,
                parent_impurity, f, nullptr, poll_search, cancelled, reg_ptr,
                reg_orig_ptr, reg_tot_ptr, prob_ptr, parent_sum_phi);
        };
        worker_runtime_->parallel_for(
            n_features_, evaluate,
            std::max<std::size_t>(1, split_work / (kParallelSplitWork / 2)));
        if (cancelled.load(std::memory_order_relaxed)) {
            if (aborted) *aborted = true;
            return {};
        }
        std::size_t* feats_ptr = out_feats.data();
        Split best;
        for (std::size_t f = 0; f < n_features_; ++f) {
            if (results_ptr[f].feature != -2) {
                feats_ptr[live_out++] = f;
                if (results_ptr[f].improvement > best.improvement) best = results_ptr[f];
            }
        }
        return best;
    }

    // [SPEED-6] Linearly branchless-filter parent's flat per-feature lists into wb.levels[dst_level],
    // pruning features that become constant in the child (stride = n_child + 1 per feature).
    std::size_t materialize_from_flat(
        RolloutWorkBuf& wb, const std::int32_t* parent_flat,
        const std::size_t* parent_live_feats, std::size_t parent_live_count,
        std::size_t n_parent, const std::int32_t* child_ids, std::size_t n_child,
        std::size_t dst_level, bool poll_search, bool* aborted) {
        if (aborted) *aborted = false;
        if (n_child < 2 || parent_live_count == 0) return 0;
        wb.ensure_depth(dst_level);
        auto& out_buf = wb.levels[dst_level];
        auto& out_feats = wb.live_feats[dst_level];
        const std::size_t parent_stride = n_parent + 1;
        const std::size_t child_stride = n_child + 1;
        const std::size_t needed = n_features_ * child_stride;
        if (out_buf.size() < needed) out_buf.resize(needed);
        if (out_feats.size() < parent_live_count) out_feats.resize(parent_live_count);

        const std::uint8_t tag = wb.next_tag(n_samples_);
        std::uint8_t* __restrict side = wb.side_tag.data();
        for (std::size_t i = 0; i < n_child; ++i) side[child_ids[i]] = tag;

        std::int32_t* out_ptr = out_buf.data();
        std::size_t* feats_ptr = out_feats.data();
        std::size_t out_live = 0;
        std::size_t work = 0;
        for (std::size_t fi = 0; fi < parent_live_count; ++fi) {
            work += n_parent;
            if (poll_search && work >= 256) {
                work &= 255U;
                if (deadline_expired() || memory_limit_exceeded()) {
                    if (aborted) *aborted = true;
                    return 0;
                }
            }
            const std::size_t f = parent_live_feats[fi];
            const std::int32_t* __restrict src = parent_flat + f * parent_stride;
            std::int32_t* __restrict dst = out_ptr + f * child_stride;
            compact_by_tag(src, n_parent, side, tag, dst);
            const double* col = col_ptr(f);
            if (col[dst[n_child - 1]] > col[dst[0]] + kFeatureThreshold) {
                feats_ptr[out_live++] = f;
            }
        }
        return out_live;
    }

    // [SPEED-6] + [BOUND-1] Unmasked best_split over flat per-depth presorted lists
    // (stride = m + 1, indexed by f * stride) with precomputed NodeStats.
    Split best_split_flat(
        const std::int32_t* flat_orders, const std::size_t* live_feats,
        std::size_t live_count, std::size_t m, double root_size,
        const NodeStats& stats, bool poll_search, bool* aborted) {
        if (aborted) *aborted = false;
        if (m < 2 || live_count == 0) return {};
        if (regression_) {
            if (!stats.reg_varying) return {};
        } else if (stats.leaf_cost == 0.0) {
            return {};
        }
        if (poll_search && (deadline_expired() || memory_limit_exceeded())) {
            if (aborted) *aborted = true;
            return {};
        }
        const std::size_t stride = m + 1;
        const std::pair<long double, long double> reg_stats{stats.reg_origin, stats.reg_total};
        const std::pair<long double, long double>* reg_ptr = (regression_ && n_outputs_ == 1) ? &reg_stats : nullptr;
        const double* reg_orig_ptr = (regression_ && n_outputs_ > 1) ? stats.reg_origins.data() : nullptr;
        const double* reg_tot_ptr = (regression_ && n_outputs_ > 1) ? stats.reg_totals.data() : nullptr;
        const std::vector<double>* prob_ptr = y_is_probs_ ? &stats.prob_sums : nullptr;
        std::int64_t parent_sq = 0;
        const double parent_impurity = (!regression_ && criterion_ == Criterion::Misclassification)
            ? gini_from_counts(stats.counts, m, parent_sq) : 0.0;
        const double parent_sum_phi = stats.sum_phi;

        const std::size_t split_work = sat_mul(sat_mul(m, live_count), row_work_factor());
        if (worker_runtime_ && worker_runtime_->parallel() && live_count >= 2
            && split_work >= kParallelSplitWork) {
            std::atomic<bool> cancelled{false};
            thread_local std::vector<Split> tl_results;
            tl_results.resize(live_count);
            Split* const results_ptr = tl_results.data();
            auto evaluate = [&](std::size_t fi) {
                const std::size_t f = live_feats[fi];
                results_ptr[fi] = best_split_for_feature(
                    flat_orders + f * stride, m, m, root_size, stats.counts, parent_sq,
                    parent_impurity, f, nullptr, poll_search, cancelled, reg_ptr,
                    reg_orig_ptr, reg_tot_ptr, prob_ptr, parent_sum_phi);
            };
            worker_runtime_->parallel_for(
                live_count, evaluate,
                std::max<std::size_t>(1, split_work / (kParallelSplitWork / 2)));
            if (cancelled.load(std::memory_order_relaxed)) {
                if (aborted) *aborted = true;
                return {};
            }
            return best_of_splits(results_ptr, live_count);
        }

        thread_local std::vector<int> left_counts;
        if (!regression_ && !y_is_probs_ && !(n_outputs_ == 1 && n_classes_ == 2)) {
            left_counts.resize(total_classes_);
        }
        auto stop = [&] {
            return poll_search && (deadline_expired() || memory_limit_exceeded());
        };
        Split best;
        std::size_t work = 0;
        for (std::size_t fi = 0; fi < live_count; ++fi) {
            work += m;
            if (poll_search && work >= 256) {
                work &= 255U;
                if (deadline_expired() || memory_limit_exceeded()) {
                    if (aborted) *aborted = true;
                    return {};
                }
            }
            const std::size_t f = live_feats[fi];
            if (!sweep_any(flat_orders + f * stride, m, f, m,
                           root_size, stats.counts, parent_sq, parent_impurity,
                           left_counts, best, stop, reg_ptr,
                           reg_orig_ptr, reg_tot_ptr, prob_ptr, parent_sum_phi)) {
                if (aborted) *aborted = true;
                return {};
            }
        }
        return best;
    }

    // [SPEED-6] Fused L1-hot branchless compact + unmasked sweep for depth==1 children:
    // filters each parent feature slice into a thread-local compact buffer (hot in L1)
    // and sweeps unmasked without writing a full F * n_child level buffer.
    Split best_split_flat_masked(
        RolloutWorkBuf& wb,
        const std::int32_t* parent_flat, const std::size_t* parent_live_feats,
        std::size_t parent_live_count, std::size_t n_parent,
        const std::int32_t* child_ids, std::size_t n_child, double root_size,
        const NodeStats& stats, bool poll_search, bool* aborted) {
        if (aborted) *aborted = false;
        if (n_child < 2 || parent_live_count == 0) return {};
        if (regression_) {
            if (!stats.reg_varying) return {};
        } else if (stats.leaf_cost == 0.0) {
            return {};
        }
        if (poll_search && (deadline_expired() || memory_limit_exceeded())) {
            if (aborted) *aborted = true;
            return {};
        }
        const std::size_t parent_stride = n_parent + 1;
        const std::uint8_t tag = wb.next_tag(n_samples_);
        std::uint8_t* __restrict side = wb.side_tag.data();
        for (std::size_t i = 0; i < n_child; ++i) side[child_ids[i]] = tag;

        const std::pair<long double, long double> reg_stats{stats.reg_origin, stats.reg_total};
        const std::pair<long double, long double>* reg_ptr = (regression_ && n_outputs_ == 1) ? &reg_stats : nullptr;
        const double* reg_orig_ptr = (regression_ && n_outputs_ > 1) ? stats.reg_origins.data() : nullptr;
        const double* reg_tot_ptr = (regression_ && n_outputs_ > 1) ? stats.reg_totals.data() : nullptr;
        const std::vector<double>* prob_ptr = y_is_probs_ ? &stats.prob_sums : nullptr;
        std::int64_t parent_sq = 0;
        const double parent_impurity = (!regression_ && criterion_ == Criterion::Misclassification)
            ? gini_from_counts(stats.counts, n_child, parent_sq) : 0.0;
        const double parent_sum_phi = stats.sum_phi;

        const std::size_t split_work = sat_mul(sat_mul(n_parent, parent_live_count), row_work_factor());
        if (worker_runtime_ && worker_runtime_->parallel() && parent_live_count >= 2
            && split_work >= kParallelSplitWork) {
            std::atomic<bool> cancelled{false};
            thread_local std::vector<Split> tl_results;
            tl_results.resize(parent_live_count);
            Split* const results_ptr = tl_results.data();
            const std::uint8_t* const side_ptr = side;
            auto evaluate = [&](std::size_t fi) {
                if (cancelled.load(std::memory_order_relaxed)) {
                    results_ptr[fi] = {};
                    return;
                }
                const std::size_t f = parent_live_feats[fi];
                const std::int32_t* __restrict src = parent_flat + f * parent_stride;
                thread_local std::vector<std::int32_t> tl_compact;
                if (tl_compact.size() < n_child + 1) tl_compact.resize(n_child + 1);
                std::int32_t* __restrict dst = tl_compact.data();
                const std::size_t k = compact_by_tag(src, n_parent, side_ptr, tag, dst);
                const double* col = col_ptr(f);
                if (k < 2 || col[dst[k - 1]] <= col[dst[0]] + kFeatureThreshold) {
                    results_ptr[fi] = {};
                    return;
                }
                results_ptr[fi] = best_split_for_feature(
                    dst, k, n_child, root_size, stats.counts, parent_sq,
                    parent_impurity, f, nullptr, poll_search, cancelled, reg_ptr,
                    reg_orig_ptr, reg_tot_ptr, prob_ptr, parent_sum_phi);
            };
            worker_runtime_->parallel_for(
                parent_live_count, evaluate,
                std::max<std::size_t>(1, split_work / (kParallelSplitWork / 2)));
            if (cancelled.load(std::memory_order_relaxed)) {
                if (aborted) *aborted = true;
                return {};
            }
            return best_of_splits(results_ptr, parent_live_count);
        }

        thread_local std::vector<int> left_counts;
        thread_local std::vector<std::int32_t> tl_compact;
        if (tl_compact.size() < n_child + 1) tl_compact.resize(n_child + 1);
        std::int32_t* __restrict dst = tl_compact.data();
        if (!regression_ && !y_is_probs_ && !(n_outputs_ == 1 && n_classes_ == 2)) {
            left_counts.resize(total_classes_);
        }
        auto stop = [&] {
            return poll_search && (deadline_expired() || memory_limit_exceeded());
        };
        Split best;
        std::size_t work = 0;
        for (std::size_t fi = 0; fi < parent_live_count; ++fi) {
            work += n_parent;
            if (poll_search && work >= 256) {
                work &= 255U;
                if (deadline_expired() || memory_limit_exceeded()) {
                    if (aborted) *aborted = true;
                    return {};
                }
            }
            const std::size_t f = parent_live_feats[fi];
            const std::int32_t* __restrict src = parent_flat + f * parent_stride;
            const std::size_t k = compact_by_tag(src, n_parent, side, tag, dst);
            const double* col = col_ptr(f);
            if (k < 2 || col[dst[k - 1]] <= col[dst[0]] + kFeatureThreshold) continue;
            if (!sweep_any(dst, k, f, n_child,
                           root_size, stats.counts, parent_sq, parent_impurity,
                           left_counts, best, stop, reg_ptr,
                           reg_orig_ptr, reg_tot_ptr, prob_ptr, parent_sum_phi)) {
                if (aborted) *aborted = true;
                return {};
            }
        }
        return best;
    }

    Split best_split_serial(const std::vector<std::int32_t>& ids, double root_size,
                            bool poll_search, bool* aborted,
                            const FeatureOrders* filtered_orders,
                            const std::uint8_t* ext_mask = nullptr,
                            const NodeStats* precomputed_stats = nullptr) {
        if (aborted) *aborted = false;
        const std::size_t m = ids.size();
        if (m < 2) return {};
        if (poll_search && (deadline_expired() || memory_limit_exceeded())) {
            if (aborted) *aborted = true;
            return {};
        }
        thread_local std::vector<int> left_counts;
        thread_local NodeStats tl_local_stats;
        const NodeStats* stats_ptr = precomputed_stats;
        if (!stats_ptr) {
            compute_node_stats(ids.data(), m, tl_local_stats);
            stats_ptr = &tl_local_stats;
        }
        if (regression_ ? !stats_ptr->reg_varying : stats_ptr->leaf_cost == 0.0) return {};
        const std::pair<long double, long double> reg_stats{stats_ptr->reg_origin, stats_ptr->reg_total};
        const std::pair<long double, long double>* reg_ptr =
            (regression_ && n_outputs_ == 1) ? &reg_stats : nullptr;
        const double* reg_orig_ptr = (regression_ && n_outputs_ > 1) ? stats_ptr->reg_origins.data() : nullptr;
        const double* reg_tot_ptr = (regression_ && n_outputs_ > 1) ? stats_ptr->reg_totals.data() : nullptr;
        const std::vector<double>* prob_ptr = y_is_probs_ ? &stats_ptr->prob_sums : nullptr;
        const std::vector<int>& parent_counts = stats_ptr->counts;
        const double parent_sum_phi = stats_ptr->sum_phi;

        const std::uint8_t* mask = filtered_orders ? ext_mask : nullptr;
        thread_local std::vector<std::uint8_t> tl_included;
        bool own_mask = false;
        const bool small_ids = (m <= 128);
        // Only build the full n_samples_ mask when we will actually scan a masked order list.
        auto ensure_own_mask = [&] {
            if (!own_mask && !filtered_orders) {
                if (tl_included.size() != n_samples_) tl_included.assign(n_samples_, 0);
                std::uint8_t* inc = tl_included.data();
                for (const std::int32_t id : ids) inc[id] = 1;
                mask = inc;
                own_mask = true;
            }
        };
        auto clear_own_mask = [&] {
            if (own_mask) {
                std::uint8_t* inc = tl_included.data();
                for (const std::int32_t id : ids) inc[id] = 0;
                own_mask = false;
            }
        };

        std::int64_t parent_sq = 0;
        const double parent_impurity = (!regression_ && criterion_ == Criterion::Misclassification)
            ? gini_from_counts(parent_counts, m, parent_sq) : 0.0;
        Split best;
        if (!regression_ && !y_is_probs_ && !(n_outputs_ == 1 && n_classes_ == 2)) {
            left_counts.resize(total_classes_);
        }
        auto stop = [&] {
            return poll_search && (deadline_expired() || memory_limit_exceeded());
        };
        thread_local std::vector<std::int32_t> local_sorted;
        std::size_t work = 0;
        for (std::size_t feature = 0; feature < n_features_; ++feature) {
            const auto& feature_order = filtered_orders
                ? (*filtered_orders)[feature] : (*order_)[feature];
            const std::size_t len = feature_order.size();
            if (len < 2) continue;
            const double* col = col_ptr(feature);
            if (filtered_orders
                && col[feature_order.back()] <= col[feature_order.front()] + kFeatureThreshold) {
                continue;
            }
            const bool masked = !filtered_orders || ext_mask != nullptr;
            if (masked && small_ids && len > m * 8) {
                double lo = col[ids[0]], hi = lo;
                for (std::size_t index = 1; index < m; ++index) {
                    const double v = col[ids[index]];
                    if (v < lo) lo = v;
                    if (v > hi) hi = v;
                }
                if (hi <= lo + kFeatureThreshold) continue;
                work += m;
                if (poll_search && work >= 256) {
                    work &= 255U;
                    if (deadline_expired() || memory_limit_exceeded()) {
                        clear_own_mask();
                        if (aborted) *aborted = true;
                        return {};
                    }
                }
                local_sorted.assign(ids.begin(), ids.end());
                std::sort(local_sorted.begin(), local_sorted.end(),
                          [col](std::int32_t a, std::int32_t b) {
                              const double la = col[a];
                              const double rb = col[b];
                              return la == rb ? a < b : la < rb;
                          });
                if (!sweep_any(local_sorted.data(), m, feature, m,
                               root_size, parent_counts, parent_sq, parent_impurity,
                               left_counts, best, stop, reg_ptr,
                               reg_orig_ptr, reg_tot_ptr, prob_ptr, parent_sum_phi)) {
                    clear_own_mask();
                    if (aborted) *aborted = true;
                    return {};
                }
                continue;
            }
            if (masked) {
                ensure_own_mask();
                work += len;
                if (poll_search && work >= 256) {
                    work &= 255U;
                    if (deadline_expired() || memory_limit_exceeded()) {
                        clear_own_mask();
                        if (aborted) *aborted = true;
                        return {};
                    }
                }
                if (local_sorted.size() < m + 1) local_sorted.resize(m + 1);
                std::int32_t* __restrict dst = local_sorted.data();
                const std::size_t k = compact_by_mask(feature_order.data(), len, mask, dst);
                if (k < 2 || col[dst[k - 1]] <= col[dst[0]] + kFeatureThreshold) continue;
                if (!sweep_any(dst, k, feature, m,
                               root_size, parent_counts, parent_sq, parent_impurity,
                               left_counts, best, stop, reg_ptr,
                               reg_orig_ptr, reg_tot_ptr, prob_ptr, parent_sum_phi)) {
                    clear_own_mask();
                    if (aborted) *aborted = true;
                    return {};
                }
                continue;
            }
            work += len;
            if (poll_search && work >= 256) {
                work &= 255U;
                if (deadline_expired() || memory_limit_exceeded()) {
                    clear_own_mask();
                    if (aborted) *aborted = true;
                    return {};
                }
            }
            if (!sweep_any(feature_order.data(), len, feature, m,
                           root_size, parent_counts, parent_sq, parent_impurity,
                           left_counts, best, stop, reg_ptr,
                           reg_orig_ptr, reg_tot_ptr, prob_ptr, parent_sum_phi)) {
                clear_own_mask();
                if (aborted) *aborted = true;
                return {};
            }
        }
        clear_own_mask();
        return best;
    }

    Split best_split_for_feature(
        const std::int32_t* list, std::size_t len, std::size_t nids, double root_size,
        const std::vector<int>& parent_counts, std::int64_t parent_sq, double parent_impurity,
        std::size_t feature, const std::uint8_t* mask,
        bool poll_search, std::atomic<bool>& cancelled,
        const std::pair<long double, long double>* precomputed_reg = nullptr,
        const double* precomputed_reg_origins = nullptr,
        const double* precomputed_reg_totals = nullptr,
        const std::vector<double>* parent_probs = nullptr,
        double parent_sum_phi = 0.0) {
        Split best;
        thread_local std::vector<int> left_counts;
        if (!regression_ && !y_is_probs_ && !(n_outputs_ == 1 && n_classes_ == 2)) {
            left_counts.resize(total_classes_);
        }
        auto stop = [&] {
            if (cancelled.load(std::memory_order_relaxed)) return true;
            if (poll_search && (deadline_expired() || memory_limit_exceeded())) {
                cancelled.store(true, std::memory_order_relaxed);
                return true;
            }
            return false;
        };
        if (mask) {
            thread_local std::vector<std::int32_t> tl_compact;
            if (tl_compact.size() < nids + 1) tl_compact.resize(nids + 1);
            std::int32_t* __restrict dst = tl_compact.data();
            const std::size_t k = compact_by_mask(list, len, mask, dst);
            const double* col = col_ptr(feature);
            if (k < 2 || col[dst[k - 1]] <= col[dst[0]] + kFeatureThreshold) return {};
            if (!sweep_any(dst, k, feature, nids, root_size, parent_counts, parent_sq,
                           parent_impurity, left_counts, best, stop,
                           precomputed_reg, precomputed_reg_origins, precomputed_reg_totals,
                           parent_probs, parent_sum_phi))
                return {};
            return best;
        }
        if (!sweep_any(list, len, feature, nids, root_size, parent_counts, parent_sq,
                       parent_impurity, left_counts, best, stop,
                       precomputed_reg, precomputed_reg_origins, precomputed_reg_totals,
                       parent_probs, parent_sum_phi))
            return {};
        return best;
    }

    Split best_split(const std::vector<std::int32_t>& ids, double root_size,
                     bool poll_search = false, bool* aborted = nullptr,
                     const FeatureOrders* filtered_orders = nullptr,
                     const std::uint8_t* ext_mask = nullptr,
                     const NodeStats* precomputed_stats = nullptr) {
        const std::size_t rwf = row_work_factor();
        const std::size_t rough_work = ids.size() * n_features_ * rwf;
        if (!worker_runtime_ || !worker_runtime_->parallel() || n_features_ < 2
            || rough_work < kParallelSplitWork)
            return best_split_serial(
                ids, root_size, poll_search, aborted, filtered_orders, ext_mask, precomputed_stats);
        if (precomputed_stats) {
            if (regression_ ? !precomputed_stats->reg_varying : precomputed_stats->leaf_cost == 0.0) {
                if (aborted) *aborted = false;
                return {};
            }
        }
        thread_local std::vector<std::size_t> tl_eligible;
        tl_eligible.clear();
        for (std::size_t feature = 0; feature < n_features_; ++feature) {
            const auto& order = filtered_orders
                ? (*filtered_orders)[feature] : (*order_)[feature];
            if (feature_is_eligible(order, feature)) tl_eligible.push_back(feature);
        }
        const std::size_t eligible_count = tl_eligible.size();
        const std::size_t split_work = sat_mul(sat_mul(ids.size(), eligible_count), rwf);
        if (eligible_count < 2 || split_work < kParallelSplitWork)
            return best_split_serial(
                ids, root_size, poll_search, aborted, filtered_orders, ext_mask, precomputed_stats);

        if (aborted) *aborted = false;
        if (poll_search && (deadline_expired() || memory_limit_exceeded())) {
            if (aborted) *aborted = true;
            return {};
        }
        if (ids.size() < 2) return {};
        thread_local NodeStats tl_local_stats;
        const NodeStats* stats_ptr = precomputed_stats;
        if (!stats_ptr) {
            compute_node_stats(ids.data(), ids.size(), tl_local_stats);
            stats_ptr = &tl_local_stats;
        }
        if (regression_ ? !stats_ptr->reg_varying : stats_ptr->leaf_cost == 0.0) return {};
        const std::pair<long double, long double> reg_stats{stats_ptr->reg_origin, stats_ptr->reg_total};
        const std::pair<long double, long double>* reg_ptr =
            (regression_ && n_outputs_ == 1) ? &reg_stats : nullptr;
        const double* reg_orig_ptr = (regression_ && n_outputs_ > 1) ? stats_ptr->reg_origins.data() : nullptr;
        const double* reg_tot_ptr = (regression_ && n_outputs_ > 1) ? stats_ptr->reg_totals.data() : nullptr;
        const std::vector<double>* prob_ptr = y_is_probs_ ? &stats_ptr->prob_sums : nullptr;
        const std::vector<int>& parent_counts = stats_ptr->counts;
        const double parent_sum_phi = stats_ptr->sum_phi;

        thread_local std::vector<std::uint8_t> tl_included;
        if (!filtered_orders) {
            if (tl_included.size() != n_samples_) tl_included.assign(n_samples_, 0);
            std::uint8_t* inc = tl_included.data();
            for (const std::int32_t id : ids) inc[id] = 1;
        }
        std::int64_t parent_sq = 0;
        const double parent_impurity = (!regression_ && criterion_ == Criterion::Misclassification)
            ? gini_from_counts(parent_counts, ids.size(), parent_sq) : 0.0;
        const std::uint8_t* mask = filtered_orders ? ext_mask : tl_included.data();
        std::atomic<bool> cancelled{false};
        thread_local std::vector<Split> tl_results;
        tl_results.resize(eligible_count);
        const std::size_t* const eligible_ptr = tl_eligible.data();
        Split* const results_ptr = tl_results.data();
        auto evaluate = [&](std::size_t index) {
            const std::size_t feature = eligible_ptr[index];
            const auto& order = filtered_orders
                ? (*filtered_orders)[feature] : (*order_)[feature];
            results_ptr[index] = best_split_for_feature(
                order.data(), order.size(), ids.size(), root_size, parent_counts, parent_sq,
                parent_impurity, feature, mask, poll_search, cancelled, reg_ptr,
                reg_orig_ptr, reg_tot_ptr, prob_ptr, parent_sum_phi);
        };
        worker_runtime_->parallel_for(
            eligible_count, evaluate,
            std::max<std::size_t>(1, split_work / (kParallelSplitWork / 2)));
        if (!filtered_orders) {
            std::uint8_t* inc = tl_included.data();
            for (const std::int32_t id : ids) inc[id] = 0;
        }
        if (cancelled.load(std::memory_order_relaxed)) {
            if (aborted) *aborted = true;
            return {};
        }
        return best_of_splits(results_ptr, eligible_count);
    }

    // Restricts the global presort to `ids` with a reused scratch mask and exact-size writes.
    // Locally constant features (min/max pre-pass) stay empty, which every reader already skips.
    std::shared_ptr<const FeatureOrders> filter_orders(
        const std::vector<std::int32_t>& ids, bool poll_search, bool* aborted) {
        if (aborted) *aborted = false;
        auto result = std::make_shared<FeatureOrders>(n_features_);
        const std::size_t keep = ids.size();
        if (keep < 2) return result;
        const std::int32_t* id_ptr = ids.data();
        auto feature_varies = [this, id_ptr, keep](std::size_t feature) {
            const double* col = col_ptr(feature);
            double lo = col[id_ptr[0]], hi = lo;
            for (std::size_t i = 1; i < keep; ++i) {
                const double v = col[id_ptr[i]];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            return hi > lo + kFeatureThreshold;
        };
        if (keep <= 128 && n_samples_ > keep * 8) {
            const bool ok = for_features(n_features_ * keep * 4, [&](std::size_t feature) {
                if (poll_search && (deadline_expired() || memory_limit_exceeded())) return false;
                if (!feature_varies(feature)) return true;
                auto& filtered = (*result)[feature];
                filtered.assign(ids.begin(), ids.end());
                const double* col = col_ptr(feature);
                std::sort(filtered.begin(), filtered.end(),
                          [col](std::int32_t a, std::int32_t b) {
                              const double la = col[a];
                              const double rb = col[b];
                              return la == rb ? a < b : la < rb;
                          });
                return true;
            });
            if (!ok) {
                if (aborted) *aborted = true;
                return {};
            }
            return result;
        }
        thread_local std::vector<std::uint8_t> scratch;
        if (scratch.size() != n_samples_) scratch.assign(n_samples_, 0);
        std::uint8_t* mask = scratch.data();
        for (const auto id : ids) mask[id] = 1;
        const bool ok = for_features(n_features_ * n_samples_, [&](std::size_t feature) {
            if (poll_search && (deadline_expired() || memory_limit_exceeded())) return false;
            if (!feature_varies(feature)) return true;
            auto& filtered = (*result)[feature];
            filtered.resize(keep + 1);
            compact_by_mask((*order_)[feature].data(), n_samples_, mask, filtered.data());
            filtered.resize(keep);
            return true;
        });
        for (const auto id : ids) mask[id] = 0;
        if (!ok) {
            if (aborted) *aborted = true;
            return {};
        }
        return result;
    }

    bool pp_parallel(std::size_t work) const {
        return worker_runtime_ && worker_runtime_->parallel() && work >= kParallelFeatureWork;
    }

    // Runs body(feature) for every feature, serially or on the pool. Each body writes only its
    // own feature's outputs. body returns false to abort.
    template <class Body>
    bool for_features(std::size_t work, Body&& body) {
        if (!pp_parallel(work)) {
            for (std::size_t feature = 0; feature < n_features_; ++feature)
                if (!body(feature)) return false;
            return true;
        }
        std::atomic<bool> failed{false};
        worker_runtime_->parallel_for(n_features_, [&](std::size_t feature) {
            if (failed.load(std::memory_order_relaxed)) return;
            if (!body(feature)) failed.store(true, std::memory_order_relaxed);
        }, std::max<std::size_t>(1, work / (kParallelFeatureWork / 2)));
        return !failed.load(std::memory_order_relaxed);
    }

    template <class GoesLeft>
    std::pair<FeatureOrders, FeatureOrders> partition_orders(
        const FeatureOrders& source, std::size_t left_size, std::size_t right_size,
        GoesLeft goes_left, bool poll_search, bool* aborted,
        bool keep_left = true, bool keep_right = true) {
        if (aborted) *aborted = false;
        FeatureOrders left(n_features_), right(n_features_);
        const std::size_t work_total = (left_size + right_size) * n_features_;
        auto partition_one = [&](std::size_t feature) {
            const auto& list = source[feature];
            if (list.size() < 2) return;
            const double* col = col_ptr(feature);
            if (col[list.back()] <= col[list.front()] + kFeatureThreshold) return;
            const std::int32_t* src = list.data();
            const std::size_t len = list.size();
            if (keep_left && keep_right) {
                left[feature].resize(left_size + 1);
                right[feature].resize(right_size + 1);
                std::int32_t* lp = left[feature].data();
                std::int32_t* rp = right[feature].data();
                for (std::size_t index = 0; index < len; ++index) {
                    const std::int32_t id = src[index];
                    const std::uint8_t gl = static_cast<std::uint8_t>(goes_left(id));
                    *lp = id;
                    *rp = id;
                    lp += gl;
                    rp += (gl ^ 1U);
                }
                left[feature].resize(left_size);
                right[feature].resize(right_size);
            } else if (keep_left) {
                left[feature].resize(left_size + 1);
                std::int32_t* lp = left[feature].data();
                for (std::size_t index = 0; index < len; ++index) {
                    const std::int32_t id = src[index];
                    *lp = id;
                    lp += static_cast<std::uint8_t>(goes_left(id));
                }
                left[feature].resize(left_size);
            } else if (keep_right) {
                right[feature].resize(right_size + 1);
                std::int32_t* rp = right[feature].data();
                for (std::size_t index = 0; index < len; ++index) {
                    const std::int32_t id = src[index];
                    *rp = id;
                    rp += static_cast<std::uint8_t>(!goes_left(id));
                }
                right[feature].resize(right_size);
            }
        };
        if (!pp_parallel(work_total)) {
            std::size_t work = 0;
            for (std::size_t feature = 0; feature < n_features_; ++feature) {
                const auto& list = source[feature];
                if (list.size() < 2) continue;
                work += list.size();
                if (poll_search && work >= 4096) {
                    work = 0;
                    if (deadline_expired() || memory_limit_exceeded()) {
                        if (aborted) *aborted = true;
                        return {};
                    }
                }
                partition_one(feature);
            }
            return {std::move(left), std::move(right)};
        }
        // Feature-parallel partitioning; one deadline poll per feature.
        const bool ok = for_features(work_total, [&](std::size_t feature) {
            if (poll_search && (deadline_expired() || memory_limit_exceeded())) return false;
            partition_one(feature);
            return true;
        });
        if (!ok) {
            if (aborted) *aborted = true;
            return {};
        }
        return {std::move(left), std::move(right)};
    }

    std::shared_ptr<const FeatureOrders> retain_orders(FeatureOrders orders) {
        // Budget is live: the last owner to release a set returns its entries.
        if (retained_order_sets_ >= kRetainedOrderSetLimit) return {};
        std::size_t entries = 0;
        for (const auto& feature : orders) {
            if (feature.capacity() > kRetainedOrderEntryLimit - entries) return {};
            entries += feature.capacity();
        }
        if (entries > kRetainedOrderEntryLimit - retained_order_entries_) return {};
        retained_order_entries_ += entries;
        ++retained_order_sets_;
        return std::shared_ptr<const FeatureOrders>(
            new FeatureOrders(std::move(orders)), [this, entries](const FeatureOrders* p) {
                retained_order_entries_ -= entries;
                --retained_order_sets_;
                delete p;
            });
    }

    std::size_t bin_for(std::int32_t id, const FeatureContext& context) const {
        const double current = value(static_cast<std::size_t>(id), static_cast<std::size_t>(context.feature));
        return static_cast<std::size_t>(
            std::lower_bound(context.thresholds.begin(), context.thresholds.end(), current)
            - context.thresholds.begin());
    }

    static inline void merge_bin_reg_stat(std::size_t& cur_size, BinRegStat& dst,
                                          std::size_t other_size, const BinRegStat& src) noexcept {
        if (other_size == 0) return;
        if (cur_size == 0) {
            dst = src;
            cur_size = other_size;
            return;
        }
        const std::size_t new_size = cur_size + other_size;
        const long double delta = (src.origin - dst.origin) + (src.mean_offset - dst.mean_offset);
        const long double weight = static_cast<long double>(other_size) / new_size;
        dst.mean_offset += delta * weight;
        dst.loss += src.loss + delta * (delta * (static_cast<long double>(cur_size) * weight));
        cur_size = new_size;
    }

    static inline double bin_reg_squared_error(std::size_t size, const BinRegStat& st) noexcept {
        if (size <= 1) return 0.0;
        const double mean = static_cast<double>(st.origin + st.mean_offset);
        const long double rounding = (static_cast<long double>(mean) - st.origin) - st.mean_offset;
        return static_cast<double>(st.loss + rounding * (rounding * size));
    }

    Shape make_shape(std::shared_ptr<const FeatureContext> context,
                     std::vector<std::uint8_t> split,
                     std::vector<int> change_points) {
        Shape shape{std::move(context), std::move(split), std::move(change_points), {}, {}};
        const std::size_t M = n_outputs_;
        const std::size_t* bin_sizes = shape.context->bin_sizes.data();
        if (regression_) {
            const BinRegStat* bin_stats = shape.context->bin_stats.data();
            if (M == 1) {
                std::size_t l_sz = 0, r_sz = 0;
                BinRegStat left, right;
                for (std::size_t bin = 0; bin < shape.split.size(); ++bin) {
                    if (shape.split[bin]) merge_bin_reg_stat(l_sz, left, bin_sizes[bin], bin_stats[bin]);
                    else merge_bin_reg_stat(r_sz, right, bin_sizes[bin], bin_stats[bin]);
                }
                shape.left = {l_sz, bin_reg_squared_error(l_sz, left), static_cast<double>(left.origin + left.mean_offset), {}};
                shape.right = {r_sz, bin_reg_squared_error(r_sz, right), static_cast<double>(right.origin + right.mean_offset), {}};
                return shape;
            }
            // Hoist bin merge weight/new_size ONCE per bin outside the o loop.
            thread_local std::vector<BinRegStat> tl_left, tl_right;
            tl_left.assign(M, BinRegStat{});
            tl_right.assign(M, BinRegStat{});
            BinRegStat* __restrict lptr = tl_left.data();
            BinRegStat* __restrict rptr = tl_right.data();
            std::size_t l_sz = 0, r_sz = 0;
            for (std::size_t bin = 0; bin < shape.split.size(); ++bin) {
                const std::size_t other_sz = bin_sizes[bin];
                if (other_sz == 0) continue;
                const BinRegStat* __restrict src = bin_stats + bin * M;
                const bool go_left = shape.split[bin] != 0;
                std::size_t& cur_sz = go_left ? l_sz : r_sz;
                BinRegStat* __restrict dst = go_left ? lptr : rptr;
                if (cur_sz == 0) {
                    std::memcpy(dst, src, M * sizeof(BinRegStat));
                    cur_sz = other_sz;
                    continue;
                }
                const std::size_t new_sz = cur_sz + other_sz;
                const long double weight = static_cast<long double>(other_sz) / new_sz;
                const long double cur_weight = static_cast<long double>(cur_sz) * weight;
                for (std::size_t o = 0; o < M; ++o) {
                    const long double delta = (src[o].origin - dst[o].origin) + (src[o].mean_offset - dst[o].mean_offset);
                    dst[o].mean_offset += delta * weight;
                    dst[o].loss += src[o].loss + delta * (delta * cur_weight);
                }
                cur_sz = new_sz;
            }
            shape.left.size = l_sz;
            shape.right.size = r_sz;
            shape.left.predictions.resize(M);
            shape.right.predictions.resize(M);
            double l_loss = 0.0, r_loss = 0.0;
            for (std::size_t o = 0; o < M; ++o) {
                shape.left.predictions[o] = static_cast<double>(lptr[o].origin + lptr[o].mean_offset);
                shape.right.predictions[o] = static_cast<double>(rptr[o].origin + rptr[o].mean_offset);
                l_loss += bin_reg_squared_error(l_sz, lptr[o]);
                r_loss += bin_reg_squared_error(r_sz, rptr[o]);
            }
            shape.left.prediction = shape.left.predictions[0];
            shape.right.prediction = shape.right.predictions[0];
            shape.left.leaf_error = l_loss * inv_n_outputs_;
            shape.right.leaf_error = r_loss * inv_n_outputs_;
            return shape;
        }
        if (y_is_probs_) {
            const std::size_t total_C = total_classes_;
            const double* bin_probs = shape.context->bin_prob_sums.data();
            const double* bin_irr = shape.context->bin_irr_entropy.data();
            thread_local std::vector<double> tl_lp, tl_rp;
            tl_lp.assign(total_C, 0.0);
            tl_rp.assign(total_C, 0.0);
            double* lp = tl_lp.data();
            double* rp = tl_rp.data();
            double l_irr = 0.0, r_irr = 0.0;
            for (std::size_t bin = 0; bin < shape.split.size(); ++bin) {
                const double* bp = bin_probs + bin * total_C;
                if (shape.split[bin]) {
                    shape.left.size += bin_sizes[bin];
                    l_irr += bin_irr[bin];
                    for (std::size_t k = 0; k < total_C; ++k) lp[k] += bp[k];
                } else {
                    shape.right.size += bin_sizes[bin];
                    r_irr += bin_irr[bin];
                    for (std::size_t k = 0; k < total_C; ++k) rp[k] += bp[k];
                }
            }
            auto fill_side = [&](SideSummary& side, const double* probs, double irr) {
                if (!side.size) return;
                double sum_phi = 0.0;
                side.leaf_error = excess_kl_from_probs(side.size, probs, irr, sum_phi);
                fill_majority_predictions(probs, side.prediction, side.predictions);
            };
            fill_side(shape.left, lp, l_irr);
            fill_side(shape.right, rp, r_irr);
            return shape;
        }
        const std::size_t C = n_classes_;
        const int* bin_counts = shape.context->bin_counts.data();
        if (M == 1 && C == 2) {
            std::size_t l_size = 0, r_size = 0;
            int l1 = 0, r1 = 0;
            for (std::size_t bin = 0; bin < shape.split.size(); ++bin) {
                const int c1 = bin_counts[bin * 2 + 1];
                if (shape.split[bin]) {
                    l_size += bin_sizes[bin];
                    l1 += c1;
                } else {
                    r_size += bin_sizes[bin];
                    r1 += c1;
                }
            }
            shape.left.size = l_size;
            shape.right.size = r_size;
            if (criterion_ == Criterion::LogLoss) {
                const double* lut = xlogx_lut_.data();
                if (l_size) {
                    const int l0 = static_cast<int>(l_size) - l1;
                    shape.left.prediction = l1 > l0 ? 1.0 : 0.0;
                    shape.left.leaf_error = excess_kl_from_sums(
                        l_size, lut[static_cast<std::size_t>(l0)] + lut[static_cast<std::size_t>(l1)], 0.0);
                }
                if (r_size) {
                    const int r0 = static_cast<int>(r_size) - r1;
                    shape.right.prediction = r1 > r0 ? 1.0 : 0.0;
                    shape.right.leaf_error = excess_kl_from_sums(
                        r_size, lut[static_cast<std::size_t>(r0)] + lut[static_cast<std::size_t>(r1)], 0.0);
                }
            } else {
                if (l_size) {
                    const int l0 = static_cast<int>(l_size) - l1;
                    if (l1 > l0) {
                        shape.left.prediction = 1.0;
                        shape.left.leaf_error = static_cast<double>(l0);
                    } else {
                        shape.left.prediction = 0.0;
                        shape.left.leaf_error = static_cast<double>(l1);
                    }
                }
                if (r_size) {
                    const int r0 = static_cast<int>(r_size) - r1;
                    if (r1 > r0) {
                        shape.right.prediction = 1.0;
                        shape.right.leaf_error = static_cast<double>(r0);
                    } else {
                        shape.right.prediction = 0.0;
                        shape.right.leaf_error = static_cast<double>(r1);
                    }
                }
            }
            return shape;
        }
        const std::size_t total_C = total_classes_;
        thread_local std::vector<int> tl_left_counts, tl_right_counts;
        tl_left_counts.assign(total_C, 0);
        tl_right_counts.assign(total_C, 0);
        int* lc = tl_left_counts.data();
        int* rc = tl_right_counts.data();
        for (std::size_t bin = 0; bin < shape.split.size(); ++bin) {
            const int* bc = bin_counts + bin * total_C;
            if (shape.split[bin]) {
                shape.left.size += bin_sizes[bin];
                for (std::size_t k = 0; k < total_C; ++k) lc[k] += bc[k];
            } else {
                shape.right.size += bin_sizes[bin];
                for (std::size_t k = 0; k < total_C; ++k) rc[k] += bc[k];
            }
        }
        auto fill_hard_side = [&](SideSummary& side, const int* counts) {
            if (!side.size) return;
            double sum_phi = 0.0;
            finalize_hard_classification_side(
                side.size, counts, side.prediction, side.predictions, side.leaf_error, sum_phi);
        };
        fill_hard_side(shape.left, lc);
        fill_hard_side(shape.right, rc);
        return shape;
    }

    std::pair<std::vector<std::int32_t>, std::vector<std::int32_t>> materialize_commit(
        const Shape& shape, bool poll_search = false, bool* aborted = nullptr) {
        if (aborted) *aborted = false;
        std::vector<std::int32_t> left, right;
        left.reserve(shape.left.size); right.reserve(shape.right.size);
        for (std::size_t index = 0; index < shape.context->parent_ids->size(); ++index) {
            if (poll_search && (index & 255U) == 0
                && (deadline_expired() || memory_limit_exceeded())) {
                if (aborted) *aborted = true;
                return {};
            }
            const auto id = (*shape.context->parent_ids)[index];
            (shape.split[shape.context->bins[index]] ? left : right).push_back(id);
        }
        return {std::move(left), std::move(right)};
    }

    inline void populate_rollout_child_stats(RolloutWorkBuf& wb, std::size_t level,
                                             const std::int32_t* ids, std::size_t m,
                                             bool is_right) const {
        if (regression_) {
            compute_node_stats(ids, m, wb.stats[level]);
        } else if (y_is_probs_) {
            if (is_right) {
                std::swap(wb.stats[level].prob_sums, wb.right_prob_sums[level]);
                wb.stats[level].irr_entropy = wb.right_irr[level];
            }
            finalize_classification_stats(wb.stats[level], m);
        } else {
            if (is_right) std::swap(wb.stats[level].counts, wb.right_counts[level]);
            finalize_classification_stats(wb.stats[level], m);
        }
    }

    Tree leaf_from_stats(const NodeStats& st) const {
        Tree result;
        result.sample_count = st.sample_count;
        result.prediction = st.leaf_prediction;
        result.predictions = st.leaf_predictions;
        result.cost = st.leaf_cost;
        return result;
    }

    Tree deterministic_cart_node(RolloutWorkBuf& wb, std::size_t level_idx,
                                 const std::int32_t* ids, std::size_t m,
                                 std::size_t live_count, int depth) {
        const std::size_t next = level_idx + 1;
        wb.ensure_depth(next);
        const NodeStats& st = wb.stats[level_idx];
        Tree best = leaf_from_stats(st);
        if (depth == 0 || st.leaf_cost == 0.0) return best;
        const Split split = best_split_flat(
            wb.levels[level_idx].data(), wb.live_feats[level_idx].data(),
            live_count, m, static_cast<double>(m), st, false, nullptr);
        if (!split_admitted(split)) return best;

        std::size_t nl = 0, nr = 0;
        partition_rollout(wb, next, ids, m, split, wb.stats[level_idx], nl, nr,
                          wb.stats[next].counts, wb.right_counts[next], false);
        const std::int32_t* l_ids = wb.left_ids[next].data();
        const std::int32_t* r_ids = wb.right_ids[next].data();

        Tree left_tree;
        if (regression_) compute_node_stats(l_ids, nl, wb.stats[next]);
        else finalize_classification_stats(wb.stats[next], nl);
        if (depth - 1 > 0 && wb.stats[next].leaf_cost > 0.0) {
            const std::size_t child_live = materialize_from_flat(
                wb, wb.levels[level_idx].data(), wb.live_feats[level_idx].data(),
                live_count, m, l_ids, nl, next, false, nullptr);
            left_tree = deterministic_cart_node(wb, next, l_ids, nl, child_live, depth - 1);
        } else {
            left_tree = leaf_from_stats(wb.stats[next]);
        }

        Tree right_tree;
        populate_rollout_child_stats(wb, next, r_ids, nr, true);
        if (depth - 1 > 0 && wb.stats[next].leaf_cost > 0.0) {
            const std::size_t child_live = materialize_from_flat(
                wb, wb.levels[level_idx].data(), wb.live_feats[level_idx].data(),
                live_count, m, r_ids, nr, next, false, nullptr);
            right_tree = deterministic_cart_node(wb, next, r_ids, nr, child_live, depth - 1);
        } else {
            right_tree = leaf_from_stats(wb.stats[next]);
        }

        Tree action;
        action.prediction = best.prediction;
        action.predictions = best.predictions;
        action.feature = split.feature;
        action.thresholds = {split.threshold};
        action.split = {1, 0};
        action.children = {std::move(left_tree), std::move(right_tree)};
        action.sample_count = m;
        action.cost = lambda_ + (action.children[0].cost + action.children[1].cost);
        return action.cost < best.cost ? action : best;
    }

    Tree deterministic_cart(const std::vector<std::int32_t>& ids, int depth) {
        thread_local RolloutWorkBuf wb;
        wb.ensure_depth(0);
        compute_node_stats(ids.data(), ids.size(), wb.stats[0]);
        Tree best = leaf_from_stats(wb.stats[0]);
        if (depth == 0 || wb.stats[0].leaf_cost == 0.0) return best;
        if (depth == 1) {
            const Split split = best_split(
                ids, static_cast<double>(ids.size()), false, nullptr, nullptr, nullptr,
                &wb.stats[0]);
            if (!split_admitted(split)) return best;
            wb.ensure_depth(1);
            std::size_t nl = 0, nr = 0;
            partition_rollout(wb, 1, ids.data(), ids.size(), split, wb.stats[0], nl, nr,
                              wb.stats[1].counts, wb.right_counts[1], false);
            populate_rollout_child_stats(wb, 1, wb.left_ids[1].data(), nl, false);
            Tree left_tree = leaf_from_stats(wb.stats[1]);
            populate_rollout_child_stats(wb, 1, wb.right_ids[1].data(), nr, true);
            Tree right_tree = leaf_from_stats(wb.stats[1]);
            Tree action;
            action.prediction = best.prediction;
            action.predictions = best.predictions;
            action.feature = split.feature;
            action.thresholds = {split.threshold};
            action.split = {1, 0};
            action.children = {std::move(left_tree), std::move(right_tree)};
            action.sample_count = ids.size();
            action.cost = lambda_ + (action.children[0].cost + action.children[1].cost);
            return action.cost < best.cost ? action : best;
        }
        const std::size_t live_count = materialize_from_orders(
            wb, *order_, ids.data(), ids.size(), 0, false, nullptr);
        return deterministic_cart_node(wb, 0, ids.data(), ids.size(), live_count, depth);
    }

    bool split_in_selected(const Split& split, const std::vector<Split>& selected) const {
        for (const auto& s : selected) {
            if (s.feature == split.feature && s.threshold == split.threshold) return true;
        }
        return false;
    }

    std::vector<std::shared_ptr<const FeatureContext>> cart_candidates(
        std::shared_ptr<const std::vector<std::int32_t>> root_view,
        int candidate_count, bool poll_search = false, bool* aborted = nullptr,
        const Split* known_root_split = nullptr,
        std::shared_ptr<const FeatureOrders> local_orders = {},
        bool retain_local_orders = false,
        std::shared_ptr<const FeatureOrders>* local_orders_out = nullptr,
        const NodeStats* known_root_stats = nullptr,
        const Split* check_legal_target = nullptr,
        bool* legal_out = nullptr) {
        if (aborted) *aborted = false;
        if (legal_out) *legal_out = false;
        if (!local_orders) local_orders = filter_orders(*root_view, poll_search, aborted);
        if (!local_orders || (aborted && *aborted)) {
            if (aborted) *aborted = true;
            return {};
        }
        if (local_orders_out) *local_orders_out = local_orders;
        if (univariate_discretizer_) {
            return cart_candidates_univariate(root_view, candidate_count, poll_search, aborted,
                                              known_root_split, local_orders, retain_local_orders,
                                              known_root_stats, check_legal_target, legal_out);
        }
        return cart_candidates_arena(root_view, candidate_count, poll_search, aborted,
                                     known_root_split, local_orders, retain_local_orders,
                                     known_root_stats, check_legal_target, legal_out);
    }

    // Per-feature 1D best-first CART candidate generation reusing sweep_any + build_contexts.
    // Each feature's lo[f] is already sorted, so splitting [begin, end) at mid requires zero copies.
    std::vector<std::shared_ptr<const FeatureContext>> cart_candidates_univariate(
        std::shared_ptr<const std::vector<std::int32_t>> root_view,
        int candidate_count, bool poll_search, bool* aborted,
        const Split* known_root_split,
        std::shared_ptr<const FeatureOrders> local_orders,
        bool retain_local_orders,
        const NodeStats* known_root_stats = nullptr,
        const Split* check_legal_target = nullptr,
        bool* legal_out = nullptr) {
        const auto& root = *root_view;
        const std::size_t n = root.size();
        const std::size_t F = n_features_;
        if (n < 2 || F == 0) return {};

        NodeStats local_root_stats;
        const NodeStats* root_stats = known_root_stats;
        if (!root_stats) {
            compute_node_stats(root.data(), n, local_root_stats);
            root_stats = &local_root_stats;
        }
        if (regression_ ? !root_stats->reg_varying : root_stats->leaf_cost == 0.0) return {};

        const std::pair<long double, long double> root_reg{root_stats->reg_origin, root_stats->reg_total};
        const std::pair<long double, long double>* root_reg_ptr =
            (regression_ && n_outputs_ == 1) ? &root_reg : nullptr;
        const double* root_reg_orig_ptr = (regression_ && n_outputs_ > 1) ? root_stats->reg_origins.data() : nullptr;
        const double* root_reg_tot_ptr = (regression_ && n_outputs_ > 1) ? root_stats->reg_totals.data() : nullptr;
        const std::vector<double>* root_prob_ptr = y_is_probs_ ? &root_stats->prob_sums : nullptr;
        std::int64_t root_sq = 0;
        const double root_impurity = (!regression_ && criterion_ == Criterion::Misclassification)
            ? gini_from_counts(root_stats->counts, n, root_sq) : 0.0;
        const double root_sum_phi = root_stats->sum_phi;

        const FeatureOrders& lo = *local_orders;
        const double root_size = static_cast<double>(n);
        struct Interval {
            std::uint32_t begin = 0, end = 0;
            Split best;
        };
        auto worse = [](const Interval& a, const Interval& b) {
            if (a.best.improvement != b.best.improvement)
                return a.best.improvement < b.best.improvement;
            return a.best.threshold > b.best.threshold;
        };

        std::atomic<bool> cancelled{false};
        std::vector<std::vector<Split>> per_feature(F);
        auto run_feature = [&](std::size_t f) {
            if (cancelled.load(std::memory_order_relaxed)) return;
            const auto& ord_vec = lo[f];
            if (ord_vec.size() < 2) return;
            const std::int32_t* ord = ord_vec.data();
            const double* col = col_ptr(f);
            if (col[ord[n - 1]] <= col[ord[0]] + kFeatureThreshold) return;

            auto check_stop = [this, poll_search, &cancelled]() -> bool {
                if (cancelled.load(std::memory_order_relaxed)) return true;
                if (poll_search && (deadline_expired() || memory_limit_exceeded())) {
                    cancelled.store(true, std::memory_order_relaxed);
                    return true;
                }
                return false;
            };
            thread_local std::vector<int> tl_left;
            thread_local NodeStats tl_sub;
            if (!regression_ && !y_is_probs_ && !(n_outputs_ == 1 && n_classes_ == 2)) {
                tl_left.resize(total_classes_);
            }
            auto sweep_interval = [&](std::uint32_t begin, std::uint32_t end,
                                      bool is_root, Split& out) -> bool {
                const std::size_t len = end - begin;
                if (len < 2) return true;
                const std::int32_t* ptr = ord + begin;
                if (col[ptr[len - 1]] <= col[ptr[0]] + kFeatureThreshold) return true;
                if (is_root) {
                    if (known_root_split && known_root_split->feature == static_cast<int>(f)) {
                        out = *known_root_split;
                        return true;
                    }
                    return sweep_any(ptr, len, f, len, root_size, root_stats->counts,
                                     root_sq, root_impurity, tl_left, out, check_stop,
                                     root_reg_ptr, root_reg_orig_ptr, root_reg_tot_ptr, root_prob_ptr, root_sum_phi);
                }
                compute_node_stats(ptr, len, tl_sub);
                if (regression_ ? !tl_sub.reg_varying : tl_sub.leaf_cost == 0.0) return true;
                const std::pair<long double, long double> sub_reg{tl_sub.reg_origin, tl_sub.reg_total};
                std::int64_t sub_sq = 0;
                const double sub_imp = (!regression_ && criterion_ == Criterion::Misclassification)
                    ? gini_from_counts(tl_sub.counts, len, sub_sq) : 0.0;
                return sweep_any(ptr, len, f, len, root_size, tl_sub.counts, sub_sq, sub_imp,
                                 tl_left, out, check_stop,
                                 (regression_ && n_outputs_ == 1) ? &sub_reg : nullptr,
                                 (regression_ && n_outputs_ > 1) ? tl_sub.reg_origins.data() : nullptr,
                                 (regression_ && n_outputs_ > 1) ? tl_sub.reg_totals.data() : nullptr,
                                 y_is_probs_ ? &tl_sub.prob_sums : nullptr,
                                 tl_sub.sum_phi);
            };

            Split first;
            if (!sweep_interval(0, static_cast<std::uint32_t>(n), true, first)) return;
            if (!split_admitted(first)) return;

            std::vector<Interval> pending;
            pending.reserve(static_cast<std::size_t>(candidate_count) + 1);
            pending.push_back({0, static_cast<std::uint32_t>(n), first});
            auto& out = per_feature[f];
            out.reserve(static_cast<std::size_t>(candidate_count));
            int leaves = 1;
            while (!pending.empty() && leaves < candidate_count + 1) {
                if (check_stop()) return;
                std::pop_heap(pending.begin(), pending.end(), worse);
                const Interval node = pending.back();
                pending.pop_back();
                out.push_back(node.best);
                if (++leaves == candidate_count + 1) break;

                const auto it = std::upper_bound(
                    ord + node.begin, ord + node.end, node.best.threshold,
                    [col](double t, std::int32_t id) { return t < col[id]; });
                const auto mid = static_cast<std::uint32_t>(it - ord);
                if (mid > node.begin && mid < node.end) {
                    const std::uint32_t bounds[3] = {node.begin, mid, node.end};
                    for (int child = 0; child < 2; ++child) {
                        Split split;
                        if (!sweep_interval(bounds[child], bounds[child + 1], false, split)) return;
                        if (split_admitted(split)) {
                            pending.push_back({bounds[child], bounds[child + 1], split});
                            std::push_heap(pending.begin(), pending.end(), worse);
                        }
                    }
                }
            }
        };

        if (check_legal_target) {
            const auto tf = static_cast<std::size_t>(check_legal_target->feature);
            if (tf < F) run_feature(tf);
            if (cancelled.load(std::memory_order_relaxed)) {
                if (aborted) *aborted = true;
                return {};
            }
            if (legal_out) {
                *legal_out = tf < F && split_in_selected(*check_legal_target, per_feature[tf]);
            }
            return {};
        }
        if (worker_runtime_ && worker_runtime_->parallel() && F >= 2
            && F * n * row_work_factor() >= kParallelSplitWork) {
            worker_runtime_->parallel_for(F, run_feature);
        } else {
            for (std::size_t f = 0; f < F; ++f) run_feature(f);
        }
        if (cancelled.load(std::memory_order_relaxed)) {
            if (aborted) *aborted = true;
            return {};
        }
        std::vector<Split> selected;
        for (auto& vec : per_feature) {
            selected.insert(selected.end(), vec.begin(), vec.end());
        }
        return build_contexts(root_view, selected, local_orders, retain_local_orders,
                              poll_search, aborted);
    }

    std::vector<std::shared_ptr<const FeatureContext>> build_contexts(
        const std::shared_ptr<const std::vector<std::int32_t>>& root_view,
        const std::vector<Split>& selected,
        const std::shared_ptr<const FeatureOrders>& local_orders, bool retain_local_orders,
        bool poll_search, bool* aborted) {
        const auto& root = *root_view;
        std::vector<std::shared_ptr<FeatureContext>> building;
        for (const auto& split : selected) {
            auto found = std::find_if(building.begin(), building.end(), [&split](const auto& context) {
                return context->feature == split.feature;
            });
            if (found == building.end()) {
                auto context = std::make_shared<FeatureContext>();
                context->feature = split.feature;
                context->thresholds.push_back(split.threshold);
                building.push_back(std::move(context));
            } else {
                (*found)->thresholds.push_back(split.threshold);
            }
        }
        std::vector<std::shared_ptr<const FeatureContext>> result;
        result.reserve(building.size());
        const std::size_t m = root.size();
        const std::int32_t* root_ptr = root.data();
        const std::size_t C = n_classes_;

        bool need_position = false;
        for (auto& context : building) {
            std::sort(context->thresholds.begin(), context->thresholds.end());
            context->thresholds.erase(
                std::unique(context->thresholds.begin(), context->thresholds.end()),
                context->thresholds.end());
            context->parent_ids = root_view;
            if (retain_local_orders) context->orders = local_orders;
            const auto feature = static_cast<std::size_t>(context->feature);
            if (context->thresholds.size() > 1 && local_orders
                && (*local_orders)[feature].size() == m) {
                need_position = true;
            }
        }
        thread_local std::vector<std::uint32_t> position;
        const std::uint32_t* pos_ptr = nullptr;
        if (need_position) {
            if (position.size() != n_samples_) position.assign(n_samples_, 0);
            std::uint32_t* pos = position.data();
            for (std::size_t index = 0; index < m; ++index)
                pos[root_ptr[index]] = static_cast<std::uint32_t>(index);
            pos_ptr = pos;
        }

        auto compute_bin_reg_stats = [&](const std::int32_t* rows, std::size_t count,
                                           BinRegStat* __restrict bs) {
            const std::size_t M = n_outputs_;
            const double* __restrict targets = targets_.data();
            const double* __restrict row0 = targets + static_cast<std::size_t>(rows[0]) * M;
            for (std::size_t o = 0; o < M; ++o) {
                bs[o].origin = row0[o];
                bs[o].mean_offset = 0.0L;
                bs[o].loss = 0.0L;
            }
            for (std::size_t j = 1; j < count; ++j) {
                const double* __restrict t_row = targets + static_cast<std::size_t>(rows[j]) * M;
                for (std::size_t o = 0; o < M; ++o)
                    bs[o].mean_offset += t_row[o] - bs[o].origin;
            }
            const long double inv_c = 1.0L / static_cast<long double>(count);
            for (std::size_t o = 0; o < M; ++o) bs[o].mean_offset *= inv_c;
            for (std::size_t j = 0; j < count; ++j) {
                const double* __restrict t_row = targets + static_cast<std::size_t>(rows[j]) * M;
                for (std::size_t o = 0; o < M; ++o) {
                    const long double d = (t_row[o] - bs[o].origin) - bs[o].mean_offset;
                    bs[o].loss += d * d;
                }
            }
        };

        auto populate_context = [&](FeatureContext& ctx, std::atomic<bool>* cancelled) -> bool {
            const std::size_t k = ctx.thresholds.size();
            const std::size_t n_bins = k + 1;
            const std::size_t M = n_outputs_;
            const std::size_t total_C = total_classes_;
            ctx.bin_sizes.assign(n_bins, 0);
            if (regression_) ctx.bin_stats.assign(n_bins * M, BinRegStat{});
            else if (y_is_probs_) {
                ctx.bin_prob_sums.assign(n_bins * total_C, 0.0);
                ctx.bin_irr_entropy.assign(n_bins, 0.0);
            } else ctx.bin_counts.assign(n_bins * total_C, 0);
            const auto feature = static_cast<std::size_t>(ctx.feature);
            const double* __restrict column = col_ptr(feature);

            if (k == 1) {
                // Fast sequential linear scan over root for 1-threshold features:
                // avoids position[] scatter and random writes to ctx.bins.
                const double t0 = ctx.thresholds[0];
                ctx.bins.resize(m);
                std::uint32_t* __restrict bins = ctx.bins.data();
                if (regression_ && M == 1) {
                    const double* __restrict targets = targets_.data();
                    std::size_t b0 = 0, b1 = 0;
                    double origin0 = 0.0, origin1 = 0.0;
                    long double sum0 = 0.0L, sum1 = 0.0L;
                    for (std::size_t i = 0; i < m; ++i) {
                        const std::int32_t id = root_ptr[i];
                        const std::uint32_t bin = column[id] > t0 ? 1U : 0U;
                        bins[i] = bin;
                        const double val = targets[id];
                        if ((b0 == 0 && !bin) || (b1 == 0 && bin)) [[unlikely]] {
                            if (!bin) origin0 = val;
                            else origin1 = val;
                        }
                        sum0 += bin ? 0.0L : (val - origin0);
                        sum1 += bin ? (val - origin1) : 0.0L;
                        b0 += (bin ^ 1U);
                        b1 += bin;
                    }
                    ctx.bin_sizes[0] = b0;
                    ctx.bin_sizes[1] = b1;
                    const long double mean0 = b0 ? sum0 / static_cast<long double>(b0) : 0.0L;
                    const long double mean1 = b1 ? sum1 / static_cast<long double>(b1) : 0.0L;
                    long double loss0 = 0.0L, loss1 = 0.0L;
                    for (std::size_t i = 0; i < m; ++i) {
                        const std::uint32_t bin = bins[i];
                        const double val = targets[root_ptr[i]];
                        const long double d0 = (val - origin0) - mean0;
                        const long double d1 = (val - origin1) - mean1;
                        loss0 += bin ? 0.0L : (d0 * d0);
                        loss1 += bin ? (d1 * d1) : 0.0L;
                    }
                    if (b0) ctx.bin_stats[0] = {origin0, mean0, loss0};
                    if (b1) ctx.bin_stats[1] = {origin1, mean1, loss1};
                } else if (regression_) {
                    // 2-pass compensated sum/loss for M > 1 (2 divs/bin instead of m*M divs).
                    const double* __restrict targets = targets_.data();
                    BinRegStat* __restrict bs = ctx.bin_stats.data();
                    std::size_t b0 = 0, b1 = 0;
                    for (std::size_t i = 0; i < m; ++i) {
                        const std::int32_t id = root_ptr[i];
                        const std::uint32_t bin = column[id] > t0 ? 1U : 0U;
                        bins[i] = bin;
                        const double* __restrict t_row = targets + static_cast<std::size_t>(id) * M;
                        BinRegStat* __restrict dst = bs + bin * M;
                        if ((bin == 0 && b0 == 0) || (bin == 1 && b1 == 0)) [[unlikely]] {
                            for (std::size_t o = 0; o < M; ++o) {
                                dst[o].origin = t_row[o];
                                dst[o].mean_offset = 0.0L;
                                dst[o].loss = 0.0L;
                            }
                        } else {
                            for (std::size_t o = 0; o < M; ++o)
                                dst[o].mean_offset += t_row[o] - dst[o].origin;
                        }
                        b0 += (bin ^ 1U);
                        b1 += bin;
                    }
                    ctx.bin_sizes[0] = b0;
                    ctx.bin_sizes[1] = b1;
                    if (b0) {
                        const long double inv0 = 1.0L / static_cast<long double>(b0);
                        for (std::size_t o = 0; o < M; ++o) bs[o].mean_offset *= inv0;
                    }
                    if (b1) {
                        const long double inv1 = 1.0L / static_cast<long double>(b1);
                        for (std::size_t o = 0; o < M; ++o) bs[M + o].mean_offset *= inv1;
                    }
                    for (std::size_t i = 0; i < m; ++i) {
                        const std::uint32_t bin = bins[i];
                        const double* __restrict t_row = targets + static_cast<std::size_t>(root_ptr[i]) * M;
                        BinRegStat* __restrict dst = bs + bin * M;
                        for (std::size_t o = 0; o < M; ++o) {
                            const long double d = (t_row[o] - dst[o].origin) - dst[o].mean_offset;
                            dst[o].loss += d * d;
                        }
                    }
                } else if (y_is_probs_) {
                    const double* __restrict yp = y_probs_.data();
                    const double* __restrict hi = sample_irr_entropy_.data();
                    double* __restrict bps = ctx.bin_prob_sums.data();
                    double* __restrict birr = ctx.bin_irr_entropy.data();
                    std::size_t b0 = 0;
                    for (std::size_t i = 0; i < m; ++i) {
                        const std::int32_t id = root_ptr[i];
                        const auto r = static_cast<std::size_t>(id);
                        const std::uint32_t bin = column[id] > t0 ? 1U : 0U;
                        bins[i] = bin;
                        b0 += (bin ^ 1U);
                        double* __restrict bp = bps + bin * total_C;
                        const double* __restrict src = yp + r * total_C;
                        for (std::size_t c = 0; c < total_C; ++c) bp[c] += src[c];
                        birr[bin] += hi[r];
                    }
                    ctx.bin_sizes[0] = b0;
                    ctx.bin_sizes[1] = m - b0;
                } else if (M == 1 && C == 2) {
                    const std::int32_t* __restrict y = y_.data();
                    std::size_t b0 = 0;
                    int c0_1 = 0, c1_1 = 0;
                    for (std::size_t i = 0; i < m; ++i) {
                        const std::int32_t id = root_ptr[i];
                        const std::uint32_t bin = column[id] > t0 ? 1U : 0U;
                        bins[i] = bin;
                        const int yi = y[id];
                        b0 += (bin ^ 1U);
                        c0_1 += bin ? 0 : yi;
                        c1_1 += bin ? yi : 0;
                    }
                    const std::size_t b1 = m - b0;
                    ctx.bin_sizes[0] = b0;
                    ctx.bin_sizes[1] = b1;
                    int* bc = ctx.bin_counts.data();
                    bc[0] = static_cast<int>(b0) - c0_1;
                    bc[1] = c0_1;
                    bc[2] = static_cast<int>(b1) - c1_1;
                    bc[3] = c1_1;
                } else if (M == 1) {
                    const std::int32_t* __restrict y = y_.data();
                    int* __restrict bc = ctx.bin_counts.data();
                    std::size_t b0 = 0;
                    for (std::size_t i = 0; i < m; ++i) {
                        const std::int32_t id = root_ptr[i];
                        const std::uint32_t bin = column[id] > t0 ? 1U : 0U;
                        bins[i] = bin;
                        b0 += (bin ^ 1U);
                        ++bc[bin * C + static_cast<std::size_t>(y[id])];
                    }
                    ctx.bin_sizes[0] = b0;
                    ctx.bin_sizes[1] = m - b0;
                } else {
                    const std::int32_t* __restrict y = y_.data();
                    int* __restrict bc = ctx.bin_counts.data();
                    std::size_t b0 = 0;
                    for (std::size_t i = 0; i < m; ++i) {
                        const std::int32_t id = root_ptr[i];
                        const std::uint32_t bin = column[id] > t0 ? 1U : 0U;
                        bins[i] = bin;
                        b0 += (bin ^ 1U);
                        const std::int32_t* yr = y + static_cast<std::size_t>(id) * M;
                        int* dst = bc + bin * total_C;
                        for (std::size_t o = 0; o < M; ++o)
                            ++dst[static_cast<std::size_t>(yr[o])];
                    }
                    ctx.bin_sizes[0] = b0;
                    ctx.bin_sizes[1] = m - b0;
                }
                if (poll_search && (deadline_expired() || memory_limit_exceeded())) {
                    if (cancelled) cancelled->store(true, std::memory_order_relaxed);
                    return false;
                }
                return true;
            }
            if (pos_ptr && local_orders && (*local_orders)[feature].size() == m) {
                // Walk the feature's sorted local order with a moving threshold cursor;
                // bin = number of thresholds strictly below the value (= lower_bound index).
                ctx.bins.resize(m);
                std::uint32_t* __restrict bins = ctx.bins.data();
                const auto& thresholds = ctx.thresholds;
                const std::int32_t* __restrict order = (*local_orders)[feature].data();
                std::size_t idx = 0;
                for (std::size_t bin = 0; bin < n_bins && idx < m; ++bin) {
                    const double upper = bin < thresholds.size()
                        ? thresholds[bin] : std::numeric_limits<double>::infinity();
                    const std::size_t start = idx;
                    const auto bin_u32 = static_cast<std::uint32_t>(bin);
                    if (regression_ && M == 1) {
                        const double* __restrict targets = targets_.data();
                        while (idx < m && column[static_cast<std::size_t>(order[idx])] <= upper) {
                            bins[pos_ptr[order[idx]]] = bin_u32;
                            ++idx;
                        }
                        const std::size_t count = idx - start;
                        ctx.bin_sizes[bin] = count;
                        if (count > 0) {
                            const double origin = targets[order[start]];
                            long double sum_offset = 0.0;
                            for (std::size_t j = start; j < idx; ++j)
                                sum_offset += targets[order[j]] - origin;
                            const long double mean_offset =
                                sum_offset / static_cast<long double>(count);
                            long double loss = 0.0;
                            for (std::size_t j = start; j < idx; ++j) {
                                const long double d = (targets[order[j]] - origin) - mean_offset;
                                loss += d * d;
                            }
                            ctx.bin_stats[bin] = {origin, mean_offset, loss};
                        }
                    } else if (regression_) {
                        while (idx < m && column[static_cast<std::size_t>(order[idx])] <= upper) {
                            bins[pos_ptr[order[idx]]] = bin_u32;
                            ++idx;
                        }
                        const std::size_t count = idx - start;
                        ctx.bin_sizes[bin] = count;
                        if (count > 0) {
                            compute_bin_reg_stats(order + start, count, ctx.bin_stats.data() + bin * M);
                        }
                    } else if (y_is_probs_) {
                        const double* __restrict yp = y_probs_.data();
                        const double* __restrict hi = sample_irr_entropy_.data();
                        double* __restrict bp = ctx.bin_prob_sums.data() + bin * total_C;
                        double bin_irr = 0.0;
                        while (idx < m && column[static_cast<std::size_t>(order[idx])] <= upper) {
                            const auto id = order[idx++];
                            const auto r = static_cast<std::size_t>(id);
                            bins[pos_ptr[id]] = bin_u32;
                            const double* __restrict src = yp + r * total_C;
                            for (std::size_t c = 0; c < total_C; ++c) bp[c] += src[c];
                            bin_irr += hi[r];
                        }
                        ctx.bin_irr_entropy[bin] = bin_irr;
                        ctx.bin_sizes[bin] = idx - start;
                    } else if (M == 1) {
                        const std::int32_t* __restrict y = y_.data();
                        int* __restrict counts = ctx.bin_counts.data() + bin * C;
                        while (idx < m && column[static_cast<std::size_t>(order[idx])] <= upper) {
                            const auto id = order[idx++];
                            bins[pos_ptr[id]] = bin_u32;
                            ++counts[static_cast<std::size_t>(y[id])];
                        }
                        ctx.bin_sizes[bin] = idx - start;
                    } else {
                        const std::int32_t* __restrict y = y_.data();
                        int* __restrict counts = ctx.bin_counts.data() + bin * total_C;
                        while (idx < m && column[static_cast<std::size_t>(order[idx])] <= upper) {
                            const auto id = order[idx++];
                            bins[pos_ptr[id]] = bin_u32;
                            const std::int32_t* yr = y + static_cast<std::size_t>(id) * M;
                            for (std::size_t o = 0; o < M; ++o)
                                ++counts[static_cast<std::size_t>(yr[o])];
                        }
                        ctx.bin_sizes[bin] = idx - start;
                    }
                }
                if (poll_search && (deadline_expired() || memory_limit_exceeded())) {
                    if (cancelled) cancelled->store(true, std::memory_order_relaxed);
                    return false;
                }
                return true;
            }
            ctx.bins.reserve(m);
            std::size_t work = 0;
            const double* __restrict yp = y_probs_.data();
            const double* __restrict hi = sample_irr_entropy_.data();
            const std::int32_t* __restrict y = y_.data();
            std::vector<std::vector<std::int32_t>> reg_bin_rows;
            if (regression_) reg_bin_rows.resize(n_bins);
            for (const auto id : root) {
                if (poll_search && (++work & 255U) == 0
                    && (deadline_expired() || memory_limit_exceeded())) {
                    if (cancelled) cancelled->store(true, std::memory_order_relaxed);
                    return false;
                }
                const auto bin = bin_for(id, ctx);
                const auto r = static_cast<std::size_t>(id);
                ctx.bins.push_back(static_cast<std::uint32_t>(bin));
                ++ctx.bin_sizes[bin];
                if (regression_) {
                    reg_bin_rows[bin].push_back(id);
                } else if (y_is_probs_) {
                    double* __restrict bp = ctx.bin_prob_sums.data() + bin * total_C;
                    const double* __restrict src = yp + r * total_C;
                    for (std::size_t c = 0; c < total_C; ++c) bp[c] += src[c];
                    ctx.bin_irr_entropy[bin] += hi[r];
                } else {
                    int* __restrict dst = ctx.bin_counts.data() + bin * total_C;
                    for (std::size_t o = 0; o < M; ++o)
                        ++dst[static_cast<std::size_t>(y[r * M + o])];
                }
            }
            if (regression_) {
                for (std::size_t bin = 0; bin < n_bins; ++bin) {
                    const auto& rows_b = reg_bin_rows[bin];
                    if (!rows_b.empty()) {
                        compute_bin_reg_stats(rows_b.data(), rows_b.size(),
                                              ctx.bin_stats.data() + bin * M);
                    }
                }
            }
            return true;
        };

        const std::size_t ctx_work = building.size() * m * row_work_factor();
        if (worker_runtime_ && worker_runtime_->parallel() && building.size() >= 2
            && ctx_work >= kParallelFeatureWork) {
            std::atomic<bool> cancelled{false};
            worker_runtime_->parallel_for(building.size(), [&](std::size_t idx) {
                if (cancelled.load(std::memory_order_relaxed)) return;
                populate_context(*building[idx], &cancelled);
            }, std::max<std::size_t>(1, ctx_work / (kParallelFeatureWork / 2)));
            if (cancelled.load(std::memory_order_relaxed)) {
                if (aborted) *aborted = true;
                return {};
            }
            for (auto& context : building) result.push_back(std::move(context));
            return result;
        }

        for (auto& context : building) {
            if (!populate_context(*context, nullptr)) {
                if (aborted) *aborted = true;
                return {};
            }
            result.push_back(std::move(context));
        }
        return result;
    }

    // Best split of the arena CART node whose rows are rows[0..m) and whose feature lists
    // are ord[f*stride + 0..m) (feature f skipped when dead[f] or bit f unset in live_mask_io).
    // When live_mask_io != nullptr (used when n_features_ <= 64), narrows *live_mask_io to
    // features that remain non-constant in this node.
    Split best_split_arena(const std::int32_t* rows, std::size_t m, const std::int32_t* ord,
                           std::size_t stride, const std::vector<std::uint8_t>& dead,
                           double root_size, bool poll_search, bool* aborted,
                           std::uint64_t* live_mask_io = nullptr,
                           const std::vector<int>* precomputed_counts = nullptr,
                           const std::pair<long double, long double>* precomputed_reg = nullptr,
                           const double* precomputed_reg_origins = nullptr,
                           const double* precomputed_reg_totals = nullptr,
                           const std::vector<double>* precomputed_probs = nullptr,
                           double precomputed_sum_phi = 0.0) {
        if (aborted) *aborted = false;
        if (m < 2) return {};
        if (poll_search && (deadline_expired() || memory_limit_exceeded())) {
            if (aborted) *aborted = true;
            return {};
        }
        // Thread-local scratch instead of per-call allocations; every buffer is reset before use.
        // Bound to references so pool workers in parallel_for see the caller's buffers.
        thread_local std::vector<std::size_t> tl_eligible;
        thread_local std::vector<int> tl_parent, tl_left;
        thread_local std::vector<Split> tl_results;
        thread_local NodeStats tl_node_stats;
        auto& eligible = tl_eligible;
        auto& left_counts = tl_left;
        auto& results = tl_results;
        std::pair<long double, long double> stack_reg{0.0L, 0.0L};
        const std::pair<long double, long double>* reg_ptr = nullptr;
        const double* reg_orig_ptr = nullptr;
        const double* reg_tot_ptr = nullptr;
        const std::vector<double>* prob_ptr = nullptr;
        const std::vector<int>* parent_counts_ptr = &tl_parent;
        double parent_sum_phi = precomputed_sum_phi;

        if (regression_ && n_outputs_ == 1) {
            if (precomputed_reg) {
                reg_ptr = precomputed_reg;
            } else {
                compute_node_stats(rows, m, tl_node_stats);
                if (!tl_node_stats.reg_varying) return {};
                stack_reg = {tl_node_stats.reg_origin, tl_node_stats.reg_total};
                reg_ptr = &stack_reg;
            }
        } else if (regression_) {
            if (precomputed_reg_origins) {
                reg_orig_ptr = precomputed_reg_origins;
                reg_tot_ptr = precomputed_reg_totals;
            } else {
                compute_node_stats(rows, m, tl_node_stats);
                if (!tl_node_stats.reg_varying) return {};
                reg_orig_ptr = tl_node_stats.reg_origins.data();
                reg_tot_ptr = tl_node_stats.reg_totals.data();
            }
        } else if (y_is_probs_) {
            if (precomputed_probs) {
                prob_ptr = precomputed_probs;
            } else {
                compute_node_stats(rows, m, tl_node_stats);
                if (tl_node_stats.leaf_cost == 0.0) return {};
                prob_ptr = &tl_node_stats.prob_sums;
                parent_sum_phi = tl_node_stats.sum_phi;
            }
        } else if (precomputed_counts) {
            parent_counts_ptr = precomputed_counts;
        } else {
            compute_node_stats(rows, m, tl_node_stats);
            if (tl_node_stats.leaf_cost == 0.0) return {};
            parent_counts_ptr = &tl_node_stats.counts;
            parent_sum_phi = tl_node_stats.sum_phi;
        }
        const std::vector<int>& parent_counts = *parent_counts_ptr;

        std::int64_t parent_sq = 0;
        const double parent_impurity = (!regression_ && criterion_ == Criterion::Misclassification)
            ? gini_from_counts(parent_counts, m, parent_sq) : 0.0;
        const std::size_t rwf = row_work_factor();
        const bool may_parallel = worker_runtime_ && worker_runtime_->parallel()
            && n_features_ >= 2 && m * n_features_ * rwf >= kParallelSplitWork;

        if (may_parallel) {
            eligible.clear();
            if (live_mask_io) {
                std::uint64_t next_mask = 0;
                for (std::uint64_t rem = *live_mask_io; rem; rem &= rem - 1) {
                    const std::size_t feature = static_cast<std::size_t>(std::countr_zero(rem));
                    const std::int32_t* list = ord + feature * stride;
                    const double* col = col_ptr(feature);
                    if (col[list[m - 1]] > col[list[0]] + kFeatureThreshold) {
                        next_mask |= (std::uint64_t{1} << feature);
                        eligible.push_back(feature);
                    }
                }
                *live_mask_io = next_mask;
            } else {
                for (std::size_t feature = 0; feature < n_features_; ++feature) {
                    if (dead[feature]) continue;
                    const std::int32_t* list = ord + feature * stride;
                    const double* col = col_ptr(feature);
                    if (col[list[m - 1]] > col[list[0]] + kFeatureThreshold)
                        eligible.push_back(feature);
                }
            }
            const std::size_t split_work = m * eligible.size() * rwf;
            if (eligible.size() >= 2 && split_work >= kParallelSplitWork) {
                std::atomic<bool> cancelled{false};
                results.resize(eligible.size());
                worker_runtime_->parallel_for(eligible.size(), [&](std::size_t index) {
                    const std::size_t feature = eligible[index];
                    results[index] = best_split_for_feature(
                        ord + feature * stride, m, m, root_size, parent_counts, parent_sq,
                        parent_impurity, feature, nullptr, poll_search, cancelled, reg_ptr,
                        reg_orig_ptr, reg_tot_ptr, prob_ptr, parent_sum_phi);
                }, std::max<std::size_t>(1, split_work / (kParallelSplitWork / 2)));
                if (cancelled.load(std::memory_order_relaxed)) {
                    if (aborted) *aborted = true;
                    return {};
                }
                return best_of_splits(results.data(), eligible.size());
            }
        }

        Split best;
        if (!regression_ && !y_is_probs_ && !(n_outputs_ == 1 && n_classes_ == 2)) {
            left_counts.resize(total_classes_);
        }
        auto stop = [&] {
            return poll_search && (deadline_expired() || memory_limit_exceeded());
        };
        std::size_t work = 0;
        auto sweep_feature = [&](std::size_t feature) -> bool {
            const std::int32_t* list = ord + feature * stride;
            work += m;
            if (poll_search && work >= 256) {
                work &= 255U;
                if (deadline_expired() || memory_limit_exceeded()) return false;
            }
            return sweep_any(list, m, feature, m, root_size,
                             parent_counts, parent_sq, parent_impurity, left_counts,
                             best, stop, reg_ptr, reg_orig_ptr,
                             reg_tot_ptr, prob_ptr, parent_sum_phi);
        };

        if (may_parallel) {
            for (const std::size_t feature : eligible) {
                if (!sweep_feature(feature)) {
                    if (aborted) *aborted = true;
                    return {};
                }
            }
        } else if (live_mask_io) {
            std::uint64_t next_mask = 0;
            for (std::uint64_t rem = *live_mask_io; rem; rem &= rem - 1) {
                const std::size_t feature = static_cast<std::size_t>(std::countr_zero(rem));
                const std::int32_t* list = ord + feature * stride;
                const double* col = col_ptr(feature);
                if (col[list[m - 1]] <= col[list[0]] + kFeatureThreshold) continue;
                next_mask |= (std::uint64_t{1} << feature);
                if (!sweep_feature(feature)) {
                    if (aborted) *aborted = true;
                    return {};
                }
            }
            *live_mask_io = next_mask;
        } else {
            for (std::size_t feature = 0; feature < n_features_; ++feature) {
                if (dead[feature]) continue;
                const std::int32_t* list = ord + feature * stride;
                const double* col = col_ptr(feature);
                if (col[list[m - 1]] <= col[list[0]] + kFeatureThreshold) continue;
                if (!sweep_feature(feature)) {
                    if (aborted) *aborted = true;
                    return {};
                }
            }
        }
        return best;
    }

    // Arena cart_candidates: nodes are [begin, end) ranges of one per-call arena of rows and
    // per-feature lists; each pop computes one side byte per row and stable-partitions every
    // live feature list in place through a scratch buffer (DPDT _core.cpp:466-482). Pops,
    // splits, and selected candidates match a node-per-child best-first CART. The last pop's
    // children are never read, so that pop is not partitioned.
    std::vector<std::shared_ptr<const FeatureContext>> cart_candidates_arena(
        std::shared_ptr<const std::vector<std::int32_t>> root_view,
        int candidate_count, bool poll_search, bool* aborted,
        const Split* known_root_split,
        std::shared_ptr<const FeatureOrders> local_orders,
        bool retain_local_orders,
        const NodeStats* known_root_stats = nullptr,
        const Split* check_legal_target = nullptr,
        bool* legal_out = nullptr) {
        const auto& root = *root_view;
        const std::size_t n = root.size();
        const std::size_t F = n_features_;
        const FeatureOrders& lo = *local_orders;
        const bool use_mask = (F <= 64);

        struct ANode {
            std::uint32_t begin = 0, end = 0;
            bool is_root = false;
            std::uint64_t live_mask = 0;
            Split best;
        };
        auto worse = [](const ANode& left, const ANode& right) {
            if (left.best.improvement != right.best.improvement)
                return left.best.improvement < right.best.improvement;
            if (left.best.feature != right.best.feature) return left.best.feature > right.best.feature;
            return left.best.threshold > right.best.threshold;
        };
        std::vector<ANode> pending;
        pending.reserve(static_cast<std::size_t>(candidate_count) + 1);
        bool split_aborted = false;
        ANode initial;
        initial.end = static_cast<std::uint32_t>(n);
        initial.is_root = true;
        initial.best = known_root_split
            ? *known_root_split
            : best_split(root, static_cast<double>(n), poll_search, &split_aborted,
                         local_orders.get(), nullptr, known_root_stats);
        if (split_aborted) {
            if (aborted) *aborted = true;
            return {};
        }
        if (split_admitted(initial.best)) {
            pending.push_back(initial);
            std::push_heap(pending.begin(), pending.end(), worse);
        }

        thread_local std::vector<std::uint8_t> dead, side;
        thread_local std::vector<std::int32_t> arena_ids, arena_ord, scratch;
        thread_local std::vector<int> tl_child_counts[2];
        thread_local std::vector<double> tl_child_probs[2];
        thread_local std::vector<double> tl_child_orig[2], tl_child_tot[2];
        bool arena_ready = false;
        std::int32_t* aid = nullptr;
        std::int32_t* aord = nullptr;
        std::int32_t* tmp = nullptr;
        std::uint8_t* sd = nullptr;
        std::uint64_t root_live_mask = 0;

        std::vector<Split> selected;
        selected.reserve(static_cast<std::size_t>(candidate_count));
        int leaves = 1;
        while (!pending.empty() && leaves < candidate_count + 1) {
            if (poll_search && (deadline_expired() || memory_limit_exceeded())) {
                if (aborted) *aborted = true;
                return {};
            }
            std::pop_heap(pending.begin(), pending.end(), worse);
            const ANode node = pending.back();
            pending.pop_back();
            if (!split_in_selected(node.best, selected)) selected.push_back(node.best);
            if (check_legal_target
                && node.best.feature == check_legal_target->feature
                && node.best.threshold == check_legal_target->threshold) {
                if (legal_out) *legal_out = true;
                return {};
            }
            ++leaves;
            if (leaves == candidate_count + 1) break;

            if (!arena_ready) {
                arena_ready = true;
                dead.assign(F, 0);
                root_live_mask = 0;
                for (std::size_t f = 0; f < F; ++f) {
                    const double* col = col_ptr(f);
                    const bool is_dead = lo[f].size() < 2
                        || col[lo[f].back()] <= col[lo[f].front()] + kFeatureThreshold;
                    dead[f] = is_dead;
                    if (!is_dead && use_mask) root_live_mask |= (std::uint64_t{1} << f);
                }
                if (arena_ids.size() < n) arena_ids.resize(n);
                if (scratch.size() < n + 1) scratch.resize(n + 1);
                if (arena_ord.size() < F * n) arena_ord.resize(F * n);
                if (side.size() != n_samples_) side.assign(n_samples_, 0);
                aid = arena_ids.data();
                aord = arena_ord.data();
                tmp = scratch.data();
                sd = side.data();
            }

            const std::size_t m = node.end - node.begin;
            const std::int32_t* node_rows = node.is_root ? root.data() : aid + node.begin;
            const std::size_t split_feature = static_cast<std::size_t>(node.best.feature);
            const double threshold = node.best.threshold;
            const double* split_col = col_ptr(split_feature);
            std::size_t n_left = 0;
            bool child_splittable[2] = {false, false};
            std::pair<long double, long double> child_reg[2] = {{0.0L, 0.0L}, {0.0L, 0.0L}};
            double child_sum_phi[2] = {0.0, 0.0};
            const std::size_t M = n_outputs_;
            if (regression_ && M == 1) {
                const double* targets = targets_.data();
                double l_origin = 0.0, r_origin = 0.0;
                long double l_total = 0.0L, r_total = 0.0L;
                bool l_varying = false, r_varying = false;
                std::size_t n_right = 0;
                for (std::size_t index = 0; index < m; ++index) {
                    const std::int32_t id = node_rows[index];
                    const std::uint8_t g = split_col[id] <= threshold;
                    sd[id] = g;
                    const double val = targets[id];
                    if ((n_left == 0 && g) || (n_right == 0 && !g)) [[unlikely]] {
                        if (g) l_origin = val;
                        else r_origin = val;
                    }
                    l_varying |= (g && val != l_origin);
                    r_varying |= (!g && val != r_origin);
                    l_total += g ? (val - l_origin) : 0.0L;
                    r_total += g ? 0.0L : (val - r_origin);
                    n_left += g;
                    n_right += (g ^ 1U);
                }
                child_splittable[0] = (n_left >= 2 && l_varying);
                child_splittable[1] = (n_right >= 2 && r_varying);
                child_reg[0] = {l_origin, l_total};
                child_reg[1] = {r_origin, r_total};
            } else if (regression_) {
                const double* targets = targets_.data();
                tl_child_orig[0].assign(M, 0.0);
                tl_child_orig[1].assign(M, 0.0);
                tl_child_tot[0].assign(M, 0.0);
                tl_child_tot[1].assign(M, 0.0);
                double* __restrict lo_ptr = tl_child_orig[0].data();
                double* __restrict ro_ptr = tl_child_orig[1].data();
                double* __restrict lt_ptr = tl_child_tot[0].data();
                double* __restrict rt_ptr = tl_child_tot[1].data();
                bool l_varying = false, r_varying = false;
                std::size_t n_right = 0;
                for (std::size_t index = 0; index < m; ++index) {
                    const std::int32_t id = node_rows[index];
                    const std::uint8_t g = split_col[id] <= threshold;
                    sd[id] = g;
                    const double* __restrict t_row = targets + static_cast<std::size_t>(id) * M;
                    if (g) {
                        if (n_left == 0) {
                            for (std::size_t o = 0; o < M; ++o) lo_ptr[o] = t_row[o];
                        } else {
                            for (std::size_t o = 0; o < M; ++o) {
                                const double d = t_row[o] - lo_ptr[o];
                                l_varying |= (d != 0.0);
                                lt_ptr[o] += d;
                            }
                        }
                        ++n_left;
                    } else {
                        if (n_right == 0) {
                            for (std::size_t o = 0; o < M; ++o) ro_ptr[o] = t_row[o];
                        } else {
                            for (std::size_t o = 0; o < M; ++o) {
                                const double d = t_row[o] - ro_ptr[o];
                                r_varying |= (d != 0.0);
                                rt_ptr[o] += d;
                            }
                        }
                        ++n_right;
                    }
                }
                child_splittable[0] = (n_left >= 2 && l_varying);
                child_splittable[1] = (n_right >= 2 && r_varying);
            } else if (y_is_probs_) {
                const std::size_t total_C = total_classes_;
                const double* yp = y_probs_.data();
                const double* hi = sample_irr_entropy_.data();
                tl_child_probs[0].assign(total_C, 0.0);
                tl_child_probs[1].assign(total_C, 0.0);
                double* lp = tl_child_probs[0].data();
                double* rp = tl_child_probs[1].data();
                double l_irr = 0.0, r_irr = 0.0;
                for (std::size_t index = 0; index < m; ++index) {
                    const std::int32_t id = node_rows[index];
                    const auto r = static_cast<std::size_t>(id);
                    const std::uint8_t goes_left = split_col[id] <= threshold;
                    sd[id] = goes_left;
                    n_left += goes_left;
                    const double* src = yp + r * total_C;
                    if (goes_left) {
                        for (std::size_t c = 0; c < total_C; ++c) lp[c] += src[c];
                        l_irr += hi[r];
                    } else {
                        for (std::size_t c = 0; c < total_C; ++c) rp[c] += src[c];
                        r_irr += hi[r];
                    }
                }
                const std::size_t n_right = m - n_left;
                child_splittable[0] = (n_left >= 2
                    && excess_kl_from_probs(n_left, lp, l_irr, child_sum_phi[0]) >= 1e-13);
                child_splittable[1] = (n_right >= 2
                    && excess_kl_from_probs(n_right, rp, r_irr, child_sum_phi[1]) >= 1e-13);
            } else if (M == 1 && n_classes_ == 2) {
                const std::int32_t* y = y_.data();
                int l1 = 0, r1 = 0;
                for (std::size_t index = 0; index < m; ++index) {
                    const std::int32_t id = node_rows[index];
                    const std::uint8_t goes_left = split_col[id] <= threshold;
                    sd[id] = goes_left;
                    n_left += goes_left;
                    const int yi = y[id];
                    l1 += goes_left ? yi : 0;
                    r1 += goes_left ? 0 : yi;
                }
                const std::size_t n_right = m - n_left;
                child_splittable[0] = (n_left >= 2 && l1 > 0 && l1 < static_cast<int>(n_left));
                child_splittable[1] = (n_right >= 2 && r1 > 0 && r1 < static_cast<int>(n_right));
                if (child_splittable[0]) {
                    tl_child_counts[0].resize(2);
                    tl_child_counts[0][0] = static_cast<int>(n_left) - l1;
                    tl_child_counts[0][1] = l1;
                    if (criterion_ == Criterion::LogLoss)
                        child_sum_phi[0] = xlogx_lut_[static_cast<std::size_t>(tl_child_counts[0][0])]
                            + xlogx_lut_[static_cast<std::size_t>(l1)];
                }
                if (child_splittable[1]) {
                    tl_child_counts[1].resize(2);
                    tl_child_counts[1][0] = static_cast<int>(n_right) - r1;
                    tl_child_counts[1][1] = r1;
                    if (criterion_ == Criterion::LogLoss)
                        child_sum_phi[1] = xlogx_lut_[static_cast<std::size_t>(tl_child_counts[1][0])]
                            + xlogx_lut_[static_cast<std::size_t>(r1)];
                }
            } else {
                const std::int32_t* y = y_.data();
                const std::size_t total_C = total_classes_;
                const std::size_t* offsets = output_offsets_.data();
                tl_child_counts[0].assign(total_C, 0);
                tl_child_counts[1].assign(total_C, 0);
                int* lc = tl_child_counts[0].data();
                int* rc = tl_child_counts[1].data();
                for (std::size_t index = 0; index < m; ++index) {
                    const std::int32_t id = node_rows[index];
                    const std::uint8_t goes_left = split_col[id] <= threshold;
                    sd[id] = goes_left;
                    n_left += goes_left;
                    int* dst = goes_left ? lc : rc;
                    if (M == 1) {
                        ++dst[static_cast<std::size_t>(y[id])];
                    } else {
                        const std::int32_t* yr = y + static_cast<std::size_t>(id) * M;
                        for (std::size_t o = 0; o < M; ++o)
                            ++dst[static_cast<std::size_t>(yr[o])];
                    }
                }
                const std::size_t n_right = m - n_left;
                auto check_child = [&](int side_idx, std::size_t n_side) -> bool {
                    if (n_side < 2) return false;
                    const int* cnt = tl_child_counts[side_idx].data();
                    if (criterion_ == Criterion::LogLoss) {
                        return excess_kl_from_int_counts(n_side, cnt, child_sum_phi[side_idx]) >= 1e-13;
                    }
                    for (std::size_t o = 0; o < M; ++o) {
                        const std::size_t off = offsets[o];
                        const std::size_t k = n_classes_per_output_[o];
                        if (cnt[off + static_cast<std::size_t>(majority_range(cnt + off, k))]
                            < static_cast<int>(n_side)) {
                            return true;
                        }
                    }
                    return false;
                };
                child_splittable[0] = check_child(0, n_left);
                child_splittable[1] = check_child(1, n_right);
            }
            if (!child_splittable[0] && !child_splittable[1]) continue;

            const int partition_mode = (child_splittable[0] && child_splittable[1]) ? 0
                : (child_splittable[0] && n_left < m ? 1
                : (child_splittable[1] && n_left > 0 ? 2 : 0));
            auto stable_split = [&](const std::int32_t* src, std::int32_t* dst) {
                std::int32_t* lp = dst;
                std::int32_t* rp = tmp;
                for (std::size_t index = 0; index < m; ++index) {
                    const std::int32_t id = src[index];
                    const std::uint8_t left = sd[id];
                    *lp = id;
                    *rp = id;
                    lp += left;
                    rp += (left ^ 1U);
                }
                std::copy(tmp, rp, lp);
            };
            auto partition_list = [&](const std::int32_t* src, std::int32_t* dst) {
                if (partition_mode == 1) {
                    std::int32_t* lp = dst;
                    for (std::size_t index = 0; index < m; ++index) {
                        const std::int32_t id = src[index];
                        *lp = id;
                        lp += sd[id];
                    }
                } else if (partition_mode == 2) {
                    std::int32_t* rp = dst + m - 1;
                    for (std::size_t index = m; index-- > 0; ) {
                        const std::int32_t id = src[index];
                        *rp = id;
                        rp -= (sd[id] ^ 1U);
                    }
                } else {
                    stable_split(src, dst);
                }
            };
            partition_list(node_rows, aid + node.begin);
            const std::uint64_t node_mask = node.is_root ? root_live_mask : node.live_mask;
            const std::size_t active_f = use_mask
                ? static_cast<std::size_t>(std::popcount(node_mask)) : F;
            if (worker_runtime_ && worker_runtime_->parallel() && active_f >= 2
                && active_f * m >= kParallelFeatureWork) {
                std::atomic<bool> split_cancelled{false};
                const bool in_place = !node.is_root;
                const std::uint32_t begin = node.begin;
                const auto& dead_ref = dead;
                worker_runtime_->parallel_for(F, [this, &dead_ref, &lo, aord, sd, n, m, n_left,
                                                  begin, in_place, use_mask, node_mask,
                                                  split_feature, partition_mode, poll_search,
                                                  &split_cancelled](std::size_t f) {
                    if (split_cancelled.load(std::memory_order_relaxed)) return;
                    if (use_mask) {
                        if (!(node_mask & (std::uint64_t{1} << f))) return;
                    } else if (dead_ref[f]) {
                        return;
                    }
                    const std::int32_t* src = in_place ? aord + f * n + begin : lo[f].data();
                    std::int32_t* dst = aord + f * n + begin;
                    if (f == split_feature) {
                        if (!in_place) {
                            if (partition_mode == 1) std::copy(src, src + n_left, dst);
                            else if (partition_mode == 2) std::copy(src + n_left, src + m, dst + n_left);
                            else std::copy(src, src + m, dst);
                        }
                        return;
                    }
                    if (!use_mask && in_place) {
                        const double* col = col_ptr(f);
                        if (col[src[m - 1]] <= col[src[0]] + kFeatureThreshold) return;
                    }
                    if (poll_search && (deadline_expired() || memory_limit_exceeded())) {
                        split_cancelled.store(true, std::memory_order_relaxed);
                        return;
                    }
                    if (partition_mode == 1) {
                        std::int32_t* lp = dst;
                        for (std::size_t index = 0; index < m; ++index) {
                            const std::int32_t id = src[index];
                            *lp = id;
                            lp += sd[id];
                        }
                    } else if (partition_mode == 2) {
                        std::int32_t* rp = dst + m - 1;
                        for (std::size_t index = m; index-- > 0; ) {
                            const std::int32_t id = src[index];
                            *rp = id;
                            rp -= (sd[id] ^ 1U);
                        }
                    } else {
                        thread_local std::vector<std::int32_t> tl_tmp;
                        if (tl_tmp.size() < m + 1) tl_tmp.resize(m + 1);
                        std::int32_t* lp = dst;
                        std::int32_t* rp = tl_tmp.data();
                        for (std::size_t index = 0; index < m; ++index) {
                            const std::int32_t id = src[index];
                            const std::uint8_t left = sd[id];
                            *lp = id;
                            *rp = id;
                            lp += left;
                            rp += (left ^ 1U);
                        }
                        std::copy(tl_tmp.data(), rp, lp);
                    }
                }, std::max<std::size_t>(1, (active_f * m) / (kParallelFeatureWork / 2)));
                if (split_cancelled.load(std::memory_order_relaxed)) {
                    if (aborted) *aborted = true;
                    return {};
                }
            } else {
                std::size_t work = 0;
                if (use_mask) {
                    for (std::uint64_t rem = node_mask; rem; rem &= rem - 1) {
                        const std::size_t f = static_cast<std::size_t>(std::countr_zero(rem));
                        const std::int32_t* src = node.is_root ? lo[f].data() : aord + f * n + node.begin;
                        std::int32_t* dst = aord + f * n + node.begin;
                        if (f == split_feature) {
                            if (node.is_root) {
                                if (partition_mode == 1) std::copy(src, src + n_left, dst);
                                else if (partition_mode == 2) std::copy(src + n_left, src + m, dst + n_left);
                                else std::copy(src, src + m, dst);
                            }
                            continue;
                        }
                        work += m;
                        if (poll_search && work >= 4096) {
                            work = 0;
                            if (deadline_expired() || memory_limit_exceeded()) {
                                if (aborted) *aborted = true;
                                return {};
                            }
                        }
                        partition_list(src, dst);
                    }
                } else {
                    for (std::size_t f = 0; f < F; ++f) {
                        if (dead[f]) continue;
                        const std::int32_t* src = node.is_root ? lo[f].data() : aord + f * n + node.begin;
                        std::int32_t* dst = aord + f * n + node.begin;
                        if (f == split_feature) {
                            if (node.is_root) {
                                if (partition_mode == 1) std::copy(src, src + n_left, dst);
                                else if (partition_mode == 2) std::copy(src + n_left, src + m, dst + n_left);
                                else std::copy(src, src + m, dst);
                            }
                            continue;
                        }
                        if (!node.is_root) {
                            const double* col = col_ptr(f);
                            if (col[src[m - 1]] <= col[src[0]] + kFeatureThreshold) continue;
                        }
                        work += m;
                        if (poll_search && work >= 4096) {
                            work = 0;
                            if (deadline_expired() || memory_limit_exceeded()) {
                                if (aborted) *aborted = true;
                                return {};
                            }
                        }
                        partition_list(src, dst);
                    }
                }
            }
            const std::uint32_t mid = node.begin + static_cast<std::uint32_t>(n_left);
            for (int child = 0; child < 2; ++child) {
                if (!child_splittable[child]) continue;
                const std::uint32_t begin = child == 0 ? node.begin : mid;
                const std::uint32_t end = child == 0 ? mid : node.end;
                split_aborted = false;
                std::uint64_t child_mask = node_mask;
                const Split split = best_split_arena(
                    aid + begin, end - begin, aord + begin, n, dead,
                    static_cast<double>(n), poll_search, &split_aborted,
                    use_mask ? &child_mask : nullptr,
                    (!regression_ && !y_is_probs_) ? &tl_child_counts[child] : nullptr,
                    (regression_ && M == 1) ? &child_reg[child] : nullptr,
                    (regression_ && M > 1) ? tl_child_orig[child].data() : nullptr,
                    (regression_ && M > 1) ? tl_child_tot[child].data() : nullptr,
                    y_is_probs_ ? &tl_child_probs[child] : nullptr,
                    child_sum_phi[child]);
                if (split_aborted) {
                    if (aborted) *aborted = true;
                    return {};
                }
                if (split_admitted(split)) {
                    ANode next;
                    next.begin = begin;
                    next.end = end;
                    next.live_mask = child_mask;
                    next.best = split;
                    pending.push_back(next);
                    std::push_heap(pending.begin(), pending.end(), worse);
                }
            }
        }
        if (check_legal_target) {
            if (legal_out) *legal_out = false;
            return {};
        }
        return build_contexts(root_view, selected, local_orders, retain_local_orders,
                              poll_search, aborted);
    }

    bool cart_split_is_legal(
        const Split& split,
        const std::vector<std::shared_ptr<const FeatureContext>>& contexts) const {
        for (const auto& context : contexts) {
            if (context->feature != split.feature) continue;
            if (std::find(context->thresholds.begin(), context->thresholds.end(), split.threshold)
                != context->thresholds.end()) return true;
        }
        return false;
    }

    // Cache lookup through a key built once by the caller (zero copy / zero refcount churn).
    const CacheEntry* cart_cache_lookup_key(
        const DatasetKey& key, std::size_t size, int depth,
        CartTransaction* transaction = nullptr) {
        if (!transaction || !transaction->detached) return cache_.lookup_key_ptr(key, size, depth);
        const CacheEntry* result = cache_.peek_key_ptr(key, size, depth);
        if (result) ++transaction->cache_hits;
        return result;
    }

    void store_state(const AoDataState& node) {
        if (node.key)
            cache_.store_search_key(*node.key, node.ids->size(), node.depth, node.dual, node.heuristic);
    }

    void store_solved_data_state(const AoDataState& node) {
        if (!node.cached_solution || !node.key) return;
        cache_.store_solved_key(*node.key, node.ids->size(), node.depth,
                                node.primal, node.primal, node.cached_solution);
    }

    void store_solved_shape_state(const AoShapeState& node) {
        if (!node.parent_key || !node.cached_solution) return;
        const auto sp_key = make_switchpoint_key(
            node.shape.change_points, node.shape.split.size());
        shape_cache_.store_solved(
            node.depth, node.shape.context->parent_ids->size(),
            node.shape.context->feature, *node.parent_key, sp_key,
            node.primal, node.primal, node.cached_solution);
    }

    KeyPtr maybe_key(const std::int32_t* ids, std::size_t count) const {
        if (!use_cache_) return {};
        return std::make_shared<const DatasetKey>(cache_.make_key(ids, count, n_samples_));
    }

    KeyPtr maybe_key(const std::vector<std::int32_t>& ids) const {
        return maybe_key(ids.data(), ids.size());
    }

    std::vector<std::shared_ptr<const FeatureContext>> rollout_legality_contexts(
        std::shared_ptr<const std::vector<std::int32_t>> node_ids,
        int depth, const Split& split, bool& aborted,
        std::shared_ptr<const FeatureOrders> local_orders = {},
        bool retain_local_orders = false,
        const NodeStats* root_stats = nullptr) {
        const int level = std::max(0, max_depth_ - depth);
        const int candidate_count = candidate_counts_[std::min(
            static_cast<std::size_t>(level), candidate_counts_.size() - 1)];
        return cart_candidates(
            std::move(node_ids), candidate_count, true, &aborted, &split,
            std::move(local_orders), retain_local_orders, nullptr, root_stats);
    }

    bool rollout_split_is_legal_fast(
        const std::int32_t* ids, std::size_t m,
        int depth, const Split& split, bool& aborted,
        const NodeStats* root_stats = nullptr) {
        if (deadline_expired() || memory_limit_exceeded()) {
            aborted = true;
            return false;
        }
        const int level = std::max(0, max_depth_ - depth);
        const int candidate_count = candidate_counts_[std::min(
            static_cast<std::size_t>(level), candidate_counts_.size() - 1)];
        // Fast O(1) legality check: when candidate_count >= 1 and split is admitted,
        // passing split as known_root_split guarantees it is popped first in both
        // arena and univariate discretizers without allocating node_ids or calling filter_orders.
        if (candidate_count >= 1 && split_admitted(split) && m >= 2 && n_features_ > 0) {
            return true;
        }
        bool legal = false;
        auto node_ids = std::make_shared<const std::vector<std::int32_t>>(ids, ids + m);
        cart_candidates(
            std::move(node_ids), candidate_count, true, &aborted, &split,
            {}, false, nullptr, root_stats, &split, &legal);
        return legal;
    }

    void combine_rollout_children(
        CartRollout& result, const Split& split,
        bool split_is_legal,
        bool require_legality, const CartRollout& left, const CartRollout& right) const {
        const double action_cost = lambda_ + (left.cost + right.cost);
        if (action_cost < result.cost) {
            result = {action_cost,
                      left.complete && right.complete,
                      require_legality && split_is_legal && left.legal && right.legal,
                      false};
        } else if (!left.complete || !right.complete) {
            // Any cache substitution makes the whole rollout hybrid,
            // even when the retained feasible action is this leaf.
            // A hybrid rollout is informative only and never closes.
            result.complete = result.legal = false;
        }
    }

    void finalize_rollout(CartTransaction& transaction, int depth, double leaf_cost,
                          const CartRollout& result, KeyPtr key, std::size_t m,
                          const Split& root_split = {},
                          std::shared_ptr<const Tree> solved_tree = {}) const {
        if (use_cache_) {
            const bool is_solved = static_cast<bool>(solved_tree);
            transaction.writes.push_back(
                {depth, is_solved ? result.cost : initial_data_dual(leaf_cost, depth),
                 result.cost, std::move(key), m, is_solved, std::move(solved_tree), root_split});
        }
        if (result.complete) ++transaction.complete_rollouts;
        else ++transaction.hybrid_rollouts;
    }

    std::shared_ptr<const Tree> make_depth1_solved_tree(
        const NodeStats& parent_st, const Split& split,
        const NodeStats& left_st, const NodeStats& right_st,
        std::size_t m, double action_cost) const {
        if (action_cost < parent_st.leaf_cost) {
            auto t = std::make_shared<Tree>();
            t->prediction = parent_st.leaf_prediction;
            t->predictions = parent_st.leaf_predictions;
            t->feature = split.feature;
            t->thresholds = {split.threshold};
            t->split = {1, 0};
            t->children = {leaf_from_stats(left_st), leaf_from_stats(right_st)};
            t->sample_count = m;
            t->cost = action_cost;
            return t;
        }
        return std::make_shared<Tree>(leaf_from_stats(parent_st));
    }

    CartRollout cart_rollout_depth1_from_flat(
        RolloutWorkBuf& wb, std::size_t level_idx,
        const std::int32_t* parent_flat, const std::size_t* parent_live_feats,
        std::size_t parent_live_count, std::size_t n_parent,
        const std::int32_t* ids, std::size_t m,
        CartTransaction& transaction, bool require_legality, KeyPtr key) {
        const std::size_t next = level_idx + 1;
        wb.ensure_depth(next);
        const double leaf_cost = wb.stats[level_idx].leaf_cost;
        CartRollout result{leaf_cost, true, require_legality, false};
        Split chosen_split;
        std::shared_ptr<const Tree> solved_tree;
        if (leaf_cost > 0.0) {
            bool aborted = false;
            const Split split = best_split_flat_masked(
                wb, parent_flat, parent_live_feats, parent_live_count, n_parent,
                ids, m, static_cast<double>(m), wb.stats[level_idx], true, &aborted);
            if (aborted) {
                transaction.aborted = true;
                return {0.0, false, false, true};
            }
            chosen_split = split;
            if (split_admitted(split)) {
                bool split_legal = false;
                if (require_legality) {
                    split_legal = rollout_split_is_legal_fast(
                        ids, m, 1, split, aborted, &wb.stats[level_idx]);
                    if (aborted) {
                        transaction.aborted = true;
                        return {0.0, false, false, true};
                    }
                }
                std::size_t nl = 0, nr = 0;
                if (!partition_rollout(wb, next, ids, m, split, wb.stats[level_idx], nl, nr,
                                       wb.stats[next].counts, wb.right_counts[next], true)) {
                    transaction.aborted = true;
                    return {0.0, false, false, true};
                }
                const bool want_exact_tree = use_cache_ && max_order_ == 1
                    && (regression_ || criterion_ == Criterion::LogLoss)
                    && require_legality && split_legal;
                NodeStats left_st_copy, right_st_copy;
                auto run_leaf_child = [&](const std::int32_t* child_ids, std::size_t child_m,
                                          bool is_right) -> CartRollout {
                    if (deadline_expired() || memory_limit_exceeded()) {
                        transaction.aborted = true;
                        return {0.0, false, false, true};
                    }
                    KeyPtr child_key = maybe_key(child_ids, child_m);
                    if (use_cache_) {
                        if (const CacheEntry* cached = cart_cache_lookup_key(
                                *child_key, child_m, 0, &transaction)) {
                            ++transaction.hybrid_rollouts;
                            return {cached->heuristic, false, false, false};
                        }
                    }
                    populate_rollout_child_stats(wb, next, child_ids, child_m, is_right);
                    if (want_exact_tree) {
                        if (is_right) right_st_copy = wb.stats[next];
                        else left_st_copy = wb.stats[next];
                    }
                    const double child_leaf = wb.stats[next].leaf_cost;
                    CartRollout leaf_res{child_leaf, true, require_legality, false};
                    finalize_rollout(transaction, 0, child_leaf, leaf_res, std::move(child_key), child_m);
                    return leaf_res;
                };
                const CartRollout left = run_leaf_child(wb.left_ids[next].data(), nl, false);
                if (left.aborted) return left;
                const CartRollout right = run_leaf_child(wb.right_ids[next].data(), nr, true);
                if (right.aborted) return right;
                combine_rollout_children(result, split, split_legal, require_legality, left, right);
                if (want_exact_tree && result.complete && result.legal) {
                    solved_tree = make_depth1_solved_tree(
                        wb.stats[level_idx], split, left_st_copy, right_st_copy,
                        m, lambda_ + (left.cost + right.cost));
                }
            } else if (use_cache_ && max_order_ == 1
                       && (regression_ || criterion_ == Criterion::LogLoss)
                       && result.complete && result.legal) {
                solved_tree = std::make_shared<Tree>(leaf_from_stats(wb.stats[level_idx]));
            }
        }
        finalize_rollout(transaction, 1, leaf_cost, result, std::move(key), m, chosen_split, std::move(solved_tree));
        return result;
    }

    CartRollout cart_rollout_node(
        RolloutWorkBuf& wb, std::size_t level_idx,
        const std::int32_t* ids, std::size_t m, std::size_t live_count, int depth,
        CartTransaction& transaction, bool require_legality, KeyPtr key) {
        const std::size_t next = level_idx + 1;
        wb.ensure_depth(next);
        const double leaf_cost = wb.stats[level_idx].leaf_cost;
        CartRollout result{leaf_cost, true, require_legality, false};
        Split chosen_split;
        if (depth > 0 && leaf_cost > 0.0) {
            bool aborted = false;
            const Split split = best_split_flat(
                wb.levels[level_idx].data(), wb.live_feats[level_idx].data(),
                live_count, m, static_cast<double>(m), wb.stats[level_idx], true, &aborted);
            if (aborted) {
                transaction.aborted = true;
                return {0.0, false, false, true};
            }
            chosen_split = split;
            if (split_admitted(split)) {
                bool split_legal = false;
                if (require_legality) {
                    split_legal = rollout_split_is_legal_fast(
                        ids, m, depth, split, aborted, &wb.stats[level_idx]);
                    if (aborted) {
                        transaction.aborted = true;
                        return {0.0, false, false, true};
                    }
                }
                std::size_t nl = 0, nr = 0;
                if (!partition_rollout(wb, next, ids, m, split, wb.stats[level_idx], nl, nr,
                                       wb.stats[next].counts, wb.right_counts[next], true)) {
                    transaction.aborted = true;
                    return {0.0, false, false, true};
                }
                auto run_child = [&](const std::int32_t* child_ids, std::size_t child_m,
                                     bool is_right) -> CartRollout {
                    if (deadline_expired() || memory_limit_exceeded()) {
                        transaction.aborted = true;
                        return {0.0, false, false, true};
                    }
                    KeyPtr child_key = maybe_key(child_ids, child_m);
                    if (use_cache_) {
                        if (const CacheEntry* cached = cart_cache_lookup_key(
                                *child_key, child_m, depth - 1, &transaction)) {
                            ++transaction.hybrid_rollouts;
                            return {cached->heuristic, false, false, false};
                        }
                    }
                    populate_rollout_child_stats(wb, next, child_ids, child_m, is_right);
                    const double child_leaf = wb.stats[next].leaf_cost;
                    if (depth - 1 == 1 && child_leaf > 0.0) {
                        return cart_rollout_depth1_from_flat(
                            wb, next, wb.levels[level_idx].data(), wb.live_feats[level_idx].data(),
                            live_count, m, child_ids, child_m,
                            transaction, require_legality, std::move(child_key));
                    }
                    if (depth - 1 > 0 && child_leaf > 0.0) {
                        bool child_aborted = false;
                        const std::size_t child_live = materialize_from_flat(
                            wb, wb.levels[level_idx].data(), wb.live_feats[level_idx].data(),
                            live_count, m, child_ids, child_m, next, true, &child_aborted);
                        if (child_aborted) {
                            transaction.aborted = true;
                            return {0.0, false, false, true};
                        }
                        return cart_rollout_node(
                            wb, next, child_ids, child_m, child_live, depth - 1,
                            transaction, require_legality, std::move(child_key));
                    }
                    CartRollout leaf_res{child_leaf, true, require_legality, false};
                    finalize_rollout(transaction, depth - 1, child_leaf, leaf_res, std::move(child_key), child_m);
                    return leaf_res;
                };
                const CartRollout left = run_child(wb.left_ids[next].data(), nl, false);
                if (left.aborted) return left;
                const CartRollout right = run_child(wb.right_ids[next].data(), nr, true);
                if (right.aborted) return right;
                combine_rollout_children(result, split, split_legal, require_legality, left, right);
            }
        }
        finalize_rollout(transaction, depth, leaf_cost, result, std::move(key), m, chosen_split);
        return result;
    }

    CartRollout cart_guidance_impl(
        std::shared_ptr<const std::vector<std::int32_t>> ids, int depth,
        CartTransaction& transaction,
        std::vector<std::shared_ptr<const FeatureContext>>* root_contexts,
        bool allow_cache_lookup, bool require_legality,
        std::shared_ptr<const FeatureOrders> local_orders = {},
        bool retain_local_orders = false,
        const FeatureOrders* ro_parent_orders = nullptr,
        KeyPtr key = {},
        const NodeStats* known_root_stats = nullptr) {
        if (deadline_expired() || memory_limit_exceeded()) {
            transaction.aborted = true;
            return {0.0, false, false, true};
        }
        const std::size_t m = ids->size();
        if (!key) key = maybe_key(*ids);
        if (allow_cache_lookup && use_cache_) {
            if (const CacheEntry* cached = cart_cache_lookup_key(*key, m, depth, &transaction)) {
                ++transaction.hybrid_rollouts;
                return {cached->heuristic, false, false, false};
            }
        }

        thread_local RolloutWorkBuf wb;
        wb.ensure_depth(static_cast<std::size_t>(depth) + 1);
        const NodeStats* root_st = known_root_stats;
        if (!root_st) {
            compute_node_stats(ids->data(), m, wb.stats[0]);
            root_st = &wb.stats[0];
        }
        const double leaf_cost = root_st->leaf_cost;
        CartRollout result{leaf_cost, true, require_legality, false};
        Split chosen_split;
        std::shared_ptr<const Tree> solved_tree;
        if (depth > 0 && leaf_cost > 0.0) {
            bool aborted = false;
            Split split;
            bool root_has_flat = false;
            std::size_t root_live = 0;
            if (local_orders) {
                split = best_split(*ids, static_cast<double>(m), true, &aborted,
                                   local_orders.get(), nullptr, root_st);
            } else if (depth == 1) {
                if (ro_parent_orders) {
                    thread_local std::vector<std::uint8_t> member;
                    if (member.size() != n_samples_) member.assign(n_samples_, 0);
                    for (const auto id : *ids) member[id] = 1;
                    split = best_split(*ids, static_cast<double>(m), true, &aborted,
                                       ro_parent_orders, member.data(), root_st);
                    for (const auto id : *ids) member[id] = 0;
                } else {
                    split = best_split(*ids, static_cast<double>(m), true, &aborted,
                                       nullptr, nullptr, root_st);
                }
            } else {
                const FeatureOrders& src_orders = ro_parent_orders ? *ro_parent_orders : *order_;
                root_has_flat = true;
                split = materialize_and_best_split_from_orders(
                    wb, src_orders, ids->data(), m, static_cast<double>(m),
                    *root_st, true, &aborted, root_live);
            }
            if (aborted) {
                transaction.aborted = true;
                return {0.0, false, false, true};
            }
            chosen_split = split;
            if (split_admitted(split)) {
                bool split_legal = false;
                if (require_legality) {
                    if (root_contexts) {
                        auto contexts = rollout_legality_contexts(
                            ids, depth, split, aborted, local_orders, retain_local_orders, root_st);
                        if (aborted) {
                            transaction.aborted = true;
                            return {0.0, false, false, true};
                        }
                        split_legal = cart_split_is_legal(split, contexts);
                        *root_contexts = std::move(contexts);
                    } else {
                        split_legal = rollout_split_is_legal_fast(
                            ids->data(), m, depth, split, aborted, root_st);
                        if (aborted) {
                            transaction.aborted = true;
                            return {0.0, false, false, true};
                        }
                    }
                }
                std::size_t nl = 0, nr = 0;
                if (!partition_rollout(wb, 1, ids->data(), m, split, *root_st, nl, nr,
                                       wb.stats[1].counts, wb.right_counts[1], true)) {
                    transaction.aborted = true;
                    return {0.0, false, false, true};
                }
                const bool want_exact_tree = use_cache_ && depth == 1 && max_order_ == 1
                    && (regression_ || criterion_ == Criterion::LogLoss)
                    && require_legality && split_legal;
                NodeStats left_st_copy, right_st_copy;
                auto run_child = [&](const std::int32_t* child_ids, std::size_t child_m,
                                     bool is_right) -> CartRollout {
                    if (deadline_expired() || memory_limit_exceeded()) {
                        transaction.aborted = true;
                        return {0.0, false, false, true};
                    }
                    KeyPtr child_key = maybe_key(child_ids, child_m);
                    if (use_cache_) {
                        if (const CacheEntry* cached = cart_cache_lookup_key(
                                *child_key, child_m, depth - 1, &transaction)) {
                            ++transaction.hybrid_rollouts;
                            return {cached->heuristic, false, false, false};
                        }
                    }
                    populate_rollout_child_stats(wb, 1, child_ids, child_m, is_right);
                    if (want_exact_tree) {
                        if (is_right) right_st_copy = wb.stats[1];
                        else left_st_copy = wb.stats[1];
                    }
                    const double child_leaf = wb.stats[1].leaf_cost;
                    if (depth - 1 == 1 && child_leaf > 0.0 && root_has_flat) {
                        return cart_rollout_depth1_from_flat(
                            wb, 1, wb.levels[0].data(), wb.live_feats[0].data(),
                            root_live, m, child_ids, child_m,
                            transaction, require_legality, std::move(child_key));
                    }
                    if (depth - 1 > 0 && child_leaf > 0.0) {
                        bool child_aborted = false;
                        std::size_t child_live = 0;
                        if (root_has_flat) {
                            child_live = materialize_from_flat(
                                wb, wb.levels[0].data(), wb.live_feats[0].data(),
                                root_live, m, child_ids, child_m, 1, true, &child_aborted);
                        } else {
                            const FeatureOrders& child_src =
                                local_orders ? *local_orders
                                : (ro_parent_orders ? *ro_parent_orders : *order_);
                            child_live = materialize_from_orders(
                                wb, child_src, child_ids, child_m, 1, true, &child_aborted);
                        }
                        if (child_aborted) {
                            transaction.aborted = true;
                            return {0.0, false, false, true};
                        }
                        return cart_rollout_node(
                            wb, 1, child_ids, child_m, child_live, depth - 1,
                            transaction, require_legality, std::move(child_key));
                    }
                    CartRollout leaf_res{child_leaf, true, require_legality, false};
                    finalize_rollout(transaction, depth - 1, child_leaf, leaf_res, std::move(child_key), child_m);
                    return leaf_res;
                };
                const CartRollout left = run_child(wb.left_ids[1].data(), nl, false);
                if (left.aborted) return left;
                const CartRollout right = run_child(wb.right_ids[1].data(), nr, true);
                if (right.aborted) return right;
                combine_rollout_children(result, split, split_legal, require_legality, left, right);
                if (want_exact_tree && result.complete && result.legal) {
                    solved_tree = make_depth1_solved_tree(
                        *root_st, split, left_st_copy, right_st_copy,
                        m, lambda_ + (left.cost + right.cost));
                }
            } else {
                if (root_contexts) root_contexts->clear();
                if (use_cache_ && depth == 1 && max_order_ == 1
                    && (regression_ || criterion_ == Criterion::LogLoss)
                    && result.complete && result.legal) {
                    solved_tree = std::make_shared<Tree>(leaf_from_stats(*root_st));
                }
            }
        } else if (root_contexts) {
            root_contexts->clear();
        }
        finalize_rollout(transaction, depth, leaf_cost, result, std::move(key), m, chosen_split, std::move(solved_tree));
        return result;
    }

    CartRollout cart_guidance_into(
        std::shared_ptr<const std::vector<std::int32_t>> ids, int depth,
        std::vector<std::shared_ptr<const FeatureContext>>* root_contexts,
        bool allow_root_cache_lookup, bool require_legality,
        CartTransaction& transaction,
        std::shared_ptr<const FeatureOrders> local_orders = {},
        bool retain_local_orders = false,
        const FeatureOrders* ro_parent_orders = nullptr,
        KeyPtr root_key = {},
        const NodeStats* known_root_stats = nullptr) {
        const auto started = std::chrono::steady_clock::now();
        CartRollout result = cart_guidance_impl(
            std::move(ids), depth, transaction, root_contexts,
            allow_root_cache_lookup, require_legality,
            std::move(local_orders), retain_local_orders, ro_parent_orders,
            std::move(root_key), known_root_stats);
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
        if (transaction.detached) transaction.heuristic_time += elapsed;
        else cart_heuristic_time_ += elapsed;
        return transaction.aborted
            ? CartRollout{result.cost, false, false, true} : result;
    }

    void commit_cart_transaction(const CartTransaction& transaction) {
        if (transaction.aborted) return;
        cache_.record_hits(transaction.cache_hits);
        data_solution_cache_hits_ += transaction.data_solution_cache_hits;
        shape_solution_cache_hits_ += transaction.shape_solution_cache_hits;
        cart_heuristic_time_ += transaction.heuristic_time;
        for (const auto& write : transaction.writes) {
            if (!write.key) continue;
            if (write.solved && write.optimal_action) {
                cache_.store_solved_key(
                    *write.key, write.size, write.depth,
                    write.heuristic, write.heuristic, write.optimal_action);
            } else {
                cache_.store_cart_if_absent_key(
                    *write.key, write.size, write.depth, write.dual, write.heuristic, write.root_split);
            }
        }
        complete_cart_rollouts_ += transaction.complete_rollouts;
        hybrid_cart_rollouts_ += transaction.hybrid_rollouts;
    }

    CartRollout cart_guidance(
        std::shared_ptr<const std::vector<std::int32_t>> ids, int depth,
        std::vector<std::shared_ptr<const FeatureContext>>* root_contexts = nullptr,
        bool allow_root_cache_lookup = true,
        std::shared_ptr<const FeatureOrders> local_orders = {},
        KeyPtr root_key = {},
        const NodeStats* known_root_stats = nullptr) {
        CartTransaction transaction;
        CartRollout result = cart_guidance_into(
            std::move(ids), depth, root_contexts,
            allow_root_cache_lookup, true, transaction,
            local_orders, static_cast<bool>(local_orders), nullptr, std::move(root_key),
            known_root_stats);
        commit_cart_transaction(transaction);
        return result;
    }

    Tree reconstruct_ao_data(DataId id) {
        const auto& node = data(id);
        if (node.cached_solution) {
            return *node.cached_solution;
        }
        if (node.cart_completed) {
            ++cart_reconstructions_;
            Tree reconstructed = deterministic_cart(*node.ids, node.depth);
            if (reconstructed.cost != node.primal)
                throw std::logic_error("CART reconstruction changed the certified objective");
            return reconstructed;
        }
        if (!valid(node.best_shape)) {
            Tree result;
            result.cost = node.leaf_error;
            result.prediction = node.leaf_prediction;
            result.predictions = node.leaf_predictions;
            result.sample_count = node.ids->size();
            return result;
        }
        Tree result = reconstruct_ao_shape(node.best_shape);
        result.cost += lambda_;
        return result;
    }

    Tree reconstruct_ao_shape(ShapeId id) {
        const auto& node = shape_state(id);
        if (node.cached_solution) {
            return *node.cached_solution;
        }
        if (!node.expanded) return committed_leaf_witness(node.shape);
        if (!node.best_is_commit) {
            if (!valid(node.best_refinement))
                throw std::logic_error("selected shape refinement is unavailable");
            Tree result = reconstruct_ao_shape(node.best_refinement);
            result.cost += alpha_;
            return result;
        }
        if (!node.commit_active || !valid(node.commit))
            throw std::logic_error("selected commit action is unavailable");
        return reconstruct_ao_commit(node.commit);
    }

    void fill_context_parent_prediction(const FeatureContext& ctx, double& pred_out,
                                        std::vector<double>& preds_out) const {
        const std::size_t M = n_outputs_;
        if (regression_) {
            const std::size_t n_bins = ctx.bin_sizes.size();
            if (M == 1) {
                std::size_t cur = 0;
                BinRegStat total;
                for (std::size_t b = 0; b < n_bins; ++b)
                    merge_bin_reg_stat(cur, total, ctx.bin_sizes[b], ctx.bin_stats[b]);
                pred_out = static_cast<double>(total.origin + total.mean_offset);
                preds_out.clear();
            } else {
                preds_out.resize(M);
                for (std::size_t o = 0; o < M; ++o) {
                    std::size_t cur = 0;
                    BinRegStat total;
                    for (std::size_t b = 0; b < n_bins; ++b)
                        merge_bin_reg_stat(cur, total, ctx.bin_sizes[b], ctx.bin_stats[b * M + o]);
                    preds_out[o] = static_cast<double>(total.origin + total.mean_offset);
                }
                pred_out = preds_out[0];
            }
            return;
        }
        const std::size_t total_C = total_classes_;
        const std::size_t n_bins = ctx.bin_sizes.size();
        if (y_is_probs_) {
            std::vector<double> total_probs(total_C, 0.0);
            const double* bp = ctx.bin_prob_sums.data();
            for (std::size_t b = 0; b < n_bins; ++b) {
                const double* row = bp + b * total_C;
                for (std::size_t c = 0; c < total_C; ++c) total_probs[c] += row[c];
            }
            fill_majority_predictions(total_probs.data(), pred_out, preds_out);
            return;
        }
        std::vector<int> total_counts(total_C, 0);
        const int* bc = ctx.bin_counts.data();
        for (std::size_t b = 0; b < n_bins; ++b) {
            const int* row = bc + b * total_C;
            for (std::size_t c = 0; c < total_C; ++c) total_counts[c] += row[c];
        }
        fill_majority_predictions(total_counts.data(), pred_out, preds_out);
    }

    Tree reconstruct_ao_commit(CommitId id) {
        const auto& node = commit_state(id);
        if (!node.expanded) return committed_leaf_witness(node.shape);
        if (!valid(node.left) || !valid(node.right))
            throw std::logic_error("selected commit children are unavailable");
        Tree result;
        fill_context_parent_prediction(*node.shape.context, result.prediction, result.predictions);
        result.feature = node.shape.context->feature;
        result.thresholds = node.shape.context->thresholds;
        result.split = node.shape.split;
        result.children = {reconstruct_ao_data(node.left), reconstruct_ao_data(node.right)};
        result.sample_count = node.shape.context->parent_ids->size();
        result.cost = result.children[0].cost + result.children[1].cost;
        return result;
    }

    bool deadline_expired() const { return std::chrono::steady_clock::now() >= search_deadline_; }

    bool memory_limit_exceeded() {
        if (memory_stop_requested_.load(std::memory_order_relaxed)) return true;
        if (memory_byte_limit_ <= 0) return false;
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS usage{};
        if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &usage, sizeof(usage))) return false;
        const auto rss_bytes = static_cast<std::int64_t>(usage.PeakWorkingSetSize);
#else
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) != 0) return false;
#ifdef __APPLE__
        const std::int64_t rss_bytes = usage.ru_maxrss;
#else
        const std::int64_t rss_bytes = usage.ru_maxrss * 1024LL;
#endif
#endif
        if (rss_bytes < memory_byte_limit_) return false;
        memory_stop_requested_.store(true, std::memory_order_relaxed);
        cancellation_requested_.store(true, std::memory_order_relaxed);
        return true;
    }

    bool search_stopped() {
        return search_interrupted()
            || (max_iter_ >= 0 && iterations_run_ >= static_cast<std::size_t>(max_iter_));
    }

    bool search_interrupted() {
        if (cancellation_requested_.load(std::memory_order_relaxed)) {
            if (memory_stop_requested_.load(std::memory_order_relaxed))
                terminated_by_memory_ = true;
            return true;
        }
        if (deadline_expired()) return true;
        if (!memory_limit_exceeded()) return false;
        terminated_by_memory_ = true;
        return true;
    }

    bool poll_search_work(std::size_t work) {
        return (work & 63U) == 0 && search_interrupted();
    }

    static bool valid(DataId id) { return id.slot != kInvalidSlot; }
    static bool valid(ShapeId id) { return id.slot != kInvalidSlot; }
    static bool valid(CommitId id) { return id.slot != kInvalidSlot; }

    DataId allocate_data(AoDataState state) {
        if (!free_data_slots_.empty()) {
            const auto slot = free_data_slots_.back();
            free_data_slots_.pop_back();
            ao_data_[slot].emplace(std::move(state));
            return {slot};
        }
        ao_data_.emplace_back(std::move(state));
        return {static_cast<std::uint32_t>(ao_data_.size() - 1)};
    }

    ShapeId allocate_shape(AoShapeState state) {
        if (!free_shape_slots_.empty()) {
            const auto slot = free_shape_slots_.back();
            free_shape_slots_.pop_back();
            ao_shapes_[slot].emplace(std::move(state));
            return {slot};
        }
        ao_shapes_.emplace_back(std::move(state));
        return {static_cast<std::uint32_t>(ao_shapes_.size() - 1)};
    }

    CommitId allocate_commit(AoCommitState state) {
        if (!free_commit_slots_.empty()) {
            const auto slot = free_commit_slots_.back();
            free_commit_slots_.pop_back();
            ao_commits_[slot].emplace(std::move(state));
            return {slot};
        }
        ao_commits_.emplace_back(std::move(state));
        return {static_cast<std::uint32_t>(ao_commits_.size() - 1)};
    }

    AoDataState& data(DataId id) { return *ao_data_[id.slot]; }
    AoShapeState& shape_state(ShapeId id) { return *ao_shapes_[id.slot]; }
    AoCommitState& commit_state(CommitId id) { return *ao_commits_[id.slot]; }

    double initial_data_dual(double leaf_error, int depth) const {
        return depth == 0 || leaf_error == 0.0
            ? leaf_error : std::min(leaf_error, lambda_);
    }

    Tree side_leaf(const SideSummary& side) const {
        Tree result;
        result.cost = side.leaf_error;
        result.prediction = side.prediction;
        result.predictions = side.predictions;
        result.sample_count = side.size;
        return result;
    }

    Tree committed_leaf_witness(const Shape& current) const {
        Tree result;
        fill_context_parent_prediction(*current.context, result.prediction, result.predictions);
        result.feature = current.context->feature;
        result.thresholds = current.context->thresholds;
        result.split = current.split;
        result.children = {side_leaf(current.left), side_leaf(current.right)};
        result.sample_count = current.context->parent_ids->size();
        result.cost = result.children[0].cost + result.children[1].cost;
        return result;
    }

    AoDataState make_ao_data(std::shared_ptr<const std::vector<std::int32_t>> ids,
                             int depth, AoRef parent,
                             std::shared_ptr<const FeatureOrders> orders = {},
                             CartTransaction* expansion_transaction = nullptr,
                             const SideSummary* known_leaf = nullptr) {
        double leaf_error = 0.0;
        double leaf_prediction = 0.0;
        std::vector<double> leaf_predictions;
        const NodeStats* computed_root_stats = nullptr;
        thread_local NodeStats tl_root_stats;
        if (known_leaf) {
            leaf_error = known_leaf->leaf_error;
            leaf_prediction = known_leaf->prediction;
            leaf_predictions = known_leaf->predictions;
        } else {
            compute_node_stats(ids->data(), ids->size(), tl_root_stats);
            leaf_error = tl_root_stats.leaf_cost;
            leaf_prediction = tl_root_stats.leaf_prediction;
            leaf_predictions = tl_root_stats.leaf_predictions;
            computed_root_stats = &tl_root_stats;
        }
        AoDataState result;
        result.ids = std::move(ids);
        result.orders = std::move(orders);
        result.depth = depth;
        result.parent = parent;
        result.leaf_error = leaf_error;
        result.leaf_prediction = leaf_prediction;
        result.leaf_predictions = std::move(leaf_predictions);
        result.primal = result.heuristic = leaf_error;
        result.dual = initial_data_dual(leaf_error, depth);
        if (depth == 0 || result.leaf_error == 0.0) {
            result.solved = true;
            return result;
        }
        bool cache_hit = false;
        result.key = maybe_key(*result.ids);
        if (use_cache_) {
            if (const CacheEntry* cached = cart_cache_lookup_key(
                    *result.key, result.ids->size(), depth, expansion_transaction)) {
                cache_hit = true;
                if (cached->solved && cached->optimal_action) {
                    result.solved = true;
                    if (cached->primal < result.leaf_error) {
                        result.primal = result.dual = cached->primal;
                        result.heuristic = cached->heuristic;
                        result.cache_floor = cached->primal;
                        result.cached_solution = cached->optimal_action;
                    } else {
                        result.primal = result.dual = result.heuristic = result.leaf_error;
                        result.cache_floor = result.leaf_error;
                    }
                    result.orders.reset();
                    if (expansion_transaction) ++expansion_transaction->data_solution_cache_hits;
                    else ++data_solution_cache_hits_;
                    return result;
                }
                result.cache_floor = cached->dual;
                result.dual = std::min(result.primal, std::max(result.dual, cached->dual));
                result.heuristic = cached->heuristic;
                if (cached->root_split.feature >= 0) {
                    result.has_cached_root_split = true;
                    result.cached_root_split = cached->root_split;
                }
                if (expansion_transaction) ++expansion_transaction->hybrid_rollouts;
                else ++hybrid_cart_rollouts_;
            }
        }
        const bool exact_depth1_criterion = regression_ || criterion_ == Criterion::LogLoss;
        const bool skip_contexts_for_closure = exact_depth1_criterion && depth == 1 && max_order_ == 1;
        if (!cache_hit && depth > 0 && result.leaf_error > 0.0
            && !terminated_by_memory_ && max_iter_ != 0 && !deadline_expired()) {
            std::vector<std::shared_ptr<const FeatureContext>> contexts;
            auto* ctx_out = skip_contexts_for_closure ? nullptr : &contexts;
            const CartRollout cart = expansion_transaction
                ? cart_guidance_into(result.ids, depth, ctx_out, false, true,
                                     *expansion_transaction, result.orders,
                                     static_cast<bool>(result.orders), nullptr, result.key,
                                     computed_root_stats)
                : cart_guidance(result.ids, depth, ctx_out, false, result.orders, result.key,
                                computed_root_stats);
            if (!cart.aborted) {
                result.cart_cost = cart.cost;
                result.cart_complete = cart.complete;
                result.cart_legal = cart.legal;
                result.heuristic = cart.cost;
                if (!skip_contexts_for_closure) {
                    result.contexts = std::move(contexts);
                    result.contexts_ready = true;
                }
                result.orders.reset();
            }
        }
        result.solved = result.dual == result.primal;
        if (result.cart_complete && result.cart_legal
            && result.cart_cost == result.dual)
            result.solved = false;  // completion requires normal action wiring.
        // Exact depth-1 / max_order == 1 closure for squared_error and log_loss:
        // sweep_any finds the global optimum 1-cut split, so a complete legal CART
        // rollout is already optimal. Guard cart_cost <= primal against 1-ULP
        // bin-vs-row rounding on soft y_probs.
        if (skip_contexts_for_closure
            && result.cart_complete && result.cart_legal
            && result.cart_cost <= result.primal) {
            result.dual = result.primal = result.heuristic = result.cart_cost;
            result.solved = result.cart_completed = true;
            result.contexts.clear();
            result.contexts_ready = true;
        }
        return result;
    }

    std::optional<double> transient_data_heuristic(
        std::shared_ptr<const std::vector<std::int32_t>> ids, int depth,
        CartTransaction& transaction, const FeatureOrders* ro_parent_orders = nullptr,
        std::optional<double> known_leaf_error = std::nullopt) {
        double leaf_cost = 0.0;
        if (known_leaf_error) {
            leaf_cost = *known_leaf_error;
        } else {
            thread_local NodeStats tl_stats;
            compute_node_stats(ids->data(), ids->size(), tl_stats);
            leaf_cost = tl_stats.leaf_cost;
        }
        if (depth == 0 || leaf_cost == 0.0) return leaf_cost;
        KeyPtr key = maybe_key(*ids);
        if (use_cache_) {
            if (const auto cached = cart_cache_lookup_key(
                    *key, ids->size(), depth, &transaction)) {
                ++transaction.hybrid_rollouts;
                return cached->heuristic;
            }
        }
        const CartRollout cart = cart_guidance_into(
            std::move(ids), depth, nullptr, false, false, transaction,
            {}, false, ro_parent_orders, std::move(key));
        if (cart.aborted) return std::nullopt;
        return cart.cost;
    }

    std::optional<double> transient_commit_heuristic(
        const Shape& current, int child_depth, CartTransaction& transaction,
        const FeatureOrders* ro_parent_orders = nullptr) {
        // A terminal successor (depth 0 or pure) has transient value = its leaf error, which the
        // shape's SideSummary already holds; only non-terminal sides are materialized.
        auto terminal = [&](const SideSummary& side) {
            return child_depth == 0 || side.leaf_error == 0.0;
        };
        const bool left_terminal = terminal(current.left);
        const bool right_terminal = terminal(current.right);
        if (left_terminal && right_terminal)
            return current.left.leaf_error + current.right.leaf_error;
        if (left_terminal || right_terminal) {
            const bool want_left = !left_terminal;
            const auto& context = *current.context;
            const auto& parent_ids = *context.parent_ids;
            std::vector<std::int32_t> rows;
            rows.reserve(want_left ? current.left.size : current.right.size);
            for (std::size_t index = 0; index < parent_ids.size(); ++index) {
                if ((index & 255U) == 0 && (deadline_expired() || memory_limit_exceeded()))
                    return std::nullopt;
                if ((current.split[context.bins[index]] != 0) == want_left)
                    rows.push_back(parent_ids[index]);
            }
            const auto open = transient_data_heuristic(
                std::make_shared<const std::vector<std::int32_t>>(std::move(rows)),
                child_depth, transaction, ro_parent_orders,
                want_left ? current.left.leaf_error : current.right.leaf_error);
            if (!open) return std::nullopt;
            return want_left ? *open + current.right.leaf_error
                             : current.left.leaf_error + *open;
        }
        bool aborted = false;
        auto [left_rows, right_rows] = materialize_commit(
            current, true, &aborted);
        if (aborted) return std::nullopt;
        auto left_ids = std::make_shared<const std::vector<std::int32_t>>(
            std::move(left_rows));
        auto right_ids = std::make_shared<const std::vector<std::int32_t>>(
            std::move(right_rows));
        const auto left = transient_data_heuristic(
            std::move(left_ids), child_depth, transaction, ro_parent_orders,
            current.left.leaf_error);
        if (!left) return std::nullopt;
        const auto right = transient_data_heuristic(
            std::move(right_ids), child_depth, transaction, ro_parent_orders,
            current.right.leaf_error);
        if (!right) return std::nullopt;
        return *left + *right;
    }

    std::optional<AoShapeState> make_ao_shape(
        Shape current, int depth, AoRef parent,
        CartTransaction& transaction, const FeatureOrders* ro_parent_orders = nullptr,
        const KeyPtr& parent_key = {}) {
        const int child_depth = depth - 1;
        const double commit_dual = initial_data_dual(current.left.leaf_error, child_depth)
            + initial_data_dual(current.right.leaf_error, child_depth);
        const bool may_refine = static_cast<int>(current.change_points.size()) < max_order_
            && current.change_points.back() + 1 < static_cast<int>(current.split.size());
        const double init_dual = may_refine ? std::min(commit_dual, alpha_) : commit_dual;
        const double init_primal = current.left.leaf_error + current.right.leaf_error;

        if (use_cache_ && max_order_ > 1 && parent_key) {
            const auto sp_key = make_switchpoint_key(
                current.change_points, current.split.size());
            if (const auto cached = shape_cache_.peek(
                    depth, current.context->parent_ids->size(),
                    current.context->feature, *parent_key, sp_key)) {
                if (cached->solved && cached->optimal_action) {
                    AoShapeState result;
                    result.shape = std::move(current);
                    result.parent_key = parent_key;
                    result.depth = depth;
                    result.parent = parent;
                    result.solved = true;
                    if (cached->primal < init_primal) {
                        result.dual = result.primal = cached->primal;
                        result.heuristic = result.commit_heuristic = cached->heuristic;
                        result.cache_floor = cached->primal;
                        result.cached_solution = cached->optimal_action;
                    } else {
                        result.dual = result.primal = result.heuristic = result.commit_heuristic = init_primal;
                        result.cache_floor = init_primal;
                    }
                    if (transaction.detached) ++transaction.shape_solution_cache_hits;
                    else ++shape_solution_cache_hits_;
                    return result;
                }
                AoShapeState result;
                result.shape = std::move(current);
                result.parent_key = parent_key;
                result.depth = depth;
                result.parent = parent;
                result.primal = init_primal;
                result.cache_floor = cached->dual;
                result.dual = std::min(result.primal, std::max(init_dual, cached->dual));
                result.heuristic = result.commit_heuristic = cached->heuristic;
                result.solved = result.dual == result.primal;
                return result;
            }
        }

        const std::size_t pre_stores = cache_.stores();
        const auto commit_heuristic = transient_commit_heuristic(
            current, child_depth, transaction, ro_parent_orders);
        if (!commit_heuristic) return std::nullopt;
        AoShapeState result;
        result.shape = std::move(current);
        result.parent_key = parent_key;
        result.depth = depth;
        result.parent = parent;
        result.dual = init_dual;
        result.primal = init_primal;
        result.heuristic = result.commit_heuristic = *commit_heuristic;
        result.cache_version = pre_stores;
        result.solved = result.dual == result.primal;
        return result;
    }

    std::optional<AoCommitState> make_ao_commit(
        const AoShapeState& owner, ShapeId parent,
        CartTransaction& transaction) {
        const int child_depth = owner.depth - 1;
        const bool both_terminal = child_depth == 0
            || (owner.shape.left.leaf_error == 0.0 && owner.shape.right.leaf_error == 0.0);
        const bool can_reuse = !use_cache_ || both_terminal
            || cache_.stores() == owner.cache_version;
        const auto commit_heuristic = can_reuse
            ? std::optional<double>(owner.commit_heuristic)
            : transient_commit_heuristic(
                owner.shape, child_depth, transaction, owner.shape.context->orders.get());
        if (!commit_heuristic) return std::nullopt;
        AoCommitState result;
        result.shape = owner.shape;
        result.child_depth = owner.depth - 1;
        result.parent = parent;
        result.dual = initial_data_dual(result.shape.left.leaf_error, result.child_depth)
            + initial_data_dual(result.shape.right.leaf_error, result.child_depth);
        result.primal = result.shape.left.leaf_error + result.shape.right.leaf_error;
        result.heuristic = *commit_heuristic;
        result.solved = result.dual == result.primal;
        return result;
    }

    bool ao_ref_valid(AoRef ref) const {
        switch (ref.kind) {
        case AoKind::data:
            return ref.slot < ao_data_.size() && ao_data_[ref.slot].has_value();
        case AoKind::shape:
            return ref.slot < ao_shapes_.size() && ao_shapes_[ref.slot].has_value();
        case AoKind::commit:
            return ref.slot < ao_commits_.size() && ao_commits_[ref.slot].has_value();
        default:
            return false;
        }
    }

    AoRef ao_parent(AoRef ref) {
        switch (ref.kind) {
        case AoKind::data:
            return data({ref.slot}).parent;
        case AoKind::shape: {
            return shape_state({ref.slot}).parent;
        }
        case AoKind::commit: {
            const ShapeId parent = commit_state({ref.slot}).parent;
            return {AoKind::shape, parent.slot};
        }
        default:
            return {};
        }
    }

    void release_ao_subgraph(AoRef root) {
        std::vector<AoRef> pending{root};
        while (!pending.empty()) {
            const AoRef current = pending.back();
            pending.pop_back();
            if (!ao_ref_valid(current)) continue;
            if (current.kind == AoKind::data) {
                auto& node = data({current.slot});
                for (const auto& edge : node.actions)
                    if (edge.active) pending.push_back({AoKind::shape, edge.child.slot});
                ao_data_[current.slot].reset();
                free_data_slots_.push_back(current.slot);
            } else if (current.kind == AoKind::shape) {
                auto& node = shape_state({current.slot});
                if (node.commit_active && valid(node.commit))
                    pending.push_back({AoKind::commit, node.commit.slot});
                for (const auto& edge : node.refinements)
                    if (edge.active) pending.push_back({AoKind::shape, edge.child.slot});
                ao_shapes_[current.slot].reset();
                free_shape_slots_.push_back(current.slot);
            } else {
                auto& node = commit_state({current.slot});
                if (valid(node.left)) pending.push_back({AoKind::data, node.left.slot});
                if (valid(node.right)) pending.push_back({AoKind::data, node.right.slot});
                ao_commits_[current.slot].reset();
                free_commit_slots_.push_back(current.slot);
            }
        }
    }

    void clear_ao() noexcept {
        ao_data_.clear();
        ao_shapes_.clear();
        ao_commits_.clear();
        free_data_slots_.clear();
        free_shape_slots_.clear();
        free_commit_slots_.clear();
    }

    static void require_bellman_invariants(const char* state_kind,
                                           double old_dual, double old_primal,
                                           double dual, double primal) {
        if (dual < old_dual)
            throw std::logic_error(std::string(state_kind) + " dual decreased");
        if (primal > old_primal)
            throw std::logic_error(std::string(state_kind) + " primal increased");
        if (dual > primal)
            throw std::logic_error(std::string(state_kind) + " dual exceeds primal");
    }

    void backup_ao_data(DataId id) {
        auto& node = data(id);
        if (!node.expanded) return;
        const bool was_solved = node.solved;
        const double old_dual = node.dual;
        const double old_primal = node.primal;
        const double old_heuristic = node.heuristic;

        // Paper order: retain a feasible primal action first, then prune.
        double bellman_primal = node.leaf_error;
        ShapeId best_shape;
        for (const auto& edge : node.actions) {
            if (!edge.active) continue;
            const auto& child = shape_state(edge.child);
            const double candidate = lambda_ + child.primal;
            if (candidate < bellman_primal) {
                bellman_primal = candidate;
                best_shape = edge.child;
            }
        }
        node.primal = std::min(node.primal, bellman_primal);
        if (bellman_primal <= old_primal) node.best_shape = best_shape;

        for (auto& edge : node.actions) {
            if (!edge.active || (valid(node.best_shape) && edge.child.slot == node.best_shape.slot)) continue;
            if (lambda_ + shape_state(edge.child).dual >= node.primal) {
                edge.active = false;
                release_ao_subgraph({AoKind::shape, edge.child.slot});
            }
        }

        // Recompute proof and informative values only over surviving actions;
        // a pruned low heuristic must never remain as stale selection state.
        double bellman_dual = node.leaf_error;
        double bellman_heuristic = node.leaf_error;
        for (const auto& edge : node.actions) {
            if (!edge.active) continue;
            const auto& child = shape_state(edge.child);
            bellman_dual = std::min(bellman_dual, lambda_ + child.dual);
            bellman_heuristic = std::min(
                bellman_heuristic, lambda_ + child.heuristic);
        }
        node.dual = std::min(node.primal,
            std::max({node.dual, node.cache_floor, bellman_dual}));
        node.heuristic = bellman_heuristic;
        node.solved = node.dual == node.primal;

        // CART may close a state only after every first-order action is wired
        // and the ordinary Bellman backup proves exact equality. Hybrid cache
        // guidance never sets cart_complete/cart_legal.
        if (node.cart_complete && node.cart_legal && node.cart_cost == node.dual) {
            node.dual = node.primal = node.heuristic = node.cart_cost;
            node.solved = node.cart_completed = true;
            node.best_shape = {};
            for (auto& edge : node.actions) {
                if (!edge.active) continue;
                edge.active = false;
                release_ao_subgraph({AoKind::shape, edge.child.slot});
            }
        }
        require_bellman_invariants(
            "data state", old_dual, old_primal, node.dual, node.primal);
        if (use_cache_) {
            if (!was_solved && node.solved) {
                if (!node.cached_solution) {
                    auto sol = std::make_shared<const Tree>(reconstruct_ao_data(id));
                    if (sol->cost != node.primal)
                        throw std::logic_error("cached data solution changed the certified objective");
                    node.cached_solution = std::move(sol);
                }
                store_solved_data_state(node);
            } else if (!node.solved && (node.dual != old_dual || node.heuristic != old_heuristic)) {
                store_state(node);
            }
        }
    }

    void backup_ao_shape(ShapeId id) {
        auto& node = shape_state(id);
        if (!node.expanded) return;
        const bool was_solved = node.solved;
        const double old_dual = node.dual;
        const double old_primal = node.primal;

        // Paper order: choose the retained feasible commit/refinement first.
        double bellman_primal = std::numeric_limits<double>::infinity();
        bool best_is_commit = false;
        ShapeId best_refinement;
        if (node.commit_active && valid(node.commit)) {
            const auto& child = commit_state(node.commit);
            bellman_primal = child.primal;
            best_is_commit = true;
        }
        for (const auto& edge : node.refinements) {
            if (!edge.active) continue;
            const auto& child = shape_state(edge.child);
            const double candidate = alpha_ + child.primal;
            if (candidate < bellman_primal) {
                bellman_primal = candidate;
                best_is_commit = false;
                best_refinement = edge.child;
            }
        }
        node.primal = std::min(node.primal, bellman_primal);
        if (bellman_primal <= old_primal) {
            node.best_is_commit = best_is_commit;
            node.best_refinement = best_refinement;
        }

        if (node.commit_active && !node.best_is_commit
            && commit_state(node.commit).dual >= node.primal) {
            node.commit_active = false;
            release_ao_subgraph({AoKind::commit, node.commit.slot});
            node.commit = {};
        }
        for (auto& edge : node.refinements) {
            if (!edge.active
                || (!node.best_is_commit && valid(node.best_refinement)
                    && edge.child.slot == node.best_refinement.slot)) continue;
            if (alpha_ + shape_state(edge.child).dual >= node.primal) {
                edge.active = false;
                release_ao_subgraph({AoKind::shape, edge.child.slot});
            }
        }

        // Only surviving actions contribute proof or selection values.
        double bellman_dual = std::numeric_limits<double>::infinity();
        double bellman_heuristic = std::numeric_limits<double>::infinity();
        if (node.commit_active && valid(node.commit)) {
            const auto& child = commit_state(node.commit);
            bellman_dual = child.dual;
            bellman_heuristic = child.heuristic;
        }
        for (const auto& edge : node.refinements) {
            if (!edge.active) continue;
            const auto& child = shape_state(edge.child);
            bellman_dual = std::min(bellman_dual, alpha_ + child.dual);
            bellman_heuristic = std::min(
                bellman_heuristic, alpha_ + child.heuristic);
        }
        node.dual = std::min(node.primal,
            std::max({node.dual, node.cache_floor, bellman_dual}));
        node.heuristic = bellman_heuristic;
        node.solved = node.dual == node.primal;
        require_bellman_invariants(
            "shape function state", old_dual, old_primal, node.dual, node.primal);
        if (use_cache_ && max_order_ > 1 && node.depth > 1 && node.parent_key && !was_solved && node.solved) {
            if (!node.cached_solution) {
                auto sol = std::make_shared<const Tree>(reconstruct_ao_shape(id));
                if (sol->cost != node.primal)
                    throw std::logic_error("cached shape solution changed the certified objective");
                node.cached_solution = std::move(sol);
            }
            store_solved_shape_state(node);
        }
    }

    void backup_ao_commit(CommitId id) {
        auto& node = commit_state(id);
        if (!node.expanded) return;
        const double old_dual = node.dual;
        const double old_primal = node.primal;
        const auto& left = data(node.left);
        const auto& right = data(node.right);
        const double primal = left.primal + right.primal;
        node.dual = std::min(primal, std::max(node.dual, left.dual + right.dual));
        node.primal = std::min(node.primal, primal);
        node.heuristic = left.heuristic + right.heuristic;
        node.solved = node.dual == node.primal;
        require_bellman_invariants(
            "commit state", old_dual, old_primal, node.dual, node.primal);
    }

    void backup_ao(AoRef ref) {
        if (ref.kind == AoKind::data) backup_ao_data({ref.slot});
        else if (ref.kind == AoKind::shape) backup_ao_shape({ref.slot});
        else if (ref.kind == AoKind::commit) backup_ao_commit({ref.slot});
    }

    void backpropagate_ao(AoRef tip) {
        AoRef current = tip;
        while (ao_ref_valid(current)) {
            backup_ao(current);
            current = ao_parent(current);
        }
    }

    std::optional<AoRef> select_ao_tip(DataId root) {
        AoRef current{AoKind::data, root.slot};
        while (ao_ref_valid(current)) {
            if (current.kind == AoKind::data) {
                auto& node = data({current.slot});
                if (node.solved) return std::nullopt;
                if (!node.expanded) return current;
                ShapeId selected;
                double best = std::numeric_limits<double>::infinity();
                for (const auto& edge : node.actions) {
                    if (!edge.active) continue;
                    const auto& child = shape_state(edge.child);
                    if (!child.solved && lambda_ + child.heuristic < best) {
                        best = lambda_ + child.heuristic;
                        selected = edge.child;
                    }
                }
                if (!valid(selected)) return std::nullopt;
                current = {AoKind::shape, selected.slot};
            } else if (current.kind == AoKind::shape) {
                auto& node = shape_state({current.slot});
                if (node.solved) return std::nullopt;
                if (!node.expanded) return current;
                AoRef selected;
                double best = std::numeric_limits<double>::infinity();
                if (node.commit_active && valid(node.commit)
                    && !commit_state(node.commit).solved) {
                    best = commit_state(node.commit).heuristic;
                    selected = {AoKind::commit, node.commit.slot};
                }
                for (const auto& edge : node.refinements) {
                    if (!edge.active) continue;
                    const auto& child = shape_state(edge.child);
                    if (!child.solved && alpha_ + child.heuristic < best) {
                        best = alpha_ + child.heuristic;
                        selected = {AoKind::shape, edge.child.slot};
                    }
                }
                if (selected.kind == AoKind::none) return std::nullopt;
                current = selected;
            } else {
                auto& node = commit_state({current.slot});
                if (node.solved) return std::nullopt;
                if (!node.expanded) return current;
                const bool left_open = !data(node.left).solved;
                const bool right_open = !data(node.right).solved;
                if (!left_open && !right_open) return std::nullopt;
                if (left_open && right_open) {
                    const DataId selected = node.choose_left_next ? node.left : node.right;
                    node.choose_left_next = !node.choose_left_next;
                    current = {AoKind::data, selected.slot};
                } else {
                    current = {AoKind::data, (left_open ? node.left : node.right).slot};
                }
            }
        }
        return std::nullopt;
    }

    static void merge_cart_transaction(CartTransaction& dst, CartTransaction& src) {
        for (auto& write : src.writes) dst.writes.push_back(std::move(write));
        dst.complete_rollouts += src.complete_rollouts;
        dst.hybrid_rollouts += src.hybrid_rollouts;
        dst.cache_hits += src.cache_hits;
        dst.data_solution_cache_hits += src.data_solution_cache_hits;
        dst.shape_solution_cache_hits += src.shape_solution_cache_hits;
        dst.heuristic_time += src.heuristic_time;
    }

    std::optional<std::vector<ShapeId>> allocate_shapes_or_rollback(
        std::vector<AoShapeState>& candidates, std::size_t& work) {
        std::vector<ShapeId> allocated;
        allocated.reserve(candidates.size());
        for (auto& candidate : candidates) {
            if (poll_search_work(work++)) {
                for (const ShapeId child : allocated)
                    release_ao_subgraph({AoKind::shape, child.slot});
                return std::nullopt;
            }
            allocated.push_back(allocate_shape(std::move(candidate)));
        }
        if (search_interrupted()) {
            for (const ShapeId child : allocated)
                release_ao_subgraph({AoKind::shape, child.slot});
            return std::nullopt;
        }
        return allocated;
    }

    void cache_solved_shapes(const std::vector<ShapeId>& ids) {
        if (!use_cache_) return;
        for (const ShapeId child : ids) {
            auto& child_node = shape_state(child);
            if (child_node.solved && !child_node.cached_solution
                && child_node.parent_key && child_node.depth > 1) {
                child_node.cached_solution = std::make_shared<const Tree>(
                    reconstruct_ao_shape(child));
                store_solved_shape_state(child_node);
            }
        }
    }

    bool expand_ao_data(DataId id) {
        if (search_stopped()) return false;
        auto& node = data(id);
        const int level = std::max(0, max_depth_ - node.depth);
        const int candidate_count = candidate_counts_[std::min(
            static_cast<std::size_t>(level), candidate_counts_.size() - 1)];
        std::vector<std::shared_ptr<const FeatureContext>> contexts;
        std::shared_ptr<const FeatureOrders> local_orders;
        if (node.contexts_ready) {
            contexts = node.contexts;
        } else {
            bool aborted = false;
            const Split* hint = node.has_cached_root_split ? &node.cached_root_split : nullptr;
            contexts = cart_candidates(
                node.ids, candidate_count, true, &aborted, hint,
                node.orders, static_cast<bool>(node.orders), &local_orders);
            if (aborted) return false;
        }
        // Shape rollouts (children at depth >= 1) sweep this state's local orders.
        const FeatureOrders* ro_parent = nullptr;
        if (node.depth >= 2 && !contexts.empty()) {
            if (!local_orders) local_orders = node.orders;
            for (const auto& context : contexts)
                if (!local_orders && context->orders) local_orders = context->orders;
            if (!local_orders) {
                bool aborted = false;
                local_orders = filter_orders(*node.ids, true, &aborted);
                if (aborted || !local_orders) return false;
            }
            ro_parent = local_orders.get();
        }
        CartTransaction cart_transaction;
        std::vector<AoShapeState> candidates;
        bool parallel_batch = false;
        std::size_t work = 0;
        std::size_t task_count = 0;
        for (const auto& context : contexts) task_count += context->thresholds.size();
        const std::size_t parallel_work = sat_mul(sat_mul(node.ids->size(), task_count), row_work_factor());
        if (worker_runtime_ && worker_runtime_->parallel() && node.depth > 1 && task_count >= 2
            && parallel_work >= kParallelCandidateWork) {
            parallel_batch = true;
            ++parallel_candidate_batches_started_;
            std::vector<std::pair<std::shared_ptr<const FeatureContext>, int>> tasks;
            tasks.reserve(task_count);
            for (const auto& context : contexts)
                for (int cut = 0; cut < static_cast<int>(context->thresholds.size()); ++cut)
                    tasks.emplace_back(context, cut);
            std::vector<CartTransaction> transactions(task_count);
            std::vector<std::optional<AoShapeState>> results(task_count);
            worker_runtime_->parallel_for(task_count, [this, id, &node, &tasks, ro_parent,
                                                        &transactions, &results](std::size_t index) {
                auto& transaction = transactions[index];
                transaction.detached = true;
                const auto& [context, cut] = tasks[index];
                const int n_bins = static_cast<int>(context->thresholds.size()) + 1;
                std::vector<std::uint8_t> split(static_cast<std::size_t>(n_bins), 0);
                std::fill(split.begin(), split.begin() + cut + 1, 1);
                Shape candidate = make_shape(context, std::move(split), {cut});
                if (!candidate.left.size || !candidate.right.size) return;
                auto state = make_ao_shape(
                    std::move(candidate), node.depth,
                    {AoKind::data, id.slot}, transaction, ro_parent, node.key);
                if (!state) {
                    transaction.aborted = true;
                    return;
                }
                results[index] = std::move(*state);
            });
            for (std::size_t index = 0; index < task_count; ++index) {
                if (transactions[index].aborted) return false;
                merge_cart_transaction(cart_transaction, transactions[index]);
                if (results[index]) candidates.push_back(std::move(*results[index]));
            }
        } else {
            for (const auto& context : contexts) {
                const int n_bins = static_cast<int>(context->thresholds.size()) + 1;
                for (int cut = 0; cut < n_bins - 1; ++cut) {
                    if (poll_search_work(work++)) return false;
                    std::vector<std::uint8_t> split(static_cast<std::size_t>(n_bins), 0);
                    std::fill(split.begin(), split.begin() + cut + 1, 1);
                    Shape candidate = make_shape(context, std::move(split), {cut});
                    if (!candidate.left.size || !candidate.right.size) continue;
                    auto state = make_ao_shape(
                        std::move(candidate), node.depth,
                        {AoKind::data, id.slot}, cart_transaction, ro_parent, node.key);
                    if (!state || cart_transaction.aborted) return false;
                    candidates.push_back(std::move(*state));
                }
            }
        }
        if (search_interrupted()) return false;

        auto allocated = allocate_shapes_or_rollback(candidates, work);
        if (!allocated) return false;

        std::vector<ShapeEdge> actions;
        actions.reserve(allocated->size());
        for (const ShapeId child : *allocated) actions.push_back({child, true});
        node.actions = std::move(actions);
        node.contexts.clear();
        node.orders.reset();
        node.contexts_ready = true;
        node.expanded = true;
        commit_cart_transaction(cart_transaction);
        cache_solved_shapes(*allocated);
        if (parallel_batch) ++parallel_candidate_batches_published_;
        backup_ao_data(id);
        return true;
    }

    bool expand_ao_shape(ShapeId id) {
        if (search_stopped()) return false;
        const Shape owner_shape = shape_state(id).shape;
        const KeyPtr owner_key = shape_state(id).parent_key;
        const int depth = shape_state(id).depth;
        CartTransaction cart_transaction;
        auto commit = make_ao_commit(shape_state(id), id, cart_transaction);
        if (!commit || cart_transaction.aborted) return false;
        std::vector<AoShapeState> refinements;
        bool parallel_batch = false;
        std::size_t work = 0;
        if (static_cast<int>(owner_shape.change_points.size()) < max_order_) {
            const FeatureOrders* ro_parent = owner_shape.context->orders.get();
            const int n_bins = static_cast<int>(owner_shape.split.size());
            const int first_point = owner_shape.change_points.back() + 1;
            const std::size_t task_count = static_cast<std::size_t>(n_bins - first_point);
            const std::size_t parallel_work = sat_mul(
                sat_mul(owner_shape.context->parent_ids->size(), task_count), row_work_factor());
            if (worker_runtime_ && worker_runtime_->parallel() && depth > 1 && task_count >= 2
                && parallel_work >= kParallelCandidateWork) {
                parallel_batch = true;
                ++parallel_candidate_batches_started_;
                std::vector<CartTransaction> transactions(task_count);
                std::vector<std::optional<AoShapeState>> results(task_count);
                worker_runtime_->parallel_for(
                    task_count, [this, id, depth, first_point, &owner_shape, &owner_key, ro_parent,
                                 &transactions, &results](std::size_t index) {
                    auto& transaction = transactions[index];
                    transaction.detached = true;
                    const int new_point = first_point + static_cast<int>(index);
                    std::vector<std::uint8_t> refined_split = owner_shape.split;
                    for (int bin = new_point;
                         bin < static_cast<int>(refined_split.size()); ++bin) {
                        if ((static_cast<std::size_t>(bin - new_point) & 63U) == 0
                            && (deadline_expired() || memory_limit_exceeded())) {
                            transaction.aborted = true;
                            return;
                        }
                        refined_split[static_cast<std::size_t>(bin)] ^= 1;
                    }
                    Shape refined = make_shape(owner_shape.context, std::move(refined_split),
                                               owner_shape.change_points);
                    refined.change_points.push_back(new_point);
                    if (!refined.left.size || !refined.right.size) return;
                    auto state = make_ao_shape(
                        std::move(refined), depth,
                        {AoKind::shape, id.slot}, transaction, ro_parent, owner_key);
                    if (!state) {
                        transaction.aborted = true;
                        return;
                    }
                    results[index] = std::move(*state);
                });
                for (std::size_t index = 0; index < task_count; ++index) {
                    if (transactions[index].aborted) return false;
                    merge_cart_transaction(cart_transaction, transactions[index]);
                    if (results[index]) refinements.push_back(std::move(*results[index]));
                }
            } else {
                for (int new_point = first_point; new_point < n_bins; ++new_point) {
                    if (poll_search_work(work++)) return false;
                    std::vector<std::uint8_t> refined_split = owner_shape.split;
                    for (int bin = new_point; bin < n_bins; ++bin) {
                        if (poll_search_work(work++)) return false;
                        refined_split[static_cast<std::size_t>(bin)] ^= 1;
                    }
                    Shape refined = make_shape(owner_shape.context, std::move(refined_split),
                                               owner_shape.change_points);
                    refined.change_points.push_back(new_point);
                    if (!refined.left.size || !refined.right.size) continue;
                    auto state = make_ao_shape(
                        std::move(refined), depth,
                        {AoKind::shape, id.slot}, cart_transaction, ro_parent, owner_key);
                    if (!state || cart_transaction.aborted) return false;
                    refinements.push_back(std::move(*state));
                }
            }
        }
        if (search_interrupted()) return false;

        const CommitId commit_id = allocate_commit(std::move(*commit));
        auto refinement_ids = allocate_shapes_or_rollback(refinements, work);
        if (!refinement_ids) {
            release_ao_subgraph({AoKind::commit, commit_id.slot});
            return false;
        }

        auto& node = shape_state(id);
        node.commit = commit_id;
        node.commit_active = true;
        node.refinements.reserve(refinement_ids->size());
        for (const ShapeId child : *refinement_ids) node.refinements.push_back({child, true});
        node.expanded = true;
        commit_cart_transaction(cart_transaction);
        cache_solved_shapes(*refinement_ids);
        if (parallel_batch) ++parallel_candidate_batches_published_;
        backup_ao_shape(id);
        return true;
    }

    bool expand_ao_commit(CommitId id) {
        if (search_stopped()) return false;
        auto& node = commit_state(id);
        bool materialize_aborted = false;
        auto [left_ids, right_ids] = materialize_commit(
            node.shape, true, &materialize_aborted);
        if (materialize_aborted) return false;
        if (search_stopped()) return false;
        auto left_view = std::make_shared<const std::vector<std::int32_t>>(std::move(left_ids));
        auto right_view = std::make_shared<const std::vector<std::int32_t>>(std::move(right_ids));
        std::shared_ptr<const FeatureOrders> left_orders, right_orders;
        if (node.shape.context->orders) {
            // A depth-0 or pure successor is never expanded, so its orders are never read;
            // do not spend retained-order budget on it.
            auto terminal = [&node](const SideSummary& side) {
                return node.child_depth == 0 || side.leaf_error == 0.0;
            };
            const bool keep_left = !terminal(node.shape.left);
            const bool keep_right = !terminal(node.shape.right);
            if (keep_left || keep_right) {
                // One side byte per parent row from the precomputed bins.
                const auto& context = *node.shape.context;
                thread_local std::vector<std::uint8_t> side;
                if (side.size() != n_samples_) side.assign(n_samples_, 0);
                const auto& parent_ids = *context.parent_ids;
                for (std::size_t index = 0; index < parent_ids.size(); ++index)
                    side[parent_ids[index]] = node.shape.split[context.bins[index]];
                const std::uint8_t* sd = side.data();
                auto partitioned = partition_orders(
                    *context.orders, left_view->size(), right_view->size(),
                    [sd](std::int32_t row) { return sd[row] != 0; },
                    true, &materialize_aborted, keep_left, keep_right);
                if (materialize_aborted) return false;
                if (keep_left) left_orders = retain_orders(std::move(partitioned.first));
                if (keep_right) right_orders = retain_orders(std::move(partitioned.second));
            }
        }
        CartTransaction cart_transaction;
        AoDataState left = make_ao_data(
            left_view, node.child_depth, {AoKind::commit, id.slot},
            std::move(left_orders), &cart_transaction, &node.shape.left);
        if (cart_transaction.aborted) return false;
        AoDataState right = make_ao_data(
            right_view, node.child_depth, {AoKind::commit, id.slot},
            std::move(right_orders), &cart_transaction, &node.shape.right);
        if (cart_transaction.aborted) return false;
        if (search_stopped()) return false;
        node.left = allocate_data(std::move(left));
        node.right = allocate_data(std::move(right));
        node.expanded = true;
        commit_cart_transaction(cart_transaction);
        if (use_cache_) {
            auto store_child = [this](DataId child_id) {
                auto& child = data(child_id);
                if (child.depth == 0 || child.leaf_error == 0.0) return;
                if (child.solved && !child.cached_solution) {
                    child.cached_solution = std::make_shared<const Tree>(
                        reconstruct_ao_data(child_id));
                    store_solved_data_state(child);
                } else if (!child.solved) {
                    store_state(child);
                }
            };
            store_child(node.left);
            store_child(node.right);
        }
        backup_ao_commit(id);
        return true;
    }

    bool expand_ao(AoRef tip) {
        if (tip.kind == AoKind::data) return expand_ao_data({tip.slot});
        if (tip.kind == AoKind::shape) return expand_ao_shape({tip.slot});
        if (tip.kind == AoKind::commit) return expand_ao_commit({tip.slot});
        return false;
    }

    DataId solve_ao(const std::vector<std::int32_t>& root_ids, int depth) {
        clear_ao();
        auto root_view = std::make_shared<const std::vector<std::int32_t>>(root_ids);
        const DataId root = allocate_data(make_ao_data(root_view, depth, {}, order_));
        if (use_cache_) {
            auto& root_node = data(root);
            if (root_node.depth > 0 && root_node.leaf_error > 0.0) {
                if (root_node.solved && !root_node.cached_solution) {
                    root_node.cached_solution = std::make_shared<const Tree>(
                        reconstruct_ao_data(root));
                    store_solved_data_state(root_node);
                } else if (!root_node.solved) {
                    store_state(root_node);
                }
            }
        }
        history_.push_back({0, data(root).dual, data(root).primal, 0.0});
        while (!data(root).solved && !search_stopped()) {
            const auto tip = select_ao_tip(root);
            if (!tip || !expand_ao(*tip)) break;
            ++iterations_run_;
            backpropagate_ao(*tip);
            const auto& updated_root = data(root);
            history_.push_back({
                iterations_run_, updated_root.dual, updated_root.primal,
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - search_started_).count(),
            });
        }
        return root;
    }

    static int tree_depth(const Tree& tree) {
        if (tree.children.empty()) return 0;
        return 1 + std::max(tree_depth(tree.children[0]), tree_depth(tree.children[1]));
    }

    static int leaf_count(const Tree& tree) {
        if (tree.children.empty()) return 1;
        return leaf_count(tree.children[0]) + leaf_count(tree.children[1]);
    }

    py::object node_pred_object(const Tree& tree, bool as_int) const {
        if (n_outputs_ == 1) {
            return as_int ? py::object(py::int_(static_cast<std::int32_t>(tree.prediction)))
                          : py::object(py::float_(tree.prediction));
        }
        py::list preds;
        for (std::size_t o = 0; o < n_outputs_; ++o) {
            const double pv = o < tree.predictions.size() ? tree.predictions[o] : tree.prediction;
            if (as_int) preds.append(static_cast<std::int32_t>(pv));
            else preds.append(pv);
        }
        return preds;
    }

    int append_tree(const Tree& tree, py::object parent_id, py::object side,
                    int depth, int& next_id, py::list& output) const {
        const int id = next_id++;
        py::dict node;
        node["id"] = id; node["parent_id"] = std::move(parent_id); node["side"] = std::move(side);
        node["depth"] = depth; node["n_samples"] = tree.sample_count;
        if (regression_) node["prediction"] = node_pred_object(tree, false);
        else node["pred_class"] = node_pred_object(tree, true);
        if (tree.children.empty()) {
            node["is_leaf"] = true; node["children"] = py::list(); output.append(node); return id;
        }
        node["is_leaf"] = false;
        node["feature"] = feature_names_[static_cast<std::size_t>(tree.feature)];
        node["feature_idx"] = tree.feature;
        py::list thresholds;
        for (const double threshold : tree.thresholds) thresholds.append(threshold);
        node["thresholds"] = thresholds;
        py::list split;
        for (const auto value : tree.split) split.append(value);
        node["split"] = split;
        node["children"] = py::list(); output.append(node);
        const int left_id = append_tree(tree.children[0], py::int_(id), py::str("left"), depth + 1, next_id, output);
        const int right_id = append_tree(tree.children[1], py::int_(id), py::str("right"), depth + 1, next_id, output);
        py::list children; children.append(left_id); children.append(right_id); node["children"] = children;
        return id;
    }

    std::size_t append_tree_export(const Tree& tree, int depth,
                                   std::size_t& next_id, py::list& output) const {
        const std::size_t id = next_id++;
        const auto& stats = export_stats_[id];
        const bool is_leaf = tree.children.empty();

        py::dict d;
        d["id"] = id;
        d["depth"] = depth;
        d["is_leaf"] = is_leaf;
        d["impurity"] = stats.impurity;
        d["n_samples"] = tree.sample_count;

        const std::size_t M = n_outputs_;
        if (!regression_) {
            py::list cc;
            for (std::size_t o = 0; o < M; ++o) {
                py::list row;
                const std::size_t off = output_offsets_[o];
                const std::size_t k = n_classes_per_output_[o];
                for (std::size_t c = 0; c < k; ++c) {
                    row.append(stats.class_counts[off + c]);
                }
                cc.append(row);
            }
            d["class_counts"] = cc;
        } else {
            if (is_leaf) {
                d["value"] = node_pred_object(tree, false);
            } else {
                d["value"] = py::none();
            }
        }

        if (is_leaf) {
            d["feature"] = py::none();
            d["features"] = py::list();
            d["thresholds"] = py::list();
            d["bin_to_partition"] = py::list();
            d["bin_counts"] = py::list();
            d["bin_sample_counts"] = py::list();
            d["children"] = py::list();
            output.append(d);
            return id;
        }

        d["feature"] = tree.feature;
        py::list feats;
        feats.append(tree.feature);
        d["features"] = feats;
        d["is_categorical"] = false;

        py::list thresholds;
        for (const double threshold : tree.thresholds) {
            thresholds.append(threshold);
        }
        d["thresholds"] = thresholds;

        const std::size_t n_bins = tree.thresholds.size() + 1;
        py::list b2p;
        for (std::size_t b = 0; b < n_bins; ++b) {
            const int part = (b < tree.split.size() && tree.split[b] != 0) ? 0 : 1;
            b2p.append(part);
        }
        d["bin_to_partition"] = b2p;

        py::list bc;
        for (std::size_t b = 0; b < n_bins; ++b) {
            py::list outputs;
            if (!regression_) {
                for (std::size_t o = 0; o < M; ++o) {
                    py::list row;
                    const std::size_t off = b * total_classes_ + output_offsets_[o];
                    const std::size_t k = n_classes_per_output_[o];
                    for (std::size_t c = 0; c < k; ++c) {
                        row.append(stats.bin_class_counts[off + c]);
                    }
                    outputs.append(row);
                }
            } else {
                const std::size_t base = b * M;
                for (std::size_t o = 0; o < M; ++o) {
                    py::list row;
                    row.append(stats.bin_sum_y[base + o]);
                    row.append(stats.bin_sum_y_sq[base + o]);
                    outputs.append(row);
                }
            }
            bc.append(outputs);
        }
        d["bin_counts"] = bc;

        py::list bw;
        py::list bsc;
        for (std::size_t b = 0; b < n_bins; ++b) {
            bw.append(static_cast<double>(stats.bin_sample_counts[b]));
            bsc.append(stats.bin_sample_counts[b]);
        }
        d["bin_weights"] = bw;
        d["bin_sample_counts"] = bsc;
        d["nan_prediction_partition"] = py::none();
        d["children"] = py::list();
        output.append(d);

        const std::size_t left_id = append_tree_export(tree.children[0], depth + 1, next_id, output);
        const std::size_t right_id = append_tree_export(tree.children[1], depth + 1, next_id, output);
        py::list children;
        children.append(left_id);
        children.append(right_id);
        d["children"] = children;
        return id;
    }

    void require_fitted() const {
        if (!fitted_) throw std::invalid_argument("Model not fitted. Call fit() first.");
    }

    bool fitted_ = false;
    bool regression_ = false;
    Criterion criterion_ = Criterion::Misclassification;
    bool y_is_probs_ = false;
    std::size_t n_samples_ = 0, n_features_ = 0, n_classes_ = 0;
    std::size_t n_outputs_ = 1, total_classes_ = 0;
    double inv_n_outputs_ = 1.0;
    std::vector<std::size_t> n_classes_per_output_;
    std::vector<std::size_t> output_offsets_;
    std::size_t predict_threads_ = 1;
    std::vector<std::int32_t> y_;
    std::vector<double> targets_;
    std::vector<double> y_probs_;
    std::vector<double> sample_irr_entropy_;
    std::vector<double> xlogx_lut_;
    std::vector<double> xlogx_diff_lut_;
    double root_irr_entropy_ = 0.0;
    std::shared_ptr<const FeatureOrders> order_;
    double lambda_ = 0.0, alpha_ = 0.0, primal_ = 0.0, dual_ = 0.0;
    double time_limit_seconds_ = 0.0;
    double search_time_ = 0.0, fit_time_ = 0.0, preprocessing_time_ = 0.0;
    double postprocessing_time_ = 0.0, cart_heuristic_time_ = 0.0;
    int max_depth_ = 0, max_order_ = 1;
    int max_iter_ = -1;
    std::size_t iterations_run_ = 0;
    std::atomic<std::size_t> retained_order_entries_{0}, retained_order_sets_{0};
    std::vector<int> candidate_counts_;
    bool solved_ = false, root_cart_completed_ = false;
    std::size_t cart_reconstructions_ = 0, complete_cart_rollouts_ = 0, hybrid_cart_rollouts_ = 0;
    std::size_t cache_hits_ = 0, cache_stores_ = 0;
    std::size_t data_solution_cache_hits_ = 0, shape_solution_cache_hits_ = 0;
    std::size_t parallel_candidate_batches_started_ = 0;
    std::size_t parallel_candidate_batches_published_ = 0;
    bool use_cache_ = true, terminated_by_memory_ = false, univariate_discretizer_ = false;
    std::atomic<bool> cancellation_requested_{false}, memory_stop_requested_{false};
    std::int64_t memory_byte_limit_ = -1;
    WorkerRuntime* worker_runtime_ = nullptr;
    std::vector<double> xt_;  // column-major training features (cleared post-fit)
    std::vector<std::string> feature_names_;
    SubproblemCache cache_;
    ShapeStateCache shape_cache_;
    std::vector<std::optional<AoDataState>> ao_data_;
    std::vector<std::optional<AoShapeState>> ao_shapes_;
    std::vector<std::optional<AoCommitState>> ao_commits_;
    std::vector<std::uint32_t> free_data_slots_, free_shape_slots_, free_commit_slots_;
    std::vector<HistoryPoint> history_;
    std::chrono::steady_clock::time_point search_started_;
    std::chrono::steady_clock::time_point search_deadline_;
    Tree tree_;
    FlatTree flat_tree_;
    std::vector<NodeExportStats> export_stats_;
};

}  // namespace

PYBIND11_MODULE(_literati, module) {
    py::class_<LeafEngine>(module, "LeafEngine")
        .def(py::init<>())
        .def("fit", &LeafEngine::fit,
             py::arg("X"), py::arg("y"), py::arg("regression"),
             py::arg("max_depth"), py::arg("lambda"), py::arg("alpha"),
             py::arg("max_order"), py::arg("candidate_counts"),
             py::arg("time_limit_seconds"), py::arg("use_cache"),
             py::arg("max_iter"), py::arg("terminated_by_memory"),
             py::arg("memory_byte_limit"), py::arg("feature_names"),
             py::arg("n_jobs"), py::arg("univariate_discretizer") = false,
             py::arg("criterion") = "",
             py::arg("n_classes_per_output") = std::vector<int>{},
             py::arg("y_is_probs") = false)
        .def("predict", &LeafEngine::predict, py::arg("X"), py::arg("check_finite") = true)
        .def("predict_class_indices", &LeafEngine::predict_class_indices,
             py::arg("X"), py::arg("check_finite") = true)
        .def("predict_proba", &LeafEngine::predict_proba,
             py::arg("X"), py::arg("check_finite") = true)
        .def("export_tree", &LeafEngine::export_tree)
        .def("tree_export", &LeafEngine::tree_export)
        .def_property_readonly("primal", &LeafEngine::primal)
        .def_property_readonly("dual", &LeafEngine::dual).def_property_readonly("depth", &LeafEngine::depth)
        .def_property_readonly("n_leaves", &LeafEngine::n_leaves).def_property_readonly("solved", &LeafEngine::solved)
        .def_property_readonly("cache_hits", &LeafEngine::cache_hits)
        .def_property_readonly("cache_stores", &LeafEngine::cache_stores)
        .def_property_readonly("data_solution_cache_hits", &LeafEngine::data_solution_cache_hits)
        .def_property_readonly("shape_solution_cache_hits", &LeafEngine::shape_solution_cache_hits)
        .def_property_readonly("root_cart_completed", &LeafEngine::root_cart_completed)
        .def_property_readonly("cart_reconstructions", &LeafEngine::cart_reconstructions)
        .def_property_readonly("complete_cart_rollouts", &LeafEngine::complete_cart_rollouts)
        .def_property_readonly("hybrid_cart_rollouts", &LeafEngine::hybrid_cart_rollouts)
        .def_property_readonly("parallel_candidate_batches_started",
                               &LeafEngine::parallel_candidate_batches_started)
        .def_property_readonly("parallel_candidate_batches_published",
                               &LeafEngine::parallel_candidate_batches_published)
        .def_property_readonly("search_time", &LeafEngine::search_time)
        .def_property_readonly("fit_time", &LeafEngine::fit_time)
        .def_property_readonly("preprocessing_time", &LeafEngine::preprocessing_time)
        .def_property_readonly("postprocessing_time", &LeafEngine::postprocessing_time)
        .def_property_readonly("cart_heuristic_time", &LeafEngine::cart_heuristic_time)
        .def_property_readonly("iterations_run", &LeafEngine::iterations_run)
        .def_property_readonly("history_array", &LeafEngine::history_array)
        .def_property_readonly("terminated_by_memory", &LeafEngine::terminated_by_memory);
}
