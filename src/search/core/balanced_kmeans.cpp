#include "balanced_kmeans.h"

#include "search_utils.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline void atomic_fadd(float* addr, float x) {
    float expected;
    __atomic_load(addr, &expected, __ATOMIC_RELAXED);
    float desired = expected + x;
    while (!__atomic_compare_exchange(addr, &expected, &desired, false,
                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        desired = expected + x;
    }
}

int FindNearest(const float* q, const float* centroids, int k, int d) {
    float best = FLT_MAX;
    int best_c = 0;
    for (int c = 0; c < k; ++c) {
        const float dd = ComputeL2Sqr(q, centroids + static_cast<std::size_t>(c) * d, d);
        if (dd < best) { best = dd; best_c = c; }
    }
    return best_c;
}

void AssignNearest(const float* pts, int n, int d,
                   const float* centroids, int k,
                   std::vector<int>& out) {
    out.assign(static_cast<std::size_t>(n), 0);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        out[static_cast<std::size_t>(i)] =
            FindNearest(pts + static_cast<std::size_t>(i) * d, centroids, k, d);
    }
}

void AggregateSums(const float* pts, int n, int d,
                   const std::vector<int>& assign, int k,
                   std::vector<float>& sums,
                   std::vector<std::size_t>& counts) {
    sums.assign(static_cast<std::size_t>(k) * d, 0.0f);
    counts.assign(static_cast<std::size_t>(k), 0);

    int nth = 1;
#ifdef _OPENMP
    nth = omp_get_max_threads();
#endif
    std::vector<std::vector<float>> lsums(
        static_cast<std::size_t>(nth),
        std::vector<float>(static_cast<std::size_t>(k) * d, 0.0f));
    std::vector<std::vector<std::size_t>> lcounts(
        static_cast<std::size_t>(nth),
        std::vector<std::size_t>(static_cast<std::size_t>(k), 0));

#pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto& ls = lsums[static_cast<std::size_t>(tid)];
        auto& lc = lcounts[static_cast<std::size_t>(tid)];

#pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) {
            const int c = assign[static_cast<std::size_t>(i)];
            lc[static_cast<std::size_t>(c)]++;
            const float* p = pts + static_cast<std::size_t>(i) * d;
            float* acc = ls.data() + static_cast<std::size_t>(c) * d;
            for (int j = 0; j < d; ++j) acc[j] += p[j];
        }
    }

    for (int t = 0; t < nth; ++t) {
        for (int c = 0; c < k; ++c) {
            counts[static_cast<std::size_t>(c)] +=
                lcounts[static_cast<std::size_t>(t)][static_cast<std::size_t>(c)];
        }
        const auto& ls = lsums[static_cast<std::size_t>(t)];
        for (std::size_t x = 0; x < sums.size(); ++x) sums[x] += ls[x];
    }
}

void NormalizeFromSums(std::vector<float>& centroids,
                       const std::vector<float>& sums,
                       const std::vector<std::size_t>& counts,
                       int k, int d) {
#pragma omp parallel for schedule(static)
    for (int c = 0; c < k; ++c) {
        if (counts[static_cast<std::size_t>(c)] == 0) continue;
        float* C = centroids.data() + static_cast<std::size_t>(c) * d;
        const float* S = sums.data() + static_cast<std::size_t>(c) * d;
        const float inv = 1.0f / static_cast<float>(counts[static_cast<std::size_t>(c)]);
        for (int j = 0; j < d; ++j) C[j] = S[j] * inv;
    }
}

void KMeansPlusPlusInit(const float* pts, int n, int d, int k,
                        std::vector<float>& centroids, std::mt19937& rng) {
    centroids.assign(static_cast<std::size_t>(k) * d, 0.0f);
    std::uniform_int_distribution<int> uni(0, n - 1);

    int first = uni(rng);
    std::copy(pts + static_cast<std::size_t>(first) * d,
              pts + static_cast<std::size_t>(first + 1) * d,
              centroids.begin());

    std::vector<double> dist2(static_cast<std::size_t>(n));
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        dist2[static_cast<std::size_t>(i)] =
            static_cast<double>(ComputeL2Sqr(
                pts + static_cast<std::size_t>(i) * d,
                centroids.data(), d)) + 1e-12;
    }

    for (int c = 1; c < k; ++c) {
        double sum = 0.0;
#pragma omp parallel for reduction(+:sum) schedule(static)
        for (int i = 0; i < n; ++i) sum += dist2[static_cast<std::size_t>(i)];

        int picked = 0;
        if (sum > 0.0) {
            std::uniform_real_distribution<double> rd(0.0, sum);
            double r = rd(rng);
            double acc = 0.0;
            for (int i = 0; i < n; ++i) {
                acc += dist2[static_cast<std::size_t>(i)];
                if (acc >= r) { picked = i; break; }
            }
        } else {
            picked = uni(rng);
        }

        float* C = centroids.data() + static_cast<std::size_t>(c) * d;
        std::copy(pts + static_cast<std::size_t>(picked) * d,
                  pts + static_cast<std::size_t>(picked + 1) * d, C);

#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            double dd = static_cast<double>(
                ComputeL2Sqr(pts + static_cast<std::size_t>(i) * d, C, d));
            if (dd < dist2[static_cast<std::size_t>(i)]) {
                dist2[static_cast<std::size_t>(i)] = dd;
            }
        }
    }
}

void VanillaKMeansWarmup(const float* pts, int n, int d, int k,
                         std::vector<float>& centroids,
                         int rounds, std::mt19937& rng) {
    if (rounds <= 0) return;
    std::vector<int> assign;
    std::vector<float> sums;
    std::vector<std::size_t> counts;
    std::uniform_int_distribution<int> uni(0, n - 1);

    for (int r = 0; r < rounds; ++r) {
        AssignNearest(pts, n, d, centroids.data(), k, assign);
        AggregateSums(pts, n, d, assign, k, sums, counts);
        for (int c = 0; c < k; ++c) {
            if (counts[static_cast<std::size_t>(c)] == 0) {
                int pick = uni(rng);
                const float* p = pts + static_cast<std::size_t>(pick) * d;
                float* S = sums.data() + static_cast<std::size_t>(c) * d;
                std::copy(p, p + d, S);
                counts[static_cast<std::size_t>(c)] = 1;
            }
        }
        NormalizeFromSums(centroids, sums, counts, k, d);
    }
}

double ObjectiveL2(const float* pts, int n, int d,
                   const std::vector<float>& centroids,
                   const std::vector<int>& assign) {
    double acc = 0.0;
#pragma omp parallel for reduction(+:acc) schedule(static)
    for (int i = 0; i < n; ++i) {
        const int c = assign[static_cast<std::size_t>(i)];
        acc += std::sqrt(static_cast<double>(ComputeL2Sqr(
            pts + static_cast<std::size_t>(i) * d,
            centroids.data() + static_cast<std::size_t>(c) * d, d)));
    }
    return acc;
}

inline double PenaltyRoundMultiplier(int round) {
    if (round > 100) return 1.01;
    return 1.5009 - 0.0009 * static_cast<double>(round);
}

void BKMPlus(const float* pts, int n, int d, int k,
             std::vector<float>& centroids,
             std::size_t max_cluster_size,
             int max_rounds, int num_subrounds,
             std::mt19937& rng,
             std::vector<int>& closest_out,
             bool verbose) {
    std::vector<int> closest;
    AssignNearest(pts, n, d, centroids.data(), k, closest);

    std::vector<float> c_sums;
    std::vector<std::size_t> c_sizes;
    AggregateSums(pts, n, d, closest, k, c_sums, c_sizes);

    auto is_balanced = [&] {
        for (std::size_t s : c_sizes) if (s > max_cluster_size) return false;
        return true;
    };

    std::vector<int> best_partition = closest;
    double best_objective = std::numeric_limits<double>::max();

    if (is_balanced()) {
        // Recompute centroids from this partition for consistency.
        NormalizeFromSums(centroids, c_sums, c_sizes, k, d);
        closest_out = std::move(closest);
        return;
    }

    std::vector<double> penalties_needed(static_cast<std::size_t>(n));

    auto atomic_move = [&](int point_id, int old_c, int new_c) {
        if (new_c == old_c) return;
        closest[static_cast<std::size_t>(point_id)] = new_c;
        __atomic_fetch_sub(&c_sizes[static_cast<std::size_t>(old_c)], 1,
                           __ATOMIC_RELAXED);
        __atomic_fetch_add(&c_sizes[static_cast<std::size_t>(new_c)], 1,
                           __ATOMIC_RELAXED);
        float* sum_new = c_sums.data() + static_cast<std::size_t>(new_c) * d;
        float* sum_old = c_sums.data() + static_cast<std::size_t>(old_c) * d;
        const float* p = pts + static_cast<std::size_t>(point_id) * d;
        for (int j = 0; j < d; ++j) {
            atomic_fadd(sum_new + j, p[j]);
            atomic_fadd(sum_old + j, -p[j]);
        }
    };

    auto update_centroids = [&] {
#pragma omp parallel for schedule(static)
        for (int c = 0; c < k; ++c) {
            if (c_sizes[static_cast<std::size_t>(c)] == 0) continue;
            float* C = centroids.data() + static_cast<std::size_t>(c) * d;
            const float* S = c_sums.data() + static_cast<std::size_t>(c) * d;
            const float inv = 1.0f /
                              static_cast<float>(c_sizes[static_cast<std::size_t>(c)]);
            for (int j = 0; j < d; ++j) C[j] = S[j] * inv;
        }
    };

    std::vector<int> perm(static_cast<std::size_t>(n));
    std::iota(perm.begin(), perm.end(), 0);

    double round_penalty = 0.0;

    for (int round = 1; round <= max_rounds; ++round) {
        std::shuffle(perm.begin(), perm.end(), rng);
        const int chunk_size = (n + num_subrounds - 1) / num_subrounds;

        for (int sub = 0; sub < num_subrounds; ++sub) {
            const int start = sub * chunk_size;
            const int end = std::min(n, start + chunk_size);
            if (start >= end) break;

#pragma omp parallel for schedule(static)
            for (int i = start; i < end; ++i) {
                const int point_id = perm[static_cast<std::size_t>(i)];
                const float* p = pts + static_cast<std::size_t>(point_id) * d;
                const int old_c = closest[static_cast<std::size_t>(point_id)];
                const double old_dist = std::sqrt(static_cast<double>(
                    ComputeL2Sqr(centroids.data() + static_cast<std::size_t>(old_c) * d,
                                 p, d)));
                const std::size_t old_size = c_sizes[static_cast<std::size_t>(old_c)];

                int best = old_c;
                double best_score = std::numeric_limits<double>::max();
                double min_pen_needed = std::numeric_limits<double>::max();

                for (int j = 0; j < k; ++j) {
                    const std::size_t cs = c_sizes[static_cast<std::size_t>(j)];
                    const double dist = std::sqrt(static_cast<double>(
                        ComputeL2Sqr(centroids.data() + static_cast<std::size_t>(j) * d,
                                     p, d)));
                    const double score = dist + round_penalty * static_cast<double>(cs);
                    long long denom = static_cast<long long>(old_size)
                                    - static_cast<long long>(cs);
                    if (denom == 0) denom = 1;
                    const double pen_needed = (dist - old_dist) / static_cast<double>(denom);

                    if (old_size > cs) {
                        if (round_penalty < pen_needed) {
                            if (pen_needed < min_pen_needed) min_pen_needed = pen_needed;
                        } else if (score < best_score) {
                            best = j; best_score = score;
                        }
                    } else {
                        if (round_penalty < pen_needed && score < best_score) {
                            best = j; best_score = score;
                        }
                    }
                }

                penalties_needed[static_cast<std::size_t>(point_id)] = min_pen_needed;
                atomic_move(point_id, old_c, best);
            }

            update_centroids();
        }

        double next_pen = std::numeric_limits<double>::max();
        for (double v : penalties_needed) if (v < next_pen) next_pen = v;
        const double objective = ObjectiveL2(pts, n, d, centroids, closest);

        if (verbose) {
            std::size_t maxs = 0, mins = std::numeric_limits<std::size_t>::max();
            for (std::size_t s : c_sizes) {
                if (s > maxs) maxs = s;
                if (s < mins) mins = s;
            }
            std::cout << "BKM+ round=" << round << " penalty=" << round_penalty
                      << " obj=" << objective << " max_cs=" << maxs
                      << " min_cs=" << mins << " cap=" << max_cluster_size
                      << "\n";
        }

        if (is_balanced()) {
            if (objective < best_objective) {
                best_objective = objective;
                best_partition = closest;
            } else {
                break;
            }
        } else {
            round_penalty = PenaltyRoundMultiplier(round) * next_pen;
        }
    }

    // Recompute centroids from best_partition so they're in sync before
    // the caller does a final (possibly full-set) assignment.
    AggregateSums(pts, n, d, best_partition, k, c_sums, c_sizes);
    NormalizeFromSums(centroids, c_sums, c_sizes, k, d);

    closest_out = std::move(best_partition);
}

void GreedyRebalance(const std::vector<float>& points, int n, int d,
                     const std::vector<float>& centroids, int k,
                     std::vector<int>& assignments,
                     std::size_t max_cluster_size,
                     bool verbose) {
    std::vector<std::size_t> sizes(static_cast<std::size_t>(k), 0);
    for (int a : assignments) sizes[static_cast<std::size_t>(a)]++;

    int overloaded = 0;
    for (int c = 0; c < k; ++c) {
        if (sizes[static_cast<std::size_t>(c)] > max_cluster_size) overloaded++;
    }
    if (overloaded == 0) return;

    if (verbose) {
        std::cout << "BalancedKMeans: " << overloaded << "/" << k
                  << " clusters exceed cap " << max_cluster_size
                  << " -> greedy rebalance\n";
    }

    std::vector<std::vector<int>> members(static_cast<std::size_t>(k));
    for (int c = 0; c < k; ++c) {
        members[static_cast<std::size_t>(c)].reserve(sizes[static_cast<std::size_t>(c)]);
    }
    for (int i = 0; i < n; ++i) {
        members[static_cast<std::size_t>(assignments[static_cast<std::size_t>(i)])]
            .push_back(i);
    }

    for (int c = 0; c < k; ++c) {
        while (members[static_cast<std::size_t>(c)].size() > max_cluster_size) {
            const int v = members[static_cast<std::size_t>(c)].back();
            const float* pv = points.data() + static_cast<std::size_t>(v) * d;
            float best = FLT_MAX;
            int target = -1;
            for (int j = 0; j < k; ++j) {
                if (members[static_cast<std::size_t>(j)].size() >= max_cluster_size)
                    continue;
                const float dd = ComputeL2Sqr(
                    pv,
                    centroids.data() + static_cast<std::size_t>(j) * d, d);
                if (dd < best) { best = dd; target = j; }
            }
            if (target < 0) break;  // all clusters at cap (shouldn't happen)
            members[static_cast<std::size_t>(c)].pop_back();
            members[static_cast<std::size_t>(target)].push_back(v);
            assignments[static_cast<std::size_t>(v)] = target;
        }
    }
}

} // namespace

BalancedKMeansResult BalancedKMeans(const std::vector<float>& points,
                                    int n_samples,
                                    int dimension,
                                    int n_clusters,
                                    const BalancedKMeansOptions& opts) {
    if (n_samples <= 0) throw std::invalid_argument("n_samples must be positive");
    if (dimension <= 0) throw std::invalid_argument("dimension must be positive");
    if (n_clusters <= 0) throw std::invalid_argument("n_clusters must be positive");
    if (points.size() != static_cast<std::size_t>(n_samples) * dimension) {
        throw std::invalid_argument("points.size() != n_samples * dimension");
    }
    if (n_clusters > n_samples) {
        throw std::invalid_argument("n_clusters must be <= n_samples");
    }

    int max_train = opts.max_train_points;
    if (max_train <= 0) max_train = 256 * n_clusters;
    if (max_train < n_clusters) max_train = n_clusters;

    const int n_train = std::min(n_samples, max_train);
    std::mt19937 rng(static_cast<std::uint32_t>(opts.seed));

    std::vector<float> train_storage;
    const float* train_ptr = nullptr;
    if (n_train == n_samples) {
        train_ptr = points.data();
    } else {
        std::vector<int> idx(static_cast<std::size_t>(n_samples));
        std::iota(idx.begin(), idx.end(), 0);
        for (int i = 0; i < n_train; ++i) {
            std::uniform_int_distribution<int> dist(i, n_samples - 1);
            std::swap(idx[static_cast<std::size_t>(i)],
                      idx[static_cast<std::size_t>(dist(rng))]);
        }
        train_storage.resize(static_cast<std::size_t>(n_train) * dimension);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n_train; ++i) {
            const float* src = points.data()
                               + static_cast<std::size_t>(idx[static_cast<std::size_t>(i)])
                                     * dimension;
            float* dst = train_storage.data() + static_cast<std::size_t>(i) * dimension;
            std::copy(src, src + dimension, dst);
        }
        train_ptr = train_storage.data();
        if (opts.verbose) {
            std::cout << "BalancedKMeans: training on subsample "
                      << n_train << "/" << n_samples << "\n";
        }
    }

    std::vector<float> centroids;
    KMeansPlusPlusInit(train_ptr, n_train, dimension, n_clusters, centroids, rng);
    VanillaKMeansWarmup(train_ptr, n_train, dimension, n_clusters, centroids,
                        opts.init_rounds, rng);

    const std::size_t train_cap = static_cast<std::size_t>(std::ceil(
        static_cast<double>(n_train) * (1.0 + opts.eps) /
        static_cast<double>(n_clusters)));

    std::vector<int> train_assign;
    BKMPlus(train_ptr, n_train, dimension, n_clusters,
            centroids, train_cap,
            opts.max_rounds, opts.num_subrounds, rng,
            train_assign, opts.verbose);

    BalancedKMeansResult result;
    result.centroids = std::move(centroids);
    result.max_cluster_size = static_cast<std::size_t>(std::ceil(
        static_cast<double>(n_samples) * (1.0 + opts.eps) /
        static_cast<double>(n_clusters)));

    if (n_train == n_samples) {
        result.assignments = std::move(train_assign);
    } else {
        AssignNearest(points.data(), n_samples, dimension,
                      result.centroids.data(), n_clusters, result.assignments);
    }

    GreedyRebalance(points, n_samples, dimension,
                    result.centroids, n_clusters,
                    result.assignments, result.max_cluster_size,
                    opts.verbose);

    return result;
}

int SqrtPow2Clusters(int n_samples) {
    if (n_samples <= 1) return 1;
    const double s = std::sqrt(static_cast<double>(n_samples));
    int floor_s = static_cast<int>(std::floor(s));
    if (floor_s < 1) floor_s = 1;
    int p = 1;
    while ((p << 1) <= floor_s) p <<= 1;
    return p;
}
