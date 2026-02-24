#include "ivf_index.h"
#include "ivf_utils.h"
#include "../utils/bruteforce.h"
#include "../utils/io_utils.h"
#include "../utils/metrics.h"
#include "../utils/timing_utils.h"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  int n_samples = 100000;
  int dimension = 748;
  int k = 5;
  int n_probe = 4;
  int n_queries = 50;
  int max_queries = -1;
  std::string corpus_path;
  std::string queries_path;
  std::string qrels_path;
  std::string metric = "ip";

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--corpus" && i + 1 < argc) {
      corpus_path = argv[++i];
    } else if (arg == "--queries" && i + 1 < argc) {
      queries_path = argv[++i];
    } else if (arg == "--qrels" && i + 1 < argc) {
      qrels_path = argv[++i];
    } else if (arg == "--k" && i + 1 < argc) {
      k = std::stoi(argv[++i]);
    } else if (arg == "--n-probe" && i + 1 < argc) {
      n_probe = std::stoi(argv[++i]);
    } else if (arg == "--n-queries" && i + 1 < argc) {
      n_queries = std::stoi(argv[++i]);
    } else if (arg == "--max-queries" && i + 1 < argc) {
      max_queries = std::stoi(argv[++i]);
    } else if (arg == "--metric" && i + 1 < argc) {
      metric = argv[++i];
    }
  }

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);

  Timer timer;

  std::vector<float> data;
  std::vector<float> queries;

  if (!corpus_path.empty()) {
    timer.Reset();
    data = LoadF32Matrix(corpus_path, &n_samples, &dimension);
    PrintTiming("Corpus load", timer.ElapsedMs());
  } else {
    data.resize(static_cast<size_t>(n_samples) * dimension);
    for (float &v : data) {
      v = dist(rng);
    }
    PrintTiming("Data generation", timer.ElapsedMs());
  }

  if (!queries_path.empty()) {
    int q_rows = 0;
    int q_dim = 0;
    timer.Reset();
    queries = LoadF32Matrix(queries_path, &q_rows, &q_dim);
    PrintTiming("Query load", timer.ElapsedMs());
    if (q_dim != dimension) {
      throw std::runtime_error("Query dimension does not match corpus dimension");
    }
    n_queries = q_rows;
  } else {
    timer.Reset();
    queries.resize(static_cast<size_t>(n_queries) * dimension);
    for (float &v : queries) {
      v = dist(rng);
    }
    PrintTiming("Query generation", timer.ElapsedMs());
  }

  if (max_queries > 0 && max_queries < n_queries) {
    n_queries = max_queries;
    queries.resize(static_cast<size_t>(n_queries) * dimension);
  }

  const int n_clusters = CalculateOptimalClusters(n_samples, 1000);
  if (n_probe > n_clusters) {
    n_probe = n_clusters;
  }
  std::cout << "Number of clusters: " << n_clusters << std::endl;

  const int recall_queries = std::min(n_queries, 10);
  bool use_qrels = !qrels_path.empty();
  std::vector<std::vector<int>> truth_ids;
  std::vector<std::vector<int>> qrels;
  if (use_qrels) {
    timer.Reset();
    qrels = LoadQrelsInt(qrels_path, n_queries);
    PrintTiming("Qrels load", timer.ElapsedMs());
  } else {
    truth_ids.resize(static_cast<size_t>(recall_queries));
    timer.Reset();
    for (int i = 0; i < recall_queries; ++i) {
      const float *q = queries.data() + static_cast<size_t>(i) * dimension;
      truth_ids[static_cast<size_t>(i)] =
          BruteForceTopK(data, n_samples, dimension, q, k, metric);
    }
    double brute_ms = timer.ElapsedMs();
    PrintTiming("Brute-force total", brute_ms);
    PrintTiming("Brute-force avg", brute_ms / recall_queries);
  }

  struct BenchConfig {
    ClusteringMode mode;
    const char *name;
    int branching_factor;
    float max_imbalance;
  };

  const std::vector<BenchConfig> configs = {
      {ClusteringMode::KMeans, "KMeans", 32, 0.1f},
      {ClusteringMode::HierarchicalKMeans, "Hierarchical", 32, 0.1f},
      {ClusteringMode::Balanced, "Balanced", 32, 0.1f},
  };

  std::vector<int> n_probe_sweep = {1, 8, 32, 128};
  n_probe_sweep.erase(
      std::remove_if(n_probe_sweep.begin(),
                     n_probe_sweep.end(),
                     [n_clusters](int v) { return v > n_clusters; }),
      n_probe_sweep.end());
  if (std::find(n_probe_sweep.begin(), n_probe_sweep.end(), n_probe) ==
      n_probe_sweep.end()) {
    n_probe_sweep.push_back(n_probe);
  }

  for (const auto &config : configs) {
    std::cout << "\n=== " << config.name << " ===" << std::endl;

    IVFIndex mode_index(dimension, n_clusters, metric);
    ClusteringOptions opts;
    opts.mode = config.mode;
    opts.branching_factor = config.branching_factor;
    opts.max_imbalance = config.max_imbalance;

    timer.Reset();
    mode_index.Train(data, n_samples, opts);
    PrintTiming(std::string(config.name) + " Train", timer.ElapsedMs());

    timer.Reset();
    mode_index.Add(data, n_samples);
    PrintTiming(std::string(config.name) + " Add", timer.ElapsedMs());

    for (int probe : n_probe_sweep) {
      timer.Reset();
      std::vector<float> last_distances;
      std::vector<int> last_ids;
      double recall_sum = 0.0;
      int recall_count = 0;
      for (int i = 0; i < n_queries; ++i) {
        const float *q = queries.data() + static_cast<size_t>(i) * dimension;
        std::vector<float> query(q, q + dimension);
        auto result = mode_index.Search(query, k, probe);
        last_distances = std::move(result.first);
        last_ids = std::move(result.second);
        if (use_qrels) {
          const auto &rel = qrels[static_cast<size_t>(i)];
          if (!rel.empty()) {
            recall_sum += RecallAtK(last_ids, rel, k);
            recall_count++;
          }
        } else if (i < recall_queries) {
          recall_sum += RecallAtK(last_ids, truth_ids[static_cast<size_t>(i)], k);
          recall_count++;
        }
      }
      double total_search_ms = timer.ElapsedMs();
      double avg_ms = total_search_ms / n_queries;
      double qps = (avg_ms > 0.0) ? (1000.0 / avg_ms) : 0.0;

      std::cout << "n_probe=" << std::setw(3) << probe
                << " QPS=" << std::fixed << std::setprecision(1) << qps
                << " latency=" << std::fixed << std::setprecision(3) << avg_ms
                << " ms";
      if (recall_count > 0) {
        double recall = recall_sum / static_cast<double>(recall_count);
        std::cout << " Recall@" << k << "=" << std::fixed
                  << std::setprecision(4) << recall;
      }
      std::cout << std::endl;

      if (probe == n_probe) {
        std::cout << "Top " << k << " results (last query):" << std::endl;
        for (size_t i = 0; i < last_distances.size(); ++i) {
          std::cout << "  id=" << last_ids[i] << " dist=" << last_distances[i]
                    << std::endl;
        }
      }
    }
  }

  return 0;
}
