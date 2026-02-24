#include "hnsw_index.h"

#include "../utils/bruteforce.h"
#include "../utils/io_utils.h"
#include "../utils/metrics.h"
#include "../utils/timing_utils.h"

#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  int n_samples = 50000;
  int dimension = 256;
  int k = 10;
  int ef_search = 64;
  int ef_construction = 200;
  int m = 16;
  int n_queries = 100;
  int max_queries = -1;
  int max_vectors = -1;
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
    } else if (arg == "--m" && i + 1 < argc) {
      m = std::stoi(argv[++i]);
    } else if (arg == "--ef-search" && i + 1 < argc) {
      ef_search = std::stoi(argv[++i]);
    } else if (arg == "--ef-construction" && i + 1 < argc) {
      ef_construction = std::stoi(argv[++i]);
    } else if (arg == "--n-queries" && i + 1 < argc) {
      n_queries = std::stoi(argv[++i]);
    } else if (arg == "--max-queries" && i + 1 < argc) {
      max_queries = std::stoi(argv[++i]);
    } else if (arg == "--max-vectors" && i + 1 < argc) {
      max_vectors = std::stoi(argv[++i]);
    } else if (arg == "--metric" && i + 1 < argc) {
      metric = argv[++i];
    }
  }

  if (metric != "l2" && metric != "ip") {
    throw std::runtime_error("--metric must be 'l2' or 'ip'");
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
    timer.Reset();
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
      throw std::runtime_error("query dimension does not match corpus dimension");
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
  if (max_vectors > 0 && max_vectors < n_samples) {
    n_samples = max_vectors;
    data.resize(static_cast<size_t>(n_samples) * dimension);
  }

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
      truth_ids[static_cast<size_t>(i)] = BruteForceTopK(data, n_samples, dimension, q, k, metric);
    }
    PrintTiming("Brute-force baseline", timer.ElapsedMs());
  }

  HNSWIndex index(dimension, m, ef_construction, metric, 42);

  timer.Reset();
  index.Add(data, n_samples);
  PrintTiming("HNSW build", timer.ElapsedMs());

  std::vector<float> last_dists;
  std::vector<int> last_ids;
  double recall_sum = 0.0;
  int recall_count = 0;

  timer.Reset();
  for (int i = 0; i < n_queries; ++i) {
    std::vector<float> q(queries.begin() + static_cast<ptrdiff_t>(i) * dimension,
                         queries.begin() + static_cast<ptrdiff_t>(i + 1) * dimension);
    auto result = index.Search(q, k, ef_search);
    last_dists = std::move(result.first);
    last_ids = std::move(result.second);

    if (use_qrels) {
      const auto &rel = qrels[static_cast<size_t>(i)];
      if (!rel.empty()) {
        recall_sum += RecallAtK(last_ids, rel, k);
        ++recall_count;
      }
    } else if (i < recall_queries) {
      recall_sum += RecallAtK(last_ids, truth_ids[static_cast<size_t>(i)], k);
      ++recall_count;
    }
  }

  double search_ms = timer.ElapsedMs();
  double avg_ms = search_ms / std::max(1, n_queries);
  double qps = (avg_ms > 0.0) ? (1000.0 / avg_ms) : 0.0;

  std::cout << "Queries: " << n_queries << "  ef_search=" << ef_search << "\n";
  std::cout << "Latency: " << std::fixed << std::setprecision(3) << avg_ms << " ms/query\n";
  std::cout << "QPS: " << std::fixed << std::setprecision(1) << qps << "\n";
  if (recall_count > 0) {
    std::cout << "Recall@" << k << ": " << std::fixed << std::setprecision(4)
              << (recall_sum / static_cast<double>(recall_count)) << "\n";
  }

  std::cout << "Top " << k << " results (last query):\n";
  for (size_t i = 0; i < last_ids.size(); ++i) {
    std::cout << "  id=" << last_ids[i] << " dist=" << last_dists[i] << "\n";
  }

  return 0;
}
