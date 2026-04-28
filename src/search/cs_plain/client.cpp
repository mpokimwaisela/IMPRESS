#include "protocol.h"
#include "balanced_kmeans.h"
#include "centroid_index.h"
#include "inverted_list_builder.h"
#include "net_utils.h"
#include "ranking.h"

#include "bruteforce.h"
#include "io_utils.h"
#include "metrics.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::pair<std::vector<int>, std::vector<float>> RecvSearchResult(int fd) {
  uint32_t raw_type = 0;
  if (!ivf_cs::RecvU32(fd, &raw_type)) {
    throw std::runtime_error("Failed reading response type");
  }
  if (static_cast<ivf_cs::MsgType>(raw_type) != ivf_cs::MsgType::SearchResult) {
    throw std::runtime_error("Unexpected response type from server");
  }

  int32_t count = 0;
  if (!ivf_cs::RecvI32(fd, &count)) {
    throw std::runtime_error("Failed reading candidate count");
  }
  if (count < 0) {
    throw std::runtime_error("Invalid candidate count");
  }

  std::vector<int32_t> ids(static_cast<size_t>(count));
  std::vector<float> scores(static_cast<size_t>(count));
  if (count > 0) {
    if (!ivf_cs::RecvI32Buffer(fd, ids.data(), ids.size()) ||
        !ivf_cs::RecvF32Buffer(fd, scores.data(), scores.size())) {
      throw std::runtime_error("Failed reading candidate payload");
    }
  }

  std::vector<int> out_ids;
  out_ids.reserve(ids.size());
  for (int32_t id : ids) {
    out_ids.push_back(static_cast<int>(id));
  }

  return {std::move(out_ids), std::move(scores)};
}

void SendUploadInit(int fd, int dim, int n_clusters) {
  uint32_t type = static_cast<uint32_t>(ivf_cs::MsgType::UploadInit);
  if (!ivf_cs::SendU32(fd, type) || !ivf_cs::SendI32(fd, dim) ||
      !ivf_cs::SendI32(fd, n_clusters)) {
    throw std::runtime_error("Failed to send UploadInit");
  }
}

void SendUploadList(int fd, int cluster_id, const InvertedList &list) {
  uint32_t type = static_cast<uint32_t>(ivf_cs::MsgType::UploadList);
  int32_t cid = cluster_id;
  int32_t count = static_cast<int32_t>(list.ids.size());

  if (!ivf_cs::SendU32(fd, type) || !ivf_cs::SendI32(fd, cid) ||
      !ivf_cs::SendI32(fd, count)) {
    throw std::runtime_error("Failed to send UploadList header");
  }

  if (count > 0) {
    std::vector<int32_t> ids_i32;
    ids_i32.reserve(list.ids.size());
    for (int id : list.ids) {
      ids_i32.push_back(static_cast<int32_t>(id));
    }

    if (!ivf_cs::SendI32Buffer(fd, ids_i32.data(), ids_i32.size()) ||
        !ivf_cs::SendF32Buffer(fd, list.vectors.data(), list.vectors.size())) {
      throw std::runtime_error("Failed to send UploadList body");
    }
  }
}

void SendSearch(int fd,
                const std::vector<int> &cluster_ids,
                const std::vector<float> &query,
                ivf_cs::ScoreMetric metric,
                int dim) {
  uint32_t type = static_cast<uint32_t>(ivf_cs::MsgType::Search);
  int32_t n_probe = static_cast<int32_t>(cluster_ids.size());
  int32_t query_dim = dim;
  int32_t metric_raw = static_cast<int32_t>(metric);

  if (!ivf_cs::SendU32(fd, type) || !ivf_cs::SendI32(fd, n_probe) ||
      !ivf_cs::SendI32(fd, query_dim) || !ivf_cs::SendI32(fd, metric_raw)) {
    throw std::runtime_error("Failed to send Search header");
  }

  std::vector<int32_t> cluster_ids_i32;
  cluster_ids_i32.reserve(cluster_ids.size());
  for (int cid : cluster_ids) {
    cluster_ids_i32.push_back(static_cast<int32_t>(cid));
  }

  if (!ivf_cs::SendI32Buffer(fd, cluster_ids_i32.data(), cluster_ids_i32.size()) ||
      !ivf_cs::SendF32Buffer(fd, query.data(), query.size())) {
    throw std::runtime_error("Failed to send Search body");
  }
}

}  // namespace

int main(int argc, char **argv) {
  std::string mode;
  std::string host = "127.0.0.1";
  int port = 9090;

  std::string corpus_path;
  std::string queries_path;
  std::string qrels_path;
  std::string centroids_out;
  std::string centroids_path;

  int n_clusters = -1;
  constexpr int n_probe = 1;
  int k = 10;
  int max_queries = -1;
  int max_corpus = -1;
  std::string metric_name = "ip";
  bool measure_recall = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--mode" && i + 1 < argc) {
      mode = argv[++i];
    } else if (arg == "--host" && i + 1 < argc) {
      host = argv[++i];
    } else if (arg == "--port" && i + 1 < argc) {
      port = std::stoi(argv[++i]);
    } else if (arg == "--corpus" && i + 1 < argc) {
      corpus_path = argv[++i];
    } else if (arg == "--queries" && i + 1 < argc) {
      queries_path = argv[++i];
    } else if (arg == "--qrels" && i + 1 < argc) {
      qrels_path = argv[++i];
    } else if (arg == "--centroids-out" && i + 1 < argc) {
      centroids_out = argv[++i];
    } else if (arg == "--centroids" && i + 1 < argc) {
      centroids_path = argv[++i];
    } else if (arg == "--n-clusters" && i + 1 < argc) {
      n_clusters = std::stoi(argv[++i]);
    } else if (arg == "--k" && i + 1 < argc) {
      k = std::stoi(argv[++i]);
    } else if (arg == "--max-queries" && i + 1 < argc) {
      max_queries = std::stoi(argv[++i]);
    } else if (arg == "--max-corpus" && i + 1 < argc) {
      max_corpus = std::stoi(argv[++i]);
    } else if (arg == "--metric" && i + 1 < argc) {
      metric_name = argv[++i];
    } else if (arg == "--measure-recall") {
      measure_recall = true;
    }
  }

  try {
    if (mode == "build") {
      if (corpus_path.empty()) {
        throw std::runtime_error("--mode build requires --corpus");
      }

      if (centroids_out.empty()) {
        // Default: save centroids next to the corpus file
        std::string dir = corpus_path;
        auto pos = dir.find_last_of('/');
        if (pos != std::string::npos) {
          dir = dir.substr(0, pos + 1);
        } else {
          dir = "";
        }
        centroids_out = dir + "ivf_centroids.f32";
      }

      int n_samples = 0;
      int dim = 0;
      std::vector<float> corpus = LoadF32Matrix(corpus_path, &n_samples, &dim,
                                                max_corpus);

      if (n_clusters <= 0) {
        n_clusters = SqrtPow2Clusters(n_samples);
        std::cout << "Auto clusters: sqrt(" << n_samples
                  << ") floored to previous power of 2 -> " << n_clusters
                  << "\n";
      }

      std::cout << "Training quantizer: n_samples=" << n_samples
                << " dim=" << dim << " n_clusters=" << n_clusters << "\n";

      BalancedKMeansResult bk =
          BalancedKMeans(corpus, n_samples, dim, n_clusters);
      const std::vector<float> &centroids = bk.centroids;
      std::vector<int> assignments = std::move(bk.assignments);

      WriteF32Matrix(centroids_out, centroids, n_clusters, dim);
      std::cout << "Saved centroids to " << centroids_out << "\n";

      std::vector<InvertedList> lists =
          BuildInvertedLists(n_clusters, dim, corpus, n_samples, assignments);

      int fd = ivf_cs::ConnectTcp(host, port);
      if (fd < 0) {
        throw std::runtime_error("Failed to connect to server");
      }

      SendUploadInit(fd, dim, n_clusters);
      for (int cid = 0; cid < n_clusters; ++cid) {
        SendUploadList(fd, cid, lists[static_cast<size_t>(cid)]);
      }

      close(fd);
      std::cout << "Uploaded all lists to server " << host << ":" << port << "\n";

    } else if (mode == "search") {
      if (queries_path.empty() || centroids_path.empty()) {
        throw std::runtime_error("--mode search requires --queries and --centroids");
      }
      ivf_cs::ScoreMetric metric = ivf_cs::ScoreMetric::InnerProduct;
      if (metric_name == "ip") {
        metric = ivf_cs::ScoreMetric::InnerProduct;
      } else if (metric_name == "l2") {
        metric = ivf_cs::ScoreMetric::L2;
      } else {
        throw std::runtime_error("--metric must be 'ip' or 'l2'");
      }

      int n_queries = 0;
      int q_dim = 0;
      std::vector<float> queries = LoadF32Matrix(queries_path, &n_queries, &q_dim);

      int c_rows = 0;
      int c_dim = 0;
      std::vector<float> centroids = LoadF32Matrix(centroids_path, &c_rows, &c_dim);
      if (q_dim != c_dim) {
        throw std::runtime_error("queries dim does not match centroids dim");
      }

      CentroidIndex quantizer(c_rows, c_dim);
      quantizer.SetCentroids(centroids);

      if (max_queries > 0 && max_queries < n_queries) {
        n_queries = max_queries;
      }

      std::vector<std::vector<int>> qrels;
      std::vector<std::vector<int>> truth_ids;
      bool use_qrels = measure_recall && !qrels_path.empty();
      bool use_bruteforce_truth = measure_recall && qrels_path.empty();

      if (use_qrels) {
        qrels = LoadQrelsInt(qrels_path, n_queries);
      } else if (use_bruteforce_truth) {
        if (corpus_path.empty()) {
          throw std::runtime_error(
              "--measure-recall without --qrels requires --corpus for brute-force truth");
        }
        int n_samples = 0;
        int corpus_dim = 0;
        std::vector<float> corpus = LoadF32Matrix(corpus_path, &n_samples, &corpus_dim);
        if (corpus_dim != q_dim) {
          throw std::runtime_error("corpus dim does not match queries dim");
        }

        truth_ids.resize(static_cast<size_t>(n_queries));
        std::string metric_for_truth =
            (metric == ivf_cs::ScoreMetric::InnerProduct) ? "ip" : "l2";
        for (int i = 0; i < n_queries; ++i) {
          const float *q = queries.data() + static_cast<size_t>(i) * q_dim;
          truth_ids[static_cast<size_t>(i)] =
              BruteForceTopK(corpus, n_samples, q_dim, q, k, metric_for_truth);
        }
      }

      int fd = ivf_cs::ConnectTcp(host, port);
      if (fd < 0) {
        throw std::runtime_error("Failed to connect to server");
      }

      double recall_sum = 0.0;
      double mrr_sum = 0.0;
      int recall_count = 0;

      for (int i = 0; i < n_queries; ++i) {
        std::vector<float> query(
            queries.begin() + static_cast<ptrdiff_t>(i) * q_dim,
            queries.begin() + static_cast<ptrdiff_t>(i + 1) * q_dim);

        std::vector<int> probe_clusters = quantizer.Search(query, n_probe); // search for nearest centroids to probe
        SendSearch(fd, probe_clusters, query, metric, q_dim); // send search request to server with probed clusters and query for scoring

        auto response = RecvSearchResult(fd); // receive candidate ids and scores from server for the probed clusters
        const ScoreOrder order = (metric == ivf_cs::ScoreMetric::InnerProduct)
                                     ? ScoreOrder::HigherIsBetter
                                     : ScoreOrder::LowerIsBetter;
        std::vector<int> ranked =
            TopKIdsByScore(response.first, response.second, k, order);

        if (i == n_queries - 1) {
          std::cout << "Top " << k << " ids (last query):";
          for (int id : ranked) {
            std::cout << " " << id;
          }
          std::cout << "\n";
        }

        if (use_qrels) {
          const auto &truth = qrels[static_cast<size_t>(i)];
          if (!truth.empty()) {
            recall_sum += RecallAtK(ranked, truth, k);
            mrr_sum += MRRAtK(ranked, truth, k);
            recall_count++;
          }
        } else if (use_bruteforce_truth) {
          recall_sum += RecallAtK(ranked, truth_ids[static_cast<size_t>(i)], k);
          mrr_sum += MRRAtK(ranked, truth_ids[static_cast<size_t>(i)], k);
          recall_count++;
        }
      }

      close(fd);

      if (recall_count > 0) {
        std::cout << "Recall@" << k << " = "
                  << (recall_sum / static_cast<double>(recall_count)) << "\n";
        std::cout << "MRR@" << k << " = "
                  << (mrr_sum / static_cast<double>(recall_count)) << "\n";
      }

    } else {
      throw std::runtime_error("Use --mode build or --mode search");
    }

  } catch (const std::exception &ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }

  return 0;
}
