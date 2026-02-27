#include "net_utils.h"
#include "protocol.h"
#include "../ivf/ivf_utils.h"
#include "../ivf/k_means.h"
#include "../utils/bruteforce.h"
#include "../utils/io_utils.h"
#include "../utils/metrics.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct LocalList {
  std::vector<int32_t> ids;
  std::vector<float> vectors;
};

float L2Sqr(const float *a, const float *b, int d) {
  float s = 0.0f;
  for (int i = 0; i < d; ++i) {
    float t = a[i] - b[i];
    s += t * t;
  }
  return s;
}

std::vector<int> AssignVectors(const std::vector<float> &data,
                               int n_samples,
                               int dim,
                               const std::vector<float> &centroids,
                               int n_clusters) {
  std::vector<int> assignments(static_cast<size_t>(n_samples), 0);
  for (int i = 0; i < n_samples; ++i) {
    const float *x = data.data() + static_cast<size_t>(i) * dim;
    float best = std::numeric_limits<float>::max();
    int best_c = 0;
    for (int c = 0; c < n_clusters; ++c) {
      const float *centroid = centroids.data() + static_cast<size_t>(c) * dim;
      float d = L2Sqr(x, centroid, dim);
      if (d < best) {
        best = d;
        best_c = c;
      }
    }
    assignments[static_cast<size_t>(i)] = best_c;
  }
  return assignments;
}

void WriteF32Matrix(const std::string &path,
                    const std::vector<float> &data,
                    int rows,
                    int dim) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Failed to open output: " + path);
  }

  int32_t rows32 = rows;
  int32_t dim32 = dim;
  out.write(reinterpret_cast<const char *>(&rows32), sizeof(rows32));
  out.write(reinterpret_cast<const char *>(&dim32), sizeof(dim32));
  out.write(reinterpret_cast<const char *>(data.data()),
            static_cast<std::streamsize>(data.size() * sizeof(float)));
  if (!out) {
    throw std::runtime_error("Failed to write matrix: " + path);
  }
}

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

std::vector<int> TopKByScore(const std::vector<int> &ids,
                             const std::vector<float> &scores,
                             ivf_cs::ScoreMetric metric,
                             int k) {
  std::vector<std::pair<float, int>> scored;
  scored.reserve(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    scored.emplace_back(scores[i], ids[i]);
  }

  int k_use = std::min(k, static_cast<int>(scored.size()));
  if (k_use <= 0) {
    return {};
  }

  auto nth = scored.begin() + k_use;
  auto better = [metric](const auto &a, const auto &b) {
    if (metric == ivf_cs::ScoreMetric::InnerProduct) {
      return a.first > b.first;
    }
    return a.first < b.first;
  };

  if (k_use < static_cast<int>(scored.size())) {
    std::nth_element(scored.begin(), nth, scored.end(), better);
    std::sort(scored.begin(), nth, better);
  } else {
    std::sort(scored.begin(), scored.end(), better);
  }

  std::vector<int> out;
  out.reserve(static_cast<size_t>(k_use));
  for (int i = 0; i < k_use; ++i) {
    out.push_back(scored[static_cast<size_t>(i)].second);
  }
  return out;
}

void SendUploadInit(int fd, int dim, int n_clusters) {
  uint32_t type = static_cast<uint32_t>(ivf_cs::MsgType::UploadInit);
  if (!ivf_cs::SendU32(fd, type) || !ivf_cs::SendI32(fd, dim) ||
      !ivf_cs::SendI32(fd, n_clusters)) {
    throw std::runtime_error("Failed to send UploadInit");
  }
}

void SendUploadList(int fd, int cluster_id, const LocalList &list) {
  uint32_t type = static_cast<uint32_t>(ivf_cs::MsgType::UploadList);
  int32_t cid = cluster_id;
  int32_t count = static_cast<int32_t>(list.ids.size());

  if (!ivf_cs::SendU32(fd, type) || !ivf_cs::SendI32(fd, cid) ||
      !ivf_cs::SendI32(fd, count)) {
    throw std::runtime_error("Failed to send UploadList header");
  }

  if (count > 0) {
    if (!ivf_cs::SendI32Buffer(fd, list.ids.data(), list.ids.size()) ||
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
  int target_list_size = 1000;
  int n_probe = 8;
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
    } else if (arg == "--target-list-size" && i + 1 < argc) {
      target_list_size = std::stoi(argv[++i]);
    } else if (arg == "--n-probe" && i + 1 < argc) {
      n_probe = std::stoi(argv[++i]);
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
        n_clusters = CalculateOptimalClusters(n_samples, target_list_size);
      }

      std::cout << "Training quantizer: n_samples=" << n_samples
                << " dim=" << dim << " n_clusters=" << n_clusters << "\n";

      KMeansQuantizer quantizer(n_clusters, dim);
      quantizer.TrainSubsampled(corpus, n_samples);
      const std::vector<float> &centroids = quantizer.centroids();

      WriteF32Matrix(centroids_out, centroids, n_clusters, dim);
      std::cout << "Saved centroids to " << centroids_out << "\n";

      std::vector<int> assignments =
          AssignVectors(corpus, n_samples, dim, centroids, n_clusters);

      std::vector<LocalList> lists(static_cast<size_t>(n_clusters));
      for (int i = 0; i < n_samples; ++i) {
        int cid = assignments[static_cast<size_t>(i)];
        LocalList &list = lists[static_cast<size_t>(cid)];
        list.ids.push_back(i);

        const float *x = corpus.data() + static_cast<size_t>(i) * dim;
        list.vectors.insert(list.vectors.end(), x, x + dim);
      }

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
      if (n_probe > c_rows) {
        n_probe = c_rows;
      }

      KMeansQuantizer quantizer(c_rows, c_dim);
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
      int recall_count = 0;

      for (int i = 0; i < n_queries; ++i) {
        std::vector<float> query(
            queries.begin() + static_cast<ptrdiff_t>(i) * q_dim,
            queries.begin() + static_cast<ptrdiff_t>(i + 1) * q_dim);

        std::vector<int> probe_clusters = quantizer.Search(query, n_probe); // search for nearest centroids to probe
        SendSearch(fd, probe_clusters, query, metric, q_dim); // send search request to server with probed clusters and query for scoring

        auto response = RecvSearchResult(fd); // receive candidate ids and scores from server for the probed clusters
        std::vector<int> ranked = TopKByScore(response.first, response.second, metric, k);  // rank candidates by score and take top k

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
            recall_count++;
          }
        } else if (use_bruteforce_truth) {
          recall_sum += RecallAtK(ranked, truth_ids[static_cast<size_t>(i)], k);
          recall_count++;
        }
      }

      close(fd);

      if (recall_count > 0) {
        std::cout << "Recall@" << k << " = "
                  << (recall_sum / static_cast<double>(recall_count)) << "\n";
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
