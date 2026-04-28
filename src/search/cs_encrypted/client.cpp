#include "enc_protocol.h"
#include "enc_net_utils.h"
#include "matrix_builder.h"
#include "quantize.h"

#include "balanced_kmeans.h"
#include "centroid_index.h"
#include "net_utils.h"
#include "ranking.h"

#include "ring_slsn_mvp.h"
#include "slsn_mvp.h"
#include "mvp/matrix.h"
#include "utils.h"

#include "bruteforce.h"
#include "io_utils.h"
#include "metrics.h"
#include "timing_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct ClusterStats {
  uint32_t min_size = 0;
  uint32_t max_size = 0;
  uint32_t median_size = 0;
  uint32_t p95_size = 0;
  uint32_t p99_size = 0;
  double mean_size = 0.0;
  uint64_t total_slots = 0;
  uint64_t total_vectors = 0;
  uint64_t padded_slots = 0;
  double padding_overhead = 0.0;
};

ClusterStats ComputeClusterStats(const std::vector<uint32_t>& cluster_sizes,
                                 uint32_t m_max) {
  ClusterStats stats;
  if (cluster_sizes.empty()) {
    return stats;
  }

  std::vector<uint32_t> sorted = cluster_sizes;
  std::sort(sorted.begin(), sorted.end());

  stats.min_size = sorted.front();
  stats.max_size = sorted.back();
  stats.median_size = sorted[sorted.size() / 2];
  stats.p95_size = sorted[(sorted.size() - 1) * 95 / 100];
  stats.p99_size = sorted[(sorted.size() - 1) * 99 / 100];
  stats.total_vectors = std::accumulate(cluster_sizes.begin(), cluster_sizes.end(), uint64_t{0});
  stats.mean_size =
      static_cast<double>(stats.total_vectors) / static_cast<double>(cluster_sizes.size());
  stats.total_slots = static_cast<uint64_t>(cluster_sizes.size()) * m_max;
  stats.padded_slots = stats.total_slots - stats.total_vectors;
  if (stats.total_vectors != 0) {
    stats.padding_overhead =
        static_cast<double>(stats.total_slots) / static_cast<double>(stats.total_vectors);
  }
  return stats;
}

// ---- State persistence -----------------------------------------------------

struct BuildState {
  int64_t  seed;
  uint32_t p, m, n, l, k_crypto, s, b;
  uint32_t K, D, M_max;
  std::vector<uint32_t> cluster_sizes;
  std::vector<int32_t>  id_map_flat;
  std::vector<float>    centroids;
};

struct DecodeReplayDump {
  uint32_t query_index = 0;
  uint32_t probe_index = 0;
  std::vector<uint32_t> response;
  emvp::SlsnAux aux;
};

struct StageTotals {
  double copy_ms = 0.0;
  double coarse_ms = 0.0;
  double quantize_ms = 0.0;
  double extend_ms = 0.0;
  double query_ms = 0.0;
  double send_ms = 0.0;
  double recv_ms = 0.0;
  double decode_ms = 0.0;
  double rank_ms = 0.0;
  double total_ms = 0.0;
  double query_eval_mask_ms = 0.0;
  double query_dual_matvec_ms = 0.0;
  double decode_core_ms = 0.0;
  double decode_extract_ms = 0.0;
};

double PercentileMs(std::vector<double> values, double percentile) {
  if (values.empty()) {
    return 0.0;
  }
  if (percentile <= 0.0) {
    return *std::min_element(values.begin(), values.end());
  }
  if (percentile >= 100.0) {
    return *std::max_element(values.begin(), values.end());
  }
  std::sort(values.begin(), values.end());
  const double position =
      (percentile / 100.0) * static_cast<double>(values.size() - 1);
  const size_t lower = static_cast<size_t>(std::floor(position));
  const size_t upper = static_cast<size_t>(std::ceil(position));
  const double weight = position - static_cast<double>(lower);
  if (lower == upper) {
    return values[lower];
  }
  return values[lower] + (values[upper] - values[lower]) * weight;
}

StageTotals AverageStageTotals(const std::vector<StageTotals>& all,
                               size_t begin_index) {
  StageTotals avg;
  if (begin_index >= all.size()) {
    return avg;
  }
  const double denom = static_cast<double>(all.size() - begin_index);
  for (size_t i = begin_index; i < all.size(); ++i) {
    avg.copy_ms += all[i].copy_ms;
    avg.coarse_ms += all[i].coarse_ms;
    avg.quantize_ms += all[i].quantize_ms;
    avg.extend_ms += all[i].extend_ms;
    avg.query_ms += all[i].query_ms;
    avg.send_ms += all[i].send_ms;
    avg.recv_ms += all[i].recv_ms;
    avg.decode_ms += all[i].decode_ms;
    avg.rank_ms += all[i].rank_ms;
    avg.total_ms += all[i].total_ms;
  avg.query_eval_mask_ms += all[i].query_eval_mask_ms;
  avg.query_dual_matvec_ms += all[i].query_dual_matvec_ms;
  avg.decode_core_ms += all[i].decode_core_ms;
  avg.decode_extract_ms += all[i].decode_extract_ms;
  }
  avg.copy_ms /= denom;
  avg.coarse_ms /= denom;
  avg.quantize_ms /= denom;
  avg.extend_ms /= denom;
  avg.query_ms /= denom;
  avg.send_ms /= denom;
  avg.recv_ms /= denom;
  avg.decode_ms /= denom;
  avg.rank_ms /= denom;
  avg.total_ms /= denom;
  avg.query_eval_mask_ms /= denom;
  avg.query_dual_matvec_ms /= denom;
  avg.decode_core_ms /= denom;
  avg.decode_extract_ms /= denom;
  return avg;
}

void PrintStageTotals(const char* label, const StageTotals& avg) {
  std::cout << label << " stages(ms): copy=" << avg.copy_ms
            << " coarse=" << avg.coarse_ms
            << " quant=" << avg.quantize_ms
            << " extend=" << avg.extend_ms
            << " query=" << avg.query_ms
            << " send=" << avg.send_ms
            << " recv=" << avg.recv_ms
            << " decode=" << avg.decode_ms
            << " rank=" << avg.rank_ms
            << " total=" << avg.total_ms << "\n";
}

void PrintQueryInternals(const char* label, const StageTotals& avg) {
  std::cout << label << " query internals(ms): dual_matvec="
            << avg.query_dual_matvec_ms
            << " eval_mask=" << avg.query_eval_mask_ms << "\n";
  std::cout << label << " decode internals(ms): core="
            << avg.decode_core_ms
            << " extract=" << avg.decode_extract_ms << "\n";
}

std::string EncodedMatrixPathForState(const std::string& state_path) {
  return state_path + ".encoded.bin";
}

void SaveDecodeReplayDump(const std::string& path,
                          uint32_t query_index,
                          uint32_t probe_index,
                          const uint32_t* response,
                          size_t response_len,
                          const emvp::SlsnAux& aux) {
  constexpr uint32_t kMagic = 0x44525031u;  // DRP1
  constexpr uint32_t kVersion = 1u;

  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Failed to open decode replay dump: " + path);
  }

  const uint32_t response_count = static_cast<uint32_t>(response_len);
  const uint32_t coeff_count = static_cast<uint32_t>(aux.coeff.size());
  const uint32_t mask_count = static_cast<uint32_t>(aux.masks.size());

  out.write(reinterpret_cast<const char*>(&kMagic), sizeof(kMagic));
  out.write(reinterpret_cast<const char*>(&kVersion), sizeof(kVersion));
  out.write(reinterpret_cast<const char*>(&query_index), sizeof(query_index));
  out.write(reinterpret_cast<const char*>(&probe_index), sizeof(probe_index));
  out.write(reinterpret_cast<const char*>(&response_count), sizeof(response_count));
  out.write(reinterpret_cast<const char*>(&coeff_count), sizeof(coeff_count));
  out.write(reinterpret_cast<const char*>(&mask_count), sizeof(mask_count));
  out.write(reinterpret_cast<const char*>(response),
            static_cast<std::streamsize>(response_count * sizeof(uint32_t)));
  out.write(reinterpret_cast<const char*>(aux.coeff.data()),
            static_cast<std::streamsize>(coeff_count * sizeof(uint32_t)));
  out.write(reinterpret_cast<const char*>(aux.masks.data()),
            static_cast<std::streamsize>(mask_count * sizeof(uint32_t)));
  if (!out) {
    throw std::runtime_error("Failed writing decode replay dump: " + path);
  }
}

DecodeReplayDump LoadDecodeReplayDump(const std::string& path) {
  constexpr uint32_t kMagic = 0x44525031u;  // DRP1
  constexpr uint32_t kVersion = 1u;

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Failed to open decode replay dump: " + path);
  }

  uint32_t magic = 0;
  uint32_t version = 0;
  DecodeReplayDump dump;
  uint32_t response_count = 0;
  uint32_t coeff_count = 0;
  uint32_t mask_count = 0;

  in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
  in.read(reinterpret_cast<char*>(&version), sizeof(version));
  in.read(reinterpret_cast<char*>(&dump.query_index), sizeof(dump.query_index));
  in.read(reinterpret_cast<char*>(&dump.probe_index), sizeof(dump.probe_index));
  in.read(reinterpret_cast<char*>(&response_count), sizeof(response_count));
  in.read(reinterpret_cast<char*>(&coeff_count), sizeof(coeff_count));
  in.read(reinterpret_cast<char*>(&mask_count), sizeof(mask_count));
  if (!in) {
    throw std::runtime_error("Failed reading decode replay dump header: " + path);
  }
  if (magic != kMagic || version != kVersion) {
    throw std::runtime_error("Invalid decode replay dump format: " + path);
  }

  dump.response.resize(response_count);
  dump.aux.coeff.resize(coeff_count);
  dump.aux.masks.resize(mask_count);

  in.read(reinterpret_cast<char*>(dump.response.data()),
          static_cast<std::streamsize>(dump.response.size() * sizeof(uint32_t)));
  in.read(reinterpret_cast<char*>(dump.aux.coeff.data()),
          static_cast<std::streamsize>(dump.aux.coeff.size() * sizeof(uint32_t)));
  in.read(reinterpret_cast<char*>(dump.aux.masks.data()),
          static_cast<std::streamsize>(dump.aux.masks.size() * sizeof(uint32_t)));
  if (!in) {
    throw std::runtime_error("Failed reading decode replay dump payload: " + path);
  }
  return dump;
}

void SaveBuildState(const std::string& path, const BuildState& st) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("Failed to open state file: " + path);

  out.write(reinterpret_cast<const char*>(&st.seed), sizeof(st.seed));
  out.write(reinterpret_cast<const char*>(&st.p), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&st.m), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&st.n), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&st.l), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&st.k_crypto), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&st.s), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&st.b), sizeof(uint32_t));

  out.write(reinterpret_cast<const char*>(&st.K), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&st.D), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&st.M_max), sizeof(uint32_t));

  out.write(reinterpret_cast<const char*>(st.cluster_sizes.data()),
            st.K * sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(st.id_map_flat.data()),
            static_cast<size_t>(st.K) * st.M_max * sizeof(int32_t));
  out.write(reinterpret_cast<const char*>(st.centroids.data()),
            static_cast<size_t>(st.K) * st.D * sizeof(float));
}

BuildState LoadBuildState(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Failed to open state file: " + path);

  BuildState st;
  in.read(reinterpret_cast<char*>(&st.seed), sizeof(st.seed));
  in.read(reinterpret_cast<char*>(&st.p), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&st.m), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&st.n), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&st.l), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&st.k_crypto), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&st.s), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&st.b), sizeof(uint32_t));

  in.read(reinterpret_cast<char*>(&st.K), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&st.D), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&st.M_max), sizeof(uint32_t));

  st.cluster_sizes.resize(st.K);
  in.read(reinterpret_cast<char*>(st.cluster_sizes.data()),
          st.K * sizeof(uint32_t));

  st.id_map_flat.resize(static_cast<size_t>(st.K) * st.M_max);
  in.read(reinterpret_cast<char*>(st.id_map_flat.data()),
          st.id_map_flat.size() * sizeof(int32_t));

  st.centroids.resize(static_cast<size_t>(st.K) * st.D);
  in.read(reinterpret_cast<char*>(st.centroids.data()),
          st.centroids.size() * sizeof(float));

  return st;
}

void SaveEncodedMatrix(const std::string& path, const emvp::Matrix& encoded) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("Failed to open encoded matrix file: " + path);

  out.write(reinterpret_cast<const char*>(&encoded.rows), sizeof(encoded.rows));
  out.write(reinterpret_cast<const char*>(&encoded.cols), sizeof(encoded.cols));
  out.write(reinterpret_cast<const char*>(encoded.data.data()),
            encoded.data.size() * sizeof(uint32_t));
}

emvp::Matrix LoadEncodedMatrix(const std::string& path,
                               uint32_t expected_rows,
                               uint32_t expected_cols) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Failed to open encoded matrix file: " + path);

  uint32_t rows = 0;
  uint32_t cols = 0;
  in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
  in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
  if (!in) {
    throw std::runtime_error("Failed reading encoded matrix header: " + path);
  }
  if (rows != expected_rows || cols != expected_cols) {
    throw std::runtime_error("Encoded matrix shape mismatch in " + path);
  }

  emvp::Matrix encoded(rows, cols);
  in.read(reinterpret_cast<char*>(encoded.data.data()),
          encoded.data.size() * sizeof(uint32_t));
  if (!in) {
    throw std::runtime_error("Failed reading encoded matrix payload: " + path);
  }
  return encoded;
}

enc_ivf::EncIvfMeta BuildMetaFromState(const BuildState& st) {
  enc_ivf::EncIvfMeta meta;
  meta.m = st.m;
  meta.n = st.n;
  meta.s = st.s;
  meta.b = st.b;
  meta.p = st.p;
  meta.K = st.K;
  meta.D = st.D;
  meta.l = st.l;
  meta.k_crypto = st.k_crypto;
  return meta;
}

// ---- Protocol send helpers -------------------------------------------------

void SendEncUploadMatrix(int fd, const enc_ivf::EncIvfMeta& meta,
                         const emvp::Matrix& encoded) {
  uint32_t type = static_cast<uint32_t>(enc_ivf::MsgType::EncUploadMatrix);
  if (!ivf_cs::SendU32(fd, type))
    throw std::runtime_error("Failed to send EncUploadMatrix type");
  if (!enc_ivf::SendMeta(fd, meta))
    throw std::runtime_error("Failed to send EncUploadMatrix meta");
  size_t total = static_cast<size_t>(encoded.rows) * encoded.cols;
  if (!enc_ivf::SendU32Buffer(fd, encoded.data.data(), total))
    throw std::runtime_error("Failed to send encoded matrix data");
}

void SendEncSearch(int fd, int n_probe,
                   const std::vector<emvp::SlsnQuery>& queries) {
  uint32_t type = static_cast<uint32_t>(enc_ivf::MsgType::EncSearch);
  if (!ivf_cs::SendU32(fd, type))
    throw std::runtime_error("Failed to send EncSearch type");
  if (!ivf_cs::SendI32(fd, static_cast<int32_t>(n_probe)))
    throw std::runtime_error("Failed to send n_probe");

  if (n_probe < 0 || static_cast<size_t>(n_probe) != queries.size()) {
    throw std::runtime_error("EncSearch query batch size mismatch");
  }
  if (queries.empty()) {
    return;
  }

  const size_t query_len = queries.front().vec.size();
  for (const auto& q : queries) {
    if (q.vec.size() != query_len) {
      throw std::runtime_error("Encrypted queries must have identical lengths");
    }
  }

  std::vector<uint32_t> flat_queries(static_cast<size_t>(n_probe) * query_len);
  for (int i = 0; i < n_probe; ++i) {
    std::memcpy(flat_queries.data() + static_cast<size_t>(i) * query_len,
                queries[static_cast<size_t>(i)].vec.data(),
                query_len * sizeof(uint32_t));
  }
  if (!enc_ivf::SendU32Buffer(fd, flat_queries.data(), flat_queries.size()))
    throw std::runtime_error("Failed to send encrypted query batch");
}

struct EncSearchResponse {
  int32_t n_probe = 0;
  uint32_t resp_size = 0;
  std::vector<uint32_t> responses;

  const uint32_t* ResponseData(int32_t probe_index) const {
    return responses.data() + static_cast<size_t>(probe_index) * resp_size;
  }
};

EncSearchResponse RecvEncSearchResult(int fd, uint32_t resp_size) {
  uint32_t raw_type = 0;
  if (!ivf_cs::RecvU32(fd, &raw_type))
    throw std::runtime_error("Failed reading EncSearchResult type");
  if (static_cast<enc_ivf::MsgType>(raw_type) !=
      enc_ivf::MsgType::EncSearchResult)
    throw std::runtime_error("Unexpected response type");

  EncSearchResponse result;
  if (!ivf_cs::RecvI32(fd, &result.n_probe))
    throw std::runtime_error("Failed reading response n_probe");

  result.resp_size = resp_size;
  if (result.n_probe < 0) {
    throw std::runtime_error("Invalid negative response n_probe");
  }
  if (result.n_probe > 0) {
    result.responses.resize(static_cast<size_t>(result.n_probe) * resp_size);
    if (!enc_ivf::RecvU32Buffer(fd, result.responses.data(), result.responses.size()))
      throw std::runtime_error("Failed reading encrypted response batch");
  }
  return result;
}

void ConfigureOpenMpThreads(int threads) {
  if (threads <= 0) {
    return;
  }
#ifdef _OPENMP
  omp_set_num_threads(threads);
  std::cout << "OpenMP threads: " << threads << "\n";
#else
  std::cout << "Ignoring --threads=" << threads
            << " because OpenMP is not enabled\n";
#endif
}

}  // namespace

// ---- Main ------------------------------------------------------------------

int main(int argc, char** argv) {
  std::string mode;
  std::string host = "127.0.0.1";
  int port = 9091;

  std::string corpus_path;
  std::string queries_path;
  std::string qrels_path;
  std::string centroids_out;
  std::string centroids_path;
  std::string state_path = "enc_ivf_state.bin";

  int n_clusters = -1;
  constexpr int n_probe = 1;
  int k = 10;
  int max_queries = -1;
  int max_corpus = -1;
  int decode_replay_iterations = 100;
  int dump_query_index = 0;
  int dump_probe_index = 0;
  int threads = 0;
  int64_t seed = 42;
  float max_imbalance = 0.05f;
  bool measure_recall = false;
  std::string decode_replay_dump_path;
  std::string decode_replay_input_path;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if      (arg == "--mode" && i + 1 < argc)             mode = argv[++i];
    else if (arg == "--host" && i + 1 < argc)             host = argv[++i];
    else if (arg == "--port" && i + 1 < argc)             port = std::stoi(argv[++i]);
    else if (arg == "--corpus" && i + 1 < argc)           corpus_path = argv[++i];
    else if (arg == "--queries" && i + 1 < argc)          queries_path = argv[++i];
    else if (arg == "--qrels" && i + 1 < argc)            qrels_path = argv[++i];
    else if (arg == "--centroids-out" && i + 1 < argc)    centroids_out = argv[++i];
    else if (arg == "--centroids" && i + 1 < argc)        centroids_path = argv[++i];
    else if (arg == "--state" && i + 1 < argc)            state_path = argv[++i];
    else if (arg == "--n-clusters" && i + 1 < argc)       n_clusters = std::stoi(argv[++i]);
    else if (arg == "--k" && i + 1 < argc)                k = std::stoi(argv[++i]);
    else if (arg == "--max-queries" && i + 1 < argc)      max_queries = std::stoi(argv[++i]);
    else if (arg == "--max-corpus" && i + 1 < argc)       max_corpus = std::stoi(argv[++i]);
    else if (arg == "--decode-replay-iterations" && i + 1 < argc)
                                                          decode_replay_iterations = std::stoi(argv[++i]);
    else if (arg == "--dump-query-index" && i + 1 < argc) dump_query_index = std::stoi(argv[++i]);
    else if (arg == "--dump-probe-index" && i + 1 < argc) dump_probe_index = std::stoi(argv[++i]);
    else if (arg == "--threads" && i + 1 < argc)          threads = std::stoi(argv[++i]);
    else if (arg == "--max-imbalance" && i + 1 < argc)    max_imbalance = std::stof(argv[++i]);
    else if (arg == "--seed" && i + 1 < argc)             seed = std::stoll(argv[++i]);
    else if (arg == "--decode-replay-dump" && i + 1 < argc)
                                                          decode_replay_dump_path = argv[++i];
    else if (arg == "--decode-replay-input" && i + 1 < argc)
                                                          decode_replay_input_path = argv[++i];
    else if (arg == "--measure-recall")                    measure_recall = true;
  }

  try {
    ConfigureOpenMpThreads(threads);

    if (mode == "build") {
      if (corpus_path.empty())
        throw std::runtime_error("--mode build requires --corpus");

      if (centroids_out.empty()) {
        auto pos = corpus_path.find_last_of('/');
        std::string dir = (pos != std::string::npos)
                              ? corpus_path.substr(0, pos + 1) : "";
        centroids_out = dir + "enc_ivf_centroids.f32";
      }

      // 1. Load corpus
      int n_samples = 0, dim = 0;
      auto corpus = LoadF32Matrix(corpus_path, &n_samples, &dim, max_corpus);

      if (n_clusters <= 0) {
        n_clusters = SqrtPow2Clusters(n_samples);
        std::cout << "Auto clusters: sqrt(" << n_samples
                  << ") floored to previous power of 2 -> " << n_clusters
                  << "\n";
      }

      std::cout << "Corpus: " << n_samples << " x " << dim
                << "  Clusters: " << n_clusters << "\n";

      // 2. Balanced k-means (penalty-based BKM+ + greedy rebalance)
      Timer timer;
      BalancedKMeansOptions bk_opts;
      bk_opts.eps = max_imbalance;
      bk_opts.seed = seed;
      bk_opts.verbose = true;
      BalancedKMeansResult bk =
          BalancedKMeans(corpus, n_samples, dim, n_clusters, bk_opts);
      std::vector<int> assignments = std::move(bk.assignments);
      std::cout << "Balanced k-means: " << timer.ElapsedMs() << " ms (cap="
                << bk.max_cluster_size << ")\n";

      CentroidIndex centroid_index(n_clusters, dim);
      centroid_index.SetCentroids(bk.centroids);

      WriteF32Matrix(centroids_out, centroid_index.centroids(), n_clusters, dim);
      std::cout << "Saved centroids to " << centroids_out << "\n";

      // 4. Build IVF matrix (input vectors are assumed pre-normalized)
      timer.Reset();
      enc_ivf::QuantParams qp = enc_ivf::DefaultQuantParams(dim);
      std::cout << "Quantization: p=" << qp.p << " S=" << qp.scale << "\n";

      auto ivf_data = enc_ivf::BuildIvfMatrix(
          corpus.data(), n_samples, dim, n_clusters, assignments, qp);
      std::cout << "IVF matrix: " << ivf_data.M_max << " x ("
                << ivf_data.K << " * " << ivf_data.D << ")\n";
      const ClusterStats cluster_stats =
          ComputeClusterStats(ivf_data.cluster_sizes, ivf_data.M_max);
      std::cout << "Cluster stats: min=" << cluster_stats.min_size
                << " mean=" << cluster_stats.mean_size
                << " median=" << cluster_stats.median_size
                << " p95=" << cluster_stats.p95_size
                << " p99=" << cluster_stats.p99_size
                << " max=" << cluster_stats.max_size << "\n";
      std::cout << "Padding waste: used=" << cluster_stats.total_vectors
                << " slots=" << cluster_stats.total_slots
                << " padded=" << cluster_stats.padded_slots
                << " overhead=" << cluster_stats.padding_overhead << "x\n";
      std::cout << "BuildIvfMatrix: " << timer.ElapsedMs() << " ms\n";

      // 5. Derive EMVP parameters
      uint32_t KD = ivf_data.K * ivf_data.D;
      auto derived = emvp::GetSlsnParams(128.0, 1.25, KD, ivf_data.M_max);
      std::cout << "EMVP params: l=" << derived.l << " k=" << derived.k
                << " n=" << derived.n << " s=" << derived.s
                << " b=" << derived.b << " m=" << derived.m << "\n";

      // 6. Build the plaintext matrix. In the common case derived.l == K*D,
      // reuse the IVF buffer directly and avoid a full matrix copy.
      emvp::Matrix plaintext_matrix;
      if (derived.l == KD) {
        plaintext_matrix =
            emvp::Matrix(derived.m, derived.l, std::move(ivf_data.matrix_data));
      } else {
        plaintext_matrix = emvp::Matrix(derived.m, derived.l);
        for (uint32_t row = 0; row < ivf_data.M_max; ++row) {
          size_t src = static_cast<size_t>(row) * KD;
          size_t dst = static_cast<size_t>(row) * derived.l;
          std::memcpy(plaintext_matrix.data.data() + dst,
                      ivf_data.matrix_data.data() + src,
                      KD * sizeof(uint32_t));
        }
      }

      // 7. EMVP: KeyGen + Encode
      timer.Reset();
      emvp::SlsnParams params(qp.p);
      params.s = derived.s;  params.b = derived.b;
      params.k = derived.k;  params.l = derived.l;
      params.n = derived.n;  params.m = derived.m;

      emvp::RingSlsnMVP mvp(params);
      emvp::SecretKey sk = mvp.KeyGen(seed);
      auto tdm_mask = mvp.GenerateTDM(sk);
      auto encoded = mvp.Encode(sk, plaintext_matrix, tdm_mask);
      std::cout << "EMVP encode: " << timer.ElapsedMs() << " ms\n";

      // Size expansion: raw corpus -> padded plaintext -> encrypted matrix.
      const double MiB = 1024.0 * 1024.0;
      const double raw_bytes    = static_cast<double>(n_samples) * dim * 4.0;
      const double padded_bytes = static_cast<double>(ivf_data.M_max)
                                  * static_cast<double>(KD) * 4.0;
      const double enc_bytes    = static_cast<double>(encoded.rows)
                                  * static_cast<double>(encoded.cols) * 4.0;
      std::cout << "\n=== SIZE EXPANSION ===\n"
                << "Raw corpus          : " << n_samples << " x " << dim
                << " f32 = " << raw_bytes / MiB << " MiB\n"
                << "Padded plaintext    : " << ivf_data.M_max << " x ("
                << ivf_data.K << "*" << ivf_data.D << ") u32 = "
                << padded_bytes / MiB << " MiB  (x"
                << padded_bytes / raw_bytes << " vs raw)\n"
                << "Encoded (encrypted) : " << encoded.rows << " x "
                << encoded.cols << " u32 = " << enc_bytes / MiB
                << " MiB  (x" << enc_bytes / padded_bytes
                << " EMVP overhead, x" << enc_bytes / raw_bytes
                << " vs raw)\n\n";

      // 8. Save build state
      BuildState bs;
      bs.seed = seed;
      bs.p = qp.p;  bs.m = derived.m;  bs.n = derived.n;
      bs.l = derived.l;  bs.k_crypto = derived.k;
      bs.s = derived.s;  bs.b = derived.b;
      bs.K = ivf_data.K;  bs.D = ivf_data.D;  bs.M_max = ivf_data.M_max;
      bs.cluster_sizes = ivf_data.cluster_sizes;
      bs.id_map_flat = ivf_data.id_map_flat;
      bs.centroids = centroid_index.centroids();
      SaveBuildState(state_path, bs);
      std::cout << "Saved build state to " << state_path << "\n";
      const std::string encoded_path = EncodedMatrixPathForState(state_path);
      SaveEncodedMatrix(encoded_path, encoded);
      std::cout << "Saved encoded matrix to " << encoded_path << "\n";

      // 9. Upload to server
      timer.Reset();
      int fd = ivf_cs::ConnectTcp(host, port);
      if (fd < 0) throw std::runtime_error("Failed to connect to server");

      enc_ivf::EncIvfMeta meta = BuildMetaFromState(bs);
      SendEncUploadMatrix(fd, meta, encoded);
      close(fd);
      std::cout << "Upload to server: " << timer.ElapsedMs() << " ms\n";
      std::cout << "Build complete.\n";

    } else if (mode == "upload") {
      if (state_path.empty())
        throw std::runtime_error("--mode upload requires --state");

      auto bs = LoadBuildState(state_path);
      const std::string encoded_path = EncodedMatrixPathForState(state_path);
      auto encoded = LoadEncodedMatrix(encoded_path, bs.m, bs.n);
      std::cout << "Loaded upload artifact: state=" << state_path
                << " encoded=" << encoded_path
                << " matrix=" << encoded.rows << " x " << encoded.cols << "\n";

      Timer timer;
      int fd = ivf_cs::ConnectTcp(host, port);
      if (fd < 0) throw std::runtime_error("Failed to connect to server");

      const auto meta = BuildMetaFromState(bs);
      SendEncUploadMatrix(fd, meta, encoded);
      close(fd);
      std::cout << "Upload to server: " << timer.ElapsedMs() << " ms\n";
      std::cout << "Upload complete.\n";

    } else if (mode == "decode-replay") {
      if (state_path.empty()) {
        throw std::runtime_error("--mode decode-replay requires --state");
      }
      if (decode_replay_input_path.empty()) {
        throw std::runtime_error(
            "--mode decode-replay requires --decode-replay-input");
      }
      if (decode_replay_iterations <= 0) {
        throw std::runtime_error("--decode-replay-iterations must be > 0");
      }

      auto bs = LoadBuildState(state_path);
      emvp::SlsnParams params(bs.p);
      params.m = bs.m;
      params.n = bs.n;
      params.l = bs.l;
      params.k = bs.k_crypto;
      params.s = bs.s;
      params.b = bs.b;

      emvp::RingSlsnMVP mvp(params);
      emvp::SecretKey sk = mvp.KeyGen(bs.seed);
      auto dump = LoadDecodeReplayDump(decode_replay_input_path);

      if (dump.response.size() < static_cast<size_t>(bs.s) * bs.m) {
        throw std::runtime_error("Decode replay dump response is too short");
      }
      if (dump.aux.coeff.size() < bs.s || dump.aux.masks.size() < bs.m) {
        throw std::runtime_error("Decode replay dump aux dimensions are invalid");
      }

      // Warm once before timing.
      volatile uint64_t checksum_sink = 0;
      {
        auto warm = mvp.Decode(sk, dump.response, dump.aux);
        if (!warm.empty()) {
          checksum_sink += warm.front();
          checksum_sink += warm.back();
        }
      }

      std::vector<double> samples_ms;
      samples_ms.reserve(static_cast<size_t>(decode_replay_iterations));
      for (int it = 0; it < decode_replay_iterations; ++it) {
        Timer timer;
        auto decoded = mvp.Decode(sk, dump.response, dump.aux);
        const double elapsed_ms = timer.ElapsedMs();
        samples_ms.push_back(elapsed_ms);
        if (!decoded.empty()) {
          checksum_sink += decoded[static_cast<size_t>(it) % decoded.size()];
        }
      }

      const double avg_ms =
          std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0) /
          static_cast<double>(samples_ms.size());
      std::cout << "Decode replay: query=" << dump.query_index
                << " probe=" << dump.probe_index
                << " iterations=" << decode_replay_iterations << "\n";
      std::cout << "Decode replay stats(ms): avg=" << avg_ms
                << " median=" << PercentileMs(samples_ms, 50.0)
                << " p95=" << PercentileMs(samples_ms, 95.0) << "\n";
      std::cout << "Decode replay checksum: " << checksum_sink << "\n";

    } else if (mode == "search") {
      if (state_path.empty())
        throw std::runtime_error("--mode search requires --state");
      if (queries_path.empty())
        throw std::runtime_error("--mode search requires --queries");

      // 1. Load build state
      auto bs = LoadBuildState(state_path);
      std::cout << "Loaded state: K=" << bs.K << " D=" << bs.D
                << " M_max=" << bs.M_max << " l=" << bs.l
                << " n=" << bs.n << " s=" << bs.s << "\n";

      // 2. Reconstruct SlsnMVP + SecretKey
      emvp::SlsnParams params(bs.p);
      params.m = bs.m;  params.n = bs.n;
      params.l = bs.l;  params.k = bs.k_crypto;
      params.s = bs.s;  params.b = bs.b;

      emvp::RingSlsnMVP mvp(params);
      emvp::SecretKey sk = mvp.KeyGen(bs.seed);

      enc_ivf::QuantParams qp = enc_ivf::DefaultQuantParams(static_cast<int>(bs.D));

      // 3. Load queries
      int n_queries_total = 0, q_dim = 0;
      auto queries = LoadF32Matrix(queries_path, &n_queries_total, &q_dim);
      if (static_cast<uint32_t>(q_dim) != bs.D)
        throw std::runtime_error("Query dim does not match build dim");
      if (max_queries > 0 && max_queries < n_queries_total)
        n_queries_total = max_queries;

      // 4. Setup centroid search
      CentroidIndex centroid_index(static_cast<int>(bs.K), static_cast<int>(bs.D));
      centroid_index.SetCentroids(bs.centroids);

      // 5. Optional: load truth for recall measurement
      std::vector<std::vector<int>> qrels;
      std::vector<std::vector<int>> truth_ids;
      bool use_qrels = measure_recall && !qrels_path.empty();
      bool use_bf = measure_recall && qrels_path.empty() && !corpus_path.empty();

      if (use_qrels) {
        qrels = LoadQrelsInt(qrels_path, n_queries_total);
      } else if (use_bf) {
        int n_samples = 0, cdim = 0;
        const uint64_t indexed_vectors =
            std::accumulate(bs.cluster_sizes.begin(), bs.cluster_sizes.end(), uint64_t{0});
        const int bf_limit =
            (indexed_vectors > static_cast<uint64_t>(std::numeric_limits<int>::max()))
                ? std::numeric_limits<int>::max()
                : static_cast<int>(indexed_vectors);
        auto corpus = LoadF32Matrix(corpus_path, &n_samples, &cdim, bf_limit);
        truth_ids.resize(n_queries_total);
        for (int i = 0; i < n_queries_total; ++i) {
          const float* q = queries.data() + static_cast<size_t>(i) * q_dim;
          truth_ids[i] = BruteForceTopK(corpus, n_samples, cdim, q, k, "ip");
        }
      }

      // 6. Connect to server
      int fd = ivf_cs::ConnectTcp(host, port);
      if (fd < 0) throw std::runtime_error("Failed to connect to server");

      uint32_t resp_size = static_cast<uint32_t>(bs.s) * bs.m;
      double recall_sum = 0.0;
      double mrr_sum = 0.0;
      int recall_count = 0;
      double avg_copy_ms = 0.0;
      double avg_coarse_ms = 0.0;
      double avg_quantize_ms = 0.0;
      double avg_extend_ms = 0.0;
      double avg_query_ms = 0.0;
      double avg_send_ms = 0.0;
      double avg_recv_ms = 0.0;
      double avg_decode_ms = 0.0;
      double avg_rank_ms = 0.0;
      double avg_total_ms = 0.0;
      double avg_query_eval_mask_ms = 0.0;
      double avg_query_dual_matvec_ms = 0.0;
      double avg_decode_core_ms = 0.0;
      double avg_decode_extract_ms = 0.0;
      std::vector<StageTotals> query_stage_totals;
      query_stage_totals.reserve(n_queries_total);
      bool decode_replay_dump_saved = false;

      for (int qi = 0; qi < n_queries_total; ++qi) {
        Timer query_timer;
        Timer stage_timer;

        // (a) Copy the pre-normalized query
        std::vector<float> q(queries.begin() + static_cast<size_t>(qi) * q_dim,
                             queries.begin() + static_cast<size_t>(qi + 1) * q_dim);
        const double copy_ms = stage_timer.ElapsedMs();

        // (b) Find probe clusters
        stage_timer.Reset();
        auto probe_clusters = centroid_index.Search(q, n_probe);
        int actual_probes = static_cast<int>(probe_clusters.size());
        const double coarse_ms = stage_timer.ElapsedMs();

        // (c) Quantize query
        stage_timer.Reset();
        auto q_fp = enc_ivf::QuantizeVec(q.data(), q_dim, qp);
        const double quantize_ms = stage_timer.ElapsedMs();

        // (d) Build encrypted queries for each probed cluster
        std::vector<std::vector<uint32_t>> extended_queries;
        extended_queries.reserve(actual_probes);
        std::vector<emvp::SlsnQuery> enc_queries;
        std::vector<emvp::SlsnAux>   aux_list;
        enc_queries.reserve(actual_probes);
        aux_list.reserve(actual_probes);
        double extend_ms = 0.0;
        double query_build_ms = 0.0;
        double query_eval_mask_ms = 0.0;
        double query_dual_matvec_ms = 0.0;

        for (int c : probe_clusters) {
          stage_timer.Reset();
          extended_queries.push_back(enc_ivf::BuildExtendedQuery(q_fp, c, q_dim, bs.l));
          extend_ms += stage_timer.ElapsedMs();
        }

        stage_timer.Reset();
        auto [batch_queries, batch_aux] = mvp.QueryBatch(sk, extended_queries);
        query_build_ms += stage_timer.ElapsedMs();
        enc_queries = std::move(batch_queries);
        aux_list = std::move(batch_aux);

        // (e) Send encrypted queries
        stage_timer.Reset();
        SendEncSearch(fd, actual_probes, enc_queries);
        const double send_ms = stage_timer.ElapsedMs();

        // (f) Receive encrypted responses
        stage_timer.Reset();
        auto result = RecvEncSearchResult(fd, resp_size);
        const double recv_ms = stage_timer.ElapsedMs();

        if (!decode_replay_dump_path.empty() && !decode_replay_dump_saved &&
            qi == dump_query_index) {
          if (dump_probe_index < 0 || dump_probe_index >= actual_probes) {
            throw std::runtime_error("Requested dump probe index is out of range");
          }
          SaveDecodeReplayDump(
              decode_replay_dump_path,
              static_cast<uint32_t>(qi),
              static_cast<uint32_t>(dump_probe_index),
              result.ResponseData(dump_probe_index),
              result.resp_size,
              aux_list[static_cast<size_t>(dump_probe_index)]);
          decode_replay_dump_saved = true;
          std::cout << "Wrote decode replay dump: "
                    << decode_replay_dump_path << "\n";
        }

        // (g) Decode and extract scores
        stage_timer.Reset();
        std::vector<int32_t> candidate_ids;
        std::vector<int32_t> candidate_scores;
        double decode_core_ms = 0.0;
        double decode_extract_ms = 0.0;
        if (actual_probes == 1) {
          Timer decode_probe_timer;
          auto decoded = mvp.Decode(sk, result.responses, aux_list[0]);
          decode_core_ms += decode_probe_timer.ElapsedMs();

          Timer extract_probe_timer;
          const int c = probe_clusters[0];
          const uint32_t sz = bs.cluster_sizes[c];
          for (uint32_t row = 0; row < sz; ++row) {
            int32_t orig_id =
                bs.id_map_flat[static_cast<size_t>(c) * bs.M_max + row];
            candidate_ids.push_back(orig_id);
            candidate_scores.push_back(
                enc_ivf::FpToSignedScore(decoded[row], bs.p));
          }
          decode_extract_ms += extract_probe_timer.ElapsedMs();
        } else {
          std::vector<uint32_t> decoded_batch(
              static_cast<size_t>(actual_probes) * bs.m, 0u);
          {
            Timer decode_batch_timer;
            mvp.DecodeBatch(sk,
                            result.responses.data(),
                            static_cast<uint32_t>(actual_probes),
                            result.resp_size,
                            aux_list,
                            decoded_batch.data());
            decode_core_ms += decode_batch_timer.ElapsedMs();
          }

          for (int pi = 0; pi < actual_probes; ++pi) {
            Timer extract_probe_timer;
            int c = probe_clusters[pi];
            uint32_t sz = bs.cluster_sizes[c];
            const uint32_t* decoded =
                decoded_batch.data() + static_cast<size_t>(pi) * bs.m;
            for (uint32_t row = 0; row < sz; ++row) {
              int32_t orig_id =
                  bs.id_map_flat[static_cast<size_t>(c) * bs.M_max + row];
              candidate_ids.push_back(orig_id);
              candidate_scores.push_back(
                  enc_ivf::FpToSignedScore(decoded[row], bs.p));
            }
            decode_extract_ms += extract_probe_timer.ElapsedMs();
          }
        }
        const double decode_ms = stage_timer.ElapsedMs();

        // (h) Top-k ranking
        stage_timer.Reset();
        auto ranked = TopKIdsByScore(candidate_ids, candidate_scores, k,
                                     ScoreOrder::HigherIsBetter);
        const double rank_ms = stage_timer.ElapsedMs();

        double query_ms = query_timer.ElapsedMs();
        avg_copy_ms += copy_ms;
        avg_coarse_ms += coarse_ms;
        avg_quantize_ms += quantize_ms;
        avg_extend_ms += extend_ms;
        avg_query_ms += query_build_ms;
        avg_send_ms += send_ms;
        avg_recv_ms += recv_ms;
        avg_decode_ms += decode_ms;
        avg_rank_ms += rank_ms;
        avg_total_ms += query_ms;
        avg_query_eval_mask_ms += query_eval_mask_ms;
        avg_query_dual_matvec_ms += query_dual_matvec_ms;
        avg_decode_core_ms += decode_core_ms;
        avg_decode_extract_ms += decode_extract_ms;
        query_stage_totals.push_back(
            StageTotals{copy_ms,
                        coarse_ms,
                        quantize_ms,
                        extend_ms,
                        query_build_ms,
                        send_ms,
                        recv_ms,
                        decode_ms,
                        rank_ms,
                        query_ms,
                        query_eval_mask_ms,
                        query_dual_matvec_ms,
                        decode_core_ms,
                        decode_extract_ms});

        if (qi == n_queries_total - 1 || qi < 3) {
          std::cout << "Query " << qi << ": total=" << query_ms << " ms\n";
          std::cout << "  stages(ms): copy=" << copy_ms
                    << " coarse=" << coarse_ms
                    << " quant=" << quantize_ms
                    << " extend=" << extend_ms
                    << " query=" << query_build_ms
                    << " recv=" << recv_ms
                    << " send=" << send_ms
                    << " decode=" << decode_ms
                    << " rank=" << rank_ms << "\n";
          std::cout << "  query internals(ms): dual_matvec="
                    << query_dual_matvec_ms
                    << " eval_mask=" << query_eval_mask_ms << "\n";
          std::cout << "  decode internals(ms): core="
                    << decode_core_ms
                    << " extract=" << decode_extract_ms << "\n";
        }

        // (i) Recall measurement
        if (use_qrels && static_cast<size_t>(qi) < qrels.size()) {
          const auto& truth = qrels[qi];
          if (!truth.empty()) {
            recall_sum += RecallAtK(ranked, truth, k);
            mrr_sum += MRRAtK(ranked, truth, k);
            recall_count++;
          }
        } else if (use_bf && static_cast<size_t>(qi) < truth_ids.size()) {
          recall_sum += RecallAtK(ranked, truth_ids[qi], k);
          mrr_sum += MRRAtK(ranked, truth_ids[qi], k);
          recall_count++;
        }
      }

      close(fd);

      if (!decode_replay_dump_path.empty() && !decode_replay_dump_saved) {
        throw std::runtime_error(
            "Failed to save decode replay dump for the requested query/probe");
      }

      if (n_queries_total > 0) {
        const double denom = static_cast<double>(n_queries_total);
        const StageTotals avg_all{avg_copy_ms / denom,
                                  avg_coarse_ms / denom,
                                  avg_quantize_ms / denom,
                                  avg_extend_ms / denom,
                                  avg_query_ms / denom,
                                  avg_send_ms / denom,
                                  avg_recv_ms / denom,
                                  avg_decode_ms / denom,
                                  avg_rank_ms / denom,
                                  avg_total_ms / denom,
                                  avg_query_eval_mask_ms / denom,
                                  avg_query_dual_matvec_ms / denom,
                                  avg_decode_core_ms / denom,
                                  avg_decode_extract_ms / denom};
        PrintStageTotals("Average", avg_all);
        PrintQueryInternals("Average", avg_all);

        const size_t steady_begin = query_stage_totals.size() > 1u ? 1u : 0u;
        const StageTotals avg_steady =
            AverageStageTotals(query_stage_totals, steady_begin);
        PrintStageTotals("Steady-state average", avg_steady);
        PrintQueryInternals("Steady-state average", avg_steady);

        std::vector<double> steady_total_ms;
        steady_total_ms.reserve(query_stage_totals.size() - steady_begin);
        for (size_t i = steady_begin; i < query_stage_totals.size(); ++i) {
          steady_total_ms.push_back(query_stage_totals[i].total_ms);
        }
        std::cout << "Steady-state latency(ms): median="
                  << PercentileMs(steady_total_ms, 50.0)
                  << " p95=" << PercentileMs(steady_total_ms, 95.0)
                  << " samples=" << steady_total_ms.size()
                  << " warmup_discarded=" << steady_begin << "\n";
      }

      if (n_queries_total > 0) {
        // bge.py divides by total queries (len(gt)), not just queries with truth.
        const double denom_q = static_cast<double>(n_queries_total);
        std::cout << "Recall@" << k << " = " << (recall_sum / denom_q)
                  << " (queries with truth: " << recall_count << "/"
                  << n_queries_total << ")\n";
        std::cout << "MRR@" << k << " = " << (mrr_sum / denom_q) << "\n";
      }
      std::cout << "Search complete.\n";

    } else {
      throw std::runtime_error("Use --mode build, --mode upload, or --mode search");
    }
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }

  return 0;
}
