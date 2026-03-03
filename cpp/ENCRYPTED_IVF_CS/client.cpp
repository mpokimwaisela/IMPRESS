#include "enc_protocol.h"
#include "enc_net_utils.h"
#include "quantize.h"
#include "matrix_builder.h"

#include "emvp_cc/slsn_mvp.h"
#include "emvp_cc/utils.h"
#include "emvp_cc/matrix.h"

#include "net_utils.h"
#include "k_means.h"
#include "ivf_utils.h"
#include "io_utils.h"
#include "metrics.h"
#include "bruteforce.h"
#include "timing_utils.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// ---- Helpers ---------------------------------------------------------------

float L2Sqr(const float* a, const float* b, int d) {
  float s = 0.0f;
  for (int i = 0; i < d; ++i) { float t = a[i] - b[i]; s += t * t; }
  return s;
}

std::vector<int> AssignVectors(const std::vector<float>& data, int n, int dim,
                               const std::vector<float>& centroids, int k) {
  std::vector<int> assignments(static_cast<size_t>(n), 0);
  for (int i = 0; i < n; ++i) {
    const float* x = data.data() + static_cast<size_t>(i) * dim;
    float best = std::numeric_limits<float>::max();
    int best_c = 0;
    for (int c = 0; c < k; ++c) {
      const float* cent = centroids.data() + static_cast<size_t>(c) * dim;
      float d = L2Sqr(x, cent, dim);
      if (d < best) { best = d; best_c = c; }
    }
    assignments[i] = best_c;
  }
  return assignments;
}

void WriteF32Matrix(const std::string& path, const std::vector<float>& data,
                    int rows, int dim) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("Failed to open: " + path);
  int32_t r32 = rows, d32 = dim;
  out.write(reinterpret_cast<const char*>(&r32), 4);
  out.write(reinterpret_cast<const char*>(&d32), 4);
  out.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size() * sizeof(float)));
}

std::vector<int> TopKBySigned(const std::vector<int32_t>& ids,
                              const std::vector<int32_t>& scores, int k) {
  std::vector<std::pair<int32_t, int32_t>> items;
  items.reserve(ids.size());
  for (size_t i = 0; i < ids.size(); ++i)
    items.emplace_back(scores[i], ids[i]);
  int k_use = std::min(k, static_cast<int>(items.size()));
  if (k_use <= 0) return {};
  auto cmp = [](const auto& a, const auto& b) { return a.first > b.first; };
  if (k_use < static_cast<int>(items.size()))
    std::nth_element(items.begin(), items.begin() + k_use, items.end(), cmp);
  std::sort(items.begin(), items.begin() + k_use, cmp);
  std::vector<int> out;
  out.reserve(k_use);
  for (int i = 0; i < k_use; ++i) out.push_back(items[i].second);
  return out;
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

// ---- Protocol send helpers -------------------------------------------------

void SendEncUploadInit(int fd, const enc_ivf::EncIvfMeta& meta) {
  uint32_t type = static_cast<uint32_t>(enc_ivf::MsgType::EncUploadInit);
  if (!ivf_cs::SendU32(fd, type))
    throw std::runtime_error("Failed to send EncUploadInit type");
  if (!enc_ivf::SendMeta(fd, meta))
    throw std::runtime_error("Failed to send EncUploadInit meta");
}

void SendEncUploadMatrix(int fd, const emvpcc::Matrix& encoded) {
  uint32_t type = static_cast<uint32_t>(enc_ivf::MsgType::EncUploadMatrix);
  if (!ivf_cs::SendU32(fd, type))
    throw std::runtime_error("Failed to send EncUploadMatrix type");
  size_t total = static_cast<size_t>(encoded.rows) * encoded.cols;
  if (!enc_ivf::SendU32Buffer(fd, encoded.data.data(), total))
    throw std::runtime_error("Failed to send encoded matrix data");
}

void SendEncSearch(int fd, int n_probe,
                   const std::vector<emvpcc::SlsnQuery>& queries) {
  uint32_t type = static_cast<uint32_t>(enc_ivf::MsgType::EncSearch);
  if (!ivf_cs::SendU32(fd, type))
    throw std::runtime_error("Failed to send EncSearch type");
  if (!ivf_cs::SendI32(fd, static_cast<int32_t>(n_probe)))
    throw std::runtime_error("Failed to send n_probe");
  for (const auto& q : queries) {
    if (!enc_ivf::SendU32Buffer(fd, q.vec.data(), q.vec.size()))
      throw std::runtime_error("Failed to send encrypted query");
  }
}

struct EncSearchResponse {
  int32_t n_probe;
  std::vector<std::vector<uint32_t>> responses;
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

  result.responses.resize(result.n_probe);
  for (int32_t pi = 0; pi < result.n_probe; ++pi) {
    result.responses[pi].resize(resp_size);
    if (!enc_ivf::RecvU32Buffer(fd, result.responses[pi].data(), resp_size))
      throw std::runtime_error("Failed reading encrypted response");
  }
  return result;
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
  int target_list_size = 1000;
  int n_probe = 8;
  int k = 10;
  int max_queries = -1;
  int max_corpus = -1;
  int64_t seed = 42;
  bool measure_recall = false;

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
    else if (arg == "--target-list-size" && i + 1 < argc) target_list_size = std::stoi(argv[++i]);
    else if (arg == "--n-probe" && i + 1 < argc)          n_probe = std::stoi(argv[++i]);
    else if (arg == "--k" && i + 1 < argc)                k = std::stoi(argv[++i]);
    else if (arg == "--max-queries" && i + 1 < argc)      max_queries = std::stoi(argv[++i]);
    else if (arg == "--max-corpus" && i + 1 < argc)       max_corpus = std::stoi(argv[++i]);
    else if (arg == "--seed" && i + 1 < argc)             seed = std::stoll(argv[++i]);
    else if (arg == "--measure-recall")                    measure_recall = true;
  }

  try {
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

      if (n_clusters <= 0)
        n_clusters = CalculateOptimalClusters(n_samples, target_list_size);

      std::cout << "Corpus: " << n_samples << " x " << dim
                << "  Clusters: " << n_clusters << "\n";

      // 2. Train k-means
      Timer timer;
      KMeansQuantizer quantizer(n_clusters, dim);
      quantizer.TrainSubsampled(corpus, n_samples);
      std::cout << "K-means training: " << timer.ElapsedMs() << " ms\n";

      WriteF32Matrix(centroids_out, quantizer.centroids(), n_clusters, dim);
      std::cout << "Saved centroids to " << centroids_out << "\n";

      // 3. Assign vectors
      auto assignments = AssignVectors(corpus, n_samples, dim,
                                       quantizer.centroids(), n_clusters);

      // 4. Build IVF matrix (normalize + quantize + layout)
      timer.Reset();
      enc_ivf::QuantParams qp = enc_ivf::DefaultQuantParams(dim);
      std::cout << "Quantization: p=" << qp.p << " S=" << qp.scale << "\n";

      auto ivf_data = enc_ivf::BuildIvfMatrix(
          corpus.data(), n_samples, dim, n_clusters, assignments, qp);
      std::cout << "IVF matrix: " << ivf_data.M_max << " x ("
                << ivf_data.K << " * " << ivf_data.D << ")\n";
      std::cout << "BuildIvfMatrix: " << timer.ElapsedMs() << " ms\n";

      // 5. Derive EMVP parameters
      uint32_t KD = ivf_data.K * ivf_data.D;
      auto derived = emvpcc::GetSlsnParams(128.0, 1.25, KD, ivf_data.M_max);
      std::cout << "EMVP params: l=" << derived.l << " k=" << derived.k
                << " n=" << derived.n << " s=" << derived.s
                << " b=" << derived.b << " m=" << derived.m << "\n";

      // 6. Build padded plaintext matrix (M_max x derived.l)
      emvpcc::Matrix plaintext_matrix(derived.m, derived.l);
      for (uint32_t row = 0; row < ivf_data.M_max; ++row) {
        size_t src = static_cast<size_t>(row) * KD;
        size_t dst = static_cast<size_t>(row) * derived.l;
        std::memcpy(plaintext_matrix.data.data() + dst,
                    ivf_data.matrix_data.data() + src,
                    KD * sizeof(uint32_t));
      }

      // 7. EMVP-CC: KeyGen + Encode
      timer.Reset();
      emvpcc::SlsnParams params(qp.p);
      params.s = derived.s;  params.b = derived.b;
      params.k = derived.k;  params.l = derived.l;
      params.n = derived.n;  params.m = derived.m;

      emvpcc::SlsnMVP mvp(params);
      emvpcc::SecretKey sk = mvp.KeyGen(seed);
      auto tdm_mask = mvp.GenerateTDM(sk);
      auto encoded = mvp.Encode(sk, plaintext_matrix, tdm_mask);
      std::cout << "EMVP encode: " << timer.ElapsedMs() << " ms\n";
      std::cout << "Encoded matrix: " << encoded.rows << " x " << encoded.cols
                << " (" << (static_cast<double>(encoded.rows) * encoded.cols * 4)
                   / (1024.0 * 1024.0) << " MiB)\n";

      // 8. Save build state
      BuildState bs;
      bs.seed = seed;
      bs.p = qp.p;  bs.m = derived.m;  bs.n = derived.n;
      bs.l = derived.l;  bs.k_crypto = derived.k;
      bs.s = derived.s;  bs.b = derived.b;
      bs.K = ivf_data.K;  bs.D = ivf_data.D;  bs.M_max = ivf_data.M_max;
      bs.cluster_sizes = ivf_data.cluster_sizes;
      bs.id_map_flat = ivf_data.id_map_flat;
      bs.centroids = quantizer.centroids();
      SaveBuildState(state_path, bs);
      std::cout << "Saved build state to " << state_path << "\n";

      // 9. Upload to server
      timer.Reset();
      int fd = ivf_cs::ConnectTcp(host, port);
      if (fd < 0) throw std::runtime_error("Failed to connect to server");

      enc_ivf::EncIvfMeta meta;
      meta.m = derived.m;  meta.n = derived.n;
      meta.s = derived.s;  meta.b = derived.b;
      meta.p = qp.p;
      meta.K = ivf_data.K;  meta.D = ivf_data.D;
      meta.l = derived.l;  meta.k_crypto = derived.k;

      SendEncUploadInit(fd, meta);
      SendEncUploadMatrix(fd, encoded);
      close(fd);
      std::cout << "Upload to server: " << timer.ElapsedMs() << " ms\n";
      std::cout << "Build complete.\n";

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
      emvpcc::SlsnParams params(bs.p);
      params.m = bs.m;  params.n = bs.n;
      params.l = bs.l;  params.k = bs.k_crypto;
      params.s = bs.s;  params.b = bs.b;

      emvpcc::SlsnMVP mvp(params);
      emvpcc::SecretKey sk = mvp.KeyGen(bs.seed);

      enc_ivf::QuantParams qp = enc_ivf::DefaultQuantParams(static_cast<int>(bs.D));

      // 3. Load queries
      int n_queries_total = 0, q_dim = 0;
      auto queries = LoadF32Matrix(queries_path, &n_queries_total, &q_dim);
      if (static_cast<uint32_t>(q_dim) != bs.D)
        throw std::runtime_error("Query dim does not match build dim");
      if (max_queries > 0 && max_queries < n_queries_total)
        n_queries_total = max_queries;

      // 4. Setup centroid search
      KMeansQuantizer quantizer(static_cast<int>(bs.K), static_cast<int>(bs.D));
      quantizer.SetCentroids(bs.centroids);

      // 5. Optional: load truth for recall measurement
      std::vector<std::vector<int>> qrels;
      std::vector<std::vector<int>> truth_ids;
      bool use_qrels = measure_recall && !qrels_path.empty();
      bool use_bf = measure_recall && qrels_path.empty() && !corpus_path.empty();

      if (use_qrels) {
        qrels = LoadQrelsInt(qrels_path, n_queries_total);
      } else if (use_bf) {
        int n_samples = 0, cdim = 0;
        auto corpus = LoadF32Matrix(corpus_path, &n_samples, &cdim);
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
      int recall_count = 0;

      for (int qi = 0; qi < n_queries_total; ++qi) {
        Timer query_timer;

        // (a) Normalize query
        std::vector<float> q(queries.begin() + static_cast<size_t>(qi) * q_dim,
                             queries.begin() + static_cast<size_t>(qi + 1) * q_dim);
        enc_ivf::L2Normalize(q.data(), q_dim);

        // (b) Find probe clusters
        auto probe_clusters = quantizer.Search(q, n_probe);
        int actual_probes = static_cast<int>(probe_clusters.size());

        // (c) Quantize query
        auto q_fp = enc_ivf::QuantizeVec(q.data(), q_dim, qp);

        // (d) Build encrypted queries for each probed cluster
        std::vector<emvpcc::SlsnQuery> enc_queries;
        std::vector<emvpcc::SlsnAux>   aux_list;
        enc_queries.reserve(actual_probes);
        aux_list.reserve(actual_probes);

        for (int c : probe_clusters) {
          auto extended = enc_ivf::BuildExtendedQuery(q_fp, c, q_dim, bs.l);
          auto [client_query, aux] = mvp.Query(sk, extended);
          enc_queries.push_back(std::move(client_query));
          aux_list.push_back(std::move(aux));
        }

        // (e) Send encrypted queries
        SendEncSearch(fd, actual_probes, enc_queries);

        // (f) Receive encrypted responses
        auto result = RecvEncSearchResult(fd, resp_size);

        // (g) Decode and extract scores
        std::vector<int32_t> candidate_ids;
        std::vector<int32_t> candidate_scores;

        for (int pi = 0; pi < actual_probes; ++pi) {
          auto decoded = mvp.Decode(sk, result.responses[pi], aux_list[pi]);

          int c = probe_clusters[pi];
          uint32_t sz = bs.cluster_sizes[c];
          for (uint32_t row = 0; row < sz; ++row) {
            int32_t orig_id = bs.id_map_flat[static_cast<size_t>(c) * bs.M_max + row];
            candidate_ids.push_back(orig_id);
            candidate_scores.push_back(enc_ivf::FpToSignedScore(decoded[row], bs.p));
          }
        }

        // (h) Top-k ranking
        auto ranked = TopKBySigned(candidate_ids, candidate_scores, k);

        double query_ms = query_timer.ElapsedMs();

        if (qi == n_queries_total - 1 || qi < 3) {
          std::cout << "Query " << qi << ": " << candidate_ids.size()
                    << " candidates, " << query_ms << " ms. Top-" << k << ":";
          for (int id : ranked) std::cout << " " << id;
          std::cout << "\n";
        }

        // (i) Recall measurement
        if (use_qrels && static_cast<size_t>(qi) < qrels.size()) {
          const auto& truth = qrels[qi];
          if (!truth.empty()) {
            recall_sum += RecallAtK(ranked, truth, k);
            recall_count++;
          }
        } else if (use_bf && static_cast<size_t>(qi) < truth_ids.size()) {
          recall_sum += RecallAtK(ranked, truth_ids[qi], k);
          recall_count++;
        }
      }

      close(fd);

      if (recall_count > 0) {
        std::cout << "Recall@" << k << " = "
                  << (recall_sum / static_cast<double>(recall_count)) << "\n";
      }
      std::cout << "Search complete.\n";

    } else {
      throw std::runtime_error("Use --mode build or --mode search");
    }
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }

  return 0;
}