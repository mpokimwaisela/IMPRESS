#include "artifacts.h"
#include "emvp_adapter.h"
#include "matrix_builder.h"
#include "protocol.h"
#include "quantize.h"

#include "net_utils.h"
#include "search_utils.h"

#include "ring_slsn_mvp.h"
#include "slsn_mvp.h"
#include "mvp/matrix.h"
#include "utils.h"

#include "io_utils.h"
#include "cli_utils.h"
#include "timing_utils.h"
#include "wire_codec.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <filesystem>
#include <thread>
#include <utility>
#include <vector>

namespace {

// Router dot products, accumulated in double (SIMD via OpenMP).
inline double DotF(const float* a, const float* b, uint32_t n) {
  double acc = 0.0;
#pragma omp simd reduction(+ : acc)
  for (uint32_t j = 0; j < n; ++j) acc += static_cast<double>(a[j]) * b[j];
  return acc;
}

inline double DotQI8(const float* q, const int8_t* code, uint32_t n) {
  double acc = 0.0;
#pragma omp simd reduction(+ : acc)
  for (uint32_t j = 0; j < n; ++j) acc += static_cast<double>(q[j]) * code[j];
  return acc;
}

inline double DotI8(const int8_t* a, const int8_t* b, uint32_t n) {
  int64_t acc = 0;
#pragma omp simd reduction(+ : acc)
  for (uint32_t j = 0; j < n; ++j) acc += static_cast<int32_t>(a[j]) * b[j];
  return static_cast<double>(acc);
}

using IMPRESS::ConfigureOpenMpThreads;

using IMPRESS::BuildMetaFromState;
using IMPRESS::BuildState;
using IMPRESS::ClusterStats;
using IMPRESS::ComputeClusterStats;
using IMPRESS::MatrixPathForState;
using IMPRESS::LoadBuildState;
using IMPRESS::LoadMatrixPayload;
using IMPRESS::PercentileMs;
using IMPRESS::PrintSizeExpansion;
using IMPRESS::RecvResult;
using IMPRESS::SaveBuildState;
using IMPRESS::SaveMatrixPayload;
using IMPRESS::SendSearch;
using IMPRESS::SendUpload;
using IMPRESS::StageTotals;

double QueryPrepMs(const StageTotals& totals) {
  return totals.copy_ms + totals.coarse_ms + totals.quantize_ms +
         totals.extend_ms + totals.query_ms;
}

void PrintClientStageTotals(const char* label, const StageTotals& totals) {
  std::cout << label << " stages(ms): total=" << totals.total_ms
            << " query_prep=" << QueryPrepMs(totals)
            << " send=" << totals.send_ms
            << " recv=" << totals.recv_ms
            << " decode=" << totals.decode_ms
            << " ranking=" << totals.rank_ms << "\n";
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
  std::string state_path = "impress_state.bin";
  std::string payload_path;
  std::string ivf_index_dir;

  int k = 10;
  int max_queries = -1;
  int concurrency = 0;        // --concurrency N: throughput run (search mode)
  double duration_s = 60.0;  // --duration: measured window of a throughput run
  double warmup_s = 5.0;     // --warmup-s: unmeasured start of a throughput run
  int max_corpus = -1;
  uint32_t prime = 65537;
  int threads = 0;
  bool measure_recall = false;
  bool upload_after_build = true;
  std::string metrics_json_path;
  std::string results_out_path;  // ranked top-k ids per query (int32 bin)

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if      (arg == "--mode" && i + 1 < argc)             mode = argv[++i];
    else if (arg == "--host" && i + 1 < argc)             host = argv[++i];
    else if (arg == "--port" && i + 1 < argc)             port = std::stoi(argv[++i]);
    else if (arg == "--corpus" && i + 1 < argc)           corpus_path = argv[++i];
    else if (arg == "--queries" && i + 1 < argc)          queries_path = argv[++i];
    else if (arg == "--qrels" && i + 1 < argc)            qrels_path = argv[++i];
    else if (arg == "--state" && i + 1 < argc)            state_path = argv[++i];
    else if ((arg == "--payload" || arg == "--payload-path") && i + 1 < argc)
                                                          payload_path = argv[++i];
    else if (arg == "--ivf-index" && i + 1 < argc)        ivf_index_dir = argv[++i];
    else if (arg == "--k" && i + 1 < argc)                k = std::stoi(argv[++i]);
    else if (arg == "--max-queries" && i + 1 < argc)      max_queries = std::stoi(argv[++i]);
    else if (arg == "--concurrency" && i + 1 < argc)      concurrency = std::stoi(argv[++i]);
    else if (arg == "--duration" && i + 1 < argc)         duration_s = std::stod(argv[++i]);
    else if (arg == "--warmup-s" && i + 1 < argc)         warmup_s = std::stod(argv[++i]);
    else if (arg == "--max-corpus" && i + 1 < argc)       max_corpus = std::stoi(argv[++i]);
    else if (arg == "--prime" && i + 1 < argc)            prime = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (arg == "--threads" && i + 1 < argc)          threads = std::stoi(argv[++i]);
    else if (arg == "--measure-recall")                    measure_recall = true;
    else if (arg == "--metrics-json" && i + 1 < argc)     metrics_json_path = argv[++i];
    else if (arg == "--results-out" && i + 1 < argc)      results_out_path = argv[++i];
    else if (arg == "--no-upload" || arg == "--build-only") upload_after_build = false;
  }

  try {
    ConfigureOpenMpThreads(threads);
    if (prime < 3u) {
      throw std::runtime_error("--prime must be >= 3");
    }

    if (mode == "build") {
      if (corpus_path.empty() || ivf_index_dir.empty())
        throw std::runtime_error("--mode build requires --corpus and --ivf-index");

      // The partition comes from an IVF index (`impress.py prepare ivf`:
      // clusters, centroids, chunk placement and router precomputed).
      auto ivf = std::make_unique<IMPRESS::IvfIndex>(IMPRESS::LoadIvfIndex(ivf_index_dir));
      const int effective_max_corpus = static_cast<int>(ivf->points);
      std::cout << "Loaded IVF index: " << ivf_index_dir << " K=" << ivf->K
                << " rows=" << ivf->M << " chunks=" << ivf->chunks
                << " B=" << ivf->chunk_B << " N=" << ivf->points << "\n";
      if (max_corpus > 0 && max_corpus != effective_max_corpus) {
        throw std::runtime_error(
            "--max-corpus does not match the index; build a matching index "
            "for that corpus size");
      }

      // 1. Load corpus
      int n_samples = 0, dim = 0;
      auto corpus = LoadF32Matrix(corpus_path, &n_samples, &dim,
                                  effective_max_corpus);

      {
        if (n_samples != ivf->points || static_cast<uint32_t>(dim) != ivf->D) {
          throw std::runtime_error("Corpus does not match the IVF index");
        }
        std::vector<std::vector<int>> cluster_lists = ivf->ClusterLists();
        std::cout << "Corpus: " << n_samples << " x " << dim
                  << "  Clusters: " << cluster_lists.size() << "\n";

        Timer timer;
        IMPRESS::QuantParams qp{
            prime, IMPRESS::ComputeQueryScale(prime, dim)};
        const double radius = ivf->radius;
        IMPRESS::DatabaseQuant dq{
            prime, IMPRESS::ComputeDatabaseScale(prime, dim, qp.scale, radius),
            ivf->center.empty() ? nullptr : ivf->center.data()};
        std::cout << "Quantization: p=" << qp.p << " query S=" << qp.scale
                  << " database S=" << dq.scale << " (score-aware"
                  << (dq.center ? ", centred, radius " + std::to_string(radius) : std::string())
                  << ")\n";

        auto matrix = IMPRESS::BuildMatrixFromClusters(
            corpus.data(), n_samples, dim, cluster_lists, dq);
        std::vector<float>().swap(corpus);
        std::vector<std::vector<int>>().swap(cluster_lists);
        std::cout << "IMPRESS matrix: " << matrix.M_max << " x ("
                  << matrix.K << " * " << matrix.D << " = "
                  << matrix.K * matrix.D << ")\n";
        const ClusterStats cluster_stats =
            ComputeClusterStats(matrix.cluster_sizes, matrix.M_max);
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
        std::cout << "BuildMatrix: " << timer.ElapsedMs() << " ms\n";

        const uint32_t K = matrix.K;
        const uint32_t D = matrix.D;
        const uint32_t M_max = matrix.M_max;
        const uint32_t KD = K * D;
        const uint32_t resolved_B = ivf->chunk_B;

        IMPRESS::ChunkedRingConfig cfg;
        cfg.p = qp.p;
        cfg.B = resolved_B;
        IMPRESS::ChunkedRingMVP cmvp(cfg, M_max, K, D);
        if (cmvp.NumChunks() != ivf->chunks) {
          throw std::runtime_error("IVF index chunk count does not match B");
        }
        const auto& chunk_params = cmvp.ChunkParams();
        std::cout << "Chunked EMVP: num_chunks=" << cmvp.NumChunks()
                  << " B=" << resolved_B
                  << " chunk_l=" << chunk_params.l
                  << " chunk_k=" << chunk_params.k
                  << " chunk_n=" << chunk_params.n
                  << " chunk_s=" << chunk_params.s
                  << " chunk_b=" << chunk_params.b
                  << " m=" << chunk_params.m << "\n";

        std::vector<uint32_t> cluster_sizes = matrix.cluster_sizes;
        std::vector<int32_t> id_map_flat = matrix.id_map_flat;

        timer.Reset();
        const emvp::Key128 key = emvp::RandomKey128();   // fresh per build
        emvp::SecretKey sk = cmvp.KeyGen(key);
        cmvp.Encode(std::move(matrix), sk);
        std::cout << "Chunked EMVP payload generation: "
                  << timer.ElapsedMs() << " ms\n";

        const emvp::Matrix& payload = cmvp.CombinedPayload();
        PrintSizeExpansion(std::cout, n_samples, dim, KD, M_max, payload);

        BuildState bs;
        bs.key = key;
        bs.p = qp.p;
        bs.m = payload.rows;
        bs.n = payload.cols;
        bs.l = payload.cols;      // Server Answer only needs m/n/s/b/p.
        bs.k_crypto = 0;
        bs.s = chunk_params.s * cmvp.NumChunks();
        bs.b = chunk_params.b;
        bs.K = K;
        bs.D = D;
        bs.M_max = M_max;
        bs.cluster_sizes = std::move(cluster_sizes);
        bs.id_map_flat = std::move(id_map_flat);
        bs.centroids = std::move(ivf->centroids);
        bs.metric = ivf->metric;
        bs.protocol = BuildState::Protocol::kChunkedIvf;
        bs.router_R = ivf->router_R;
        bs.router_shrink = ivf->router_shrink;
        bs.rep_scales = std::move(ivf->rep_scales);
        bs.rep_codes = std::move(ivf->rep_codes);
        std::cout << "IVF router: "
                  << (bs.router_R ? std::to_string(bs.router_R) +
                                        " sub-centroids per cluster, shrink " +
                                        std::to_string(bs.router_shrink)
                                  : std::string("centroids"))
                  << "\n";
        bs.chunk_B = resolved_B;
        bs.chunk_l = chunk_params.l;
        bs.chunk_k_crypto = chunk_params.k;
        bs.chunk_n = chunk_params.n;
        bs.chunk_s = chunk_params.s;
        bs.chunk_b = chunk_params.b;

        SaveBuildState(state_path, bs);
        std::cout << "Saved build state to " << state_path << "\n";
        const std::string payload_path = MatrixPathForState(state_path);
        SaveMatrixPayload(payload_path, payload);
        std::cout << "Saved payload matrix to " << payload_path << "\n";

        if (!upload_after_build) {
          std::cout << "Build complete; upload skipped by --no-upload.\n";
          return 0;
        }

        timer.Reset();
        int fd = IMPRESS::ConnectTcp(host, port);
        if (fd < 0) throw std::runtime_error("Failed to connect to server");

        IMPRESS::Meta meta = BuildMetaFromState(bs);
        SendUpload(fd, meta, std::move(payload));
        close(fd);
        std::cout << "Upload to server: " << timer.ElapsedMs() << " ms\n";
        std::cout << "Build complete.\n";
      }

    } else if (mode == "load") {
      // Server on this machine: it reads the payload file itself.
      if (state_path.empty())
        throw std::runtime_error("--mode load requires --state for metadata");

      auto bs = LoadBuildState(state_path);
      const std::string file = std::filesystem::absolute(
          payload_path.empty() ? MatrixPathForState(state_path) : payload_path).string();

      Timer timer;
      int fd = IMPRESS::ConnectTcp(host, port);
      if (fd < 0) throw std::runtime_error("Failed to connect to server");
      IMPRESS::SendLoad(fd, BuildMetaFromState(bs), file);
      close(fd);
      std::cout << "Server load of " << file << ": " << timer.ElapsedMs() << " ms\n";
      std::cout << "Load complete.\n";

    } else if (mode == "upload") {
      if (state_path.empty())
        throw std::runtime_error("--mode upload requires --state for metadata");

      auto bs = LoadBuildState(state_path);
      const std::string upload_payload_path =
          payload_path.empty() ? MatrixPathForState(state_path) : payload_path;
      auto payload = LoadMatrixPayload(upload_payload_path, bs.m, bs.n);
      std::cout << "Loaded upload artifact: state=" << state_path
                << " payload=" << upload_payload_path
                << " matrix=" << payload.rows << " x " << payload.cols << "\n";

      Timer timer;
      int fd = IMPRESS::ConnectTcp(host, port);
      if (fd < 0) throw std::runtime_error("Failed to connect to server");

      const auto meta = BuildMetaFromState(bs);
      SendUpload(fd, meta, std::move(payload));
      close(fd);
      std::cout << "Upload to server: " << timer.ElapsedMs() << " ms\n";
      std::cout << "Upload complete.\n";

    } else if (mode == "search") {
      if (state_path.empty())
        throw std::runtime_error("--mode search requires --state");
      if (queries_path.empty())
        throw std::runtime_error("--mode search requires --queries");

      // 1. Load build state
      auto bs = LoadBuildState(state_path);
      if (bs.protocol != BuildState::Protocol::kChunkedIvf) {
        throw std::runtime_error(
            "Only IVF states are supported; rebuild the state from an IVF index "
            "(impress.py prepare states)");
      }
      if (bs.chunk_B == 0) {
        throw std::runtime_error("IVF state is missing chunk_B");
      }
      // One query fetches the routed cluster of every chunk.
      const int n_probe = static_cast<int>(bs.K / bs.chunk_B);
      std::cout << "Loaded state: K=" << bs.K << " D=" << bs.D
                << " M_max=" << bs.M_max << " l=" << bs.l
                << " n=" << bs.n << " s=" << bs.s
                << " n_probe=" << n_probe << " protocol=ivf\n";

      // 2. Reconstruct the client-side cryptographic helper + SecretKey.
      std::unique_ptr<IMPRESS::ChunkedRingMVP> cmvp;
      emvp::SecretKey sk;
      {
        IMPRESS::ChunkedRingConfig cfg;
        cfg.p = bs.p;
        cfg.B = bs.chunk_B;
        cmvp = std::make_unique<IMPRESS::ChunkedRingMVP>(
            cfg, bs.M_max, bs.K, bs.D);
        const auto& chunk_params = cmvp->ChunkParams();
        if (chunk_params.l != bs.chunk_l ||
            chunk_params.k != bs.chunk_k_crypto ||
            chunk_params.n != bs.chunk_n ||
            chunk_params.s != bs.chunk_s ||
            chunk_params.b != bs.chunk_b ||
            chunk_params.s * cmvp->NumChunks() != bs.s ||
            chunk_params.n * cmvp->NumChunks() != bs.n) {
          throw std::runtime_error(
              "Chunked state does not match reconstructed ChunkedRingMVP");
        }
        sk = cmvp->KeyGen(bs.key);
      }

      IMPRESS::QuantParams qp{
          bs.p, IMPRESS::ComputeQueryScale(bs.p, static_cast<int>(bs.D))};

      // 3. Load queries
      int n_queries_total = 0, q_dim = 0;
      auto queries = LoadF32Matrix(queries_path, &n_queries_total, &q_dim);
      if (static_cast<uint32_t>(q_dim) != bs.D)
        throw std::runtime_error("Query dim does not match build dim");
      if (max_queries > 0 && max_queries < n_queries_total)
        n_queries_total = max_queries;

      // 4. Setup the router: the stored centroids, or the IVF sub-centroid router (BuildState::router_R > 0) on the int8 codes
      // (4x less memory traffic than floats), accumulated in double so the
      // plaintext simulation (ivf_index.Router) picks the same clusters. For
      // L2, the squared norms of the sub-centroids and centroids.
      const bool l2 = bs.metric == BuildState::Metric::kL2;
      std::vector<double> rep_norms, centroid_norms;
      if (bs.router_R > 0) {
        if (l2) {
          rep_norms.resize(static_cast<size_t>(bs.K) * bs.router_R);
          for (size_t r = 0; r < rep_norms.size(); ++r) {
            const double scale = bs.rep_scales[r / bs.router_R];
            rep_norms[r] = scale * scale *
                           DotI8(bs.rep_codes.data() + r * bs.D, bs.rep_codes.data() + r * bs.D,
                                 bs.D);
          }
          centroid_norms.resize(bs.K);
          for (uint32_t k = 0; k < bs.K; ++k) {
            const float* c = bs.centroids.data() + static_cast<size_t>(k) * bs.D;
            centroid_norms[k] = DotF(c, c, bs.D);
          }
        }
        std::cout << "IVF router: " << bs.router_R << " sub-centroids per cluster, "
                  << "shrink " << bs.router_shrink << "\n";
      }
      // Sub-centroid router score of cluster k (higher is better).
      auto router_score = [&](const float* q, uint32_t k) {
        double sim_c = DotF(q, bs.centroids.data() + static_cast<size_t>(k) * bs.D, bs.D);
        if (l2) sim_c = 2.0 * sim_c - centroid_norms[k];
        const double scale = bs.rep_scales[k];
        double best_rep = -std::numeric_limits<double>::infinity();
        for (uint32_t r = 0; r < bs.router_R; ++r) {
          const size_t idx = static_cast<size_t>(k) * bs.router_R + r;
          double sim = scale * DotQI8(q, bs.rep_codes.data() + idx * bs.D, bs.D);
          if (l2) sim = 2.0 * sim - rep_norms[idx];
          best_rep = std::max(best_rep, sim);
        }
        return (1.0 - bs.router_shrink) * best_rep + bs.router_shrink * sim_c;
      };
      // IVF: best cluster of every chunk; returns the local slot per chunk.
      auto route_ivf = [&](const std::vector<float>& q) {
        const uint32_t B = bs.chunk_B;
        std::vector<int> slots((bs.K + B - 1) / B, -1);  // last chunk may be short
        if (bs.router_R > 0) {
          const int n_chunks = static_cast<int>(slots.size());
#pragma omp parallel for schedule(static)
          for (int c = 0; c < n_chunks; ++c) {  // chunks are independent
            double best = -std::numeric_limits<double>::infinity();
            for (uint32_t s = 0; s < std::min(B, bs.K - c * B); ++s) {
              const double score = router_score(q.data(), c * B + s);
              if (score > best) {
                best = score;
                slots[c] = static_cast<int>(s);
              }
            }
          }
          return slots;
        }
        for (uint32_t c = 0; c < slots.size(); ++c) {
          float best = std::numeric_limits<float>::infinity();
          for (uint32_t s = 0; s < std::min(B, bs.K - c * B); ++s) {
            const float* cen =
                bs.centroids.data() + static_cast<size_t>(c * B + s) * bs.D;
            float score = 0.0f;  // lower is nearer
            if (bs.metric == BuildState::Metric::kL2) {
              for (uint32_t j = 0; j < bs.D; ++j) {
                const float d = q[j] - cen[j];
                score += d * d;
              }
            } else {
              for (uint32_t j = 0; j < bs.D; ++j) score -= q[j] * cen[j];
            }
            if (score < best) {
              best = score;
              slots[c] = static_cast<int>(s);
            }
          }
        }
        return slots;
      };
      // 5. Optional: load truth for recall measurement
      std::vector<std::vector<int>> qrels;
      const bool use_qrels = measure_recall;
      if (measure_recall && qrels_path.empty()) {
        throw std::runtime_error(
            "--measure-recall requires --qrels; plaintext brute-force truth "
            "is not part of the active search path");
      }
      if (use_qrels) {
        qrels = LoadQrelsInt(qrels_path, n_queries_total);
      }

      if (concurrency > 0) {
        // Throughput run (closed loop): the --max-queries queries are built and
        // encrypted first, so client work does not compete with the server on
        // a shared machine. A reference pass sends each once on one connection
        // (decoded: recall, and a checksum of its response). Then `concurrency`
        // connections each send them round-robin, the next as soon as the
        // previous response arrives, for warmup_s + duration_s; completions in
        // the last duration_s count. Each connection checks its first response
        // to every query against that query's reference checksum (same encrypted
        // query => same answer); checking every 21 MB response would leave the
        // server idle between queries at N = 1.
        struct Built {
          std::vector<emvp::SlsnQuery> queries;
          std::vector<emvp::SlsnAux> aux;
          std::vector<int> probes;
        };
        std::vector<Built> built(n_queries_total);
        for (int qi = 0; qi < n_queries_total; ++qi) {
          std::vector<float> q(queries.begin() + static_cast<size_t>(qi) * q_dim,
                               queries.begin() + static_cast<size_t>(qi + 1) * q_dim);
          const std::vector<int> slots = route_ivf(q);
          for (uint32_t c = 0; c < slots.size(); ++c)
            built[qi].probes.push_back(static_cast<int>(c * bs.chunk_B) + slots[c]);
          auto q_fp = IMPRESS::QuantizeVec(q.data(), q_dim, qp);
          auto [query, aux] = cmvp->CombinedQueryPerChunk(q_fp, slots, q_dim, sk);
          built[qi].queries.push_back(std::move(query));
          built[qi].aux = std::move(aux);
        }
        const uint32_t resp_size = static_cast<uint32_t>(bs.s) * bs.m;
        auto checksum = [](const std::vector<uint32_t>& v) {
          uint64_t a = 0, b = 0;   // sum and position-weighted sum
          for (size_t i = 0; i < v.size(); ++i) {
            a += v[i];
            b += static_cast<uint64_t>(v[i]) * (i + 1);
          }
          return a * 0x9E3779B97F4A7C15ull ^ b;
        };

        // Reference pass.
        std::vector<uint64_t> reference(n_queries_total);
        double recall_sum = 0.0, mrr_sum = 0.0;
        int recall_count = 0;
        {
          int fd = IMPRESS::ConnectTcp(host, port);
          if (fd < 0) throw std::runtime_error("Failed to connect to server");
          IMPRESS::SearchResponse result;
          for (int qi = 0; qi < n_queries_total; ++qi) {
            const Built& b = built[qi];
            SendSearch(fd, 1, b.queries, bs.p);
            RecvResult(fd, resp_size, bs.p, &result);
            reference[qi] = checksum(result.responses);
            std::vector<int32_t> ids, scores;
            for (size_t pi = 0; pi < b.probes.size(); ++pi) {
              const int c = b.probes[pi];
              const std::vector<uint32_t> decoded = cmvp->DecodeChunk(
                  result.responses, static_cast<uint32_t>(pi), b.aux[pi], sk);
              const int32_t* map = bs.id_map_flat.data() + static_cast<size_t>(c) * bs.M_max;
              for (uint32_t row = 0; row < bs.cluster_sizes[c]; ++row) {
                ids.push_back(map[row]);
                scores.push_back(IMPRESS::FpToSignedScore(decoded[row], bs.p));
              }
            }
            const auto ranked = TopKUniqueIdsByScore(ids, scores, k, ScoreOrder::HigherIsBetter);
            if (use_qrels && static_cast<size_t>(qi) < qrels.size() && !qrels[qi].empty()) {
              recall_sum += RecallAtK(ranked, qrels[qi], k);
              mrr_sum += MRRAtK(ranked, qrels[qi], k);
              recall_count++;
            }
          }
          close(fd);
        }

        // Load phase.
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        const auto measure_from = start + std::chrono::duration_cast<Clock::duration>(
                                              std::chrono::duration<double>(warmup_s));
        const auto stop = measure_from + std::chrono::duration_cast<Clock::duration>(
                                             std::chrono::duration<double>(duration_s));
        std::vector<std::vector<double>> latencies(concurrency);
        std::vector<long> mismatches(concurrency, 0), done_total(concurrency, 0);
        std::vector<std::string> errors(concurrency);
        std::vector<std::thread> threads;
        for (int t = 0; t < concurrency; ++t) {
          threads.emplace_back([&, t] {
            try {
              int fd = IMPRESS::ConnectTcp(host, port);
              if (fd < 0) throw std::runtime_error("Failed to connect to server");
              IMPRESS::SearchResponse result;
              std::vector<char> checked(n_queries_total, 0);
              for (long i = t; Clock::now() < stop; i += concurrency) {
                const int qi = static_cast<int>(i % n_queries_total);
                const auto t0 = Clock::now();
                SendSearch(fd, 1, built[qi].queries, bs.p);
                RecvResult(fd, resp_size, bs.p, &result);
                const auto t1 = Clock::now();
                if (!checked[qi]) {
                  checked[qi] = 1;
                  if (checksum(result.responses) != reference[qi]) mismatches[t]++;
                  done_total[t]++;   // responses checked
                }
                if (t1 >= measure_from && t1 < stop) {
                  latencies[t].push_back(
                      std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
              }
              close(fd);
            } catch (const std::exception& ex) {
              errors[t] = ex.what();
            }
          });
        }
        for (auto& th : threads) th.join();
        for (const auto& e : errors)
          if (!e.empty()) throw std::runtime_error("throughput connection failed: " + e);

        std::vector<double> all;
        long total_mismatches = 0;
        for (int t = 0; t < concurrency; ++t) {
          all.insert(all.end(), latencies[t].begin(), latencies[t].end());
          total_mismatches += mismatches[t];
        }
        std::sort(all.begin(), all.end());
        auto pct = [&](double q) {
          return all.empty() ? 0.0 : all[std::min(all.size() - 1,
                                                  static_cast<size_t>(q * all.size()))];
        };
        double mean = 0.0;
        for (double x : all) mean += x;
        mean = all.empty() ? 0.0 : mean / all.size();
        const double qps = all.size() / duration_s;
        const double recall = recall_count ? recall_sum / recall_count : 0.0;
        const double mrr = recall_count ? mrr_sum / recall_count : 0.0;
        std::cout << "Throughput: concurrency=" << concurrency << " qps=" << qps
                  << " completed=" << all.size() << " latency_mean=" << mean
                  << " ms p50=" << pct(0.50) << " ms p95=" << pct(0.95)
                  << " ms p99=" << pct(0.99) << " ms mismatches=" << total_mismatches
                  << " reference_recall=" << recall << "\n";
        if (!metrics_json_path.empty()) {
          std::ofstream out(metrics_json_path);
          out << std::setprecision(10) << "{\n"
              << "  \"mode\": \"throughput\",\n"
              << "  \"concurrency\": " << concurrency << ",\n"
              << "  \"duration_s\": " << duration_s << ",\n"
              << "  \"warmup_s\": " << warmup_s << ",\n"
              << "  \"distinct_queries\": " << n_queries_total << ",\n"
              << "  \"completed\": " << all.size() << ",\n"
              << "  \"qps\": " << qps << ",\n"
              << "  \"latency_mean_ms\": " << mean << ",\n"
              << "  \"latency_p50_ms\": " << pct(0.50) << ",\n"
              << "  \"latency_p95_ms\": " << pct(0.95) << ",\n"
              << "  \"latency_p99_ms\": " << pct(0.99) << ",\n"
              << "  \"latency_max_ms\": " << (all.empty() ? 0.0 : all.back()) << ",\n"
              << "  \"responses_checked\": " << [&] { long n = 0; for (long d : done_total) n += d; return n; }() << ",\n"
              << "  \"mismatches\": " << total_mismatches << ",\n"
              << "  \"reference_recall\": " << recall << ",\n"
              << "  \"reference_mrr\": " << mrr << ",\n"
              << "  \"k\": " << k << "\n}\n";
        }
        if (total_mismatches > 0)
          throw std::runtime_error("responses differ from the reference pass");
        return 0;
      }

      // 6. Connect to server
      int fd = IMPRESS::ConnectTcp(host, port);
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
      // Wire bytes per query (query upload, response download), for modelled
      // network time; computed outside the timed stages.
      double sum_upload_bytes = 0.0;
      double sum_download_bytes = 0.0;
      std::vector<StageTotals> query_stage_totals;
      query_stage_totals.reserve(n_queries_total);
      std::vector<int32_t> result_ids;  // n_queries x k, for --results-out
      IMPRESS::SearchResponse result;   // reused: its buffer persists across queries

      for (int qi = 0; qi < n_queries_total; ++qi) {
        Timer query_timer;
        Timer stage_timer;

        // (a) Copy the pre-normalized query
        std::vector<float> q(queries.begin() + static_cast<size_t>(qi) * q_dim,
                             queries.begin() + static_cast<size_t>(qi + 1) * q_dim);
        const double copy_ms = stage_timer.ElapsedMs();

        // (b) Find probe clusters (one per chunk, in chunk order)
        stage_timer.Reset();
        std::vector<int> probe_clusters;
        const std::vector<int> ivf_slots = route_ivf(q);
        for (uint32_t c = 0; c < ivf_slots.size(); ++c) {
          probe_clusters.push_back(static_cast<int>(c * bs.chunk_B) + ivf_slots[c]);
        }
        int actual_probes = static_cast<int>(probe_clusters.size());
        const double coarse_ms = stage_timer.ElapsedMs();

        // (c) Quantize query
        stage_timer.Reset();
        auto q_fp = IMPRESS::QuantizeVec(q.data(), q_dim, qp);
        const double quantize_ms = stage_timer.ElapsedMs();

        // (d) Build the one query that covers the probed cluster of every chunk
        std::vector<emvp::SlsnQuery> search_queries;
        std::vector<emvp::SlsnAux>   aux_list;
        const double extend_ms = 0.0;  // no query extend on the chunked path

        stage_timer.Reset();
        {
          auto [query, aux_per_chunk] =
              cmvp->CombinedQueryPerChunk(q_fp, ivf_slots, q_dim, sk);
          search_queries.push_back(std::move(query));
          aux_list = std::move(aux_per_chunk);
        }
        const double query_build_ms = stage_timer.ElapsedMs();
        const int sent = static_cast<int>(search_queries.size());

        // (e) Send queries
        stage_timer.Reset();
        SendSearch(fd, sent, search_queries, bs.p);
        const double send_ms = stage_timer.ElapsedMs();

        // (f) Receive responses
        stage_timer.Reset();
        RecvResult(fd, resp_size, bs.p, &result);
        const double recv_ms = stage_timer.ElapsedMs();
        if (result.n_probe != sent) {
          throw std::runtime_error(
              "Server returned a different number of probe responses");
        }

        // (g) Decode and extract scores: probes in parallel, each into its
        // own slice of the candidate arrays (the order of a serial loop).
        stage_timer.Reset();
        std::vector<size_t> cand_offset(static_cast<size_t>(actual_probes) + 1, 0);
        for (int pi = 0; pi < actual_probes; ++pi) {
          cand_offset[pi + 1] = cand_offset[pi] + bs.cluster_sizes[probe_clusters[pi]];
        }
        std::vector<int32_t> candidate_ids(cand_offset[actual_probes]);
        std::vector<int32_t> candidate_scores(cand_offset[actual_probes]);
        std::exception_ptr decode_error;
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (int pi = 0; pi < actual_probes; ++pi) {
          try {
            const int c = probe_clusters[pi];
            // One shared response, decoded per chunk in place.
            const std::vector<uint32_t> decoded = cmvp->DecodeChunk(
                result.responses, static_cast<uint32_t>(pi), aux_list[pi], sk);
            const uint32_t sz = bs.cluster_sizes[c];
            const int32_t* ids = bs.id_map_flat.data() + static_cast<size_t>(c) * bs.M_max;
            const size_t o = cand_offset[pi];
            for (uint32_t row = 0; row < sz; ++row) {
              candidate_ids[o + row] = ids[row];
              candidate_scores[o + row] = IMPRESS::FpToSignedScore(decoded[row], bs.p);
            }
          } catch (...) {
#if defined(_OPENMP)
#pragma omp critical(decode_error)
#endif
            if (!decode_error) decode_error = std::current_exception();
          }
        }
        if (decode_error) std::rethrow_exception(decode_error);
        const double decode_ms = stage_timer.ElapsedMs();

        // (h) Top-k ranking
        stage_timer.Reset();
        auto ranked = TopKUniqueIdsByScore(candidate_ids, candidate_scores, k,
                                           ScoreOrder::HigherIsBetter);
        if (!results_out_path.empty()) {
          for (int r = 0; r < k; ++r) {
            result_ids.push_back(r < static_cast<int>(ranked.size()) ? ranked[r] : -1);
          }
        }
        const double rank_ms = stage_timer.ElapsedMs();

        double query_ms = query_timer.ElapsedMs();
        for (const auto& sq : search_queries) {
          sum_upload_bytes += static_cast<double>(
              IMPRESS::WireBytes(sq.vec.data(), sq.vec.size(), bs.p));
        }
        sum_download_bytes += static_cast<double>(IMPRESS::WireBytes(
            result.responses.data(), result.responses.size(), bs.p));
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
        const StageTotals stage_totals{copy_ms,
                                       coarse_ms,
                                       quantize_ms,
                                       extend_ms,
                                       query_build_ms,
                                       send_ms,
                                       recv_ms,
                                       decode_ms,
                                       rank_ms,
                                       query_ms};
        query_stage_totals.push_back(stage_totals);

        if (qi == n_queries_total - 1 || qi < 3) {
          std::cout << "Query " << qi << ": total=" << query_ms
                    << " ms query_prep=" << QueryPrepMs(stage_totals)
                    << " ms send=" << send_ms
                    << " ms recv=" << recv_ms
                    << " ms decode=" << decode_ms
                    << " ms ranking=" << rank_ms << " ms\n";
        }

        // (i) Recall measurement
        if (use_qrels && static_cast<size_t>(qi) < qrels.size()) {
          const auto& truth = qrels[qi];
          if (!truth.empty()) {
            recall_sum += RecallAtK(ranked, truth, k);
            mrr_sum += MRRAtK(ranked, truth, k);
            recall_count++;
          }
        }
      }

      close(fd);

      if (!results_out_path.empty()) {
        std::ofstream out(results_out_path, std::ios::binary);
        const int32_t header[2] = {n_queries_total, k};
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        out.write(reinterpret_cast<const char*>(result_ids.data()),
                  static_cast<std::streamsize>(result_ids.size() * sizeof(int32_t)));
        if (!out) throw std::runtime_error("Failed writing " + results_out_path);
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
                                  avg_total_ms / denom};
        PrintClientStageTotals("AVG Latency", avg_all);

        std::vector<double> all_total_ms;
        all_total_ms.reserve(query_stage_totals.size());
        for (const auto& st : query_stage_totals) {
          all_total_ms.push_back(st.total_ms);
        }
        const double p95_ms = PercentileMs(all_total_ms, 95.0);
        std::cout << "P95 Latency(ms): p95=" << p95_ms
                  << " samples=" << all_total_ms.size() << "\n";

        // bge.py divides by total queries (len(gt)), not just queries with truth.
        const double recall = recall_sum / denom;
        const double mrr = mrr_sum / denom;
        std::cout << "Recall@" << k << " = " << recall
                  << " (queries with truth: " << recall_count << "/"
                  << n_queries_total << ")\n";
        std::cout << "MRR@" << k << " = " << mrr << "\n";

        if (!metrics_json_path.empty()) {
          std::ofstream out(metrics_json_path);
          if (!out) {
            throw std::runtime_error("Cannot write --metrics-json file: " +
                                     metrics_json_path);
          }
          out << std::setprecision(10)
              << "{\n  \"dim\": " << bs.D
              << ",\n  \"clusters\": " << bs.K
              << ",\n  \"n_probe\": " << n_probe
              << ",\n  \"k\": " << k
              << ",\n  \"num_queries\": " << all_total_ms.size()
              << ",\n  \"queries_with_truth\": " << recall_count
              << ",\n  \"total_avg_ms\": " << avg_all.total_ms
              << ",\n  \"total_p95_ms\": " << p95_ms
              << ",\n  \"query_prep_avg_ms\": " << QueryPrepMs(avg_all)
              << ",\n  \"routing_avg_ms\": " << avg_all.coarse_ms
              << ",\n  \"quantize_avg_ms\": " << avg_all.quantize_ms
              << ",\n  \"query_build_avg_ms\": " << avg_all.query_ms
              << ",\n  \"send_avg_ms\": " << avg_all.send_ms
              << ",\n  \"recv_avg_ms\": " << avg_all.recv_ms
              << ",\n  \"decode_avg_ms\": " << avg_all.decode_ms
              << ",\n  \"ranking_avg_ms\": " << avg_all.rank_ms
              << ",\n  \"upload_bytes_avg\": "
              << sum_upload_bytes / static_cast<double>(n_queries_total)
              << ",\n  \"download_bytes_avg\": "
              << sum_download_bytes / static_cast<double>(n_queries_total)
              << ",\n  \"mrr_at_k\": " << mrr
              << ",\n  \"recall_at_k\": " << recall << "\n}\n";
        }
      }
      std::cout << "Search complete.\n";

    } else {
      throw std::runtime_error("Use --mode build, --mode load, --mode upload, or --mode search");
    }
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }

  return 0;
}
