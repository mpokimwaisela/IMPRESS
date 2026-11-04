#include "artifacts.h"
#include "emvp_adapter.h"
#include "matrix_builder.h"
#include "protocol.h"
#include "quantize.h"

#include "graph_partitioner.h"
#include "hnsw_router.h"
#include "net_utils.h"
#include "search_utils.h"

#include "ring_slsn_mvp.h"
#include "slsn_mvp.h"
#include "mvp/matrix.h"
#include "utils.h"

#include "io_utils.h"
#include "cli_utils.h"
#include "timing_utils.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace {

using IMPRESS::ConfigureOpenMpThreads;

using IMPRESS::BuildMetaFromState;
using IMPRESS::BuildState;
using IMPRESS::ClusterStats;
using IMPRESS::ComputeClusterStats;
using IMPRESS::MatrixPathForState;
using IMPRESS::LoadBuildState;
using IMPRESS::LoadMatrixPayload;
using IMPRESS::OgpArtifact;
using IMPRESS::PercentileMs;
using IMPRESS::ResolveOgpArtifact;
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
  std::string gp_prefix;
  std::string ogp_clusters_path;
  std::string overlap_str;

  int n_clusters = -1;
  int n_probe = 1;
  int k = 10;
  int max_queries = -1;
  int max_corpus = -1;
  int voting_neighbors = 60;
  HnswMetric router_metric = HnswMetric::kInnerProduct;  // ip; pass l2 for deep1b
  int chunk_B = 0;
  uint32_t prime = 65537;
  int threads = 0;
  int64_t seed = 42;
  bool measure_recall = false;
  bool upload_after_build = true;
  std::string metrics_json_path;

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
    else if (arg == "--gp-prefix" && i + 1 < argc)        gp_prefix = argv[++i];
    else if (arg == "--ogp-clusters" && i + 1 < argc)     ogp_clusters_path = argv[++i];
    else if (arg == "--overlap" && i + 1 < argc)          overlap_str = argv[++i];
    else if (arg == "--n-clusters" && i + 1 < argc)       n_clusters = std::stoi(argv[++i]);
    else if (arg == "--k" && i + 1 < argc)                k = std::stoi(argv[++i]);
    else if (arg == "--max-queries" && i + 1 < argc)      max_queries = std::stoi(argv[++i]);
    else if (arg == "--max-corpus" && i + 1 < argc)       max_corpus = std::stoi(argv[++i]);
    else if (arg == "--voting-neighbors" && i + 1 < argc) voting_neighbors = std::stoi(argv[++i]);
    else if (arg == "--n-probe" && i + 1 < argc)          n_probe = std::stoi(argv[++i]);
    else if (arg == "--router-metric" && i + 1 < argc)    router_metric = ParseHnswMetric(argv[++i]);
    else if (arg == "--chunk-B" && i + 1 < argc)          chunk_B = std::stoi(argv[++i]);
    else if (arg == "--prime" && i + 1 < argc)            prime = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (arg == "--threads" && i + 1 < argc)          threads = std::stoi(argv[++i]);
    else if (arg == "--seed" && i + 1 < argc)             seed = std::stoll(argv[++i]);
    else if (arg == "--measure-recall")                    measure_recall = true;
    else if (arg == "--metrics-json" && i + 1 < argc)     metrics_json_path = argv[++i];
    else if (arg == "--no-upload" || arg == "--build-only") upload_after_build = false;
  }

  try {
    ConfigureOpenMpThreads(threads);
    if (prime < 3u || chunk_B < 0) {
      throw std::runtime_error("--prime must be >= 3 and --chunk-B must be >= 0");
    }

    if (mode == "build") {
      if (corpus_path.empty())
        throw std::runtime_error("--mode build requires --corpus");

      OgpArtifact ogp_artifact =
          ResolveOgpArtifact(gp_prefix, ogp_clusters_path,
                             n_clusters, overlap_str, -1);
      if (max_corpus > 0 && max_corpus != ogp_artifact.num_points) {
        throw std::runtime_error(
            "--max-corpus does not match the OGP clusters header; build a "
            "matching partition for that corpus size");
      }
      const int effective_max_corpus = ogp_artifact.num_points;
      std::cout << "Resolved OGP artifact: " << ogp_artifact.clusters_path
                << " requested_k=" << ogp_artifact.requested_k
                << " overlap=" << ogp_artifact.overlap
                << " actual_shards=" << ogp_artifact.actual_shards
                << " N=" << ogp_artifact.num_points << "\n";

      // 1. Load corpus
      int n_samples = 0, dim = 0;
      auto corpus = LoadF32Matrix(corpus_path, &n_samples, &dim,
                                  effective_max_corpus);

      {
        OverlappingClusters oc =
            OverlappingClusters::LoadFromFile(ogp_artifact.clusters_path,
                                              n_samples);
        n_clusters = oc.num_clusters();

        std::cout << "Loaded OGP clusters: requested_k="
                  << ogp_artifact.requested_k
                  << " actual_shards=" << n_clusters
                  << " total_assignments=" << oc.total_assignments()
                  << " duplication="
                  << (static_cast<double>(oc.total_assignments()) /
                      static_cast<double>(n_samples))
                  << "\n";
        std::cout << "Corpus: " << n_samples << " x " << dim
                  << "  Partitioner: ogp"
                  << "  Clusters: " << n_clusters << "\n";

        Timer timer;
        IMPRESS::QuantParams qp{
            prime, IMPRESS::ComputeSafeScale(prime, dim)};
        std::cout << "Quantization: p=" << qp.p << " S=" << qp.scale << "\n";

        auto matrix = IMPRESS::BuildMatrixFromClusters(
            corpus.data(), n_samples, dim, oc.clusters(), qp);
        std::vector<float>().swap(corpus);
        oc = OverlappingClusters{};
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
        const uint32_t resolved_B = chunk_B > 0
            ? static_cast<uint32_t>(chunk_B)
            : IMPRESS::PickChunkB(qp.p, D, K, M_max);
        if (chunk_B == 0) {
          std::cout << "Auto-picked chunk B=" << resolved_B << "\n";
        }

        IMPRESS::ChunkedRingConfig cfg;
        cfg.p = qp.p;
        cfg.B = resolved_B;
        IMPRESS::ChunkedRingMVP cmvp(cfg, M_max, K, D);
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
        emvp::SecretKey sk = cmvp.KeyGen(seed);
        cmvp.Encode(std::move(matrix), sk);
        std::cout << "Chunked EMVP payload generation: "
                  << timer.ElapsedMs() << " ms\n";

        const emvp::Matrix& payload = cmvp.CombinedPayload();
        PrintSizeExpansion(std::cout, n_samples, dim, KD, M_max, payload);

        BuildState bs;
        bs.seed = seed;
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
        bs.centroids.assign(static_cast<size_t>(K) * D, 0.0f);
        bs.protocol = BuildState::Protocol::kChunked;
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
        SendUpload(fd, meta, payload);
        close(fd);
        std::cout << "Upload to server: " << timer.ElapsedMs() << " ms\n";
        std::cout << "Build complete.\n";
      }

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
      SendUpload(fd, meta, payload);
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
      if (n_probe <= 0 || static_cast<uint32_t>(n_probe) > bs.K) {
        throw std::runtime_error(
            "--n-probe must be between 1 and the number of shards (" +
            std::to_string(bs.K) + ")");
      }
      const bool chunked_state =
          bs.protocol == BuildState::Protocol::kChunked;
      std::cout << "Loaded state: K=" << bs.K << " D=" << bs.D
                << " M_max=" << bs.M_max << " l=" << bs.l
                << " n=" << bs.n << " s=" << bs.s
                << " n_probe=" << n_probe
                << " protocol=" << (chunked_state ? "chunked" : "unchunked")
                << "\n";

      // 2. Reconstruct the client-side cryptographic helper + SecretKey.
      //    Only chunked (OGP) states are supported.
      if (!chunked_state) {
        throw std::runtime_error(
            "Only chunked (OGP) states are supported; rebuild the index with "
            "OGP");
      }
      if (bs.chunk_B == 0) {
        throw std::runtime_error("Chunked state is missing chunk_B");
      }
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
        sk = cmvp->KeyGen(bs.seed);
      }

      IMPRESS::QuantParams qp{
          bs.p, IMPRESS::ComputeSafeScale(bs.p, static_cast<int>(bs.D))};

      // 3. Load queries
      int n_queries_total = 0, q_dim = 0;
      auto queries = LoadF32Matrix(queries_path, &n_queries_total, &q_dim);
      if (static_cast<uint32_t>(q_dim) != bs.D)
        throw std::runtime_error("Query dim does not match build dim");
      if (max_queries > 0 && max_queries < n_queries_total)
        n_queries_total = max_queries;

      // 4. Setup OGP router.
      std::unique_ptr<HnswRouter> ogp_router;
      {
        OgpArtifact ogp_artifact =
            ResolveOgpArtifact(gp_prefix, ogp_clusters_path, n_clusters,
                               overlap_str, static_cast<int>(bs.K));
        std::cout << "Resolved OGP router artifact: "
                  << ogp_artifact.clusters_path
                  << " actual_shards=" << ogp_artifact.actual_shards
                  << " N=" << ogp_artifact.num_points << "\n";
        ogp_router = std::make_unique<HnswRouter>(
            ogp_artifact.hnsw_path(),
            ogp_artifact.routing_partition_path(),
            static_cast<int>(bs.D),
            voting_neighbors,
            /*ef_search=*/200,
            router_metric);
        if (static_cast<uint32_t>(ogp_router->num_clusters()) != bs.K) {
          throw std::runtime_error("OGP router shard count does not match state");
        }
      }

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
      std::vector<StageTotals> query_stage_totals;
      query_stage_totals.reserve(n_queries_total);

      for (int qi = 0; qi < n_queries_total; ++qi) {
        Timer query_timer;
        Timer stage_timer;

        // (a) Copy the pre-normalized query
        std::vector<float> q(queries.begin() + static_cast<size_t>(qi) * q_dim,
                             queries.begin() + static_cast<size_t>(qi + 1) * q_dim);
        const double copy_ms = stage_timer.ElapsedMs();

        // (b) Find probe clusters
        stage_timer.Reset();
        std::vector<int> probe_clusters = ogp_router->Search(q, n_probe);
        int actual_probes = static_cast<int>(probe_clusters.size());
        const double coarse_ms = stage_timer.ElapsedMs();

        // (c) Quantize query
        stage_timer.Reset();
        auto q_fp = IMPRESS::QuantizeVec(q.data(), q_dim, qp);
        const double quantize_ms = stage_timer.ElapsedMs();

        // (d) Build queries for each probed cluster
        std::vector<emvp::SlsnQuery> search_queries;
        std::vector<emvp::SlsnAux>   aux_list;
        search_queries.reserve(actual_probes);
        aux_list.reserve(actual_probes);
        const double extend_ms = 0.0;  // OGP/chunked path does no query extend
        double query_build_ms = 0.0;

        stage_timer.Reset();
        for (int c : probe_clusters) {
          auto [query, aux] = cmvp->CombinedQuery(q_fp, c, q_dim, sk);
          search_queries.push_back(std::move(query));
          aux_list.push_back(std::move(aux));
        }
        query_build_ms += stage_timer.ElapsedMs();

        // (e) Send queries
        stage_timer.Reset();
        SendSearch(fd, actual_probes, search_queries);
        const double send_ms = stage_timer.ElapsedMs();

        // (f) Receive responses
        stage_timer.Reset();
        auto result = RecvResult(fd, resp_size);
        const double recv_ms = stage_timer.ElapsedMs();
        if (result.n_probe != actual_probes) {
          throw std::runtime_error(
              "Server returned a different number of probe responses");
        }

        // (g) Decode and extract scores — one Decode per probe
        stage_timer.Reset();
        std::vector<int32_t> candidate_ids;
        std::vector<int32_t> candidate_scores;
        const size_t candidate_reserve =
            static_cast<size_t>(actual_probes) * bs.M_max;
        candidate_ids.reserve(candidate_reserve);
        candidate_scores.reserve(candidate_reserve);
        for (int pi = 0; pi < actual_probes; ++pi) {
          const uint32_t* resp_ptr = result.ResponseData(pi);
          std::vector<uint32_t> response_pi(resp_ptr,
                                            resp_ptr + result.resp_size);
          const int c = probe_clusters[pi];
          std::vector<uint32_t> decoded =
              cmvp->Decode(response_pi, c, aux_list[pi], sk);

          const uint32_t sz = bs.cluster_sizes[c];
          for (uint32_t row = 0; row < sz; ++row) {
            int32_t orig_id =
                bs.id_map_flat[static_cast<size_t>(c) * bs.M_max + row];
            candidate_ids.push_back(orig_id);
            candidate_scores.push_back(
                IMPRESS::FpToSignedScore(decoded[row], bs.p));
          }
        }
        const double decode_ms = stage_timer.ElapsedMs();

        // (h) Top-k ranking
        stage_timer.Reset();
        auto ranked = TopKUniqueIdsByScore(candidate_ids, candidate_scores, k,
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
              << ",\n  \"mrr_at_k\": " << mrr
              << ",\n  \"recall_at_k\": " << recall << "\n}\n";
        }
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
