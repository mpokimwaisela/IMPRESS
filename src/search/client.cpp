#include "artifacts.h"
#include "emvp_adapter.h"
#include "matrix_builder.h"
#include "protocol.h"
#include "quantize.h"

#include "balanced_kmeans.h"
#include "centroid_index.h"
#include "graph_partitioner.h"
#include "hnsw_router.h"
#include "net_utils.h"
#include "search_utils.h"

#include "ring_slsn_mvp.h"
#include "slsn_mvp.h"
#include "mvp/matrix.h"
#include "utils.h"

#include "io_utils.h"
#include "timing_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using IMPRESS::AverageStageTotals;
using IMPRESS::BuildMetaFromState;
using IMPRESS::BuildPlaintextMatrix;
using IMPRESS::BuildState;
using IMPRESS::ClusterStats;
using IMPRESS::ComputeClusterStats;
using IMPRESS::MatrixPathForState;
using IMPRESS::LoadBuildState;
using IMPRESS::LoadDecodeReplayDump;
using IMPRESS::LoadMatrixPayload;
using IMPRESS::MakeSlsnParams;
using IMPRESS::PercentileMs;
using IMPRESS::PrintSizeExpansion;
using IMPRESS::RecvResult;
using IMPRESS::SaveBuildState;
using IMPRESS::SaveDecodeReplayDump;
using IMPRESS::SaveMatrixPayload;
using IMPRESS::SendSearch;
using IMPRESS::SendUpload;
using IMPRESS::SlsnParamsFromState;
using IMPRESS::StageTotals;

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

struct OgpArtifact {
  std::string base_path;
  std::string clusters_path;
  int requested_k = -1;
  std::string overlap;
  int actual_shards = -1;
  int num_points = -1;
};

std::pair<int, int> ReadOgpClustersHeader(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Cannot open OGP clusters file: " + path);
  }
  int actual_shards = 0;
  int num_points = 0;
  if (!(in >> actual_shards >> num_points) ||
      actual_shards <= 0 || num_points <= 0) {
    throw std::runtime_error("Bad OGP clusters header: " + path);
  }
  return {actual_shards, num_points};
}

bool OverlapMatches(const std::string& artifact_overlap,
                    const std::string& requested_overlap) {
  if (requested_overlap.empty()) {
    return true;
  }
  try {
    return std::abs(std::stod(artifact_overlap) -
                    std::stod(requested_overlap)) < 1e-12;
  } catch (const std::exception&) {
    return artifact_overlap == requested_overlap;
  }
}

std::optional<OgpArtifact> ParseOgpClustersFilename(
    const std::filesystem::path& path,
    const std::string& gp_prefix,
    int requested_k_filter,
    const std::string& overlap_filter,
    int actual_shards_filter) {
  const std::filesystem::path prefix_path(gp_prefix);
  const std::string prefix_name = prefix_path.filename().string();
  const std::string filename = path.filename().string();
  const std::string head = prefix_name + ".k=";
  const std::string mid = ".OGP.o=";
  const std::string tail = ".clusters";

  if (filename.rfind(head, 0) != 0 ||
      filename.size() <= head.size() + mid.size() + tail.size() ||
      filename.compare(filename.size() - tail.size(), tail.size(), tail) != 0) {
    return std::nullopt;
  }

  const size_t mid_pos = filename.find(mid, head.size());
  if (mid_pos == std::string::npos) {
    return std::nullopt;
  }
  const std::string k_str =
      filename.substr(head.size(), mid_pos - head.size());
  const std::string overlap =
      filename.substr(mid_pos + mid.size(),
                      filename.size() - tail.size() -
                          (mid_pos + mid.size()));

  int requested_k = -1;
  try {
    requested_k = std::stoi(k_str);
  } catch (const std::exception&) {
    return std::nullopt;
  }
  if (requested_k_filter > 0 && requested_k != requested_k_filter) {
    return std::nullopt;
  }
  if (!OverlapMatches(overlap, overlap_filter)) {
    return std::nullopt;
  }

  auto [actual_shards, num_points] = ReadOgpClustersHeader(path.string());
  if (actual_shards_filter > 0 && actual_shards != actual_shards_filter) {
    return std::nullopt;
  }

  OgpArtifact artifact;
  artifact.clusters_path = path.string();
  artifact.base_path =
      (path.parent_path() /
       filename.substr(0, filename.size() - tail.size())).string();
  artifact.requested_k = requested_k;
  artifact.overlap = overlap;
  artifact.actual_shards = actual_shards;
  artifact.num_points = num_points;
  return artifact;
}

OgpArtifact ResolveOgpArtifact(const std::string& gp_prefix,
                               const std::string& clusters_path,
                               int requested_k_filter,
                               const std::string& overlap_filter,
                               int actual_shards_filter) {
  if (!clusters_path.empty()) {
    auto [actual_shards, num_points] = ReadOgpClustersHeader(clusters_path);
    if (actual_shards_filter > 0 && actual_shards != actual_shards_filter) {
      throw std::runtime_error(
          "--ogp-clusters actual shard count does not match the state");
    }
    OgpArtifact artifact;
    artifact.clusters_path = clusters_path;
    const std::string tail = ".clusters";
    artifact.base_path = clusters_path;
    if (artifact.base_path.size() >= tail.size() &&
        artifact.base_path.compare(artifact.base_path.size() - tail.size(),
                                   tail.size(), tail) == 0) {
      artifact.base_path.resize(artifact.base_path.size() - tail.size());
    }
    artifact.actual_shards = actual_shards;
    artifact.num_points = num_points;
    const std::string filename =
        std::filesystem::path(clusters_path).filename().string();
    const std::string k_marker = ".k=";
    const std::string overlap_marker = ".OGP.o=";
    const size_t k_pos = filename.find(k_marker);
    const size_t overlap_pos = filename.find(overlap_marker);
    if (k_pos != std::string::npos &&
        overlap_pos != std::string::npos &&
        overlap_pos > k_pos + k_marker.size()) {
      try {
        artifact.requested_k = std::stoi(
            filename.substr(k_pos + k_marker.size(),
                            overlap_pos - (k_pos + k_marker.size())));
        artifact.overlap = filename.substr(
            overlap_pos + overlap_marker.size(),
            filename.size() - std::string(".clusters").size() -
                (overlap_pos + overlap_marker.size()));
      } catch (const std::exception&) {
        artifact.requested_k = -1;
        artifact.overlap.clear();
      }
    }
    return artifact;
  }

  if (gp_prefix.empty()) {
    throw std::runtime_error(
        "OGP requires --gp-prefix or --ogp-clusters");
  }

  const std::filesystem::path prefix_path(gp_prefix);
  const std::filesystem::path dir =
      prefix_path.has_parent_path() ? prefix_path.parent_path()
                                    : std::filesystem::path(".");
  std::vector<OgpArtifact> matches;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    auto parsed = ParseOgpClustersFilename(entry.path(), gp_prefix,
                                           requested_k_filter,
                                           overlap_filter,
                                           actual_shards_filter);
    if (parsed.has_value()) {
      matches.push_back(std::move(*parsed));
    }
  }

  std::sort(matches.begin(), matches.end(),
            [](const OgpArtifact& a, const OgpArtifact& b) {
              if (a.actual_shards != b.actual_shards) {
                return a.actual_shards < b.actual_shards;
              }
              return a.clusters_path < b.clusters_path;
            });

  if (matches.empty()) {
    throw std::runtime_error("No matching OGP clusters file found for prefix: " +
                             gp_prefix);
  }
  if (matches.size() > 1) {
    std::string msg =
        "Ambiguous OGP clusters for prefix " + gp_prefix +
        "; pass --ogp-clusters, or use --n-clusters/--overlap as filters. "
        "Matches:";
    for (const auto& m : matches) {
      msg += "\n  " + m.clusters_path +
             " (requested_k=" + std::to_string(m.requested_k) +
             ", overlap=" + m.overlap +
             ", actual_shards=" + std::to_string(m.actual_shards) +
             ", N=" + std::to_string(m.num_points) + ")";
    }
    throw std::runtime_error(msg);
  }
  return matches.front();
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
  std::string state_path = "impress_state.bin";
  std::string payload_path;
  std::string partitioner = "kmeans";
  std::string gp_prefix;
  std::string ogp_clusters_path;
  std::string overlap_str;

  int n_clusters = -1;
  constexpr int n_probe = 1;
  int k = 10;
  int max_queries = -1;
  int max_corpus = -1;
  int voting_neighbors = 60;
  int chunk_B = 0;
  uint32_t prime = 65537;
  int decode_replay_iterations = 100;
  int dump_query_index = 0;
  int dump_probe_index = 0;
  int threads = 0;
  int64_t seed = 42;
  float max_imbalance = 0.05f;
  bool measure_recall = false;
  bool upload_after_build = true;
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
    else if ((arg == "--payload" || arg == "--payload-path") && i + 1 < argc)
                                                          payload_path = argv[++i];
    else if (arg == "--partitioner" && i + 1 < argc)      partitioner = argv[++i];
    else if (arg == "--gp-prefix" && i + 1 < argc)        gp_prefix = argv[++i];
    else if (arg == "--ogp-clusters" && i + 1 < argc)     ogp_clusters_path = argv[++i];
    else if (arg == "--overlap" && i + 1 < argc)          overlap_str = argv[++i];
    else if (arg == "--n-clusters" && i + 1 < argc)       n_clusters = std::stoi(argv[++i]);
    else if (arg == "--k" && i + 1 < argc)                k = std::stoi(argv[++i]);
    else if (arg == "--max-queries" && i + 1 < argc)      max_queries = std::stoi(argv[++i]);
    else if (arg == "--max-corpus" && i + 1 < argc)       max_corpus = std::stoi(argv[++i]);
    else if (arg == "--voting-neighbors" && i + 1 < argc) voting_neighbors = std::stoi(argv[++i]);
    else if (arg == "--chunk-B" && i + 1 < argc)          chunk_B = std::stoi(argv[++i]);
    else if (arg == "--prime" && i + 1 < argc)            prime = static_cast<uint32_t>(std::stoul(argv[++i]));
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
    else if (arg == "--no-upload" || arg == "--build-only") upload_after_build = false;
  }

  try {
    ConfigureOpenMpThreads(threads);
    if (!ogp_clusters_path.empty() && partitioner == "kmeans") {
      partitioner = "ogp";
    }
    if (partitioner != "kmeans" && partitioner != "ogp") {
      throw std::runtime_error("--partitioner must be kmeans or ogp");
    }
    if (prime < 3u || chunk_B < 0) {
      throw std::runtime_error("--prime must be >= 3 and --chunk-B must be >= 0");
    }

    if (mode == "build") {
      if (corpus_path.empty())
        throw std::runtime_error("--mode build requires --corpus");

      if (centroids_out.empty()) {
        auto pos = corpus_path.find_last_of('/');
        std::string dir = (pos != std::string::npos)
                              ? corpus_path.substr(0, pos + 1) : "";
        centroids_out = dir + "impress_centroids.f32";
      }

      std::optional<OgpArtifact> ogp_artifact;
      int effective_max_corpus = max_corpus;
      if (partitioner == "ogp") {
        ogp_artifact = ResolveOgpArtifact(gp_prefix, ogp_clusters_path,
                                          n_clusters, overlap_str, -1);
        if (max_corpus > 0 && max_corpus != ogp_artifact->num_points) {
          throw std::runtime_error(
              "--max-corpus does not match the OGP clusters header; build a "
              "matching partition for that corpus size");
        }
        effective_max_corpus = ogp_artifact->num_points;
        std::cout << "Resolved OGP artifact: " << ogp_artifact->clusters_path
                  << " requested_k=" << ogp_artifact->requested_k
                  << " overlap=" << ogp_artifact->overlap
                  << " actual_shards=" << ogp_artifact->actual_shards
                  << " N=" << ogp_artifact->num_points << "\n";
      }

      // 1. Load corpus
      int n_samples = 0, dim = 0;
      auto corpus = LoadF32Matrix(corpus_path, &n_samples, &dim,
                                  effective_max_corpus);

      if (partitioner == "ogp") {
        OverlappingClusters oc =
            OverlappingClusters::LoadFromFile(ogp_artifact->clusters_path,
                                              n_samples);
        n_clusters = oc.num_clusters();

        std::cout << "Loaded OGP clusters: requested_k="
                  << ogp_artifact->requested_k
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

      } else {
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

      // 4. Build IMPRESS matrix (input vectors are assumed pre-normalized)
      timer.Reset();
      IMPRESS::QuantParams qp = IMPRESS::DefaultQuantParams(dim);
      std::cout << "Quantization: p=" << qp.p << " S=" << qp.scale << "\n";

      auto matrix = IMPRESS::BuildMatrix(
          corpus.data(), n_samples, dim, n_clusters, assignments, qp);
      std::cout << "IMPRESS matrix: " << matrix.M_max << " x ("
                << matrix.K << " * " << matrix.D << ")\n";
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

      // 5. Derive EMVP parameters
      const uint32_t K = matrix.K;
      const uint32_t D = matrix.D;
      const uint32_t M_max = matrix.M_max;
      const uint32_t KD = K * D;
      auto derived = emvp::GetSlsnParams(128.0, 1.25, KD, M_max);
      std::cout << "EMVP params: l=" << derived.l << " k=" << derived.k
                << " n=" << derived.n << " s=" << derived.s
                << " b=" << derived.b << " m=" << derived.m << "\n";

      // 6. Build the plaintext matrix. This reuses the IMPRESS buffer directly
      // when derived.l == K*D.
      emvp::Matrix plaintext_matrix =
          BuildPlaintextMatrix(std::move(matrix), derived.l);

      // 7. EMVP: KeyGen + matrix payload generation
      timer.Reset();
      emvp::SlsnParams params = MakeSlsnParams(qp.p, derived);
      emvp::RingSlsnMVP mvp(params);
      emvp::SecretKey sk = mvp.KeyGen(seed);
      auto tdm_mask = mvp.GenerateTDM(sk);
      auto payload = mvp.Encode(sk, plaintext_matrix, tdm_mask);
      std::cout << "EMVP payload generation: " << timer.ElapsedMs() << " ms\n";

      PrintSizeExpansion(std::cout, n_samples, dim, KD, M_max, payload);

      // 8. Save build state
      BuildState bs;
      bs.seed = seed;
      bs.p = qp.p;  bs.m = derived.m;  bs.n = derived.n;
      bs.l = derived.l;  bs.k_crypto = derived.k;
      bs.s = derived.s;  bs.b = derived.b;
      bs.K = K;  bs.D = D;  bs.M_max = M_max;
      bs.cluster_sizes = std::move(matrix.cluster_sizes);
      bs.id_map_flat = std::move(matrix.id_map_flat);
      bs.centroids = centroid_index.centroids();
      SaveBuildState(state_path, bs);
      std::cout << "Saved build state to " << state_path << "\n";
      const std::string payload_path = MatrixPathForState(state_path);
      SaveMatrixPayload(payload_path, payload);
      std::cout << "Saved payload matrix to " << payload_path << "\n";

      if (!upload_after_build) {
        std::cout << "Build complete; upload skipped by --no-upload.\n";
        return 0;
      }

      // 9. Upload to server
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
      if (bs.protocol == BuildState::Protocol::kChunked) {
        throw std::runtime_error(
            "decode-replay currently supports only unchunked states");
      }
      emvp::SlsnParams params = SlsnParamsFromState(bs);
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
      const bool chunked_state =
          bs.protocol == BuildState::Protocol::kChunked;
      std::cout << "Loaded state: K=" << bs.K << " D=" << bs.D
                << " M_max=" << bs.M_max << " l=" << bs.l
                << " n=" << bs.n << " s=" << bs.s
                << " protocol=" << (chunked_state ? "chunked" : "unchunked")
                << "\n";

      // 2. Reconstruct the client-side cryptographic helper + SecretKey.
      std::unique_ptr<emvp::RingSlsnMVP> mvp;
      std::unique_ptr<IMPRESS::ChunkedRingMVP> cmvp;
      emvp::SecretKey sk;
      if (chunked_state) {
        if (bs.chunk_B == 0) {
          throw std::runtime_error("Chunked state is missing chunk_B");
        }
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
      } else {
        emvp::SlsnParams params = SlsnParamsFromState(bs);
        mvp = std::make_unique<emvp::RingSlsnMVP>(params);
        sk = mvp->KeyGen(bs.seed);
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

      // 4. Setup router.
      std::unique_ptr<CentroidIndex> centroid_index;
      std::unique_ptr<HnswRouter> ogp_router;
      if (chunked_state) {
        OgpArtifact ogp_artifact =
            ResolveOgpArtifact(gp_prefix, ogp_clusters_path, n_clusters,
                               overlap_str, static_cast<int>(bs.K));
        std::cout << "Resolved OGP router artifact: "
                  << ogp_artifact.clusters_path
                  << " actual_shards=" << ogp_artifact.actual_shards
                  << " N=" << ogp_artifact.num_points << "\n";
        const std::string& base = ogp_artifact.base_path;
        ogp_router = std::make_unique<HnswRouter>(
            base + ".routing.hnsw",
            base + ".routing.hnsw.routing_index_partition",
            static_cast<int>(bs.D),
            voting_neighbors);
        if (static_cast<uint32_t>(ogp_router->num_clusters()) != bs.K) {
          throw std::runtime_error("OGP router shard count does not match state");
        }
      } else {
        centroid_index = std::make_unique<CentroidIndex>(
            static_cast<int>(bs.K), static_cast<int>(bs.D));
        centroid_index->SetCentroids(bs.centroids);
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
        std::vector<int> probe_clusters = chunked_state
            ? ogp_router->Search(q, n_probe)
            : centroid_index->Search(q, n_probe);
        int actual_probes = static_cast<int>(probe_clusters.size());
        const double coarse_ms = stage_timer.ElapsedMs();

        // (c) Quantize query
        stage_timer.Reset();
        auto q_fp = IMPRESS::QuantizeVec(q.data(), q_dim, qp);
        const double quantize_ms = stage_timer.ElapsedMs();

        // (d) Build queries for each probed cluster
        std::vector<std::vector<uint32_t>> extended_queries;
        extended_queries.reserve(actual_probes);
        std::vector<emvp::SlsnQuery> search_queries;
        std::vector<emvp::SlsnAux>   aux_list;
        search_queries.reserve(actual_probes);
        aux_list.reserve(actual_probes);
        double extend_ms = 0.0;
        double query_build_ms = 0.0;
        double query_eval_mask_ms = 0.0;
        double query_dual_matvec_ms = 0.0;

        stage_timer.Reset();
        if (chunked_state) {
          for (int c : probe_clusters) {
            auto [query, aux] = cmvp->CombinedQuery(q_fp, c, q_dim, sk);
            search_queries.push_back(std::move(query));
            aux_list.push_back(std::move(aux));
          }
        } else {
          for (int c : probe_clusters) {
            stage_timer.Reset();
            extended_queries.push_back(
                IMPRESS::BuildExtendedQuery(q_fp, c, q_dim, bs.l));
            extend_ms += stage_timer.ElapsedMs();
          }
          stage_timer.Reset();
          for (auto& ext : extended_queries) {
            auto [query, aux] = mvp->Query(sk, ext);
            search_queries.push_back(std::move(query));
            aux_list.push_back(std::move(aux));
          }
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

        // (g) Decode and extract scores — one Decode per probe
        stage_timer.Reset();
        std::vector<int32_t> candidate_ids;
        std::vector<int32_t> candidate_scores;
        const size_t candidate_reserve =
            static_cast<size_t>(actual_probes) * bs.M_max;
        candidate_ids.reserve(candidate_reserve);
        candidate_scores.reserve(candidate_reserve);
        double decode_core_ms = 0.0;
        double decode_extract_ms = 0.0;
        for (int pi = 0; pi < actual_probes; ++pi) {
          const uint32_t* resp_ptr = result.ResponseData(pi);
          std::vector<uint32_t> response_pi(resp_ptr,
                                            resp_ptr + result.resp_size);
          Timer decode_probe_timer;
          const int c = probe_clusters[pi];
          std::vector<uint32_t> decoded = chunked_state
              ? cmvp->Decode(response_pi, c, aux_list[pi], sk)
              : mvp->Decode(sk, response_pi, aux_list[pi]);
          decode_core_ms += decode_probe_timer.ElapsedMs();

          Timer extract_probe_timer;
          const uint32_t sz = bs.cluster_sizes[c];
          for (uint32_t row = 0; row < sz; ++row) {
            int32_t orig_id =
                bs.id_map_flat[static_cast<size_t>(c) * bs.M_max + row];
            candidate_ids.push_back(orig_id);
            candidate_scores.push_back(
                IMPRESS::FpToSignedScore(decoded[row], bs.p));
          }
          decode_extract_ms += extract_probe_timer.ElapsedMs();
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
        avg_query_eval_mask_ms += query_eval_mask_ms;
        avg_query_dual_matvec_ms += query_dual_matvec_ms;
        avg_decode_core_ms += decode_core_ms;
        avg_decode_extract_ms += decode_extract_ms;
        const StageTotals stage_totals{copy_ms,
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
                                       decode_extract_ms};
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
        PrintClientStageTotals("Average", avg_all);

        const size_t steady_begin = query_stage_totals.size() > 1u ? 1u : 0u;
        const StageTotals avg_steady =
            AverageStageTotals(query_stage_totals, steady_begin);
        PrintClientStageTotals("Steady-state average", avg_steady);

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
