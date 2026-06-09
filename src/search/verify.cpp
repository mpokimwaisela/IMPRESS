#include "emvp_adapter.h"
#include "matrix_builder.h"
#include "quantize.h"

#include "balanced_kmeans.h"
#include "centroid_index.h"
#include "graph_partitioner.h"
#include "hnsw_router.h"
#include "search_utils.h"

#include "ring_slsn_mvp.h"
#include "slsn_mvp.h"
#include "mvp/matrix.h"
#include "utils.h"

#include "io_utils.h"
#include "timing_utils.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string GetArg(int argc, char** argv, const std::string& key, const std::string& def) {
  for (int i = 1; i + 1 < argc; ++i)
    if (argv[i] == key) return argv[i + 1];
  return def;
}

// c = ceil-pow2(sqrt(N / D)).
// At n_probe=1 this balances upload (c*D) against ranking (N/c) and lands
// just above the s=1 -> s=2 crossover for EMVP at MSMARCO scale.
int CeilPow2SqrtNOverD(int n_samples, int dim) {
  if (n_samples <= 1 || dim <= 0) return 1;
  const double s = std::sqrt(static_cast<double>(n_samples) /
                             static_cast<double>(dim));
  int target = static_cast<int>(std::ceil(s));
  if (target < 1) target = 1;
  int p = 1;
  while (p < target) p <<= 1;
  return p;
}

// Find files whose name is exactly `<stem>.k=<int>` + `suffix` in the directory
// of `gp_prefix`. Returns sorted (k, path) pairs. Used to make --n-clusters
// optional for graph/ogp: when only one variant exists on disk, auto-pick.
std::vector<std::pair<int, std::filesystem::path>> DiscoverGPK(
    const std::string& gp_prefix, const std::string& suffix) {
  namespace fs = std::filesystem;
  fs::path p(gp_prefix);
  fs::path dir = p.parent_path();
  if (dir.empty()) dir = ".";
  const std::string stem = p.filename().string();
  const std::string head = stem + ".k=";
  std::vector<std::pair<int, fs::path>> out;
  if (!fs::exists(dir)) return out;
  for (const auto& entry : fs::directory_iterator(dir)) {
    const std::string name = entry.path().filename().string();
    if (name.rfind(head, 0) != 0) continue;
    if (name.size() < head.size() + suffix.size() + 1) continue;
    if (name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
      continue;
    const std::string k_str =
        name.substr(head.size(), name.size() - head.size() - suffix.size());
    if (k_str.empty() ||
        !std::all_of(k_str.begin(), k_str.end(),
                     [](unsigned char c) { return std::isdigit(c); })) {
      continue;
    }
    out.emplace_back(std::stoi(k_str), entry.path());
  }
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  // Flush cout after every << so progress shows up live when piped through
  // tee / redirected to a file. Without this, "\n" stays block-buffered and
  // nothing appears until the buffer fills (~8 KB).
  std::cout << std::unitbuf;
  std::cerr << std::unitbuf;

  std::string corpus_path  = GetArg(argc, argv, "--corpus", "");
  std::string queries_path = GetArg(argc, argv, "--queries", "");
  std::string qrels_path   = GetArg(argc, argv, "--qrels", "");
  int n_clusters   = std::stoi(GetArg(argc, argv, "--n-clusters", "-1"));
  int k            = std::stoi(GetArg(argc, argv, "--k", "10"));
  int mrr_k        = std::stoi(GetArg(argc, argv, "--mrr-k", "10"));
  int max_corpus   = std::stoi(GetArg(argc, argv, "--max-corpus", "500"));
  int max_queries  = std::stoi(GetArg(argc, argv, "--max-queries", "5"));
  int64_t seed     = std::stoll(GetArg(argc, argv, "--seed", "42"));
  std::string partitioner = GetArg(argc, argv, "--partitioner", "kmeans");
  std::string gp_prefix   = GetArg(argc, argv, "--gp-prefix", "");
  int voting_neighbors    = std::stoi(GetArg(argc, argv, "--voting-neighbors", "60"));
  int n_probe             = std::stoi(GetArg(argc, argv, "--n-probe", "4"));
  // Router metric; must match the gp-ann build: ip for ms_marco/tripclick,
  // l2 for deep1b-*.
  HnswMetric router_metric =
      ParseHnswMetric(GetArg(argc, argv, "--router-metric", "ip"));
  const std::string vote_str = GetArg(argc, argv, "--vote", "min");
  VoteMode vote_mode = ParseVoteMode(vote_str);
  double alpha = std::stod(GetArg(argc, argv, "--alpha", "1"));
  double beta = std::stod(GetArg(argc, argv, "--beta", "1"));
  std::string overlap_str = GetArg(argc, argv, "--overlap", "");
  uint32_t prime  = static_cast<uint32_t>(
      std::stoul(GetArg(argc, argv, "--prime", "65537")));
  // 0 (the default) means auto-pick: largest power-of-2 B in [1, prev_pow2(K)]
  // that satisfies the chunk's EMVP NTT divisibility for the given prime.
  int chunk_B     = std::stoi(GetArg(argc, argv, "--chunk-B", "0"));

  if (corpus_path.empty() || queries_path.empty()) {
    std::cerr << "Usage: IMPRESS_verify --corpus <path> --queries <path> "
              << "[--qrels <path>] [--n-clusters N] [--k N] "
              << "[--mrr-k N] [--max-corpus N] [--max-queries N] [--seed N] "
              << "[--partitioner kmeans|graph|ogp] [--gp-prefix PATH] "
              << "[--n-probe N] "
              << "[--voting-neighbors N] [--prime P] [--chunk-B N] "
              << "[--router-metric ip|l2] "
              << "[--vote min|freq|weighted|weighted-norm|combined] "
              << "[--alpha F] [--beta F]\n";
    return 1;
  }
  if (prime < 3u || chunk_B < 0 || n_probe <= 0) {
    std::cerr << "--prime must be >= 3, --chunk-B must be >= 0 (0 = auto), "
              << "and --n-probe must be > 0\n";
    return 1;
  }

  if (partitioner != "kmeans" && partitioner != "graph" &&
      partitioner != "ogp") {
    std::cerr << "Unknown --partitioner: " << partitioner
              << " (expected kmeans|graph|ogp)\n";
    return 1;
  }
  if ((partitioner == "graph" || partitioner == "ogp") && gp_prefix.empty()) {
    std::cerr << "--partitioner " << partitioner
              << " requires --gp-prefix <output-prefix> "
              << "(same one passed to BuildGPIndex)\n";
    return 1;
  }
  if (partitioner == "ogp" && overlap_str.empty()) {
    std::cerr << "--partitioner ogp requires --overlap <F> (same F passed to "
              << "BuildGPIndex --overlap)\n";
    return 1;
  }

  // 1. Load data
  int n_samples = 0, dim = 0, n_queries = 0, q_dim = 0;
  auto corpus  = LoadF32Matrix(corpus_path, &n_samples, &dim, max_corpus);
  auto queries = LoadF32Matrix(queries_path, &n_queries, &q_dim, max_queries);

  if (q_dim != dim) {
    std::cerr << "Dimension mismatch: corpus=" << dim << " queries=" << q_dim << "\n";
    return 1;
  }

  std::vector<std::vector<int>> qrels;
  const bool use_qrels = !qrels_path.empty();
  if (use_qrels) qrels = LoadQrelsInt(qrels_path, n_queries);
  const int rank_k = std::max(k, use_qrels ? mrr_k : k);

  if (n_clusters <= 0 && partitioner == "kmeans") {
    n_clusters = CeilPow2SqrtNOverD(n_samples, dim);
  }

  // 2. Partitioning + router. Three paths:
  //    kmeans -> BalancedKMeans + CentroidIndex (centroid brute-force).
  //    graph  -> load GP assignments + HNSW router from gp-ann artifacts.
  //    ogp    -> load OGP clusters (overlap >0, points may live in multiple
  //              shards) + HNSW router. Skips boundary-duplicate padding since
  //              OGP already duplicates boundary points natively.
  Timer timer;
  std::vector<int> assignments;              // kmeans/graph paths only
  std::vector<std::vector<int>> ogp_clusters;  // ogp path only
  std::vector<float> centroids;  // [n_clusters * dim], used by boundary-dup fill
  std::function<std::vector<int>(const std::vector<float>&)> route;
  double train_ms = 0.0;

  if (partitioner == "kmeans") {
    BalancedKMeansOptions bk_opts;
    bk_opts.seed = seed;
    BalancedKMeansResult bk =
        BalancedKMeans(corpus, n_samples, dim, n_clusters, bk_opts);
    train_ms = timer.ElapsedMs();
    assignments = std::move(bk.assignments);
    centroids = bk.centroids;
    auto quantizer = std::make_shared<CentroidIndex>(n_clusters, dim);
    quantizer->SetCentroids(bk.centroids);
    std::cout << "Balanced k-means: clusters=" << n_clusters
              << " cap=" << bk.max_cluster_size
              << " train=" << train_ms << " ms\n";
    route = [quantizer, n_probe](const std::vector<float>& q) {
      return quantizer->Search(q, n_probe);
    };
  } else if (partitioner == "graph") {
    if (n_clusters <= 0) {
      auto cands = DiscoverGPK(gp_prefix, ".GP.assignments");
      if (cands.empty()) {
        std::cerr << "No GP index found at " << gp_prefix
                  << ".k=*.GP.assignments\n";
        return 1;
      }
      if (cands.size() > 1) {
        std::cerr << "Multiple GP indexes under " << gp_prefix
                  << "; pass --n-clusters to disambiguate. Found:";
        for (auto& c : cands) std::cerr << " k=" << c.first;
        std::cerr << "\n";
        return 1;
      }
      n_clusters = cands.front().first;
    }
    const std::string k_suffix = ".k=" + std::to_string(n_clusters) + ".GP";
    const std::string assignments_file = gp_prefix + k_suffix + ".assignments";
    const std::string hnsw_file = gp_prefix + k_suffix + ".routing.hnsw";
    const std::string routing_partition_file =
        hnsw_file + ".routing_index_partition";

    auto gp = GraphPartitionAssignments::LoadFromFile(assignments_file,
                                                      n_samples);
    if (gp.num_clusters() != n_clusters) {
      std::cerr << "GP assignments num_clusters=" << gp.num_clusters()
                << " does not match k=" << n_clusters << " from filename\n";
      return 1;
    }
    assignments = gp.assignments();

    // Compute centroids from the partition (mean of each cluster's vectors).
    // Used only by boundary-duplicate fill; the router itself uses HNSW.
    centroids.assign(static_cast<size_t>(n_clusters) * dim, 0.0f);
    std::vector<int> counts(n_clusters, 0);
    for (int v = 0; v < n_samples; ++v) {
      const int c = assignments[v];
      if (c < 0 || c >= n_clusters) continue;
      float* dst = centroids.data() + static_cast<size_t>(c) * dim;
      const float* src = corpus.data() + static_cast<size_t>(v) * dim;
      for (int d = 0; d < dim; ++d) dst[d] += src[d];
      counts[c]++;
    }
    for (int c = 0; c < n_clusters; ++c) {
      if (counts[c] == 0) continue;
      const float inv = 1.0f / static_cast<float>(counts[c]);
      float* dst = centroids.data() + static_cast<size_t>(c) * dim;
      for (int d = 0; d < dim; ++d) dst[d] *= inv;
    }

    auto router = std::make_shared<HnswRouter>(hnsw_file,
                                               routing_partition_file,
                                               dim,
                                               voting_neighbors,
                                               /*ef_search=*/200,
                                               router_metric,
                                               vote_mode,
                                               alpha,
                                               beta);
    train_ms = timer.ElapsedMs();
    std::cout << "GP partition + HNSW router: shards=" << n_clusters
              << " load=" << train_ms << " ms\n";
    route = [router, n_probe](const std::vector<float>& q) {
      return router->Search(q, n_probe);
    };
  } else {
    // ogp: overlapping clusters. The filename uses the *requested* k; OGP
    // silently rescales shard count to fit (1+overlap)*N assignments at the
    // same max_cluster_size, so the actual shard count is read from the file.
    const std::string ogp_suffix = ".OGP.o=" + overlap_str + ".clusters";
    if (n_clusters <= 0) {
      auto cands = DiscoverGPK(gp_prefix, ogp_suffix);
      if (cands.empty()) {
        std::cerr << "No OGP index found at " << gp_prefix
                  << ".k=*" << ogp_suffix << "\n";
        return 1;
      }
      if (cands.size() > 1) {
        std::cerr << "Multiple OGP indexes under " << gp_prefix
                  << " for overlap=" << overlap_str
                  << "; pass --n-clusters to disambiguate. Found:";
        for (auto& c : cands) std::cerr << " k=" << c.first;
        std::cerr << "\n";
        return 1;
      }
      n_clusters = cands.front().first;
    }
    const std::string k_suffix = ".k=" + std::to_string(n_clusters) +
                                 ".OGP.o=" + overlap_str;
    const std::string clusters_file = gp_prefix + k_suffix + ".clusters";
    const std::string hnsw_file = gp_prefix + k_suffix + ".routing.hnsw";
    const std::string routing_partition_file =
        hnsw_file + ".routing_index_partition";

    auto oc = OverlappingClusters::LoadFromFile(clusters_file, n_samples);
    const int requested_k = n_clusters;
    n_clusters = oc.num_clusters();  // actual shards, used downstream
    ogp_clusters = oc.clusters();

    auto router = std::make_shared<HnswRouter>(hnsw_file,
                                               routing_partition_file,
                                               dim,
                                               voting_neighbors,
                                               /*ef_search=*/200,
                                               router_metric,
                                               vote_mode,
                                               alpha,
                                               beta);
    train_ms = timer.ElapsedMs();
    const double duplication =
        static_cast<double>(oc.total_assignments()) / n_samples;
    std::cout << "OGP clusters + HNSW router: shards=" << n_clusters
              << " (requested " << requested_k << ")"
              << " duplication=" << duplication
              << " load=" << train_ms << " ms\n";
    route = [router, n_probe](const std::vector<float>& q) {
      return router->Search(q, n_probe);
    };
  }

  std::cout << "Corpus: " << n_samples << " x " << dim
            << "  Queries: " << n_queries << " x " << q_dim;
  if (use_qrels) std::cout << "  qrels=" << qrels.size();
  std::cout << "  partitioner=" << partitioner
            << "  n_probe=" << n_probe << "  k=" << k << "\n";
  if (partitioner == "graph" || partitioner == "ogp") {
    std::cout << "Router: vote=" << vote_str;
    if (vote_mode == VoteMode::kWeighted ||
        vote_mode == VoteMode::kWeightedNormalized ||
        vote_mode == VoteMode::kCombined)
      std::cout << "  alpha=" << alpha;
    if (vote_mode == VoteMode::kCombined) std::cout << "  beta=" << beta;
    std::cout << "\n";
  }

  // 4. Build IMPRESS matrix
  timer.Reset();
  IMPRESS::QuantParams qp{prime, IMPRESS::ComputeSafeScale(prime, dim)};

  IMPRESS::MatrixData matrix;
  if (partitioner == "ogp") {
    matrix = IMPRESS::BuildMatrixFromClusters(
        corpus.data(), n_samples, dim, ogp_clusters, qp);
  } else {
    matrix = IMPRESS::BuildMatrix(
        corpus.data(), n_samples, dim, n_clusters, assignments, qp);
  }
  const double build_ms = timer.ElapsedMs();

  size_t pad_before = 0;
  uint32_t min_sz = matrix.cluster_sizes.empty() ? 0 : matrix.M_max;
  uint32_t max_sz = 0;
  for (uint32_t c = 0; c < matrix.K; ++c) {
    pad_before += (matrix.M_max - matrix.cluster_sizes[c]);
    min_sz = std::min(min_sz, matrix.cluster_sizes[c]);
    max_sz = std::max(max_sz, matrix.cluster_sizes[c]);
  }
  const double pad_pct = 100.0 * pad_before /
      (static_cast<double>(matrix.M_max) * matrix.K);
  std::cout << "Matrix: " << matrix.M_max << " x (" << matrix.K << " * "
            << matrix.D << " = " << matrix.K * matrix.D << ")"
            << "  cluster_sz=[" << min_sz << "," << max_sz << "]"
            << "  pad=" << pad_pct << "%"
            << "  build=" << build_ms << " ms"
            << "  quant: p=" << qp.p << " S=" << qp.scale << "\n";

  // OGP already duplicates boundary points natively. For kmeans/graph we fill
  // pad rows with nearest-boundary duplicates; print only when something is
  // filled.
  if (partitioner != "ogp") {
    timer.Reset();
    IMPRESS::FillPaddingWithBoundaryDuplicates(
        corpus.data(), n_samples, dim, centroids, assignments, matrix, qp);
    size_t pad_after = 0;
    for (uint32_t c = 0; c < matrix.K; ++c) {
      pad_after += (matrix.M_max - matrix.effective_sizes[c]);
    }
    if (pad_before > pad_after) {
      std::cout << "Boundary-duplicate fill: "
                << (pad_before - pad_after) << "/" << pad_before
                << " pad rows in " << timer.ElapsedMs() << " ms\n";
    }
  }

  // 5. EMVP setup. Chunked encryption keeps p small (no big NTT prime
  // required). Each chunk holds B clusters; server runs one combined mat-vec.
  timer.Reset();
  const uint32_t KD = matrix.K * matrix.D;
  const uint32_t M_max = matrix.M_max;

  uint32_t resolved_B = chunk_B > 0
      ? static_cast<uint32_t>(chunk_B)
      : IMPRESS::PickChunkB(qp.p, matrix.D, matrix.K, M_max);

  IMPRESS::ChunkedRingConfig cfg;
  cfg.p = qp.p;
  cfg.B = resolved_B;
  IMPRESS::ChunkedRingMVP cmvp(cfg, M_max, matrix.K, matrix.D);
  const auto& chunk_derived = cmvp.ChunkDerived();
  const uint64_t num_chunks = cmvp.NumChunks();
  const uint64_t combined_n = static_cast<uint64_t>(chunk_derived.n) *
                              num_chunks;
  const uint64_t combined_s = static_cast<uint64_t>(chunk_derived.s) *
                              num_chunks;
  std::cout << "EMVP (full m x n): m=" << chunk_derived.m
            << " n=" << combined_n
            << " s=" << combined_s
            << " b=" << chunk_derived.b
            << " k=" << chunk_derived.k
            << " l=" << chunk_derived.l
            << "  [chunks=" << num_chunks << " B=" << resolved_B << "]\n";

  // Print chunking padding and per-chunk view only when there's non-trivial
  // chunking (>1 chunk or non-zero column waste).
  if (num_chunks > 1) {
    const uint64_t real_cols   = static_cast<uint64_t>(matrix.K) * matrix.D;
    const uint64_t total_chunked_cols = num_chunks * chunk_derived.l;
    const uint64_t total_padding = total_chunked_cols - real_cols;
    const double pct = total_chunked_cols == 0
        ? 0.0
        : 100.0 * static_cast<double>(total_padding) /
              static_cast<double>(total_chunked_cols);
    const double pad_bytes_mib =
        static_cast<double>(M_max) *
        static_cast<double>(total_padding) * 4.0 / (1024.0 * 1024.0);
    std::cout << "  chunk: n=" << chunk_derived.n
              << " s=" << chunk_derived.s
              << "  padding=" << total_padding << " cols (" << pct << "%, "
              << pad_bytes_mib << " MiB)\n";
  }

  emvp::SecretKey sk = cmvp.KeyGen(seed);
  // Build/encode in one shot. Encode internally splits into chunks, encodes
  // each with a fresh per-slice TDM mask, and assembles the combined payload.
  // Hold a copy of the per-cluster bookkeeping (id_map_flat, effective_sizes)
  // before Encode consumes the matrix.
  std::vector<int32_t> id_map_flat = std::move(matrix.id_map_flat);
  std::vector<uint32_t> effective_sizes = std::move(matrix.effective_sizes);
  cmvp.Encode(std::move(matrix), sk);
  std::cout << "Chunked EMVP setup (keygen+encode): "
            << timer.ElapsedMs() << " ms\n";

  IMPRESS::PrintSizeExpansion(std::cout, n_samples, dim, KD, M_max,
                               cmvp.CombinedPayload());

  // 6. Per-query verification
  int total_match = 0, total_checked = 0;
  double total_topk_recall = 0.0;
  double result_recall_gt_sum = 0.0, result_mrr_gt_sum = 0.0;
  double plain_recall_gt_sum = 0.0, plain_mrr_gt_sum = 0.0;
  int qrels_count = 0;
  int mismatch_prints = 0;
  constexpr int kMismatchPrintCap = 20;
  const bool per_query_log = n_queries <= 50;
  double total_locate_ms = 0.0;
  double total_query_ms = 0.0;
  double total_rank_ms = 0.0;
  size_t total_upload_bytes = 0;
  size_t total_download_bytes = 0;

  for (int qi = 0; qi < n_queries; ++qi) {
    // Copy the pre-normalized query
    std::vector<float> q(queries.begin() + static_cast<size_t>(qi) * dim,
                         queries.begin() + static_cast<size_t>(qi + 1) * dim);

    // Probe clusters
    Timer locate_timer;
    auto probe_clusters = route(q);
    double locate_ms = locate_timer.ElapsedMs();
    total_locate_ms += locate_ms;

    // Quantize query to Fp
    auto q_fp = IMPRESS::QuantizeVec(q.data(), dim, qp);

    std::vector<int32_t> candidate_ids, candidate_scores;
    std::vector<int>     plain_ids;
    std::vector<float>   plain_scores;
    const size_t candidate_reserve =
        probe_clusters.size() * static_cast<size_t>(M_max);
    candidate_ids.reserve(candidate_reserve);
    candidate_scores.reserve(candidate_reserve);
    plain_ids.reserve(candidate_reserve);
    plain_scores.reserve(candidate_reserve);

    double query_ms = 0.0;
    size_t query_upload_bytes = 0;
    size_t query_download_bytes = 0;

    for (int c : probe_clusters) {
      // --- Query path (timed) ---
      Timer query_timer;
      auto [client_query, aux] = cmvp.CombinedQuery(q_fp, c, dim, sk);
      auto response = cmvp.Answer(client_query);
      auto decoded = cmvp.Decode(response, c, aux, sk);
      query_ms += query_timer.ElapsedMs();

      query_upload_bytes += client_query.vec.size() * sizeof(uint32_t);
      query_download_bytes += response.size() * sizeof(uint32_t);

      uint32_t sz = effective_sizes[c];
      for (uint32_t row = 0; row < sz; ++row) {
        int32_t orig_id =
            id_map_flat[static_cast<size_t>(c) * M_max + row];
        candidate_ids.push_back(orig_id);
        candidate_scores.push_back(IMPRESS::FpToSignedScore(decoded[row], qp.p));
      }

      // --- Plaintext path (untimed, reference only) ---
      for (uint32_t row = 0; row < sz; ++row) {
        int32_t orig_id =
            id_map_flat[static_cast<size_t>(c) * M_max + row];
        const float* v = corpus.data() + static_cast<size_t>(orig_id) * dim;
        float ip = ComputeInnerProduct(v, q.data(), dim);
        plain_ids.push_back(orig_id);
        plain_scores.push_back(ip);
      }
    }

    total_query_ms += query_ms;
    total_upload_bytes += query_upload_bytes;
    total_download_bytes += query_download_bytes;

    // Element-wise comparison. Quantization error bound: two L2-normalized
    // vectors with per-component rounding error |e| <= 0.5 give a dot-product
    // error bounded by S * sqrt(dim) in expectation (|e · v| <= |e| * |v|).
    // We allow a small multiplier to absorb both vectors' rounding.
    const int32_t elem_tolerance = static_cast<int32_t>(
        std::ceil(2.0 * std::sqrt(static_cast<double>(dim)) * qp.scale));
    int query_match = 0;
    for (size_t i = 0; i < candidate_ids.size(); ++i) {
      float expected_fp = plain_scores[i] * qp.scale * qp.scale;
      int32_t expected_int = static_cast<int32_t>(std::round(expected_fp));
      int32_t result_score = candidate_scores[i];
      if (std::abs(result_score - expected_int) <= elem_tolerance) {
        query_match++;
      } else if (mismatch_prints < kMismatchPrintCap) {
        std::cerr << "  MISMATCH q=" << qi << " vec=" << candidate_ids[i]
                  << " expected~" << expected_int << " got=" << result_score
                  << " delta=" << std::abs(result_score - expected_int) << "\n";
        mismatch_prints++;
      }
    }
    total_match += query_match;
    total_checked += static_cast<int>(candidate_ids.size());

    // Top-k ranking (query timed; plain for reference only). The helper uses a
    // no-dedup fast path when the direct top-k ids are already unique, and falls
    // back to full dedup only when duplicate ids can affect the result.
    Timer rank_timer;
    auto ranked =
        TopKUniqueIdsByScore(candidate_ids, candidate_scores, rank_k,
                             ScoreOrder::HigherIsBetter);
    double rank_ms = rank_timer.ElapsedMs();
    total_rank_ms += rank_ms;
    auto plain_ranked =
        TopKUniqueIdsByScore(plain_ids, plain_scores, rank_k,
                             ScoreOrder::HigherIsBetter);
    double recall_result_vs_plain = RecallAtK(ranked, plain_ranked, k);
    total_topk_recall += recall_result_vs_plain;

    double q_result_recall = 0.0, q_result_mrr = 0.0;
    double q_plain_recall = 0.0, q_plain_mrr = 0.0;
    bool q_has_truth = false;
    if (use_qrels && qi < static_cast<int>(qrels.size()) &&
        !qrels[qi].empty()) {
      q_has_truth = true;
      q_result_recall = RecallAtK(ranked, qrels[qi], k);
      q_result_mrr = MRRAtK(ranked, qrels[qi], mrr_k);
      q_plain_recall = RecallAtK(plain_ranked, qrels[qi], k);
      q_plain_mrr = MRRAtK(plain_ranked, qrels[qi], mrr_k);
      result_recall_gt_sum += q_result_recall;
      result_mrr_gt_sum += q_result_mrr;
      plain_recall_gt_sum += q_plain_recall;
      plain_mrr_gt_sum += q_plain_mrr;
      qrels_count++;
    }

    if (per_query_log) {
      std::cout << "Query " << qi << ": " << query_match << "/"
                << candidate_ids.size() << " match, R@" << k << "(e/p)="
                << recall_result_vs_plain << ", locate=" << locate_ms
                << " ms, query=" << query_ms
                << " ms, rank=" << rank_ms
                << " ms, up=" << (query_upload_bytes / (1024.0 * 1024.0))
                << " MB, dn=" << (query_download_bytes / (1024.0 * 1024.0))
                << " MB";
      if (q_has_truth) {
        std::cout << " | gt R@" << k << " result=" << q_result_recall
                  << " plain=" << q_plain_recall << " MRR@" << mrr_k
                  << " result=" << q_result_mrr << " plain=" << q_plain_mrr;
      }
      std::cout << "\n";
    } else if ((qi + 1) % 500 == 0 || qi + 1 == n_queries) {
      std::cout << "  progress: " << (qi + 1) << "/" << n_queries << "\n";
    }
  }

  // Summary
  const double inv_nq = n_queries > 0 ? 1.0 / static_cast<double>(n_queries) : 0.0;
  std::cout << "\n=== SUMMARY ===\n";
  std::cout << "Partition training: " << train_ms << " ms\n";
  std::cout << "Cluster locate: total=" << total_locate_ms
            << " ms, avg=" << (total_locate_ms * inv_nq)
            << " ms/query\n";
  std::cout << "Query path (Query+Answer+Decode): avg="
            << (total_query_ms * inv_nq) << " ms/query  total="
            << total_query_ms << " ms\n";
  std::cout << "Ranking (top-" << rank_k << " over " << n_probe
            << " cluster): avg=" << (total_rank_ms * inv_nq)
            << " ms/query  total=" << total_rank_ms << " ms\n";
  const double mb = 1024.0 * 1024.0;
  std::cout << "Upload   (client -> server): avg="
            << (total_upload_bytes * inv_nq / mb) << " MB/query  total="
            << (total_upload_bytes / mb) << " MB\n";
  std::cout << "Download (server -> client): avg="
            << (total_download_bytes * inv_nq / mb) << " MB/query  total="
            << (total_download_bytes / mb) << " MB\n";
  std::cout << "Element-wise match: " << total_match << "/" << total_checked;
  if (total_checked > 0)
    std::cout << " (" << (100.0 * total_match / total_checked) << "%)";
  std::cout << "\n";
  std::cout << "Avg Recall@" << k << " (result vs plain): "
            << (n_queries > 0 ? total_topk_recall / n_queries : 0.0) << "\n";

  if (use_qrels) {
    std::cout << "Queries with ground truth: " << qrels_count << "/" << n_queries << "\n";
    const double inv_qrels =
        qrels_count > 0 ? 1.0 / static_cast<double>(qrels_count) : 0.0;
    std::cout << "Result     | Recall@" << k << "=" << (result_recall_gt_sum * inv_qrels)
              << "  MRR@" << mrr_k << "=" << (result_mrr_gt_sum * inv_qrels) << "\n";
    std::cout << "Plaintext  | Recall@" << k << "=" << (plain_recall_gt_sum * inv_qrels)
              << "  MRR@" << mrr_k << "=" << (plain_mrr_gt_sum * inv_qrels) << "\n";
  }

  return 0;
}
