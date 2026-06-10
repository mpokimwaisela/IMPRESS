#include "emvp_adapter.h"
#include "matrix_builder.h"
#include "quantize.h"

#include "artifacts.h"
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
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string GetArg(int argc, char** argv, const std::string& key, const std::string& def) {
  for (int i = 1; i + 1 < argc; ++i)
    if (argv[i] == key) return argv[i + 1];
  return def;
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
              << "--gp-prefix PATH --overlap F "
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

  if (gp_prefix.empty()) {
    std::cerr << "--gp-prefix <output-prefix> is required "
              << "(same one passed to BuildGPIndex)\n";
    return 1;
  }
  if (overlap_str.empty()) {
    std::cerr << "--overlap <F> is required (same F passed to "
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

  // 2. Partitioning + router (OGP): resolve the on-disk artifact, load its
  //    overlapping clusters (points may live in multiple shards), and build the
  //    HNSW router. OGP duplicates boundary points natively, so there's no
  //    boundary-duplicate padding step later.
  Timer timer;
  std::vector<std::vector<int>> ogp_clusters;
  std::shared_ptr<HnswRouter> router;
  double train_ms = 0.0;

  {
    IMPRESS::OgpArtifact artifact;
    try {
      artifact = IMPRESS::ResolveOgpArtifact(gp_prefix, /*clusters_path=*/"",
                                             n_clusters, overlap_str,
                                             /*actual_shards_filter=*/-1);
    } catch (const std::exception& ex) {
      std::cerr << ex.what() << "\n";
      return 1;
    }
    const int requested_k = artifact.requested_k;

    auto oc = OverlappingClusters::LoadFromFile(artifact.clusters_path,
                                                n_samples);
    n_clusters = oc.num_clusters();  // actual shards, used downstream
    ogp_clusters = oc.clusters();

    router = std::make_shared<HnswRouter>(artifact.hnsw_path(),
                                          artifact.routing_partition_path(),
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
  }

  std::cout << "Corpus: " << n_samples << " x " << dim
            << "  Queries: " << n_queries << " x " << q_dim;
  if (use_qrels) std::cout << "  qrels=" << qrels.size();
  std::cout << "  partitioner=ogp"
            << "  n_probe=" << n_probe << "  k=" << k << "\n";
  std::cout << "Router: vote=" << vote_str;
  if (vote_mode == VoteMode::kWeighted ||
      vote_mode == VoteMode::kWeightedNormalized ||
      vote_mode == VoteMode::kCombined)
    std::cout << "  alpha=" << alpha;
  if (vote_mode == VoteMode::kCombined) std::cout << "  beta=" << beta;
  std::cout << "\n";

  // 4. Build IMPRESS matrix
  timer.Reset();
  IMPRESS::QuantParams qp{prime, IMPRESS::ComputeSafeScale(prime, dim)};

  IMPRESS::MatrixData matrix = IMPRESS::BuildMatrixFromClusters(
      corpus.data(), n_samples, dim, ogp_clusters, qp);
  const double build_ms = timer.ElapsedMs();

  const IMPRESS::ClusterStats stats =
      IMPRESS::ComputeClusterStats(matrix.cluster_sizes, matrix.M_max);
  const double pad_pct = stats.total_slots == 0
      ? 0.0
      : 100.0 * static_cast<double>(stats.padded_slots) /
            static_cast<double>(stats.total_slots);
  std::cout << "Matrix: " << matrix.M_max << " x (" << matrix.K << " * "
            << matrix.D << " = " << matrix.K * matrix.D << ")"
            << "  cluster_sz=[" << stats.min_size << "," << stats.max_size << "]"
            << "  pad=" << pad_pct << "%"
            << "  build=" << build_ms << " ms"
            << "  quant: p=" << qp.p << " S=" << qp.scale << "\n";

  // OGP already duplicates boundary points natively, so no boundary-duplicate
  // padding fill is needed here.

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
    auto probe_clusters = router->Search(q, n_probe);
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
