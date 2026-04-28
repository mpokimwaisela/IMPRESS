#include "matrix_builder.h"
#include "quantize.h"

#include "balanced_kmeans.h"
#include "centroid_index.h"
#include "graph_partitioner.h"
#include "hnsw_router.h"
#include "math_utils.h"
#include "ranking.h"

#include "ring_slsn_mvp.h"
#include "slsn_mvp.h"
#include "mvp/matrix.h"
#include "utils.h"

#include "io_utils.h"
#include "metrics.h"
#include "timing_utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_set>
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
  int mrr_k        = std::stoi(GetArg(argc, argv, "--mrr-k", "100"));
  int max_corpus   = std::stoi(GetArg(argc, argv, "--max-corpus", "500"));
  int max_queries  = std::stoi(GetArg(argc, argv, "--max-queries", "5"));
  int64_t seed     = std::stoll(GetArg(argc, argv, "--seed", "42"));
  std::string partitioner = GetArg(argc, argv, "--partitioner", "kmeans");
  std::string gp_prefix   = GetArg(argc, argv, "--gp-prefix", "");
  int voting_neighbors    = std::stoi(GetArg(argc, argv, "--voting-neighbors", "60"));
  std::string overlap_str = GetArg(argc, argv, "--overlap", "");
  constexpr int n_probe = 1;

  if (corpus_path.empty() || queries_path.empty()) {
    std::cerr << "Usage: enc_ivf_verify --corpus <path> --queries <path> "
              << "[--qrels <path>] [--n-clusters N] [--k N] "
              << "[--mrr-k N] [--max-corpus N] [--max-queries N] [--seed N] "
              << "[--partitioner kmeans|graph] [--gp-prefix PATH] "
              << "[--voting-neighbors N]\n";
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
  if (use_qrels) {
    qrels = LoadQrelsInt(qrels_path, n_queries);
    std::cout << "Loaded qrels: " << qrels.size() << " rows\n";
  }
  const int rank_k = std::max(k, use_qrels ? mrr_k : k);

  if (n_clusters <= 0 && partitioner == "kmeans") {
    n_clusters = CeilPow2SqrtNOverD(n_samples, dim);
    std::cout << "Auto clusters: ceil-pow2(sqrt(N/D)) = ceil-pow2(sqrt("
              << n_samples << "/" << dim << ")) -> " << n_clusters << "\n";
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
    std::cout << "Balanced k-means training: " << train_ms << " ms (cap="
              << bk.max_cluster_size << ")\n";
    route = [quantizer](const std::vector<float>& q) {
      return quantizer->Search(q, n_probe);
    };
  } else if (partitioner == "graph") {
    if (n_clusters <= 0) {
      std::cerr << "--partitioner graph requires --n-clusters to match the k "
                << "passed to BuildGPIndex\n";
      return 1;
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
                << " does not match --n-clusters=" << n_clusters << "\n";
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
                                               voting_neighbors);
    train_ms = timer.ElapsedMs();
    std::cout << "Loaded GP partition + HNSW router: " << train_ms
              << " ms  (routing_partition=" << routing_partition_file << ")\n";
    route = [router](const std::vector<float>& q) {
      return router->Search(q, n_probe);
    };
  } else {
    // ogp: overlapping clusters. Each point may appear in multiple shards.
    // --n-clusters is the *requested* k (used in the filename); the actual
    // shard count is read from the clusters file header, since OGP silently
    // rescales shard count to fit (1+overlap)*N assignments at the same
    // max_cluster_size.
    if (n_clusters <= 0) {
      std::cerr << "--partitioner ogp requires --n-clusters (the requested k "
                << "passed to BuildGPIndex, not the actual shard count)\n";
      return 1;
    }
    // Match BuildGPIndex's FormatOverlap (%g) naming convention. The
    // filename uses the *requested* k.
    const std::string k_suffix = ".k=" + std::to_string(n_clusters) +
                                 ".OGP.o=" + overlap_str;
    const std::string clusters_file = gp_prefix + k_suffix + ".clusters";
    const std::string hnsw_file = gp_prefix + k_suffix + ".routing.hnsw";
    const std::string routing_partition_file =
        hnsw_file + ".routing_index_partition";

    auto oc = OverlappingClusters::LoadFromFile(clusters_file, n_samples);
    const int requested_k = n_clusters;
    n_clusters = oc.num_clusters();  // actual shards, used downstream
    std::cout << "OGP requested_k=" << requested_k
              << " actual_shards=" << n_clusters << "\n";
    ogp_clusters = oc.clusters();

    auto router = std::make_shared<HnswRouter>(hnsw_file,
                                               routing_partition_file,
                                               dim,
                                               voting_neighbors);
    train_ms = timer.ElapsedMs();
    std::cout << "Loaded OGP clusters + HNSW router: " << train_ms
              << " ms  total_assignments=" << oc.total_assignments()
              << "  duplication="
              << static_cast<double>(oc.total_assignments()) / n_samples
              << "\n";
    route = [router](const std::vector<float>& q) {
      return router->Search(q, n_probe);
    };
  }

  std::cout << "Corpus: " << n_samples << " x " << dim
            << "  Queries: " << n_queries << " x " << q_dim << "\n"
            << "Partitioner: " << partitioner
            << "  Clusters: " << n_clusters
            << "  n_probe: " << n_probe << "  k: " << k << "\n";

  // 4. Build IVF matrix
  timer.Reset();
  enc_ivf::QuantParams qp = enc_ivf::DefaultQuantParams(dim);
  std::cout << "Quantization: p=" << qp.p << " S=" << qp.scale << "\n";

  enc_ivf::IvfMatrixData ivf_data;
  if (partitioner == "ogp") {
    ivf_data = enc_ivf::BuildIvfMatrixFromClusters(
        corpus.data(), n_samples, dim, ogp_clusters, qp);
  } else {
    ivf_data = enc_ivf::BuildIvfMatrix(
        corpus.data(), n_samples, dim, n_clusters, assignments, qp);
  }
  std::cout << "IVF matrix: " << ivf_data.M_max << " x ("
            << ivf_data.K << " * " << ivf_data.D << " = "
            << ivf_data.K * ivf_data.D << ")\n";
  std::cout << "BuildIvfMatrix: " << timer.ElapsedMs() << " ms\n";

  // Cluster balance report + boundary-duplicate padding.
  // OGP already duplicates boundary points natively (the overlap is baked
  // into the clusters), and shards are balanced by construction with
  // |c| <= (1+eps) * N/k. So we skip boundary-dup fill for ogp and just
  // report the pad deficit that remains.
  size_t pad_before = 0;
  uint32_t min_sz = ivf_data.cluster_sizes.empty() ? 0 : ivf_data.M_max;
  uint32_t max_sz = 0;
  for (uint32_t c = 0; c < ivf_data.K; ++c) {
    pad_before += (ivf_data.M_max - ivf_data.cluster_sizes[c]);
    min_sz = std::min(min_sz, ivf_data.cluster_sizes[c]);
    max_sz = std::max(max_sz, ivf_data.cluster_sizes[c]);
  }
  std::cout << "Cluster balance: min=" << min_sz << " max=" << max_sz
            << " M_max=" << ivf_data.M_max
            << " pad_rows=" << pad_before << " ("
            << (100.0 * pad_before /
                (static_cast<double>(ivf_data.M_max) * ivf_data.K))
            << "%)\n";

  if (partitioner != "ogp") {
    timer.Reset();
    enc_ivf::FillPaddingWithBoundaryDuplicates(
        corpus.data(), n_samples, dim, centroids, assignments, ivf_data, qp);
    size_t pad_after = 0;
    for (uint32_t c = 0; c < ivf_data.K; ++c) {
      pad_after += (ivf_data.M_max - ivf_data.effective_sizes[c]);
    }
    std::cout << "Boundary-duplicate fill: filled "
              << (pad_before - pad_after) << " / " << pad_before
              << " pad rows in " << timer.ElapsedMs() << " ms\n";
  } else {
    std::cout << "Boundary-duplicate fill: skipped (OGP already duplicates "
              << "boundary points; shards are size-capped by construction)\n";
  }

  // 5. EMVP setup
  timer.Reset();
  uint32_t KD = ivf_data.K * ivf_data.D;
  emvp::SlsnDerivedParams derived = emvp::GetSlsnParams(128.0, 1.25, KD, ivf_data.M_max);
  std::cout << "EMVP params: l=" << derived.l << " k=" << derived.k
            << " n=" << derived.n << " s=" << derived.s << " b=" << derived.b
            << " m=" << derived.m << "\n";

  // Build the plaintext Fp matrix. Reuse the IVF buffer directly when the
  // EMVP plaintext width already matches K*D.
  emvp::Matrix plaintext_matrix;
  if (derived.l == KD) {
    plaintext_matrix =
        emvp::Matrix(derived.m, derived.l, std::move(ivf_data.matrix_data));
  } else {
    plaintext_matrix = emvp::Matrix(derived.m, derived.l);
    for (uint32_t row = 0; row < ivf_data.M_max; ++row) {
      size_t src_offset = static_cast<size_t>(row) * KD;
      size_t dst_offset = static_cast<size_t>(row) * derived.l;
      std::memcpy(plaintext_matrix.data.data() + dst_offset,
                  ivf_data.matrix_data.data() + src_offset,
                  KD * sizeof(uint32_t));
    }
  }

  // Setup EMVP
  emvp::SlsnParams params(qp.p);
  params.s = derived.s;  params.b = derived.b;
  params.k = derived.k;  params.l = derived.l;
  params.n = derived.n;  params.m = derived.m;

  emvp::RingSlsnMVP mvp(params);
  emvp::SecretKey sk = mvp.KeyGen(seed);
  auto tdm_mask = mvp.GenerateTDM(sk);
  auto encoded = mvp.Encode(sk, plaintext_matrix, tdm_mask);
  std::cout << "EMVP setup (keygen+tdm+encode): " << timer.ElapsedMs() << " ms\n";

  // Size expansion report 
  const double MiB = 1024.0 * 1024.0;
  const double raw_bytes    = static_cast<double>(n_samples) * dim * 4.0;
  const double padded_bytes = static_cast<double>(ivf_data.M_max)
                              * static_cast<double>(KD) * 4.0;
  const double enc_bytes    = static_cast<double>(encoded.rows)
                              * static_cast<double>(encoded.cols) * 4.0;

  std::cout << "\n=== SIZE EXPANSION ===\n";
  std::cout << "Raw corpus          : " << n_samples << " x " << dim
            << " f32 = " << raw_bytes / MiB << " MiB\n";
  std::cout << "Padded plaintext    : " << ivf_data.M_max << " x ("
            << ivf_data.K << "*" << ivf_data.D << ") u32 = "
            << padded_bytes / MiB << " MiB  (x"
            << padded_bytes / raw_bytes << " vs raw)\n";
  std::cout << "Encoded (encrypted) : " << encoded.rows << " x "
            << encoded.cols << " u32 = " << enc_bytes / MiB
            << " MiB  (x" << enc_bytes / padded_bytes
            << " EMVP overhead, x" << enc_bytes / raw_bytes
            << " vs raw)\n\n";

  // 6. Per-query verification
  int total_match = 0, total_checked = 0;
  double total_topk_recall = 0.0;
  double enc_recall_gt_sum = 0.0, enc_mrr_gt_sum = 0.0;
  double plain_recall_gt_sum = 0.0, plain_mrr_gt_sum = 0.0;
  int qrels_count = 0;
  int mismatch_prints = 0;
  constexpr int kMismatchPrintCap = 20;
  const bool per_query_log = n_queries <= 50;
  double total_locate_ms = 0.0;
  double total_enc_query_ms = 0.0;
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
    auto q_fp = enc_ivf::QuantizeVec(q.data(), dim, qp);

    std::vector<int32_t> enc_ids, enc_scores;
    std::vector<int>     plain_ids;
    std::vector<float>   plain_scores;

    double enc_query_ms = 0.0;
    size_t query_upload_bytes = 0;
    size_t query_download_bytes = 0;

    for (int c : probe_clusters) {
      // --- Encrypted path (timed) ---
      Timer enc_timer;
      auto extended = enc_ivf::BuildExtendedQuery(q_fp, c, dim, derived.l);
      auto [client_query, aux] = mvp.Query(sk, extended);
      auto response = mvp.Answer(encoded, client_query);
      auto decoded = mvp.Decode(sk, response, aux);
      enc_query_ms += enc_timer.ElapsedMs();

      query_upload_bytes += client_query.vec.size() * sizeof(uint32_t);
      query_download_bytes += response.size() * sizeof(uint32_t);

      uint32_t sz = ivf_data.effective_sizes[c];
      for (uint32_t row = 0; row < sz; ++row) {
        int32_t orig_id = ivf_data.id_map_flat[static_cast<size_t>(c) * ivf_data.M_max + row];
        enc_ids.push_back(orig_id);
        enc_scores.push_back(enc_ivf::FpToSignedScore(decoded[row], qp.p));
      }

      // --- Plaintext path (untimed, reference only) ---
      for (uint32_t row = 0; row < sz; ++row) {
        int32_t orig_id = ivf_data.id_map_flat[static_cast<size_t>(c) * ivf_data.M_max + row];
        const float* v = corpus.data() + static_cast<size_t>(orig_id) * dim;
        float ip = ComputeInnerProduct(v, q.data(), dim);
        plain_ids.push_back(orig_id);
        plain_scores.push_back(ip);
      }
    }

    total_enc_query_ms += enc_query_ms;
    total_upload_bytes += query_upload_bytes;
    total_download_bytes += query_download_bytes;

    // Element-wise comparison. Quantization error bound: two L2-normalized
    // vectors with per-component rounding error |e| <= 0.5 give a dot-product
    // error bounded by S * sqrt(dim) in expectation (|e · v| <= |e| * |v|).
    // We allow a small multiplier to absorb both vectors' rounding.
    const int32_t elem_tolerance = static_cast<int32_t>(
        std::ceil(2.0 * std::sqrt(static_cast<double>(dim)) * qp.scale));
    int query_match = 0;
    for (size_t i = 0; i < enc_ids.size(); ++i) {
      float expected_fp = plain_scores[i] * qp.scale * qp.scale;
      int32_t expected_int = static_cast<int32_t>(std::round(expected_fp));
      int32_t enc_int = enc_scores[i];
      if (std::abs(enc_int - expected_int) <= elem_tolerance) {
        query_match++;
      } else if (mismatch_prints < kMismatchPrintCap) {
        std::cerr << "  MISMATCH q=" << qi << " vec=" << enc_ids[i]
                  << " expected~" << expected_int << " got=" << enc_int
                  << " delta=" << std::abs(enc_int - expected_int) << "\n";
        mismatch_prints++;
      }
    }
    total_match += query_match;
    total_checked += static_cast<int>(enc_ids.size());

    // Top-k ranking (enc timed; plain for reference only). Dedup by ID keeps
    // the highest-scored occurrence for each doc, which matters once n_probe>1
    // or the boundary-duplicate fill replicates the same doc across probed
    // clusters.
    Timer rank_timer;
    auto enc_ranked =
        TopKIdsByScore(enc_ids, enc_scores, rank_k, ScoreOrder::HigherIsBetter);
    {
      std::unordered_set<int> seen;
      seen.reserve(enc_ranked.size() * 2);
      auto it = std::remove_if(enc_ranked.begin(), enc_ranked.end(),
                               [&](int id) { return !seen.insert(id).second; });
      enc_ranked.erase(it, enc_ranked.end());
    }
    double rank_ms = rank_timer.ElapsedMs();
    total_rank_ms += rank_ms;
    auto plain_ranked =
        TopKIdsByScore(plain_ids, plain_scores, rank_k, ScoreOrder::HigherIsBetter);
    {
      std::unordered_set<int> seen;
      seen.reserve(plain_ranked.size() * 2);
      auto it = std::remove_if(plain_ranked.begin(), plain_ranked.end(),
                               [&](int id) { return !seen.insert(id).second; });
      plain_ranked.erase(it, plain_ranked.end());
    }
    double recall_enc_vs_plain = RecallAtK(enc_ranked, plain_ranked, k);
    total_topk_recall += recall_enc_vs_plain;

    double q_enc_recall = 0.0, q_enc_mrr = 0.0;
    double q_plain_recall = 0.0, q_plain_mrr = 0.0;
    bool q_has_truth = false;
    if (use_qrels && qi < static_cast<int>(qrels.size()) &&
        !qrels[qi].empty()) {
      q_has_truth = true;
      q_enc_recall = RecallAtK(enc_ranked, qrels[qi], k);
      q_enc_mrr = MRRAtK(enc_ranked, qrels[qi], mrr_k);
      q_plain_recall = RecallAtK(plain_ranked, qrels[qi], k);
      q_plain_mrr = MRRAtK(plain_ranked, qrels[qi], mrr_k);
      enc_recall_gt_sum += q_enc_recall;
      enc_mrr_gt_sum += q_enc_mrr;
      plain_recall_gt_sum += q_plain_recall;
      plain_mrr_gt_sum += q_plain_mrr;
      qrels_count++;
    }

    if (per_query_log) {
      std::cout << "Query " << qi << ": " << query_match << "/"
                << enc_ids.size() << " match, R@" << k << "(e/p)="
                << recall_enc_vs_plain << ", locate=" << locate_ms
                << " ms, enc_query=" << enc_query_ms
                << " ms, rank=" << rank_ms
                << " ms, up=" << (query_upload_bytes / (1024.0 * 1024.0))
                << " MB, dn=" << (query_download_bytes / (1024.0 * 1024.0))
                << " MB";
      if (q_has_truth) {
        std::cout << " | gt R@" << k << " enc=" << q_enc_recall
                  << " plain=" << q_plain_recall << " MRR@" << mrr_k
                  << " enc=" << q_enc_mrr << " plain=" << q_plain_mrr;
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
  std::cout << "Encrypted query (Query+Answer+Decode): avg="
            << (total_enc_query_ms * inv_nq) << " ms/query  total="
            << total_enc_query_ms << " ms\n";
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
  std::cout << "Avg Recall@" << k << " (enc vs plain): "
            << (n_queries > 0 ? total_topk_recall / n_queries : 0.0) << "\n";

  if (use_qrels) {
    // bge.py divides by total queries (len(gt)), not just queries with truth.
    std::cout << "Queries with ground truth: " << qrels_count << "/" << n_queries << "\n";
    std::cout << "Encrypted  | Recall@" << k << "=" << (enc_recall_gt_sum * inv_nq)
              << "  MRR@" << mrr_k << "=" << (enc_mrr_gt_sum * inv_nq) << "\n";
    std::cout << "Plaintext  | Recall@" << k << "=" << (plain_recall_gt_sum * inv_nq)
              << "  MRR@" << mrr_k << "=" << (plain_mrr_gt_sum * inv_nq) << "\n";
  }

  return 0;
}
