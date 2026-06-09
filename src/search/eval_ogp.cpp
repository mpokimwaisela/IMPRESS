// eval_ogp: plaintext-only quality sweep for the OGP index.
//
// Loads the same OGP clusters + HNSW router that `verify` uses, but skips all
// EMVP setup (no keygen, no payload encode, no encrypted query path). For each
// requested n_probe it routes every query, gathers the probed shards'
// candidate vectors, scores them with plaintext inner products, ranks top-k,
// and reports Recall@k / MRR@k against qrels.
//
// This measures the *ceiling* the encrypted path tracks (the encrypted scores
// match these plaintext scores up to quantization), so it's the right tool to
// pick n_probe quickly: it avoids the ~minutes-to-tens-of-minutes EMVP encode
// and runs the sweep in one corpus load.
//
// Usage:
//   eval_ogp --corpus C --queries Q --qrels R
//            --gp-prefix PREFIX --overlap F [--n-clusters K]
//            [--probes 1,2,4,8,16] [--k 10] [--mrr-k 10]
//            [--max-corpus N] [--max-queries N]
//            [--voting-neighbors 60] [--ef-search 200]
//            [--vote min|freq|weighted|weighted-norm|combined]
//            [--alpha F] [--beta F]
//            [--oracle] [--routing-only]

#include "graph_partitioner.h"
#include "hnsw_router.h"

#include "io_utils.h"
#include "search_utils.h"
#include "timing_utils.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string GetArg(int argc, char** argv, const std::string& key,
                   const std::string& def) {
  for (int i = 1; i + 1 < argc; ++i)
    if (argv[i] == key) return argv[i + 1];
  return def;
}

// Parse "1,2,4,8" -> {1,2,4,8}. Ignores empty/non-positive entries.
std::vector<int> ParseProbes(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok.empty()) continue;
    try {
      int v = std::stoi(tok);
      if (v > 0) out.push_back(v);
    } catch (...) {
    }
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

// Mirror of verify.cpp's OGP auto-discovery: find <prefix>.k=<int><suffix>.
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
  std::cout << std::unitbuf;
  std::cerr << std::unitbuf;

  const std::string corpus_path  = GetArg(argc, argv, "--corpus", "");
  const std::string queries_path = GetArg(argc, argv, "--queries", "");
  const std::string qrels_path   = GetArg(argc, argv, "--qrels", "");
  const std::string gp_prefix    = GetArg(argc, argv, "--gp-prefix", "");
  const std::string overlap_str  = GetArg(argc, argv, "--overlap", "");
  int n_clusters   = std::stoi(GetArg(argc, argv, "--n-clusters", "-1"));
  int k            = std::stoi(GetArg(argc, argv, "--k", "10"));
  int mrr_k        = std::stoi(GetArg(argc, argv, "--mrr-k", "10"));
  int max_corpus   = std::stoi(GetArg(argc, argv, "--max-corpus", "-1"));
  int max_queries  = std::stoi(GetArg(argc, argv, "--max-queries", "1000"));
  int voting_neighbors = std::stoi(GetArg(argc, argv, "--voting-neighbors", "60"));
  int ef_search    = std::stoi(GetArg(argc, argv, "--ef-search", "200"));
  // Router distance metric. Default ip (ms_marco/tripclick); pass l2 for deep1b.
  HnswMetric router_metric =
      ParseHnswMetric(GetArg(argc, argv, "--router-metric", "ip"));
  // Weighted modes interpolate between raw frequency (alpha=0) and min distance
  // (large alpha). weighted-norm also compensates for per-shard centroid count.
  const std::string vote_str = GetArg(argc, argv, "--vote", "min");
  VoteMode vote_mode = ParseVoteMode(vote_str);
  double alpha = std::stod(GetArg(argc, argv, "--alpha", "1"));
  double beta = std::stod(GetArg(argc, argv, "--beta", "1"));
  std::vector<int> probes = ParseProbes(GetArg(argc, argv, "--probes", "1,2,4,8"));
  // Oracle routing: ignore the HNSW router and probe exactly the shard(s) that
  // contain the qrels doc. Upper bound on what any routing could achieve, so it
  // separates routing error (oracle vs router) from the partition/embedding
  // wall (oracle vs 1.0). Requires --qrels.
  bool oracle = false;
  bool routing_only = false;
  for (int i = 1; i < argc; ++i)
    if (std::string(argv[i]) == "--oracle")
      oracle = true;
    else if (std::string(argv[i]) == "--routing-only")
      routing_only = true;

  if ((!routing_only && corpus_path.empty()) || queries_path.empty() ||
      gp_prefix.empty() ||
      overlap_str.empty() || probes.empty()) {
    std::cerr << "Usage: eval_ogp --corpus C --queries Q [--qrels R] "
              << "--gp-prefix PREFIX --overlap F [--n-clusters K] "
              << "[--probes 1,2,4,8] [--k N] [--mrr-k N] "
              << "[--max-corpus N] [--max-queries N] "
              << "[--voting-neighbors N] [--ef-search N] "
              << "[--router-metric ip|l2] "
              << "[--vote min|freq|weighted|weighted-norm|combined] "
              << "[--alpha F] [--beta F] "
              << "[--oracle] [--routing-only]\n";
    return 1;
  }
  if (routing_only && qrels_path.empty()) {
    std::cerr << "--routing-only requires --qrels\n";
    return 1;
  }

  // 1. Load data (plaintext, no quantization).
  int n_samples = 0, dim = 0, n_queries = 0, q_dim = 0;
  std::vector<float> corpus;
  if (!routing_only)
    corpus = LoadF32Matrix(corpus_path, &n_samples, &dim, max_corpus);
  auto queries = LoadF32Matrix(queries_path, &n_queries, &q_dim, max_queries);
  if (routing_only) {
    dim = q_dim;
  } else if (q_dim != dim) {
    std::cerr << "Dimension mismatch: corpus=" << dim << " queries=" << q_dim
              << "\n";
    return 1;
  }

  std::vector<std::vector<int>> qrels;
  const bool use_qrels = !qrels_path.empty();
  if (use_qrels) qrels = LoadQrelsInt(qrels_path, n_queries);
  const int rank_k = std::max(k, use_qrels ? mrr_k : k);

  // 2. Load OGP clusters + HNSW router (same artifacts verify uses).
  const std::string ogp_suffix = ".OGP.o=" + overlap_str + ".clusters";
  if (n_clusters <= 0) {
    auto cands = DiscoverGPK(gp_prefix, ogp_suffix);
    if (cands.empty()) {
      std::cerr << "No OGP index found at " << gp_prefix << ".k=*" << ogp_suffix
                << "\n";
      return 1;
    }
    if (cands.size() > 1) {
      std::cerr << "Multiple OGP indexes under " << gp_prefix
                << "; pass --n-clusters to disambiguate. Found:";
      for (auto& c : cands) std::cerr << " k=" << c.first;
      std::cerr << "\n";
      return 1;
    }
    n_clusters = cands.front().first;
  }
  const std::string k_suffix =
      ".k=" + std::to_string(n_clusters) + ".OGP.o=" + overlap_str;
  const std::string clusters_file = gp_prefix + k_suffix + ".clusters";
  const std::string hnsw_file = gp_prefix + k_suffix + ".routing.hnsw";
  const std::string routing_partition_file =
      hnsw_file + ".routing_index_partition";

  Timer load_timer;
  auto oc =
      OverlappingClusters::LoadFromFile(clusters_file, routing_only ? -1 : n_samples);
  if (routing_only) n_samples = oc.num_points();
  const int num_shards = oc.num_clusters();
  const auto& clusters = oc.clusters();
  HnswRouter router(hnsw_file, routing_partition_file, dim, voting_neighbors,
                    ef_search, router_metric, vote_mode, alpha, beta);

  // Inverted index doc_id -> shards (only needed for oracle routing).
  std::vector<std::vector<int>> doc_to_shards;
  if ((oracle || routing_only) && use_qrels) {
    doc_to_shards.assign(static_cast<size_t>(n_samples), {});
    for (int c = 0; c < num_shards; ++c)
      for (int doc_id : clusters[c])
        if (doc_id >= 0 && doc_id < n_samples)
          doc_to_shards[doc_id].push_back(c);
  }
  const double duplication =
      static_cast<double>(oc.total_assignments()) / n_samples;
  std::cout << "OGP clusters + HNSW router: shards=" << num_shards
            << " (requested k=" << n_clusters << ")"
            << " duplication=" << duplication
            << " load=" << load_timer.ElapsedMs() << " ms\n";
  std::cout << "Corpus: " << n_samples << " x " << dim
            << "  Queries: " << n_queries << " x " << q_dim;
  if (use_qrels) std::cout << "  qrels=" << qrels.size();
  std::cout << "  k=" << k << "  mrr-k=" << mrr_k
            << "  router=" << (router_metric == HnswMetric::kL2 ? "l2" : "ip")
            << "  vote=" << vote_str;
  if (vote_mode == VoteMode::kWeighted ||
      vote_mode == VoteMode::kWeightedNormalized ||
      vote_mode == VoteMode::kCombined)
    std::cout << "  alpha=" << alpha;
  if (vote_mode == VoteMode::kCombined) std::cout << "  beta=" << beta;
  std::cout << "\n\n";

  // 3. Probe sweep. Plaintext IP scoring, parallel over queries.
  if (!routing_only) {
    std::cout << "n_probe | avg_cands | Recall@" << k << " | MRR@" << mrr_k
              << " | with_gt | ms/query\n";
    std::cout << "--------+-----------+-----------+---------+---------+---------\n";

    for (int n_probe : probes) {
      double recall_sum = 0.0, mrr_sum = 0.0;
      long long cand_total = 0;
      int gt_count = 0;

      Timer sweep_timer;
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) \
    reduction(+ : recall_sum, mrr_sum, cand_total, gt_count)
#endif
      for (int qi = 0; qi < n_queries; ++qi) {
        std::vector<float> q(
            queries.begin() + static_cast<size_t>(qi) * dim,
            queries.begin() + static_cast<size_t>(qi + 1) * dim);

        std::vector<int> probe_clusters = router.Search(q, n_probe);

        std::vector<int> cand_ids;
        std::vector<float> cand_scores;
        for (int c : probe_clusters) {
          if (c < 0 || c >= num_shards) continue;
          for (int doc_id : clusters[c]) {
            const float* v = corpus.data() + static_cast<size_t>(doc_id) * dim;
            cand_ids.push_back(doc_id);
            cand_scores.push_back(ComputeInnerProduct(v, q.data(), dim));
          }
        }
        cand_total += static_cast<long long>(cand_ids.size());

        std::vector<int> ranked = TopKUniqueIdsByScore(
            cand_ids, cand_scores, rank_k, ScoreOrder::HigherIsBetter);

        if (use_qrels && qi < static_cast<int>(qrels.size()) &&
            !qrels[qi].empty()) {
          recall_sum += RecallAtK(ranked, qrels[qi], k);
          mrr_sum += MRRAtK(ranked, qrels[qi], mrr_k);
          gt_count += 1;
        }
      }
      const double wall_ms = sweep_timer.ElapsedMs();

      const double inv_gt = gt_count > 0 ? 1.0 / gt_count : 0.0;
      const double avg_cands =
          n_queries > 0 ? static_cast<double>(cand_total) / n_queries : 0.0;
      printf("%7d | %9.0f | %9.4f | %7.4f | %7d | %8.3f\n", n_probe, avg_cands,
             recall_sum * inv_gt, mrr_sum * inv_gt, gt_count,
             n_queries > 0 ? wall_ms / n_queries : 0.0);
    }
  } else {
    std::cout << "Routing diagnostics only: skipped corpus load and candidate "
                 "scoring.\n";
  }

  // Oracle routing pass: probe exactly the shard(s) holding the qrels doc.
  if ((oracle || routing_only) && use_qrels) {
    double recall_sum = 0.0, mrr_sum = 0.0;
    long long cand_total = 0, shard_total = 0;
    int gt_count = 0;
    // Rank of the relevant doc's shard in the router's ordering, per query.
    // -2 = no qrels (skip), -1 = shard got no votes, >=0 = 0-based rank.
    std::vector<int> best_rank(static_cast<size_t>(n_queries), -2);

    Timer oracle_timer;
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic) \
    reduction(+ : recall_sum, mrr_sum, cand_total, shard_total, gt_count)
#endif
    for (int qi = 0; qi < n_queries; ++qi) {
      if (qi >= static_cast<int>(qrels.size()) || qrels[qi].empty()) continue;
      std::vector<float> q(
          queries.begin() + static_cast<size_t>(qi) * dim,
          queries.begin() + static_cast<size_t>(qi + 1) * dim);

      // Oracle shards = union of shards containing any relevant doc.
      std::vector<int> shards;
      for (int r : qrels[qi]) {
        if (r < 0 || r >= n_samples) continue;
        for (int c : doc_to_shards[r]) shards.push_back(c);
      }
      std::sort(shards.begin(), shards.end());
      shards.erase(std::unique(shards.begin(), shards.end()), shards.end());
      shard_total += static_cast<long long>(shards.size());

      // Where does the relevant doc's shard sit in the router's full ordering?
      std::vector<int> router_order = router.RankedShards(q);
      int br = -1;  // -1 = relevant shard received no votes (beyond horizon)
      for (size_t pos = 0; pos < router_order.size(); ++pos) {
        if (std::find(shards.begin(), shards.end(), router_order[pos]) !=
            shards.end()) {
          br = static_cast<int>(pos);
          break;
        }
      }
      best_rank[qi] = br;

      if (!routing_only) {
        std::vector<int> cand_ids;
        std::vector<float> cand_scores;
        for (int c : shards) {
          for (int doc_id : clusters[c]) {
            const float* v = corpus.data() + static_cast<size_t>(doc_id) * dim;
            cand_ids.push_back(doc_id);
            cand_scores.push_back(ComputeInnerProduct(v, q.data(), dim));
          }
        }
        cand_total += static_cast<long long>(cand_ids.size());

        std::vector<int> ranked = TopKUniqueIdsByScore(
            cand_ids, cand_scores, rank_k, ScoreOrder::HigherIsBetter);
        recall_sum += RecallAtK(ranked, qrels[qi], k);
        mrr_sum += MRRAtK(ranked, qrels[qi], mrr_k);
      }
      gt_count += 1;
    }
    const double wall_ms = oracle_timer.ElapsedMs();
    const double inv_gt = gt_count > 0 ? 1.0 / gt_count : 0.0;
    if (!routing_only) {
      printf("%7s | %9.0f | %9.4f | %7.4f | %7d | %8.3f\n", "oracle",
             n_queries > 0 ? static_cast<double>(cand_total) / n_queries : 0.0,
             recall_sum * inv_gt, mrr_sum * inv_gt, gt_count,
             n_queries > 0 ? wall_ms / n_queries : 0.0);
      printf("(oracle = probe only shard(s) holding the qrels doc; "
             "avg shards/query=%.2f)\n",
             gt_count > 0 ? static_cast<double>(shard_total) / gt_count : 0.0);
    }

    // Distribution of the relevant doc's shard rank in the router ordering.
    // Cumulative "within top-N" = fraction of queries whose relevant shard the
    // router WOULD probe at n_probe=N. Near rank 0 -> reachable by better voting
    // / small n_probe; far down or unvoted -> needs coverage or re-partition.
    const int Ns[] = {1, 2, 4, 8, 16, 32};
    int considered = 0, not_voted = 0;
    long long rank_sum = 0;
    int within[6] = {0, 0, 0, 0, 0, 0};
    for (int qi = 0; qi < n_queries; ++qi) {
      const int br = best_rank[qi];
      if (br == -2) continue;
      considered++;
      if (br < 0) {
        not_voted++;
        continue;
      }
      rank_sum += br;
      for (int b = 0; b < 6; ++b)
        if (br < Ns[b]) within[b]++;
    }
    if (considered > 0) {
      const double inv = 1.0 / considered;
      printf("\nRelevant-doc shard rank in router ordering "
             "(%d shards, %d queries):\n",
             num_shards, considered);
      for (int b = 0; b < 6; ++b)
        printf("  within router top-%-2d : %.4f\n", Ns[b], within[b] * inv);
      const int voted = considered - not_voted;
      printf("  not in any voted shard: %.4f   mean rank when voted: %.2f\n",
             not_voted * inv,
             voted > 0 ? static_cast<double>(rank_sum) / voted : 0.0);
    }
  }

  return 0;
}
