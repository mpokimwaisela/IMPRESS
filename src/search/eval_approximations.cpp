// Per-query retrieval-quality decomposition for routing and quantization.
//
// The output is deliberately long-form CSV so confidence intervals and
// paired stage deltas can be computed without rerunning the search.

#include "artifacts.h"
#include "graph_partitioner.h"
#include "hnsw_router.h"
#include "quantize.h"

#include "io_utils.h"
#include "search_utils.h"
#include "timing_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::string GetArg(int argc, char** argv, const std::string& key,
                   const std::string& def) {
  for (int i = 1; i + 1 < argc; ++i)
    if (argv[i] == key) return argv[i + 1];
  return def;
}

bool HasFlag(int argc, char** argv, const std::string& key) {
  for (int i = 1; i < argc; ++i)
    if (argv[i] == key) return true;
  return false;
}

std::vector<int> ParsePositiveInts(const std::string& raw) {
  std::vector<int> out;
  std::stringstream ss(raw);
  std::string token;
  while (std::getline(ss, token, ',')) {
    if (token.empty()) continue;
    const int value = std::stoi(token);
    if (value > 0) out.push_back(value);
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

struct Row {
  int query_id = -1;
  std::string stage;
  std::string router;
  std::string score_mode;
  int n_probe = 0;
  int scale = 0;
  int candidates = 0;
  double recall = 0.0;
  double mrr = 0.0;
  double topk_agreement = 0.0;
  double route_agreement = 0.0;
  double routing_ms = 0.0;
  double scoring_ms = 0.0;
};

struct EvalOutput {
  std::vector<Row> rows;
  std::vector<std::vector<int>> ranks;
  std::vector<std::vector<int>> routes;
};

std::vector<int> TopKAllFp32(const float* corpus, int n_docs, int dim,
                             const float* query, int k) {
  using Item = std::pair<float, int>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> top;
  for (int doc = 0; doc < n_docs; ++doc) {
    const float score = ComputeInnerProduct(
        corpus + static_cast<size_t>(doc) * dim, query, dim);
    const Item item{score, doc};
    if (static_cast<int>(top.size()) < k) {
      top.push(item);
    } else if (item > top.top()) {
      top.pop();
      top.push(item);
    }
  }
  std::vector<Item> ordered;
  ordered.reserve(top.size());
  while (!top.empty()) {
    ordered.push_back(top.top());
    top.pop();
  }
  std::sort(ordered.begin(), ordered.end(), std::greater<Item>());
  std::vector<int> ids;
  ids.reserve(ordered.size());
  for (const auto& [score, id] : ordered) {
    (void)score;
    ids.push_back(id);
  }
  return ids;
}

std::vector<int16_t> QuantizeCorpus(const std::vector<float>& corpus,
                                    int scale) {
  std::vector<int16_t> result(corpus.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (size_t i = 0; i < corpus.size(); ++i) {
    const long value = std::lround(static_cast<double>(corpus[i]) * scale);
    if (value < std::numeric_limits<int16_t>::min() ||
        value > std::numeric_limits<int16_t>::max()) {
      throw std::runtime_error("quantized corpus value exceeds int16 range");
    }
    result[i] = static_cast<int16_t>(value);
  }
  return result;
}

std::vector<int16_t> QuantizeQuery(const float* query, int dim, int scale) {
  std::vector<int16_t> result(static_cast<size_t>(dim));
  for (int j = 0; j < dim; ++j)
    result[j] = static_cast<int16_t>(
        std::lround(static_cast<double>(query[j]) * scale));
  return result;
}

int64_t QuantizedInnerProduct(const int16_t* a, const int16_t* b, int dim) {
  int64_t result = 0;
  for (int j = 0; j < dim; ++j)
    result += static_cast<int32_t>(a[j]) * static_cast<int32_t>(b[j]);
  return result;
}

double SetAgreement(const std::vector<int>& a, const std::vector<int>& b,
                    int k) {
  return RecallAtK(a, b, k);
}

EvalOutput EvaluateRouted(
    const std::vector<float>& corpus,
    const std::vector<int16_t>* quantized_corpus,
    const std::vector<float>& queries,
    const std::vector<std::vector<int>>& qrels,
    const std::vector<std::vector<int>>& clusters,
    const HnswRouter& router,
    const std::vector<int>& probes,
    const std::vector<std::vector<int>>* reference_ranks,
    const std::vector<std::vector<int>>* reference_routes,
    int n_docs, int dim, int n_queries, int k, int mrr_k,
    bool exact, int scale) {
  const int rank_k = std::max(k, mrr_k);
  const int max_probe = probes.back();
  EvalOutput output;
  output.rows.resize(static_cast<size_t>(n_queries) * probes.size());
  output.ranks.resize(static_cast<size_t>(n_queries) * probes.size());
  output.routes.resize(static_cast<size_t>(n_queries) * probes.size());

  // Populate the exact-point cache before entering the parallel region.
  if (exact && n_queries > 0) {
    std::vector<float> warmup(queries.begin(), queries.begin() + dim);
    (void)router.ExactSearch(warmup, max_probe);
  }

#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic)
#endif
  for (int qi = 0; qi < n_queries; ++qi) {
    const float* query = queries.data() + static_cast<size_t>(qi) * dim;
    std::vector<float> query_vec(query, query + dim);
    Timer route_timer;
    const std::vector<int> all_routes = exact
        ? router.ExactSearch(query_vec, max_probe)
        : router.Search(query_vec, max_probe);
    const double route_ms = route_timer.ElapsedMs();
    std::vector<int16_t> query_q;
    if (quantized_corpus) query_q = QuantizeQuery(query, dim, scale);

    for (size_t pi = 0; pi < probes.size(); ++pi) {
      const int n_probe = probes[pi];
      const size_t offset = static_cast<size_t>(qi) * probes.size() + pi;
      const int use = std::min(n_probe, static_cast<int>(all_routes.size()));
      std::vector<int> selected(all_routes.begin(), all_routes.begin() + use);

      std::vector<int> ids;
      size_t reserve = 0;
      for (int shard : selected) reserve += clusters[shard].size();
      ids.reserve(reserve);
      Timer score_timer;
      std::vector<int> ranked;
      if (quantized_corpus) {
        std::vector<int64_t> scores;
        scores.reserve(reserve);
        for (int shard : selected) {
          for (int doc : clusters[shard]) {
            if (doc < 0 || doc >= n_docs) continue;
            ids.push_back(doc);
            scores.push_back(QuantizedInnerProduct(
                quantized_corpus->data() + static_cast<size_t>(doc) * dim,
                query_q.data(), dim));
          }
        }
        ranked = TopKUniqueIdsByScore(ids, scores, rank_k,
                                      ScoreOrder::HigherIsBetter);
      } else {
        std::vector<float> scores;
        scores.reserve(reserve);
        for (int shard : selected) {
          for (int doc : clusters[shard]) {
            if (doc < 0 || doc >= n_docs) continue;
            ids.push_back(doc);
            scores.push_back(ComputeInnerProduct(
                corpus.data() + static_cast<size_t>(doc) * dim, query, dim));
          }
        }
        ranked = TopKUniqueIdsByScore(ids, scores, rank_k,
                                      ScoreOrder::HigherIsBetter);
      }
      const double scoring_ms = score_timer.ElapsedMs();

      Row row;
      row.query_id = qi;
      row.router = exact ? "exact" : "hnsw";
      row.score_mode = quantized_corpus ? "quantized" : "fp32";
      row.stage = row.router + "_" + row.score_mode;
      row.n_probe = n_probe;
      row.scale = scale;
      row.candidates = static_cast<int>(ids.size());
      if (qi < static_cast<int>(qrels.size()) && !qrels[qi].empty()) {
        row.recall = RecallAtK(ranked, qrels[qi], k);
        row.mrr = MRRAtK(ranked, qrels[qi], mrr_k);
      }
      if (reference_ranks) {
        row.topk_agreement = SetAgreement(
            ranked, (*reference_ranks)[offset], k);
      } else {
        row.topk_agreement = 1.0;
      }
      if (reference_routes) {
        row.route_agreement = SetAgreement(
            selected, (*reference_routes)[offset], n_probe);
      } else {
        row.route_agreement = 1.0;
      }
      // One routing operation produces the full ordering used by every probe.
      row.routing_ms = route_ms;
      row.scoring_ms = scoring_ms;
      output.rows[offset] = std::move(row);
      output.ranks[offset] = std::move(ranked);
      output.routes[offset] = std::move(selected);
    }
  }
  return output;
}

void AppendRows(std::vector<Row>* dst, std::vector<Row>&& src) {
  dst->insert(dst->end(), std::make_move_iterator(src.begin()),
              std::make_move_iterator(src.end()));
}

}  // namespace

int main(int argc, char** argv) {
  std::cout << std::unitbuf;
  const std::string dataset = GetArg(argc, argv, "--dataset", "dataset");
  const std::string corpus_path = GetArg(argc, argv, "--corpus", "");
  const std::string queries_path = GetArg(argc, argv, "--queries", "");
  const std::string qrels_path = GetArg(argc, argv, "--qrels", "");
  const std::string gp_prefix = GetArg(argc, argv, "--gp-prefix", "");
  const std::string overlap = GetArg(argc, argv, "--overlap", "");
  const std::string out_path = GetArg(argc, argv, "--out", "");
  const int requested_k = std::stoi(GetArg(argc, argv, "--n-clusters", "-1"));
  const int max_queries = std::stoi(GetArg(argc, argv, "--max-queries", "1000"));
  const int k = std::stoi(GetArg(argc, argv, "--k", "10"));
  const int mrr_k = std::stoi(GetArg(argc, argv, "--mrr-k", "10"));
  const int voting_neighbors =
      std::stoi(GetArg(argc, argv, "--voting-neighbors", "60"));
  const int ef_search = std::stoi(GetArg(argc, argv, "--ef-search", "200"));
  const uint32_t prime = static_cast<uint32_t>(
      std::stoul(GetArg(argc, argv, "--prime", "65537")));
  const auto probes = ParsePositiveInts(GetArg(argc, argv, "--probes", "1,2,4,8"));
  auto scales = ParsePositiveInts(GetArg(argc, argv, "--scales", "32,64,128"));
  const HnswMetric metric =
      ParseHnswMetric(GetArg(argc, argv, "--router-metric", "ip"));
  const std::string vote_name = GetArg(argc, argv, "--vote", "min");
  const VoteMode vote = ParseVoteMode(vote_name);
  const double alpha = std::stod(GetArg(argc, argv, "--alpha", "1"));
  const double beta = std::stod(GetArg(argc, argv, "--beta", "1"));
  const bool skip_full = HasFlag(argc, argv, "--skip-full");
  const bool skip_exact = HasFlag(argc, argv, "--skip-exact");

  if (corpus_path.empty() || queries_path.empty() || qrels_path.empty() ||
      gp_prefix.empty() || overlap.empty() || out_path.empty() || probes.empty()) {
    std::cerr
        << "Usage: eval_approximations --dataset NAME --corpus C --queries Q "
           "--qrels R --gp-prefix P --overlap F --out CSV "
           "[--n-clusters K] [--max-queries N] [--probes 1,2,4,8] "
           "[--scales 32,64,128] [--router-metric ip|l2] "
           "[--skip-full] [--skip-exact]\n";
    return 1;
  }

  try {
    const auto artifact = IMPRESS::ResolveOgpArtifact(
        gp_prefix, "", requested_k, overlap, -1);
    auto partition = OverlappingClusters::LoadFromFile(artifact.clusters_path);
    int n_docs = 0, dim = 0, n_queries = 0, query_dim = 0;
    auto corpus = LoadF32Matrix(corpus_path, &n_docs, &dim,
                                partition.num_points());
    auto queries = LoadF32Matrix(queries_path, &n_queries, &query_dim,
                                 max_queries);
    if (query_dim != dim) throw std::runtime_error("query dimension mismatch");
    auto qrels = LoadQrelsInt(qrels_path, n_queries);

    const int safe_scale = IMPRESS::ComputeSafeScale(prime, dim);
    scales.push_back(safe_scale);
    std::sort(scales.begin(), scales.end());
    scales.erase(std::unique(scales.begin(), scales.end()), scales.end());
    for (int scale : scales) {
      if (scale > safe_scale) {
        throw std::runtime_error("requested scale " + std::to_string(scale) +
                                 " exceeds safe scale " +
                                 std::to_string(safe_scale));
      }
    }

    HnswRouter router(artifact.hnsw_path(), artifact.routing_partition_path(),
                      dim, voting_neighbors, ef_search, metric, vote, alpha,
                      beta);
    std::cout << "Dataset " << dataset << ": " << n_docs << " x " << dim
              << ", queries=" << n_queries
              << ", shards=" << partition.num_clusters()
              << ", safe_scale=" << safe_scale << "\n";

    std::vector<Row> all_rows;
    std::vector<std::vector<int>> full_ranks(static_cast<size_t>(n_queries));
    if (!skip_full) {
      std::cout << "  exhaustive FP32 baseline...\n";
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic)
#endif
      for (int qi = 0; qi < n_queries; ++qi) {
        const float* query = queries.data() + static_cast<size_t>(qi) * dim;
        Timer timer;
        auto ranked = TopKAllFp32(corpus.data(), n_docs, dim, query,
                                  std::max(k, mrr_k));
        Row row;
        row.query_id = qi;
        row.stage = "full_fp32";
        row.router = "full";
        row.score_mode = "fp32";
        row.n_probe = partition.num_clusters();
        row.candidates = n_docs;
        row.recall = RecallAtK(ranked, qrels[qi], k);
        row.mrr = MRRAtK(ranked, qrels[qi], mrr_k);
        row.topk_agreement = 1.0;
        row.route_agreement = 1.0;
        row.scoring_ms = timer.ElapsedMs();
        full_ranks[qi] = std::move(ranked);
#if defined(_OPENMP)
#pragma omp critical
#endif
        all_rows.push_back(std::move(row));
      }
    }

    EvalOutput exact_fp;
    if (!skip_exact) {
      std::cout << "  exact routing + FP32 scoring...\n";
      exact_fp = EvaluateRouted(
          corpus, nullptr, queries, qrels, partition.clusters(), router,
          probes, nullptr, nullptr, n_docs, dim, n_queries, k, mrr_k,
          true, 0);
      AppendRows(&all_rows, std::move(exact_fp.rows));
    }

    std::cout << "  HNSW routing + FP32 scoring...\n";
    const std::vector<std::vector<int>>* exact_routes =
        skip_exact ? nullptr : &exact_fp.routes;
    auto hnsw_fp = EvaluateRouted(
        corpus, nullptr, queries, qrels, partition.clusters(), router, probes,
        nullptr, exact_routes, n_docs, dim, n_queries, k, mrr_k, false, 0);
    AppendRows(&all_rows, std::move(hnsw_fp.rows));

    for (int scale : scales) {
      std::cout << "  quantizing corpus at S=" << scale << "...\n";
      auto corpus_q = QuantizeCorpus(corpus, scale);
      std::cout << "  HNSW routing + quantized scoring at S=" << scale
                << "...\n";
      auto quant = EvaluateRouted(
          corpus, &corpus_q, queries, qrels, partition.clusters(), router,
          probes, &hnsw_fp.ranks, exact_routes, n_docs, dim, n_queries, k,
          mrr_k, false, scale);
      AppendRows(&all_rows, std::move(quant.rows));
    }

    std::sort(all_rows.begin(), all_rows.end(), [](const Row& a, const Row& b) {
      if (a.query_id != b.query_id) return a.query_id < b.query_id;
      if (a.stage != b.stage) return a.stage < b.stage;
      if (a.n_probe != b.n_probe) return a.n_probe < b.n_probe;
      return a.scale < b.scale;
    });
    std::ofstream out(out_path);
    if (!out) throw std::runtime_error("cannot open output: " + out_path);
    out << "dataset,n_docs,dim,num_queries,query_id,stage,router,score_mode,"
           "n_probe,scale,candidates,recall_at_k,mrr_at_k,topk_agreement,"
           "route_agreement,routing_ms,scoring_ms\n";
    out << std::setprecision(10);
    for (const Row& row : all_rows) {
      out << dataset << ',' << n_docs << ',' << dim << ',' << n_queries << ','
          << row.query_id << ',' << row.stage << ',' << row.router << ','
          << row.score_mode << ',' << row.n_probe << ',' << row.scale << ','
          << row.candidates << ',' << row.recall << ',' << row.mrr << ','
          << row.topk_agreement << ',' << row.route_agreement << ','
          << row.routing_ms << ',' << row.scoring_ms << '\n';
    }
    std::cout << "  wrote " << all_rows.size() << " per-query rows to "
              << out_path << "\n";
  } catch (const std::exception& error) {
    std::cerr << "eval_approximations: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
