#include "quantize.h"
#include "matrix_builder.h"

#include "emvp_cc/slsn_mvp.h"
#include "emvp_cc/utils.h"
#include "emvp_cc/matrix.h"

#include "k_means.h"
#include "ivf_utils.h"
#include "io_utils.h"
#include "metrics.h"
#include "timing_utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

float Dot(const float* a, const float* b, int d) {
  float s = 0.0f;
  for (int i = 0; i < d; ++i) s += a[i] * b[i];
  return s;
}

std::vector<int> AssignVectors(const std::vector<float>& data, int n, int dim,
                               const std::vector<float>& centroids, int k) {
  std::vector<int> assignments(n);
  for (int i = 0; i < n; ++i) {
    const float* v = data.data() + static_cast<size_t>(i) * dim;
    float best = 1e30f;
    int best_c = 0;
    for (int c = 0; c < k; ++c) {
      const float* cent = centroids.data() + static_cast<size_t>(c) * dim;
      float dist = 0.0f;
      for (int d = 0; d < dim; ++d) {
        float diff = v[d] - cent[d];
        dist += diff * diff;
      }
      if (dist < best) { best = dist; best_c = c; }
    }
    assignments[i] = best_c;
  }
  return assignments;
}

std::vector<int> TopKBySigned(const std::vector<int32_t>& ids,
                              const std::vector<int32_t>& scores, int k) {
  std::vector<std::pair<int32_t, int32_t>> items;
  items.reserve(ids.size());
  for (size_t i = 0; i < ids.size(); ++i)
    items.emplace_back(scores[i], ids[i]);
  int k_use = std::min(k, static_cast<int>(items.size()));
  auto cmp = [](const auto& a, const auto& b) { return a.first > b.first; };
  if (k_use < static_cast<int>(items.size()))
    std::nth_element(items.begin(), items.begin() + k_use, items.end(), cmp);
  std::sort(items.begin(), items.begin() + k_use, cmp);
  std::vector<int> out;
  out.reserve(k_use);
  for (int i = 0; i < k_use; ++i) out.push_back(items[i].second);
  return out;
}

std::vector<int> TopKByFloat(const std::vector<int>& ids,
                             const std::vector<float>& scores, int k) {
  std::vector<std::pair<float, int>> items;
  items.reserve(ids.size());
  for (size_t i = 0; i < ids.size(); ++i)
    items.emplace_back(scores[i], ids[i]);
  int k_use = std::min(k, static_cast<int>(items.size()));
  auto cmp = [](const auto& a, const auto& b) { return a.first > b.first; };
  if (k_use < static_cast<int>(items.size()))
    std::nth_element(items.begin(), items.begin() + k_use, items.end(), cmp);
  std::sort(items.begin(), items.begin() + k_use, cmp);
  std::vector<int> out;
  out.reserve(k_use);
  for (int i = 0; i < k_use; ++i) out.push_back(items[i].second);
  return out;
}

std::string GetArg(int argc, char** argv, const std::string& key, const std::string& def) {
  for (int i = 1; i + 1 < argc; ++i)
    if (argv[i] == key) return argv[i + 1];
  return def;
}

bool HasFlag(int argc, char** argv, const std::string& flag) {
  for (int i = 1; i < argc; ++i)
    if (argv[i] == flag) return true;
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  std::string corpus_path  = GetArg(argc, argv, "--corpus", "");
  std::string queries_path = GetArg(argc, argv, "--queries", "");
  int n_clusters   = std::stoi(GetArg(argc, argv, "--n-clusters", "8"));
  int n_probe      = std::stoi(GetArg(argc, argv, "--n-probe", "4"));
  int k            = std::stoi(GetArg(argc, argv, "--k", "10"));
  int max_corpus   = std::stoi(GetArg(argc, argv, "--max-corpus", "500"));
  int max_queries  = std::stoi(GetArg(argc, argv, "--max-queries", "5"));
  int64_t seed     = std::stoll(GetArg(argc, argv, "--seed", "42"));

  if (corpus_path.empty() || queries_path.empty()) {
    std::cerr << "Usage: enc_ivf_verify --corpus <path> --queries <path> "
              << "[--n-clusters N] [--n-probe N] [--k N] "
              << "[--max-corpus N] [--max-queries N] [--seed N]\n";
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

  std::cout << "Corpus: " << n_samples << " x " << dim
            << "  Queries: " << n_queries << " x " << q_dim << "\n"
            << "Clusters: " << n_clusters << "  n_probe: " << n_probe
            << "  k: " << k << "\n";

  // 2. Train k-means
  Timer timer;
  KMeansQuantizer quantizer(n_clusters, dim);
  quantizer.TrainSubsampled(corpus, n_samples);
  std::cout << "K-means training: " << timer.ElapsedMs() << " ms\n";

  // 3. Assign vectors to clusters
  auto assignments = AssignVectors(corpus, n_samples, dim,
                                   quantizer.centroids(), n_clusters);

  // 4. Build IVF matrix
  timer.Reset();
  enc_ivf::QuantParams qp = enc_ivf::DefaultQuantParams(dim);
  std::cout << "Quantization: p=" << qp.p << " S=" << qp.scale << "\n";

  enc_ivf::IvfMatrixData ivf_data = enc_ivf::BuildIvfMatrix(
      corpus.data(), n_samples, dim, n_clusters, assignments, qp);
  std::cout << "IVF matrix: " << ivf_data.M_max << " x ("
            << ivf_data.K << " * " << ivf_data.D << " = "
            << ivf_data.K * ivf_data.D << ")\n";
  std::cout << "BuildIvfMatrix: " << timer.ElapsedMs() << " ms\n";

  // 5. EMVP-CC setup
  timer.Reset();
  uint32_t KD = ivf_data.K * ivf_data.D;
  emvpcc::SlsnDerivedParams derived = emvpcc::GetSlsnParams(128.0, 1.25, KD, ivf_data.M_max);
  std::cout << "EMVP params: l=" << derived.l << " k=" << derived.k
            << " n=" << derived.n << " s=" << derived.s << " b=" << derived.b
            << " m=" << derived.m << "\n";

  // Build the plaintext Fp matrix padded to derived.l columns.
  emvpcc::Matrix plaintext_matrix(derived.m, derived.l);
  for (uint32_t row = 0; row < ivf_data.M_max; ++row) {
    size_t src_offset = static_cast<size_t>(row) * KD;
    size_t dst_offset = static_cast<size_t>(row) * derived.l;
    std::memcpy(plaintext_matrix.data.data() + dst_offset,
                ivf_data.matrix_data.data() + src_offset,
                KD * sizeof(uint32_t));
  }

  // Setup EMVP
  emvpcc::SlsnParams params(qp.p);
  params.s = derived.s;  params.b = derived.b;
  params.k = derived.k;  params.l = derived.l;
  params.n = derived.n;  params.m = derived.m;

  emvpcc::SlsnMVP mvp(params);
  emvpcc::SecretKey sk = mvp.KeyGen(seed);
  auto tdm_mask = mvp.GenerateTDM(sk);
  auto encoded = mvp.Encode(sk, plaintext_matrix, tdm_mask);
  std::cout << "EMVP setup (keygen+tdm+encode): " << timer.ElapsedMs() << " ms\n";
  std::cout << "Encoded matrix: " << encoded.rows << " x " << encoded.cols
            << " (" << (static_cast<double>(encoded.rows) * encoded.cols * 4)
               / (1024.0 * 1024.0) << " MiB)\n\n";

  // 6. Per-query verification
  int total_match = 0, total_checked = 0;
  double total_topk_recall = 0.0;

  for (int qi = 0; qi < n_queries; ++qi) {
    // Normalize query
    std::vector<float> q(queries.begin() + static_cast<size_t>(qi) * dim,
                         queries.begin() + static_cast<size_t>(qi + 1) * dim);
    enc_ivf::L2Normalize(q.data(), dim);

    // Probe clusters
    auto probe_clusters = quantizer.Search(q, n_probe);

    // Quantize query to Fp
    auto q_fp = enc_ivf::QuantizeVec(q.data(), dim, qp);

    std::vector<int32_t> enc_ids, enc_scores;
    std::vector<int>     plain_ids;
    std::vector<float>   plain_scores;

    Timer query_timer;

    for (int c : probe_clusters) {
      // --- Encrypted path ---
      auto extended = enc_ivf::BuildExtendedQuery(q_fp, c, dim, derived.l);
      auto [client_query, aux] = mvp.Query(sk, extended);
      auto response = mvp.Answer(encoded, client_query);
      auto decoded = mvp.Decode(sk, response, aux);

      uint32_t sz = ivf_data.cluster_sizes[c];
      for (uint32_t row = 0; row < sz; ++row) {
        int32_t orig_id = ivf_data.id_map_flat[static_cast<size_t>(c) * ivf_data.M_max + row];
        enc_ids.push_back(orig_id);
        enc_scores.push_back(enc_ivf::FpToSignedScore(decoded[row], qp.p));
      }

      // --- Plaintext path ---
      for (uint32_t row = 0; row < sz; ++row) {
        int32_t orig_id = ivf_data.id_map_flat[static_cast<size_t>(c) * ivf_data.M_max + row];
        std::vector<float> v(corpus.data() + static_cast<size_t>(orig_id) * dim,
                             corpus.data() + static_cast<size_t>(orig_id + 1) * dim);
        enc_ivf::L2Normalize(v.data(), dim);
        float ip = Dot(v.data(), q.data(), dim);
        plain_ids.push_back(orig_id);
        plain_scores.push_back(ip);
      }
    }

    double query_ms = query_timer.ElapsedMs();

    // Element-wise comparison
    int query_match = 0;
    for (size_t i = 0; i < enc_ids.size(); ++i) {
      float expected_fp = plain_scores[i] * qp.scale * qp.scale;
      int32_t expected_int = static_cast<int32_t>(std::round(expected_fp));
      int32_t enc_int = enc_scores[i];
      if (std::abs(enc_int - expected_int) <= dim) {
        query_match++;
      } else {
        std::cerr << "  MISMATCH q=" << qi << " vec=" << enc_ids[i]
                  << " expected~" << expected_int << " got=" << enc_int
                  << " delta=" << std::abs(enc_int - expected_int) << "\n";
      }
    }
    total_match += query_match;
    total_checked += static_cast<int>(enc_ids.size());

    // Top-k comparison
    auto enc_topk = TopKBySigned(enc_ids, enc_scores, k);
    auto plain_topk = TopKByFloat(plain_ids, plain_scores, k);
    double recall = RecallAtK(enc_topk, plain_topk, k);
    total_topk_recall += recall;

    std::cout << "Query " << qi << ": " << query_match << "/"
              << enc_ids.size() << " element match, recall@" << k
              << "=" << recall << ", " << query_ms << " ms\n";
  }

  // Summary
  std::cout << "\n=== SUMMARY ===\n";
  std::cout << "Element-wise match: " << total_match << "/" << total_checked;
  if (total_checked > 0)
    std::cout << " (" << (100.0 * total_match / total_checked) << "%)";
  std::cout << "\n";
  std::cout << "Avg top-" << k << " recall (enc vs plain): "
            << (n_queries > 0 ? total_topk_recall / n_queries : 0.0) << "\n";

  return 0;
}
