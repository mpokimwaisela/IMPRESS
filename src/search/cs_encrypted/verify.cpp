#include "matrix_builder.h"
#include "quantize.h"

#include "assignment.h"
#include "ivf_utils.h"
#include "k_means.h"
#include "math_utils.h"
#include "ranking.h"

#include "emvp/slsn_mvp.h"
#include "emvp/matrix.h"
#include "emvp/utils.h"

#include "io_utils.h"
#include "metrics.h"
#include "timing_utils.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

std::string GetArg(int argc, char** argv, const std::string& key, const std::string& def) {
  for (int i = 1; i + 1 < argc; ++i)
    if (argv[i] == key) return argv[i + 1];
  return def;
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
  std::cout << "Assigning corpus vectors to centroids...\n";
  timer.Reset();
  auto assignments = AssignVectorsToCentroids(
      corpus, n_samples, dim, quantizer.centroids(), n_clusters);
  std::cout << "Vector assignment: " << timer.ElapsedMs() << " ms\n";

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

  emvp::SlsnMVP mvp(params);
  emvp::SecretKey sk = mvp.KeyGen(seed);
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
    // Copy the pre-normalized query
    std::vector<float> q(queries.begin() + static_cast<size_t>(qi) * dim,
                         queries.begin() + static_cast<size_t>(qi + 1) * dim);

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
        const float* v = corpus.data() + static_cast<size_t>(orig_id) * dim;
        float ip = ComputeInnerProduct(v, q.data(), dim);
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
    auto enc_topk =
        TopKIdsByScore(enc_ids, enc_scores, k, ScoreOrder::HigherIsBetter);
    auto plain_topk =
        TopKIdsByScore(plain_ids, plain_scores, k, ScoreOrder::HigherIsBetter);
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
