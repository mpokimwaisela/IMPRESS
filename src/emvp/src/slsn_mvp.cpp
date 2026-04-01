#include "emvp/slsn_mvp.h"

#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <stdexcept>

#include "emvp/linear_code.h"
#include "emvp/profiler.h"
#include "mvp.h"

namespace emvp {

namespace {

inline uint32_t AddModP(uint32_t a, uint32_t b, uint32_t p) {
  const uint64_t sum = static_cast<uint64_t>(a) + b;
  return static_cast<uint32_t>((sum >= p) ? (sum - p) : sum);
}

void AddContiguousModP(const uint32_t* a,
                       const uint32_t* b,
                       uint32_t* dst,
                       uint32_t length,
                       uint32_t p) {
#if defined(__AVX2__)
  uint32_t i = 0;
  if (p <= 0x80000000u) {
    const __m256i vp = _mm256_set1_epi32(static_cast<int>(p));
    const __m256i sign = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    const __m256i threshold =
        _mm256_xor_si256(_mm256_set1_epi32(static_cast<int>(p - 1)), sign);

    for (; i + 8 <= length; i += 8) {
      const __m256i av =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
      const __m256i bv =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
      const __m256i sum = _mm256_add_epi32(av, bv);
      const __m256i sum_unsigned = _mm256_xor_si256(sum, sign);
      const __m256i ge = _mm256_cmpgt_epi32(sum_unsigned, threshold);
      const __m256i sub = _mm256_and_si256(ge, vp);
      const __m256i res = _mm256_sub_epi32(sum, sub);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), res);
    }
  }

  for (; i < length; ++i) {
    dst[i] = AddModP(a[i], b[i], p);
  }
#else
  for (uint32_t i = 0; i < length; ++i) {
    dst[i] = AddModP(a[i], b[i], p);
  }
#endif
}

void BatchDualMatVecProduct(const uint32_t* dual_matrix,
                            const std::vector<uint32_t>& coeff_batch,
                            uint32_t batch_size,
                            uint32_t l,
                            uint32_t k,
                            uint32_t p,
                            std::vector<uint32_t>* out) {
  if (batch_size == 0 || l == 0 || k == 0) {
    out->clear();
    return;
  }

  const uint32_t padded_batch =
#if defined(__AVX2__)
      (batch_size + 7u) & ~7u;
#else
      batch_size;
#endif

  std::vector<uint32_t> coeff_transposed(static_cast<size_t>(k) * padded_batch, 0);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (uint32_t col = 0; col < k; ++col) {
    uint32_t* dst = coeff_transposed.data() + static_cast<size_t>(col) * padded_batch;
    for (uint32_t qi = 0; qi < batch_size; ++qi) {
      dst[qi] = coeff_batch[static_cast<size_t>(qi) * k + col];
    }
  }

  out->assign(static_cast<size_t>(batch_size) * l, 0);

  const unsigned __int128 max_elem =
      static_cast<unsigned __int128>(p - 1) * static_cast<unsigned __int128>(p - 1);
  const unsigned __int128 max_row_sum = static_cast<unsigned __int128>(k) * max_elem;
  const bool can_use_u64_acc =
      max_row_sum <= static_cast<unsigned __int128>(std::numeric_limits<uint64_t>::max());

  if (can_use_u64_acc) {
#if defined(_OPENMP)
#pragma omp parallel
#endif
    {
      std::vector<uint64_t> acc(padded_batch, 0);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
      for (uint32_t row = 0; row < l; ++row) {
        std::fill(acc.begin(), acc.end(), 0);
        const uint32_t* dual_row = dual_matrix + static_cast<size_t>(row) * k;

        for (uint32_t col = 0; col < k; ++col) {
          const uint64_t dual_val = dual_row[col];
          const uint32_t* coeff_col =
              coeff_transposed.data() + static_cast<size_t>(col) * padded_batch;

#if defined(__AVX2__)
          uint32_t qi = 0;
          const __m256i dual64 = _mm256_set1_epi64x(static_cast<long long>(dual_val));
          for (; qi + 8 <= padded_batch; qi += 8) {
            const __m128i low128 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(coeff_col + qi));
            const __m128i high128 = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(coeff_col + qi + 4));
            const __m256i coeff_low = _mm256_cvtepu32_epi64(low128);
            const __m256i coeff_high = _mm256_cvtepu32_epi64(high128);
            __m256i acc_low = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(acc.data() + qi));
            __m256i acc_high = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(acc.data() + qi + 4));
            acc_low = _mm256_add_epi64(acc_low, _mm256_mul_epu32(coeff_low, dual64));
            acc_high = _mm256_add_epi64(acc_high, _mm256_mul_epu32(coeff_high, dual64));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc.data() + qi), acc_low);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc.data() + qi + 4), acc_high);
          }
          for (; qi < batch_size; ++qi) {
            acc[qi] += dual_val * coeff_col[qi];
          }
#else
          for (uint32_t qi = 0; qi < batch_size; ++qi) {
            acc[qi] += dual_val * coeff_col[qi];
          }
#endif
        }

        for (uint32_t qi = 0; qi < batch_size; ++qi) {
          (*out)[static_cast<size_t>(qi) * l + row] =
              static_cast<uint32_t>(acc[qi] % p);
        }
      }
    }
    return;
  }

#if defined(_OPENMP)
#pragma omp parallel
#endif
  {
    std::vector<unsigned __int128> acc(batch_size, 0);
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
    for (uint32_t row = 0; row < l; ++row) {
      std::fill(acc.begin(), acc.end(), static_cast<unsigned __int128>(0));
      const uint32_t* dual_row = dual_matrix + static_cast<size_t>(row) * k;

      for (uint32_t col = 0; col < k; ++col) {
        const unsigned __int128 dual_val = dual_row[col];
        const uint32_t* coeff_col =
            coeff_transposed.data() + static_cast<size_t>(col) * padded_batch;
        for (uint32_t qi = 0; qi < batch_size; ++qi) {
          acc[qi] += dual_val * coeff_col[qi];
        }
      }

      for (uint32_t qi = 0; qi < batch_size; ++qi) {
        (*out)[static_cast<size_t>(qi) * l + row] =
            static_cast<uint32_t>(acc[qi] % p);
      }
    }
  }
}

void MaterializeBlockRowMajorWithMask(const Matrix& input,
                                      const std::vector<uint32_t>& coded,
                                      const std::vector<uint32_t>& mask,
                                      uint32_t l,
                                      uint32_t k,
                                      uint32_t s,
                                      uint32_t p,
                                      std::vector<uint32_t>* out) {
  const uint32_t m = input.rows;
  const uint32_t n = l + k;
  const uint32_t b = n / s;

  out->resize(static_cast<size_t>(m) * n);
  uint32_t* out_data = out->data();

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (uint32_t row = 0; row < m; ++row) {
    const uint32_t* input_row = input.data.data() + static_cast<size_t>(row) * l;
    const uint32_t* coded_row = coded.data() + static_cast<size_t>(row) * k;
    const uint32_t* mask_row = mask.data() + static_cast<size_t>(row) * n;

    for (uint32_t blk = 0; blk < s; ++blk) {
      const uint32_t block_start = blk * b;
      const uint32_t block_end = block_start + b;
      uint32_t* dst = out_data + (static_cast<size_t>(blk) * m + row) * b;

      const uint32_t identity_len =
          (block_start < l) ? std::min<uint32_t>(b, l - block_start) : 0;
      if (identity_len > 0) {
        AddContiguousModP(input_row + block_start, mask_row + block_start, dst,
                          identity_len, p);
      }

      if (block_end > l) {
        const uint32_t coded_start = std::max(block_start, l);
        const uint32_t coded_len = block_end - coded_start;
        const uint32_t coded_row_offset = coded_start - l;
        const uint32_t dst_offset = coded_start - block_start;
        if (coded_len > 0) {
          AddContiguousModP(coded_row + coded_row_offset, mask_row + coded_start,
                            dst + dst_offset, coded_len, p);
        }
      }
    }
  }
}

}  // namespace

SlsnMVP::SlsnMVP(SlsnParams params) : params_(std::move(params)) {}

SecretKey SlsnMVP::KeyGen(int64_t seed) const {
  SecretKey sk;
  sk.linear_code_key = seed;
  sk.pre_loaded_matrix = linear_code::Generate1DDualMatrix(params_.l, params_.k, params_.field, seed);

  sk.tdm = TDM(
      params_.m,
      params_.n,
      params_.p,
      seed + 1,
      seed + (1LL << 10),
      seed + (1LL << 11),
      seed + (1LL << 12),
      seed + (1LL << 13));

  return sk;
}

std::vector<uint32_t> SlsnMVP::GenerateTDM(SecretKey& sk) const {
  return sk.tdm.GenerateFlattenedTrapDooredMatrix();
}

Matrix SlsnMVP::Encode(const SecretKey& sk, const Matrix& input,
                       const std::vector<uint32_t>& mask) const {
  if (input.rows != params_.m || input.cols != params_.l) {
    throw std::invalid_argument("Encode input dimensions do not match SlsnParams");
  }

  if (mask.size() != static_cast<size_t>(params_.m) * params_.n) {
    throw std::invalid_argument("Encode mask length must be m*n");
  }

  enum EncodeProfileStage : size_t {
    kRlcPrepStage = 0,
    kIdentityCopyStage = 1,
    kMatMulStage = 2,
    kAddMaskStage = 3,
    kTransformLayoutStage = 4,
    kTotalStage = 5,
    kEncodeProfileStageCount = 6,
  };

  Profiler profiler(kEncodeProfileStageCount);
  std::vector<uint32_t> rlc_matrix;
  std::vector<uint32_t> coded;
  std::vector<uint32_t> blockwise_encoded;

  {
    Profiler::ScopedTimer total_timer(profiler, kTotalStage);
    {
      Profiler::ScopedTimer timer(profiler, kRlcPrepStage);
      if (sk.pre_loaded_matrix.size() == static_cast<size_t>(params_.l) * params_.k) {
        rlc_matrix = linear_code::Generate1DRLCMatrixFromDual(
            params_.l, params_.k, params_.field, sk.pre_loaded_matrix);
      } else {
        rlc_matrix = linear_code::Generate1DRLCMatrix(
            params_.l, params_.k, params_.field, sk.linear_code_key);
      }
    }

    {
      Profiler::ScopedTimer timer(profiler, kIdentityCopyStage);
      coded.assign(static_cast<size_t>(input.rows) * params_.k, 0);
    }

    {
      Profiler::ScopedTimer timer(profiler, kMatMulStage);
      // Tiled matrix-matrix multiply for coded part, writing directly into the
      // compact m x k coded tail.
      MatMatProduct(
          input.data.data(),
          rlc_matrix.data(),
          coded.data(),
          input.rows,
          params_.k,
          params_.l,
          params_.k,
          params_.p);
    }

    {
      Profiler::ScopedTimer timer(profiler, kAddMaskStage);
      // Mask addition is fused into the blockwise materialization stage below.
    }

    {
      Profiler::ScopedTimer timer(profiler, kTransformLayoutStage);
      MaterializeBlockRowMajorWithMask(
          input, coded, mask, params_.l, params_.k, params_.s, params_.p,
          &blockwise_encoded);
    }
  }

  EncodeTiming timing;
  timing.rlc_prep_ns = profiler.Get(kRlcPrepStage);
  timing.identity_copy_ns = profiler.Get(kIdentityCopyStage);
  timing.matmul_ns = profiler.Get(kMatMulStage);
  timing.add_mask_ns = profiler.Get(kAddMaskStage);
  timing.transform_layout_ns = profiler.Get(kTransformLayoutStage);
  timing.total_ns = profiler.Get(kTotalStage);
  last_encode_timing_ = timing;

  return Matrix(params_.m, params_.n, std::move(blockwise_encoded));
}

std::pair<SlsnQuery, SlsnAux> SlsnMVP::Query(SecretKey& sk,
                                             const std::vector<uint32_t>& vec) const {
  if (vec.size() < params_.l) {
    throw std::invalid_argument("Query vector must have at least l entries");
  }

  enum QueryProfileStage : size_t {
    kDualPrepStage = 0,
    kSampleNullspaceStage = 1,
    kDualMatVecStage = 2,
    kEmbedCoeffStage = 3,
    kAddPlainQueryStage = 4,
    kEvalMaskStage = 5,
    kSampleScaleCoeffStage = 6,
    kScaleBlocksStage = 7,
    kTotalStage = 8,
    kQueryProfileStageCount = 9,
  };

  Profiler profiler(kQueryProfileStageCount);
  const std::vector<uint32_t>* dual_matrix = nullptr;
  std::vector<uint32_t> nullspace_coeff;
  std::vector<uint32_t> query_vector(params_.n, 0);
  std::vector<uint32_t> masks;
  std::vector<uint32_t> coeff;

  {
    Profiler::ScopedTimer total_timer(profiler, kTotalStage);
    {
      Profiler::ScopedTimer timer(profiler, kDualPrepStage);
      if (sk.pre_loaded_matrix.empty()) {
        sk.pre_loaded_matrix = linear_code::Generate1DDualMatrix(params_.l, params_.k,
                                                                 params_.field, sk.linear_code_key);
      }
      dual_matrix = &sk.pre_loaded_matrix;
    }

    {
      Profiler::ScopedTimer timer(profiler, kSampleNullspaceStage);
      nullspace_coeff = params_.field.SampleVector(params_.k);
    }

    {
      Profiler::ScopedTimer timer(profiler, kDualMatVecStage);
      MatVecProduct(
          dual_matrix->data(),
          nullspace_coeff.data(),
          query_vector.data(),
          params_.l,
          params_.k,
          params_.p);
    }

    {
      Profiler::ScopedTimer timer(profiler, kEmbedCoeffStage);
      std::copy(nullspace_coeff.begin(), nullspace_coeff.end(),
                query_vector.begin() + params_.l);
    }

    {
      Profiler::ScopedTimer timer(profiler, kAddPlainQueryStage);
      params_.field.AddVectors(query_vector, 0, query_vector, 0, vec, 0, params_.l);
    }

    {
      Profiler::ScopedTimer timer(profiler, kEvalMaskStage);
      masks = sk.tdm.EvaluationCircuit(query_vector);
    }

    {
      Profiler::ScopedTimer timer(profiler, kSampleScaleCoeffStage);
      coeff = params_.field.SampleInvertibleVec(params_.s);
    }

    {
      Profiler::ScopedTimer timer(profiler, kScaleBlocksStage);
      for (uint32_t i = 0; i < params_.s; ++i) {
        params_.field.MulVector(query_vector,
                                static_cast<size_t>(i) * params_.b,
                                query_vector,
                                static_cast<size_t>(i) * params_.b,
                                coeff[i],
                                params_.b);
      }
    }
  }

  QueryTiming timing;
  timing.dual_prep_ns = profiler.Get(kDualPrepStage);
  timing.sample_nullspace_ns = profiler.Get(kSampleNullspaceStage);
  timing.dual_matvec_ns = profiler.Get(kDualMatVecStage);
  timing.embed_coeff_ns = profiler.Get(kEmbedCoeffStage);
  timing.add_plain_query_ns = profiler.Get(kAddPlainQueryStage);
  timing.eval_mask_ns = profiler.Get(kEvalMaskStage);
  timing.sample_scale_coeff_ns = profiler.Get(kSampleScaleCoeffStage);
  timing.scale_blocks_ns = profiler.Get(kScaleBlocksStage);
  timing.total_ns = profiler.Get(kTotalStage);

  const std::chrono::nanoseconds dur{
      static_cast<std::chrono::nanoseconds::rep>(timing.eval_mask_ns)};

  SlsnQuery query{std::move(query_vector)};
  SlsnAux aux{std::move(coeff), std::move(masks), dur, timing};
  return {std::move(query), std::move(aux)};
}

std::pair<std::vector<SlsnQuery>, std::vector<SlsnAux>> SlsnMVP::QueryBatch(
    SecretKey& sk,
    const std::vector<std::vector<uint32_t>>& vecs) const {
  if (vecs.empty()) {
    return {};
  }
  for (const auto& vec : vecs) {
    if (vec.size() < params_.l) {
      throw std::invalid_argument("Each batch query vector must have at least l entries");
    }
  }

  const uint32_t batch_size = static_cast<uint32_t>(vecs.size());
  const std::vector<uint32_t>* dual_matrix = nullptr;
  std::vector<uint32_t> coeff_batch(static_cast<size_t>(batch_size) * params_.k, 0);
  std::vector<uint32_t> dual_products(static_cast<size_t>(batch_size) * params_.l, 0);
  std::vector<SlsnQuery> queries;
  std::vector<SlsnAux> aux_list;
  queries.reserve(batch_size);
  aux_list.reserve(batch_size);

  uint64_t dual_prep_ns = 0;
  uint64_t sample_nullspace_ns = 0;
  uint64_t dual_matvec_ns = 0;

  {
    Profiler profiler(3);
    enum BatchSharedStage : size_t {
      kDualPrepStage = 0,
      kSampleNullspaceStage = 1,
      kDualMatMulStage = 2,
    };

    {
      Profiler::ScopedTimer timer(profiler, kDualPrepStage);
      if (sk.pre_loaded_matrix.empty()) {
        sk.pre_loaded_matrix = linear_code::Generate1DDualMatrix(
            params_.l, params_.k, params_.field, sk.linear_code_key);
      }
      dual_matrix = &sk.pre_loaded_matrix;
    }

    {
      Profiler::ScopedTimer timer(profiler, kSampleNullspaceStage);
      for (uint32_t qi = 0; qi < batch_size; ++qi) {
        std::vector<uint32_t> coeff = params_.field.SampleVector(params_.k);
        std::copy(coeff.begin(), coeff.end(),
                  coeff_batch.begin() + static_cast<size_t>(qi) * params_.k);
      }
    }

    {
      Profiler::ScopedTimer timer(profiler, kDualMatMulStage);
      BatchDualMatVecProduct(dual_matrix->data(), coeff_batch, batch_size,
                             params_.l, params_.k, params_.p, &dual_products);
    }

    dual_prep_ns = profiler.Get(kDualPrepStage);
    sample_nullspace_ns = profiler.Get(kSampleNullspaceStage);
    dual_matvec_ns = profiler.Get(kDualMatMulStage);
  }

  const uint64_t dual_prep_share_ns = dual_prep_ns / batch_size;
  const uint64_t sample_nullspace_share_ns = sample_nullspace_ns / batch_size;
  const uint64_t dual_matvec_share_ns = dual_matvec_ns / batch_size;

  for (uint32_t qi = 0; qi < batch_size; ++qi) {
    enum QueryProfileStage : size_t {
      kEmbedCoeffStage = 0,
      kAddPlainQueryStage = 1,
      kEvalMaskStage = 2,
      kSampleScaleCoeffStage = 3,
      kScaleBlocksStage = 4,
      kTotalStage = 5,
      kStageCount = 6,
    };

    Profiler profiler(kStageCount);
    std::vector<uint32_t> query_vector(params_.n, 0);
    std::vector<uint32_t> masks;
    std::vector<uint32_t> coeff;

    {
      Profiler::ScopedTimer total_timer(profiler, kTotalStage);
      const uint32_t* dual_row =
          dual_products.data() + static_cast<size_t>(qi) * params_.l;
      std::copy(dual_row, dual_row + params_.l, query_vector.begin());

      {
        Profiler::ScopedTimer timer(profiler, kEmbedCoeffStage);
        const uint32_t* coeff_row =
            coeff_batch.data() + static_cast<size_t>(qi) * params_.k;
        std::copy(coeff_row, coeff_row + params_.k,
                  query_vector.begin() + params_.l);
      }

      {
        Profiler::ScopedTimer timer(profiler, kAddPlainQueryStage);
        params_.field.AddVectors(query_vector, 0, query_vector, 0, vecs[qi], 0,
                                 params_.l);
      }

      {
        Profiler::ScopedTimer timer(profiler, kEvalMaskStage);
        masks = sk.tdm.EvaluationCircuit(query_vector);
      }

      {
        Profiler::ScopedTimer timer(profiler, kSampleScaleCoeffStage);
        coeff = params_.field.SampleInvertibleVec(params_.s);
      }

      {
        Profiler::ScopedTimer timer(profiler, kScaleBlocksStage);
        for (uint32_t i = 0; i < params_.s; ++i) {
          params_.field.MulVector(query_vector,
                                  static_cast<size_t>(i) * params_.b,
                                  query_vector,
                                  static_cast<size_t>(i) * params_.b,
                                  coeff[i],
                                  params_.b);
        }
      }
    }

    QueryTiming timing;
    timing.dual_prep_ns = dual_prep_share_ns;
    timing.sample_nullspace_ns = sample_nullspace_share_ns;
    timing.dual_matvec_ns = dual_matvec_share_ns;
    timing.embed_coeff_ns = profiler.Get(kEmbedCoeffStage);
    timing.add_plain_query_ns = profiler.Get(kAddPlainQueryStage);
    timing.eval_mask_ns = profiler.Get(kEvalMaskStage);
    timing.sample_scale_coeff_ns = profiler.Get(kSampleScaleCoeffStage);
    timing.scale_blocks_ns = profiler.Get(kScaleBlocksStage);
    timing.total_ns = dual_prep_share_ns + sample_nullspace_share_ns +
                      dual_matvec_share_ns + profiler.Get(kTotalStage);

    const std::chrono::nanoseconds dur{
        static_cast<std::chrono::nanoseconds::rep>(timing.eval_mask_ns)};

    queries.push_back(SlsnQuery{std::move(query_vector)});
    aux_list.push_back(
        SlsnAux{std::move(coeff), std::move(masks), dur, timing});
  }

  return {std::move(queries), std::move(aux_list)};
}

std::vector<uint32_t> SlsnMVP::Answer(const Matrix& encoded_matrix,
                                      const SlsnQuery& client_query) const {
  if (encoded_matrix.rows != params_.m || encoded_matrix.cols != params_.n) {
    throw std::invalid_argument("Answer matrix dimensions do not match SlsnParams");
  }

  if (client_query.vec.size() < params_.n) {
    throw std::invalid_argument("Query vector length must be at least n");
  }

  std::vector<uint32_t> result(static_cast<size_t>(params_.s) * params_.m, 0);
  BlockMatVecProductOmp(encoded_matrix.data.data(),
                        client_query.vec.data(),
                        result.data(),
                        params_.m,
                        params_.n,
                        params_.s,
                        params_.p);

  return result;
}

std::vector<uint32_t> SlsnMVP::Decode(const SecretKey& /*sk*/,
                                      const std::vector<uint32_t>& response,
                                      const SlsnAux& aux) const {
  if (response.size() < static_cast<size_t>(params_.s) * params_.m) {
    throw std::invalid_argument("Response length must be at least s*m");
  }
  if (aux.coeff.size() < params_.s || aux.masks.size() < params_.m) {
    throw std::invalid_argument("Auxiliary vectors have invalid sizes");
  }

  std::vector<uint32_t> inv_coeff = params_.field.InvertVector(aux.coeff);

  std::vector<uint32_t> result(params_.m, 0);
  BlockVecMatProduct(response.data(), inv_coeff.data(), result.data(),
                     params_.s, params_.m, 1, params_.p);

  for (uint32_t i = 0; i < params_.m; ++i) {
    result[i] = params_.field.Sub(result[i], aux.masks[i]);
  }

  return result;
}

const SlsnParams& SlsnMVP::Params() const {
  return params_;
}

EncodeTiming SlsnMVP::LastEncodeTiming() const {
  return last_encode_timing_;
}

}  // namespace emvp
