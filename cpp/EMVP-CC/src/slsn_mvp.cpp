#include "emvp_cc/slsn_mvp.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "emvp_cc/linear_code.h"
#include "emvp_cc/profiler.h"
#include "matrixShapeTransform.h"
#include "mvp.h"

namespace emvpcc {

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
  std::vector<uint32_t> encoded;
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
      encoded.assign(static_cast<size_t>(input.rows) * params_.n, 0);
      // Copy identity part: first l columns of each encoded row from input
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
      for (uint32_t i = 0; i < input.rows; ++i) {
        const size_t in_start = static_cast<size_t>(i) * input.cols;
        const size_t out_start = static_cast<size_t>(i) * params_.n;
        std::memcpy(encoded.data() + out_start,
                    input.data.data() + in_start,
                    static_cast<size_t>(params_.l) * sizeof(uint32_t));
      }
    }

    {
      Profiler::ScopedTimer timer(profiler, kMatMulStage);
      // Tiled matrix-matrix multiply for coded part (columns l .. l+k-1)
      MatMatProduct(
          input.data.data(),
          rlc_matrix.data(),
          encoded.data() + params_.l,
          input.rows,
          params_.k,
          params_.l,
          params_.n,
          params_.p);
    }

    {
      Profiler::ScopedTimer timer(profiler, kAddMaskStage);
      params_.field.AddVectors(encoded, 0, encoded, 0, mask, 0, encoded.size());
    }

    {
      Profiler::ScopedTimer timer(profiler, kTransformLayoutStage);
      blockwise_encoded.assign(encoded.size(), 0);
      TransformRowMajorToBlockRowMajor(
          encoded.data(),
          blockwise_encoded.data(),
          params_.m,
          params_.n,
          params_.s);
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

std::vector<uint32_t> SlsnMVP::Answer(const Matrix& encoded_matrix,
                                      const SlsnQuery& client_query) const {
  if (encoded_matrix.rows != params_.m || encoded_matrix.cols != params_.n) {
    throw std::invalid_argument("Answer matrix dimensions do not match SlsnParams");
  }

  if (client_query.vec.size() < params_.n) {
    throw std::invalid_argument("Query vector length must be at least n");
  }

  std::vector<uint32_t> result(static_cast<size_t>(params_.s) * params_.m, 0);
  BlockMatVecProduct(encoded_matrix.data.data(),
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

}  // namespace emvpcc
