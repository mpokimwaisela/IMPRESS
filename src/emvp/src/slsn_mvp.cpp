#include "slsn_mvp.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "linear_code.h"
#include "mvp/mvp.h"

namespace emvp {

namespace {

const std::vector<uint32_t>& EnsurePreloadedDualMatrix(SecretKey& sk,
                                                       const SlsnParams& params) {
  if (sk.pre_loaded_matrix.empty()) {
    sk.pre_loaded_matrix = linear_code::Generate1DDualMatrix(
        params.l, params.k, params.field, sk.linear_code_key);
  }
  return sk.pre_loaded_matrix;
}

void ApplyBlockCoefficients(const SlsnParams& params,
                            const std::vector<uint32_t>& coeff,
                            std::vector<uint32_t>* query_vector) {
  for (uint32_t i = 0; i < params.s; ++i) {
    params.field.MulVector(*query_vector,
                           static_cast<size_t>(i) * params.b,
                           *query_vector,
                           static_cast<size_t>(i) * params.b,
                           coeff[i],
                           params.b);
  }
}

void ValidateAuxSizes(const SlsnParams& params,
                      const SlsnAux& aux,
                      const char* context) {
  if (aux.coeff.size() < params.s || aux.masks.size() < params.m) {
    throw std::invalid_argument(context);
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

  std::vector<uint32_t> rlc_matrix;
  std::vector<uint32_t> coded;
  std::vector<uint32_t> blockwise_encoded;

  if (sk.pre_loaded_matrix.size() == static_cast<size_t>(params_.l) * params_.k) {
    rlc_matrix = linear_code::Generate1DRLCMatrixFromDual(
        params_.l, params_.k, params_.field, sk.pre_loaded_matrix);
  } else {
    rlc_matrix = linear_code::Generate1DRLCMatrix(
        params_.l, params_.k, params_.field, sk.linear_code_key);
  }

  coded.assign(static_cast<size_t>(input.rows) * params_.k, 0);
  blockwise_encoded.resize(static_cast<size_t>(input.rows) * params_.n);

  MatMatProduct(
      input.data.data(),
      rlc_matrix.data(),
      coded.data(),
      input.rows,
      params_.k,
      params_.l,
      params_.k,
      params_.p);

  MaterializeBlockRowMajorWithMask(
      input.data.data(),
      coded.data(),
      mask.data(),
      input.rows,
      params_.l,
      params_.k,
      params_.s,
      params_.p,
      blockwise_encoded.data());

  return Matrix(params_.m, params_.n, std::move(blockwise_encoded));
}

std::pair<SlsnQuery, SlsnAux> SlsnMVP::Query(SecretKey& sk,
                                             const std::vector<uint32_t>& vec) const {
  if (vec.size() < params_.l) {
    throw std::invalid_argument("Query vector must have at least l entries");
  }

  std::vector<uint32_t> nullspace_coeff;
  std::vector<uint32_t> query_vector(params_.n, 0);
  std::vector<uint32_t> masks;
  std::vector<uint32_t> coeff;

  const std::vector<uint32_t>& dual_matrix = EnsurePreloadedDualMatrix(sk, params_);

  nullspace_coeff = params_.field.SampleVector(params_.k);

  MatVecProduct(
      dual_matrix.data(),
      nullspace_coeff.data(),
      query_vector.data(),
      params_.l,
      params_.k,
      params_.p);

  std::copy(nullspace_coeff.begin(), nullspace_coeff.end(),
            query_vector.begin() + params_.l);

  params_.field.AddVectors(query_vector, 0, query_vector, 0, vec, 0, params_.l);

  masks = sk.tdm.EvaluationCircuit(query_vector);

  coeff = params_.field.SampleInvertibleVec(params_.s);
  ApplyBlockCoefficients(params_, coeff, &query_vector);

  SlsnQuery query{std::move(query_vector)};
  SlsnAux aux{std::move(coeff), std::move(masks)};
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
  std::vector<uint32_t> coeff_batch(static_cast<size_t>(batch_size) * params_.k, 0);
  std::vector<uint32_t> dual_products(static_cast<size_t>(batch_size) * params_.l, 0);
  std::vector<SlsnQuery> queries;
  std::vector<SlsnAux> aux_list;
  queries.reserve(batch_size);
  aux_list.reserve(batch_size);

  const std::vector<uint32_t>& dual_matrix = EnsurePreloadedDualMatrix(sk, params_);

  for (uint32_t qi = 0; qi < batch_size; ++qi) {
    std::vector<uint32_t> coeff = params_.field.SampleVector(params_.k);
    std::copy(coeff.begin(), coeff.end(),
              coeff_batch.begin() + static_cast<size_t>(qi) * params_.k);
  }

  BatchDualMatVecProduct(dual_matrix.data(), coeff_batch.data(), batch_size,
                         params_.l, params_.k, params_.p, dual_products.data());

  for (uint32_t qi = 0; qi < batch_size; ++qi) {
    std::vector<uint32_t> query_vector(params_.n, 0);
    std::vector<uint32_t> masks;
    std::vector<uint32_t> coeff;

    const uint32_t* dual_row = dual_products.data() + static_cast<size_t>(qi) * params_.l;
    std::copy(dual_row, dual_row + params_.l, query_vector.begin());

    const uint32_t* coeff_row = coeff_batch.data() + static_cast<size_t>(qi) * params_.k;
    std::copy(coeff_row, coeff_row + params_.k, query_vector.begin() + params_.l);

    params_.field.AddVectors(query_vector, 0, query_vector, 0, vecs[qi], 0,
                             params_.l);

    masks = sk.tdm.EvaluationCircuit(query_vector);

    coeff = params_.field.SampleInvertibleVec(params_.s);
    ApplyBlockCoefficients(params_, coeff, &query_vector);

    queries.emplace_back(SlsnQuery{std::move(query_vector)});
    aux_list.emplace_back(SlsnAux{std::move(coeff), std::move(masks)});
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

void SlsnMVP::AnswerBatch(const Matrix& encoded_matrix,
                          const uint32_t* query_batch,
                          uint32_t query_count,
                          uint32_t* out_batch) const {
  if (encoded_matrix.rows != params_.m || encoded_matrix.cols != params_.n) {
    throw std::invalid_argument(
        "AnswerBatch matrix dimensions do not match SlsnParams");
  }
  if (query_count == 0u) {
    return;
  }
  if (query_batch == nullptr || out_batch == nullptr) {
    throw std::invalid_argument("AnswerBatch received null buffer");
  }

  const uint32_t b = params_.n / params_.s;
  const size_t query_stride = params_.n;
  const size_t response_stride = static_cast<size_t>(params_.s) * params_.m;

  std::vector<uint32_t> block_queries(static_cast<size_t>(query_count) * b, 0u);
  std::vector<uint32_t> block_answers(static_cast<size_t>(params_.m) * query_count,
                                      0u);

  for (uint32_t blk = 0; blk < params_.s; ++blk) {
    for (uint32_t qi = 0; qi < query_count; ++qi) {
      const uint32_t* src =
          query_batch + static_cast<size_t>(qi) * query_stride +
          static_cast<size_t>(blk) * b;
      std::memcpy(block_queries.data() + static_cast<size_t>(qi) * b,
                  src,
                  static_cast<size_t>(b) * sizeof(uint32_t));
    }

    const uint32_t* mat_block = encoded_matrix.data.data() + static_cast<size_t>(blk) * params_.m * b;
    MatMatProduct(mat_block,
                  block_queries.data(),
                  block_answers.data(),
                  params_.m,
                  query_count,
                  b,
                  query_count,
                  params_.p);

    for (uint32_t qi = 0; qi < query_count; ++qi) {
      uint32_t* dst =
          out_batch + static_cast<size_t>(qi) * response_stride +
          static_cast<size_t>(blk) * params_.m;
      for (uint32_t row = 0; row < params_.m; ++row) {
        dst[row] = block_answers[static_cast<size_t>(row) * query_count + qi];
      }
    }
  }
}

std::vector<uint32_t> SlsnMVP::Decode(const SecretKey& /*sk*/,
                                      const std::vector<uint32_t>& response,
                                      const SlsnAux& aux) const {
  const uint32_t* response_ptr = response.data();
  const size_t response_len = response.size();

  if (response_len < static_cast<size_t>(params_.s) * params_.m) {
    throw std::invalid_argument("Response length must be at least s*m");
  }
  ValidateAuxSizes(params_, aux, "Auxiliary vectors have invalid sizes");

  std::vector<uint32_t> inv_coeff = params_.field.InvertVector(aux.coeff);

  std::vector<uint32_t> result(params_.m, 0);
  BlockVecMatProduct(response_ptr, inv_coeff.data(), result.data(),
                     params_.s, params_.m, 1, params_.p);

  for (uint32_t i = 0; i < params_.m; ++i) {
    result[i] = params_.field.Sub(result[i], aux.masks[i]);
  }

  return result;
}

void SlsnMVP::DecodeBatch(const SecretKey& /*sk*/,
                          const uint32_t* response_batch,
                          uint32_t query_count,
                          size_t response_stride,
                          const std::vector<SlsnAux>& aux_list,
                          uint32_t* out_batch) const {
  if (query_count == 0u) {
    return;
  }
  if (response_batch == nullptr || out_batch == nullptr) {
    throw std::invalid_argument("DecodeBatch received null buffer");
  }
  if (response_stride < static_cast<size_t>(params_.s) * params_.m) {
    throw std::invalid_argument("DecodeBatch response_stride must be at least s*m");
  }
  if (aux_list.size() < query_count) {
    throw std::invalid_argument("DecodeBatch auxiliary list is too small");
  }

  std::vector<uint32_t> inv_coeff_batch(static_cast<size_t>(query_count) * params_.s);

  for (uint32_t qi = 0; qi < query_count; ++qi) {
    const SlsnAux& aux = aux_list[qi];
    ValidateAuxSizes(params_, aux,
                     "DecodeBatch auxiliary vectors have invalid sizes");
    std::vector<uint32_t> inv_coeff = params_.field.InvertVector(aux.coeff);
    std::copy(inv_coeff.begin(), inv_coeff.end(),
              inv_coeff_batch.begin() + static_cast<size_t>(qi) * params_.s);
  }

  BlockVecMatProductBatch(response_batch,
                          inv_coeff_batch.data(),
                          out_batch,
                          query_count,
                          params_.s,
                          params_.m,
                          response_stride,
                          params_.p);

  for (uint32_t qi = 0; qi < query_count; ++qi) {
    uint32_t* dst = out_batch + static_cast<size_t>(qi) * params_.m;
    const auto& masks = aux_list[qi].masks;
    for (uint32_t row = 0; row < params_.m; ++row) {
      dst[row] = params_.field.Sub(dst[row], masks[row]);
    }
  }
}

const SlsnParams& SlsnMVP::Params() const {
  return params_;
}

}  // namespace emvp
