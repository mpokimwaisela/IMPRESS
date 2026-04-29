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

const SlsnParams& SlsnMVP::Params() const {
  return params_;
}

}  // namespace emvp
