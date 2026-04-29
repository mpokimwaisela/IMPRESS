#include "ring_slsn_mvp.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "mvp/mvp.h"

namespace emvp {

namespace {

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

RingSlsnMVP::RingSlsnMVP(SlsnParams params)
    : slsn_(params),
      encoder_(params.k, params.l, params.field) {}

SecretKey RingSlsnMVP::KeyGen(int64_t seed) const {
  const SlsnParams& p = slsn_.Params();
  SecretKey sk;
  sk.linear_code_key = seed;
  // NOTE: no pre-loaded dual matrix — encoding is handled by `encoder_`.

  sk.tdm = TDM(
      p.m,
      p.n,
      p.p,
      seed + 1,
      seed + (1LL << 10),
      seed + (1LL << 11),
      seed + (1LL << 12),
      seed + (1LL << 13));

  return sk;
}

std::vector<uint32_t> RingSlsnMVP::GenerateTDM(SecretKey& sk) const {
  return sk.tdm.GenerateFlattenedTrapDooredMatrix();
}

void RingSlsnMVP::EncodeInto(const SecretKey& /*sk*/, const Matrix& input,
                             const std::vector<uint32_t>& mask,
                             uint32_t* block_row_major_out) const {
  const SlsnParams& p = slsn_.Params();
  if (input.rows != p.m || input.cols != p.l) {
    throw std::invalid_argument(
        "RingSlsnMVP::Encode input dimensions do not match SlsnParams");
  }
  if (mask.size() != static_cast<size_t>(p.m) * p.n) {
    throw std::invalid_argument("RingSlsnMVP::Encode mask length must be m*n");
  }
  if (block_row_major_out == nullptr) {
    throw std::invalid_argument("RingSlsnMVP::EncodeInto output is null");
  }

  // Build the coded portion (M x K row-major) via NTT-based EncodeDual.
  std::vector<uint32_t> coded(static_cast<size_t>(input.rows) * p.k);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (uint32_t row = 0; row < input.rows; ++row) {
    std::vector<uint32_t> enc = encoder_.EncodeDual(
        input.data.data() + static_cast<size_t>(row) * p.l);
    std::memcpy(coded.data() + static_cast<size_t>(row) * p.k,
                enc.data(),
                static_cast<size_t>(p.k) * sizeof(uint32_t));
  }

  MaterializeBlockRowMajorWithMask(
      input.data.data(),
      coded.data(),
      mask.data(),
      input.rows,
      p.l,
      p.k,
      p.s,
      p.p,
      block_row_major_out);
}

Matrix RingSlsnMVP::Encode(const SecretKey& sk, const Matrix& input,
                           const std::vector<uint32_t>& mask) const {
  const SlsnParams& p = slsn_.Params();
  Matrix blockwise_encoded(p.m, p.n);
  EncodeInto(sk, input, mask, blockwise_encoded.data.data());

  return blockwise_encoded;
}

void RingSlsnMVP::EncodeWithTdmSliceInto(
    SecretKey& sk,
    const Matrix& input,
    int64_t slice_num,
    uint32_t* block_row_major_out) const {
  const SlsnParams& p = slsn_.Params();
  if (input.rows != p.m || input.cols != p.l) {
    throw std::invalid_argument(
        "RingSlsnMVP::EncodeWithTdmSliceInto input dimensions do not match "
        "SlsnParams");
  }
  if (block_row_major_out == nullptr) {
    throw std::invalid_argument(
        "RingSlsnMVP::EncodeWithTdmSliceInto output is null");
  }

  // Build the coded portion (M x K row-major) via NTT-based EncodeDual.
  std::vector<uint32_t> coded(static_cast<size_t>(input.rows) * p.k);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (uint32_t row = 0; row < input.rows; ++row) {
    std::vector<uint32_t> enc = encoder_.EncodeDual(
        input.data.data() + static_cast<size_t>(row) * p.l);
    std::memcpy(coded.data() + static_cast<size_t>(row) * p.k,
                enc.data(),
                static_cast<size_t>(p.k) * sizeof(uint32_t));
  }

  MaterializeBlockRowMajorNoMask(input.data.data(),
                                 coded.data(),
                                 input.rows,
                                 p.l,
                                 p.k,
                                 p.s,
                                 block_row_major_out);
  sk.tdm.AddFlattenedTrapDooredMatrixPerSliceToBlockRowMajor(
      slice_num, p.s, p.b, block_row_major_out);
}

std::pair<SlsnQuery, SlsnAux> RingSlsnMVP::Query(
    SecretKey& sk, const std::vector<uint32_t>& vec,
    int64_t slice_num) const {
  const SlsnParams& p = slsn_.Params();
  std::vector<uint32_t> nullspace_coeff = p.field.SampleVector(p.k);
  std::vector<uint32_t> coeff = p.field.SampleInvertibleVec(p.s);
  return QueryWithRandomness(sk, vec, nullspace_coeff, coeff, slice_num);
}

std::pair<SlsnQuery, SlsnAux> RingSlsnMVP::QueryWithRandomness(
    SecretKey& sk,
    const std::vector<uint32_t>& vec,
    const std::vector<uint32_t>& nullspace_coeff,
    const std::vector<uint32_t>& coeff,
    int64_t slice_num) const {
  const SlsnParams& p = slsn_.Params();
  if (vec.size() < p.l) {
    throw std::invalid_argument("Query vector must have at least l entries");
  }
  if (nullspace_coeff.size() < p.k || coeff.size() < p.s) {
    throw std::invalid_argument(
        "RingSlsnMVP::QueryWithRandomness: randomness has invalid size");
  }

  std::vector<uint32_t> query_vector(p.n, 0);

  // queryVec[L:N] = nullspace_coeff[:K]
  std::copy(nullspace_coeff.begin(), nullspace_coeff.end(),
            query_vector.begin() + p.l);

  // queryVec[:L] = NTT(nullspace_coeff padded)[:L]
  std::vector<uint32_t> lsn_encoded = encoder_.EncodeLSN(nullspace_coeff.data());
  std::copy(lsn_encoded.begin(), lsn_encoded.end(), query_vector.begin());

  // Add the plaintext query vec into the first L positions.
  p.field.AddVectors(query_vector, 0, query_vector, 0, vec, 0, p.l);

  // TDM mask evaluation. slice_num=0 reproduces the legacy single-payload
  // path; nonzero slices match per-chunk masks generated via
  // sk.tdm.GenerateFlattenedTrapDooredMatrixPerSlice(slice).
  std::vector<uint32_t> masks =
      sk.tdm.EvaluationCircuitPerSlice(query_vector, slice_num);

  // Per-block invertible scaling.
  ApplyBlockCoefficients(p, coeff, &query_vector);

  SlsnQuery query{std::move(query_vector)};
  SlsnAux aux{coeff, std::move(masks)};
  return {std::move(query), std::move(aux)};
}

std::vector<uint32_t> RingSlsnMVP::Answer(
    const Matrix& encoded_matrix, const SlsnQuery& client_query) const {
  return slsn_.Answer(encoded_matrix, client_query);
}

std::vector<uint32_t> RingSlsnMVP::Decode(const SecretKey& sk,
                                          const std::vector<uint32_t>& response,
                                          const SlsnAux& aux) const {
  const SlsnParams& p = slsn_.Params();
  ValidateAuxSizes(p, aux, "RingSlsnMVP::Decode auxiliary vectors have invalid sizes");
  return slsn_.Decode(sk, response, aux);
}

const SlsnParams& RingSlsnMVP::Params() const { return slsn_.Params(); }

}  // namespace emvp
