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

Matrix RingSlsnMVP::Encode(const SecretKey& /*sk*/, const Matrix& input,
                           const std::vector<uint32_t>& mask) const {
  const SlsnParams& p = slsn_.Params();
  if (input.rows != p.m || input.cols != p.l) {
    throw std::invalid_argument(
        "RingSlsnMVP::Encode input dimensions do not match SlsnParams");
  }
  if (mask.size() != static_cast<size_t>(p.m) * p.n) {
    throw std::invalid_argument("RingSlsnMVP::Encode mask length must be m*n");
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

  std::vector<uint32_t> blockwise_encoded(static_cast<size_t>(input.rows) *
                                          p.n);

  MaterializeBlockRowMajorWithMask(
      input.data.data(),
      coded.data(),
      mask.data(),
      input.rows,
      p.l,
      p.k,
      p.s,
      p.p,
      blockwise_encoded.data());

  return Matrix(p.m, p.n, std::move(blockwise_encoded));
}

std::pair<SlsnQuery, SlsnAux> RingSlsnMVP::Query(
    SecretKey& sk, const std::vector<uint32_t>& vec) const {
  const SlsnParams& p = slsn_.Params();
  if (vec.size() < p.l) {
    throw std::invalid_argument("Query vector must have at least l entries");
  }

  std::vector<uint32_t> query_vector(p.n, 0);

  // Sample nullspace coefficient (K entries).
  std::vector<uint32_t> nullspace_coeff = p.field.SampleVector(p.k);

  // queryVec[L:N] = nullspace_coeff[:K]
  std::copy(nullspace_coeff.begin(), nullspace_coeff.end(),
            query_vector.begin() + p.l);

  // queryVec[:L] = NTT(nullspace_coeff padded)[:L]
  std::vector<uint32_t> lsn_encoded = encoder_.EncodeLSN(nullspace_coeff.data());
  std::copy(lsn_encoded.begin(), lsn_encoded.end(), query_vector.begin());

  // Add the plaintext query vec into the first L positions.
  p.field.AddVectors(query_vector, 0, query_vector, 0, vec, 0, p.l);

  // TDM mask evaluation.
  std::vector<uint32_t> masks = sk.tdm.EvaluationCircuit(query_vector);

  // Per-block invertible scaling.
  std::vector<uint32_t> coeff = p.field.SampleInvertibleVec(p.s);
  ApplyBlockCoefficients(p, coeff, &query_vector);

  SlsnQuery query{std::move(query_vector)};
  SlsnAux aux{std::move(coeff), std::move(masks)};
  return {std::move(query), std::move(aux)};
}

std::pair<std::vector<SlsnQuery>, std::vector<SlsnAux>>
RingSlsnMVP::QueryBatch(SecretKey& sk,
                        const std::vector<std::vector<uint32_t>>& vecs) const {
  std::vector<SlsnQuery> queries;
  std::vector<SlsnAux> aux_list;
  queries.reserve(vecs.size());
  aux_list.reserve(vecs.size());
  for (const auto& vec : vecs) {
    auto [q, aux] = Query(sk, vec);
    queries.emplace_back(std::move(q));
    aux_list.emplace_back(std::move(aux));
  }
  return {std::move(queries), std::move(aux_list)};
}

std::vector<uint32_t> RingSlsnMVP::Answer(
    const Matrix& encoded_matrix, const SlsnQuery& client_query) const {
  return slsn_.Answer(encoded_matrix, client_query);
}

void RingSlsnMVP::AnswerBatch(const Matrix& encoded_matrix,
                              const uint32_t* query_batch,
                              uint32_t query_count,
                              uint32_t* out_batch) const {
  slsn_.AnswerBatch(encoded_matrix, query_batch, query_count, out_batch);
}

std::vector<uint32_t> RingSlsnMVP::Decode(const SecretKey& sk,
                                          const std::vector<uint32_t>& response,
                                          const SlsnAux& aux) const {
  const SlsnParams& p = slsn_.Params();
  ValidateAuxSizes(p, aux, "RingSlsnMVP::Decode auxiliary vectors have invalid sizes");
  return slsn_.Decode(sk, response, aux);
}

void RingSlsnMVP::DecodeBatch(const SecretKey& sk,
                              const uint32_t* response_batch,
                              uint32_t query_count,
                              size_t response_stride,
                              const std::vector<SlsnAux>& aux_list,
                              uint32_t* out_batch) const {
  slsn_.DecodeBatch(sk, response_batch, query_count, response_stride,
                    aux_list, out_batch);
}

const SlsnParams& RingSlsnMVP::Params() const { return slsn_.Params(); }

}  // namespace emvp
