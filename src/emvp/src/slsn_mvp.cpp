#include "slsn_mvp.h"

#include <stdexcept>

#include "mvp/mvp.h"

namespace emvp {

SlsnMVP::SlsnMVP(SlsnParams params) : params_(std::move(params)) {}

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

}  // namespace emvp
