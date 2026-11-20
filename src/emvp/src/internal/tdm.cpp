#include "tdm.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "NTT.h"
#include "utils.h"
#include "fields.h"
#include "rnd_api.h"

namespace emvp {
namespace {

inline uint32_t AddMod(uint32_t a, uint32_t b, uint32_t q) {
  const uint64_t sum = static_cast<uint64_t>(a) + b;
  return static_cast<uint32_t>((sum >= q) ? (sum - q) : sum);
}

std::vector<uint32_t> GetPermutation(uint32_t n, const uint8_t* key, int64_t seed) {
  std::vector<uint32_t> perm(n);
  if (n > 0) {
    randomize_permutation_with_key(perm.data(), n, key, static_cast<uint64_t>(seed));
  }
  return perm;
}

void PermuteRowsInPlace(std::vector<std::vector<uint32_t>>& matrix,
                        std::vector<uint32_t> perm) {
  const uint32_t n = static_cast<uint32_t>(matrix.size());
  for (uint32_t i = 0; i < n; ++i) {
    if (perm[i] == i) {
      continue;
    }

    uint32_t j = i;
    std::vector<uint32_t> temp = matrix[i];
    for (;;) {
      const uint32_t next = perm[j];
      perm[j] = j;

      if (next == i) {
        matrix[j] = temp;
        break;
      }

      matrix[j] = matrix[next];
      j = next;
    }
  }
}

void PermuteVectorInPlace(std::vector<uint32_t>& vec,
                          std::vector<uint32_t> perm) {
  const uint32_t n = static_cast<uint32_t>(vec.size());
  for (uint32_t i = 0; i < n; ++i) {
    if (perm[i] == i) {
      continue;
    }

    uint32_t j = i;
    uint32_t temp = vec[i];
    for (;;) {
      const uint32_t next = perm[j];
      perm[j] = j;

      if (next == i) {
        vec[j] = temp;
        break;
      }

      vec[j] = vec[next];
      j = next;
    }
  }
}

std::vector<uint32_t> SampleReverseFilledPoly(uint32_t block_size,
                                              uint32_t q,
                                              const uint8_t* key,
                                              int64_t seed) {
  std::vector<uint32_t> poly(block_size, 0);
  if (block_size == 0) {
    return poly;
  }

  // Match Go's USE_FAST_CODE path: generate linearly, then swap to reverse
  randomize_vector_with_modulus_and_key(poly.data(), block_size, q, key,
                                        static_cast<uint64_t>(seed));
  for (uint32_t t = 1; t < block_size / 2; ++t) {
    std::swap(poly[t], poly[block_size - t]);
  }
  return poly;
}

std::vector<std::vector<uint32_t>> CirculantMatrixMul(
    uint32_t block_size, uint32_t q, uint32_t root,
    const uint8_t* key, int64_t seed,
    const std::vector<std::vector<uint32_t>>& mat) {
  if (mat.empty() || block_size == 0) {
    return {};
  }

  const size_t cols = mat[0].size();
  std::vector<std::vector<uint32_t>> result(block_size,
                                            std::vector<uint32_t>(cols, 0));

  // Precompute NTT of the polynomial once
  std::vector<uint32_t> poly_qc = SampleReverseFilledPoly(block_size, q, key, seed);
  ntt(poly_qc.data(), block_size, root, q);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (size_t col = 0; col < cols; ++col) {
    std::vector<uint32_t> v(block_size, 0);
    std::vector<uint32_t> res(block_size, 0);

    for (uint32_t row = 0; row < block_size; ++row) {
      v[row] = mat[row][col];
    }

    ntt_convolution_precomputed(poly_qc.data(), v.data(), res.data(),
                                block_size, root, q);

    for (uint32_t row = 0; row < block_size; ++row) {
      result[row][col] = res[row];
    }
  }

  return result;
}

std::vector<uint32_t> CirculantVectorMulRaw(uint32_t block_size,
                                            uint32_t q,
                                            uint32_t root,
                                            const uint8_t* key,
                                            int64_t seed,
                                            const uint32_t* v) {
  std::vector<uint32_t> result(block_size, 0);
  std::vector<uint32_t> poly_qc = SampleReverseFilledPoly(block_size, q, key, seed);

  ntt_convolution(poly_qc.data(), v, result.data(), block_size, root, q);
  return result;
}

std::vector<uint32_t> EvaluationCircuitBasicRaw(uint32_t block_size,
                                                uint32_t q,
                                                uint32_t root_k,
                                                uint32_t root_2k,
                                                const uint8_t* key,
                                                int64_t seed_r,
                                                int64_t seed_pr,
                                                int64_t seed_c,
                                                int64_t seed_pl,
                                                int64_t seed_l,
                                                const uint32_t* v,
                                                int64_t add_on_seed) {
  std::vector<uint32_t> res_r(TDM::kExpansionFactor * block_size, 0);
  std::copy(v, v + block_size, res_r.begin());

  std::vector<uint32_t> vec =
      CirculantVectorMulRaw(block_size, q, root_k, key, seed_r + add_on_seed, v);
  std::copy(vec.begin(), vec.end(), res_r.begin() + block_size);

  std::vector<uint32_t> perm =
      GetPermutation(TDM::kExpansionFactor * block_size, key, seed_pr + add_on_seed);
  PermuteVectorInPlace(res_r, std::move(perm));

  std::vector<uint32_t> res_c =
      CirculantVectorMulRaw(TDM::kExpansionFactor * block_size, q, root_2k,
                            key, seed_c + add_on_seed, res_r.data());

  perm = GetPermutation(TDM::kExpansionFactor * block_size, key, seed_pl + add_on_seed);
  PermuteVectorInPlace(res_c, std::move(perm));

  vec = CirculantVectorMulRaw(block_size, q, root_k, key, seed_l + add_on_seed,
                              res_c.data() + block_size);

  FieldAddVectors(res_c.data(), 0,
                  res_c.data(), 0,
                  vec.data(), 0,
                  block_size, q);

  res_c.resize(block_size);
  return res_c;
}

std::vector<std::vector<uint32_t>> GetCirculantMatrix(uint32_t k,
                                                      uint32_t q,
                                                      const uint8_t* key,
                                                      int64_t seed) {
  std::vector<std::vector<uint32_t>> s(k, std::vector<uint32_t>(k, 0));

  std::vector<uint32_t> poly(k, 0);
  randomize_vector_with_modulus_and_key(poly.data(), k, q, key,
                                        static_cast<uint64_t>(seed));

  for (uint32_t row = 0; row < k; ++row) {
    for (uint32_t col = row; col < k; ++col) {
      s[row][col] = poly[col - row];
    }
    for (uint32_t col = 0; col < row; ++col) {
      s[row][col] = poly[k - row + col];
    }
  }

  return s;
}

std::vector<std::vector<uint32_t>> GetQuasiCyclicMatrix(uint32_t block_size,
                                                        uint32_t q,
                                                        const uint8_t* key,
                                                        int64_t seed) {
  const uint32_t rows = 2 * block_size;
  std::vector<std::vector<uint32_t>> qmat(rows,
                                          std::vector<uint32_t>(block_size, 0));

  for (uint32_t i = 0; i < block_size; ++i) {
    qmat[i][i] = 1;
  }

  const std::vector<std::vector<uint32_t>> s = GetCirculantMatrix(block_size, q, key, seed);
  for (uint32_t i = 0; i < block_size; ++i) {
    qmat[block_size + i] = s[i];
  }

  return qmat;
}

}  // namespace

TDM::TDM(uint32_t m, uint32_t n, uint32_t q, const Key128& key)
    : M(m),
      N(n),
      Q(q),
      key_(key) {
  UpdateInternalUseParams();
}

std::vector<std::vector<uint32_t>> TDM::GenerateBasicTrapDooredMatrix(
    int64_t seed_l, int64_t seed_pl, int64_t seed_c,
    int64_t seed_pr, int64_t seed_r) {
  std::vector<std::vector<uint32_t>> s_r =
      GetQuasiCyclicMatrix(block_, Q, key_.data(), seed_r);

  std::vector<uint32_t> perm_r = GetPermutation(kExpansionFactor * block_, key_.data(), seed_pr);
  PermuteRowsInPlace(s_r, std::move(perm_r));

  std::vector<std::vector<uint32_t>> r =
      CirculantMatrixMul(kExpansionFactor * block_, Q, root_2k_, key_.data(), seed_c, s_r);

  std::vector<uint32_t> perm_l = GetPermutation(kExpansionFactor * block_, key_.data(), seed_pl);
  PermuteRowsInPlace(r, std::move(perm_l));

  std::vector<std::vector<uint32_t>> r_bottom(block_);
  for (uint32_t i = 0; i < block_; ++i) {
    r_bottom[i] = r[block_ + i];
  }

  std::vector<std::vector<uint32_t>> l =
      CirculantMatrixMul(block_, Q, root_k_, key_.data(), seed_l, r_bottom);

  for (uint32_t i = 0; i < block_; ++i) {
    FieldAddVectors(l[i].data(), 0, r[i].data(), 0, l[i].data(), 0,
                    block_, Q);
  }

  return l;
}

void TDM::AddFlattenedTrapDooredMatrixPerSliceToBlockRowMajor(
    int64_t slice_num, uint32_t s, uint32_t b, uint32_t* block_row_major) {
  if (block_row_major == nullptr) {
    throw std::invalid_argument(
        "TDM::AddFlattenedTrapDooredMatrixPerSliceToBlockRowMajor: null output");
  }
  if (s == 0 || b == 0 || static_cast<uint64_t>(s) * b != N) {
    throw std::invalid_argument(
        "TDM::AddFlattenedTrapDooredMatrixPerSliceToBlockRowMajor: bad layout");
  }

  UpdateInternalUseParams();
  const uint32_t num_row_blocks = m_ / block_;
  const uint32_t num_col_blocks = n_ / block_;
  const int64_t shift = slice_num * kSliceSeedShift;

  for (uint32_t i = 0; i < num_row_blocks; ++i) {
    const uint32_t row_base = i * block_;
    if (row_base >= M) {
      continue;
    }
    const uint32_t rows =
        std::min<uint32_t>(block_, static_cast<uint32_t>(M - row_base));

    for (uint32_t j = 0; j < num_col_blocks; ++j) {
      const uint32_t col_base = j * block_;
      if (col_base >= N) {
        continue;
      }
      const uint32_t cols =
          std::min<uint32_t>(block_, static_cast<uint32_t>(N - col_base));
      const int64_t seed = static_cast<int64_t>(i) * num_col_blocks + j;
      const std::vector<std::vector<uint32_t>> block_tdm =
          GenerateBasicTrapDooredMatrix(SeedL + shift + seed,
                                        SeedPL + shift + seed,
                                        SeedC + shift + seed,
                                        SeedPR + shift + seed,
                                        SeedR + shift + seed);

      for (uint32_t local_row = 0; local_row < rows; ++local_row) {
        const uint32_t row = row_base + local_row;
        const uint32_t* src = block_tdm[local_row].data();
        uint32_t local_col = 0;
        while (local_col < cols) {
          const uint32_t col = col_base + local_col;
          const uint32_t out_block = col / b;
          const uint32_t block_offset = col - out_block * b;
          const uint32_t run =
              std::min<uint32_t>(cols - local_col, b - block_offset);
          uint32_t* dst =
              block_row_major +
              (static_cast<size_t>(out_block) * M + row) * b + block_offset;
          for (uint32_t t = 0; t < run; ++t) {
            dst[t] = AddMod(dst[t], src[local_col + t], Q);
          }
          local_col += run;
        }
      }
    }
  }
}

std::vector<uint32_t> TDM::EvaluationCircuitPerSlice(const std::vector<uint32_t>& v,
                                                     int64_t slice_num) {
  if (m_ == 0) {
    UpdateInternalUseParams();
  }

  std::vector<uint32_t> padded = v;
  if (padded.size() < n_) {
    padded.resize(n_, 0);
  }

  std::vector<uint32_t> masks(m_, 0);

  const uint32_t row_blocks = m_ / block_;
  const uint32_t col_blocks = n_ / block_;
  if (row_blocks == 0 || col_blocks == 0) {
    masks.resize(M);
    return masks;
  }

  if (col_blocks == 1) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t i = 0; i < row_blocks; ++i) {
      const int64_t add_on_seed =
          static_cast<int64_t>(i) * col_blocks + slice_num * kSliceSeedShift;
      const std::vector<uint32_t> temp =
          EvaluationCircuitBasicRaw(block_, Q, root_k_, root_2k_, key_.data(),
                                    SeedR, SeedPR, SeedC, SeedPL, SeedL,
                                    padded.data(), add_on_seed);
      std::copy(temp.begin(), temp.end(),
                masks.begin() + static_cast<size_t>(i) * block_);
    }

    masks.resize(M);
    return masks;
  }

  // Each col_block accumulates into masks, so use per-col private buffers
  std::vector<std::vector<uint32_t>> col_masks(col_blocks, std::vector<uint32_t>(m_, 0));

#if defined(_OPENMP)
#pragma omp parallel for collapse(2) schedule(static)
#endif
  for (uint32_t j = 0; j < col_blocks; ++j) {
    for (uint32_t i = 0; i < row_blocks; ++i) {
      const uint32_t* bv_ptr = padded.data() + static_cast<size_t>(j) * block_;
      const int64_t add_on_seed =
          static_cast<int64_t>(i) * col_blocks + j + slice_num * kSliceSeedShift;
      const std::vector<uint32_t> temp =
          EvaluationCircuitBasicRaw(block_, Q, root_k_, root_2k_, key_.data(),
                                    SeedR, SeedPR, SeedC, SeedPL, SeedL,
                                    bv_ptr, add_on_seed);
      std::copy(temp.begin(), temp.end(),
                col_masks[j].begin() + static_cast<size_t>(i) * block_);
    }
  }

  // Reduce per-col buffers into masks
  for (uint32_t j = 0; j < col_blocks; ++j) {
    FieldAddVectors(masks.data(), 0, masks.data(), 0, col_masks[j].data(), 0, m_, Q);
  }

  masks.resize(M);
  return masks;
}

void TDM::PrepareMaskTasks() {
  if (m_ == 0) {
    UpdateInternalUseParams();
  }
}

void TDM::EvaluateMaskTask(const uint32_t* padded, int64_t slice_num,
                           uint32_t i, uint32_t j, uint32_t* out) const {
  // Same stream and input block as EvaluationCircuitPerSlice and the encoded
  // mask: block (i, j) of slice `slice_num` is index i * col_blocks + j.
  const uint32_t col_blocks = n_ / block_;
  const int64_t add_on_seed =
      static_cast<int64_t>(i) * col_blocks + j + slice_num * kSliceSeedShift;
  const std::vector<uint32_t> temp =
      EvaluationCircuitBasicRaw(block_, Q, root_k_, root_2k_, key_.data(),
                                SeedR, SeedPR, SeedC, SeedPL, SeedL,
                                padded + static_cast<size_t>(j) * block_, add_on_seed);
  std::copy(temp.begin(), temp.end(), out);
}

void TDM::AccumulateMask(uint32_t* masks, const uint32_t* col_mask) const {
  FieldAddVectors(masks, 0, masks, 0, col_mask, 0, m_, Q);
}

void TDM::UpdateInternalUseParams() {
  block_ = DetermineBlockSize(M, N);
  m_ = RoundUp(M, block_);
  n_ = RoundUp(N, block_);
  // Block indices live in the low 24 bits of the stream tweak.
  if (static_cast<int64_t>(m_ / block_) * (n_ / block_) >= kSliceSeedShift) {
    throw std::invalid_argument("TDM: too many mask blocks for the stream tweak");
  }

  root_k_ = NthRootOfUnity(Q, block_);
  root_2k_ = NthRootOfUnity(Q, block_ * 2);
}

uint32_t TDM::DetermineBlockSize(uint32_t m, uint32_t n) const {
  const uint32_t min_mn = std::min(m, n);
  const uint32_t limit = (Q - 1) / 2;

  if (min_mn >= limit) {
    return limit;
  }

  uint32_t block = 1;
  while (block < min_mn) {
    block <<= 1;
  }
  return block;
}

}  // namespace emvp
