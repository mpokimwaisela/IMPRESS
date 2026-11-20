#ifndef EMVP_TDM_H_
#define EMVP_TDM_H_

#include <array>
#include <cstdint>
#include <vector>

namespace emvp {

// The client's 128-bit secret key.
using Key128 = std::array<uint8_t, 16>;

class TDM {
 public:
  static constexpr uint32_t kExpansionFactor = 2;
  // Every secret stream is AES-CTR under AES_key(tweak), with
  //   tweak = component tag << 56 | slice << 24 | block index,
  // so no two (component, slice, block) streams share a subkey.
  static constexpr int64_t kSliceSeedShift = int64_t{1} << 24;
  static constexpr int64_t kComponentShift = int64_t{1} << 56;

  TDM() = default;

  TDM(uint32_t m, uint32_t n, uint32_t q, const Key128& key);

  void AddFlattenedTrapDooredMatrixPerSliceToBlockRowMajor(
      int64_t slice_num, uint32_t s, uint32_t b, uint32_t* block_row_major);

  std::vector<uint32_t> EvaluationCircuitPerSlice(const std::vector<uint32_t>& v, int64_t slice_num);

  // EvaluationCircuitPerSlice split into independent (row block i, column
  // block j) tasks, so a caller can spread the tasks of many slices over all
  // threads. Call PrepareMaskTasks() once, single-threaded, before the rest.
  // Masks of a slice = sum over j of its column-block results (mod Q),
  // truncated to MaskRows(); identical to EvaluationCircuitPerSlice.
  void PrepareMaskTasks();
  uint32_t MaskRowBlocks() const { return block_ ? m_ / block_ : 0; }
  uint32_t MaskColBlocks() const { return block_ ? n_ / block_ : 0; }
  uint32_t MaskBlock() const { return block_; }
  uint32_t MaskPaddedRows() const { return m_; }   // per column-block buffer size
  uint32_t MaskPaddedCols() const { return n_; }   // length of the padded vector
  uint32_t MaskRows() const { return M; }
  // out[0, MaskBlock()) = task (i, j) of `slice_num` on `padded` (MaskPaddedCols()).
  void EvaluateMaskTask(const uint32_t* padded, int64_t slice_num,
                        uint32_t i, uint32_t j, uint32_t* out) const;
  // masks[0, MaskPaddedRows()) += col_mask (mod Q).
  void AccumulateMask(uint32_t* masks, const uint32_t* col_mask) const;

 private:
  uint32_t M = 0;
  uint32_t N = 0;
  uint32_t Q = 0;

  Key128 key_{};
  // Component tags of the five secret streams (high bits of the tweak).
  static constexpr int64_t SeedL = 1 * kComponentShift;
  static constexpr int64_t SeedPL = 2 * kComponentShift;
  static constexpr int64_t SeedC = 3 * kComponentShift;
  static constexpr int64_t SeedPR = 4 * kComponentShift;
  static constexpr int64_t SeedR = 5 * kComponentShift;

  uint32_t m_ = 0;
  uint32_t n_ = 0;
  uint32_t root_k_ = 0;
  uint32_t root_2k_ = 0;
  uint32_t block_ = 0;

  void UpdateInternalUseParams();
  uint32_t DetermineBlockSize(uint32_t m, uint32_t n) const;

  std::vector<std::vector<uint32_t>> GenerateBasicTrapDooredMatrix(
      int64_t seed_l, int64_t seed_pl, int64_t seed_c,
      int64_t seed_pr, int64_t seed_r);
};

}  // namespace emvp

#endif  // EMVP_TDM_H_
