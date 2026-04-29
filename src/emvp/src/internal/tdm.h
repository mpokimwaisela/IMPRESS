#ifndef EMVP_TDM_H_
#define EMVP_TDM_H_

#include <cstdint>
#include <vector>

namespace emvp {

class TDM {
 public:
  static constexpr bool kUseFastCodeForCirculant = true;
  static constexpr uint32_t kExpansionFactor = 2;
  static constexpr int64_t kSliceSeedShift = 13758;

  TDM() = default;

  TDM(uint32_t m, uint32_t n, uint32_t q,
      int64_t seed_l, int64_t seed_pl,
      int64_t seed_c, int64_t seed_pr,
      int64_t seed_r);

  std::vector<uint32_t> GenerateFlattenedTrapDooredMatrix();
  std::vector<uint32_t> GenerateFlattenedTrapDooredMatrixPerSlice(int64_t slice_num);
  void AddFlattenedTrapDooredMatrixPerSliceToBlockRowMajor(
      int64_t slice_num, uint32_t s, uint32_t b, uint32_t* block_row_major);

  std::vector<uint32_t> EvaluationCircuit(const std::vector<uint32_t>& v);
  std::vector<uint32_t> EvaluationCircuitPerSlice(const std::vector<uint32_t>& v, int64_t slice_num);

 private:
  uint32_t M = 0;
  uint32_t N = 0;
  uint32_t Q = 0;

  int64_t SeedL = 0;
  int64_t SeedC = 0;
  int64_t SeedR = 0;
  int64_t SeedPL = 0;
  int64_t SeedPR = 0;

  uint32_t m_ = 0;
  uint32_t n_ = 0;
  uint32_t root_k_ = 0;
  uint32_t root_2k_ = 0;
  uint32_t block_ = 0;

  void UpdateInternalUseParams();
  uint32_t DetermineBlockSize(uint32_t m, uint32_t n) const;

  std::vector<std::vector<uint32_t>> GenerateTrapDooredMatrix(
      int64_t seed_l, int64_t seed_pl, int64_t seed_c,
      int64_t seed_pr, int64_t seed_r);

  std::vector<std::vector<uint32_t>> GenerateBasicTrapDooredMatrix(
      int64_t seed_l, int64_t seed_pl, int64_t seed_c,
      int64_t seed_pr, int64_t seed_r);

  std::vector<uint32_t> EvaluationCircuitBasic(const std::vector<uint32_t>& v,
                                               int64_t add_on_seed);
};

}  // namespace emvp

#endif  // EMVP_TDM_H_
