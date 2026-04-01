#ifndef EMVP_PIM_ACCELERATOR_H_
#define EMVP_PIM_ACCELERATOR_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "emvp/matrix.h"

namespace emvp {

struct PimAnswerTiming {
  // Full host-side query preparation before H2D transfer.
  // For dlog/RNS kernels this includes domain conversion.
  uint64_t pack_query_ns = 0;
  uint64_t h2d_query_ns = 0;
  uint64_t kernel_ns = 0;
  uint64_t d2h_result_ns = 0;
  // Host-side result-domain reconstruction after D2H transfer.
  uint64_t result_reconstruct_ns = 0;
  // Final layout unpack into [s][m].
  uint64_t unpack_result_ns = 0;
};

// PIM (Processing-In-Memory) accelerator for the Answer kernel.
//
// Usage:
//   PimContext pim(nr_dpus);              // allocate DPUs, load kernel
//   pim.LoadMatrix(encoded, s, p);        // offline: send encoded matrix to MRAM
//   auto result = pim.Answer(query_vec);  // online: send query, run kernel, get result
//
// The encoded matrix (from Encode()) stays in DPU MRAM across queries.
// Only the small query vector is transferred per query (online cost).
class PimContext {
 public:
  // Allocate DPUs and load the DPU kernel binary.
  // nr_dpus=0 means allocate all available DPUs.
  // dpu_binary=nullptr defaults to "./dpu_gemv".
  explicit PimContext(uint32_t nr_dpus = 0, const char* dpu_binary = nullptr);
  ~PimContext();

  PimContext(const PimContext&) = delete;
  PimContext& operator=(const PimContext&) = delete;
  PimContext(PimContext&&) noexcept;
  PimContext& operator=(PimContext&&) noexcept;

  // Load the encoded matrix (block-row-major, output of Encode) into DPU MRAM.
  // This is the "offline" / "setup" cost.
  // s = number of column blocks, p = modulus.
  void LoadMatrix(const Matrix& encoded_matrix, uint32_t s, uint32_t p);

  // Execute BlockMatVecProduct on DPUs. Returns result of size s * m.
  // query_vec must have at least encoded_matrix.cols elements.
  // This is the "online" cost (only transfers the small query vector).
  // The result is unpacked into [s][m] layout.
  std::vector<uint32_t> Answer(const uint32_t* query_vec) const;

  // Execute BlockMatVecProduct on DPUs and return packed C buffer in DPU layout:
  // [dpu][block][max_rows].
  std::vector<uint32_t> AnswerPacked(const uint32_t* query_vec) const;

  // Compare packed DPU output against expected [s][m] row-major-block output.
  // Returns true when all entries match; on mismatch fills optional outputs.
  bool PackedResultMatches(const std::vector<uint32_t>& packed_result,
                           const std::vector<uint32_t>& expected_result,
                           size_t* mismatch_index = nullptr,
                           uint32_t* packed_value = nullptr,
                           uint32_t* expected_value = nullptr) const;

  PimAnswerTiming LastAnswerTiming() const;

  uint32_t NumDpus() const;
  bool IsLoaded() const;

 private:
  void RunAnswerImpl(const uint32_t* query_vec,
                     bool packed_result_layout) const;

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace emvp

#endif  // EMVP_PIM_ACCELERATOR_H_
