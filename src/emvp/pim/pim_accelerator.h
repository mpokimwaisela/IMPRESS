#ifndef EMVP_PIM_ACCELERATOR_H_
#define EMVP_PIM_ACCELERATOR_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "mvp/matrix.h"

namespace emvp {

struct PimAnswerTiming {
  uint64_t total_ns = 0;

  uint64_t pack_query_ns = 0;
  uint64_t h2d_query_ns = 0;
  uint64_t kernel_ns = 0;
  uint64_t d2h_prepare_ns = 0;
  uint64_t d2h_result_ns = 0;
  uint64_t result_reconstruct_ns = 0;
  uint64_t unpack_result_ns = 0;
};

class PimContext {
 public:

  explicit PimContext(uint32_t nr_dpus = 0, const char* dpu_binary = nullptr);
  ~PimContext();

  PimContext(const PimContext&) = delete;
  PimContext& operator=(const PimContext&) = delete;
  PimContext(PimContext&&) noexcept;
  PimContext& operator=(PimContext&&) noexcept;


  void LoadMatrix(const Matrix& encoded_matrix, uint32_t s, uint32_t p);
  // The same from a rows x cols array (block-row-major, as Matrix::data).
  void LoadMatrix(const uint32_t* data, uint32_t rows, uint32_t cols, uint32_t s,
                  uint32_t p);


  const std::vector<uint32_t>& AnswerView(const uint32_t* query_vec) const;

  std::vector<uint32_t> Answer(const uint32_t* query_vec) const;

  std::vector<uint32_t> AnswerPacked(const uint32_t* query_vec) const;

  // Batched Answer: nq queries (query q at queries + q * s * b) answered in
  // one launch by dpu_gemv_fermat16_batch (nq <= kMaxBatch); query q's
  // response is [q * s * m, (q + 1) * s * m) of the result, in AnswerView's
  // layout. With any other kernel the queries are answered one by one.
  static constexpr uint32_t kMaxBatch = 8;
  const std::vector<uint32_t>& AnswerBatchView(const uint32_t* queries,
                                               uint32_t nq) const;


  PimAnswerTiming LastAnswerTiming() const;
  std::vector<uint32_t> RnsModuli() const;

  uint32_t NumDpus() const;
  bool IsLoaded() const;

 private:
  void RunAnswerImpl(const uint32_t* query_vec,
                     bool packed_result_layout) const;

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  

#endif  // EMVP_PIM_ACCELERATOR_H_
