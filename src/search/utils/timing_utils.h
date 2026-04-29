#pragma once

#include <chrono>
#include <cstddef>
#include <string>
#include <vector>

struct Timer {
  using Clock = std::chrono::high_resolution_clock;

  Timer();
  void Reset();
  double ElapsedMs() const;

  Clock::time_point start;
};

void PrintTiming(const std::string &label, double ms);

namespace IMPRESS {

struct StageTotals {
  double copy_ms = 0.0;
  double coarse_ms = 0.0;
  double quantize_ms = 0.0;
  double extend_ms = 0.0;
  double query_ms = 0.0;
  double send_ms = 0.0;
  double recv_ms = 0.0;
  double decode_ms = 0.0;
  double rank_ms = 0.0;
  double total_ms = 0.0;
  double query_eval_mask_ms = 0.0;
  double query_dual_matvec_ms = 0.0;
  double decode_core_ms = 0.0;
  double decode_extract_ms = 0.0;
};

double PercentileMs(std::vector<double> values, double percentile);
StageTotals AverageStageTotals(const std::vector<StageTotals>& all,
                               size_t begin_index);
void PrintStageTotals(const char* label, const StageTotals& avg);
void PrintQueryInternals(const char* label, const StageTotals& avg);

}  // namespace IMPRESS
