#include "timing_utils.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

Timer::Timer() : start(Clock::now()) {}

void Timer::Reset() { start = Clock::now(); }

double Timer::ElapsedMs() const {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void PrintTiming(const std::string &label, double ms) {
  std::cout << std::left << std::setw(24) << label << " " << std::fixed
            << std::setprecision(3) << ms << " ms" << std::endl;
}

namespace IMPRESS {

double PercentileMs(std::vector<double> values, double percentile) {
  if (values.empty()) {
    return 0.0;
  }
  if (percentile <= 0.0) {
    return *std::min_element(values.begin(), values.end());
  }
  if (percentile >= 100.0) {
    return *std::max_element(values.begin(), values.end());
  }
  std::sort(values.begin(), values.end());
  const double position =
      (percentile / 100.0) * static_cast<double>(values.size() - 1);
  const size_t lower = static_cast<size_t>(std::floor(position));
  const size_t upper = static_cast<size_t>(std::ceil(position));
  const double weight = position - static_cast<double>(lower);
  if (lower == upper) {
    return values[lower];
  }
  return values[lower] + (values[upper] - values[lower]) * weight;
}

StageTotals AverageStageTotals(const std::vector<StageTotals>& all,
                               size_t begin_index) {
  StageTotals avg;
  if (begin_index >= all.size()) {
    return avg;
  }
  const double denom = static_cast<double>(all.size() - begin_index);
  for (size_t i = begin_index; i < all.size(); ++i) {
    avg.copy_ms += all[i].copy_ms;
    avg.coarse_ms += all[i].coarse_ms;
    avg.quantize_ms += all[i].quantize_ms;
    avg.extend_ms += all[i].extend_ms;
    avg.query_ms += all[i].query_ms;
    avg.send_ms += all[i].send_ms;
    avg.recv_ms += all[i].recv_ms;
    avg.decode_ms += all[i].decode_ms;
    avg.rank_ms += all[i].rank_ms;
    avg.total_ms += all[i].total_ms;
    avg.query_eval_mask_ms += all[i].query_eval_mask_ms;
    avg.query_dual_matvec_ms += all[i].query_dual_matvec_ms;
    avg.decode_core_ms += all[i].decode_core_ms;
    avg.decode_extract_ms += all[i].decode_extract_ms;
  }
  avg.copy_ms /= denom;
  avg.coarse_ms /= denom;
  avg.quantize_ms /= denom;
  avg.extend_ms /= denom;
  avg.query_ms /= denom;
  avg.send_ms /= denom;
  avg.recv_ms /= denom;
  avg.decode_ms /= denom;
  avg.rank_ms /= denom;
  avg.total_ms /= denom;
  avg.query_eval_mask_ms /= denom;
  avg.query_dual_matvec_ms /= denom;
  avg.decode_core_ms /= denom;
  avg.decode_extract_ms /= denom;
  return avg;
}

void PrintStageTotals(const char* label, const StageTotals& avg) {
  std::cout << label << " stages(ms): copy=" << avg.copy_ms
            << " coarse=" << avg.coarse_ms
            << " quant=" << avg.quantize_ms
            << " extend=" << avg.extend_ms
            << " query=" << avg.query_ms
            << " send=" << avg.send_ms
            << " recv=" << avg.recv_ms
            << " decode=" << avg.decode_ms
            << " rank=" << avg.rank_ms
            << " total=" << avg.total_ms << "\n";
}

void PrintQueryInternals(const char* label, const StageTotals& avg) {
  std::cout << label << " query internals(ms): dual_matvec="
            << avg.query_dual_matvec_ms
            << " eval_mask=" << avg.query_eval_mask_ms << "\n";
  std::cout << label << " decode internals(ms): core="
            << avg.decode_core_ms
            << " extract=" << avg.decode_extract_ms << "\n";
}

}  // namespace IMPRESS
