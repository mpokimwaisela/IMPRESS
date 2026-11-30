#include "timing_utils.h"

#include <algorithm>
#include <cmath>

Timer::Timer() : start(Clock::now()) {}

void Timer::Reset() { start = Clock::now(); }

double Timer::ElapsedMs() const {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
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

} // namespace IMPRESS
