#ifndef EMVP_PROFILER_H_
#define EMVP_PROFILER_H_

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <ostream>
#include <vector>

namespace emvp {

// Lightweight monotonic interval timer: the single ad-hoc timing abstraction
// for the emvp/PIM code (mirrors the search-side Timer). Use Profiler /
// Profiler::ScopedTimer below for accumulated per-stage breakdowns.
class Timer {
 public:
  Timer() : start_(Clock::now()) {}
  void Reset() { start_ = Clock::now(); }

  uint64_t ElapsedNs() const {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now() - start_)
            .count());
  }
  double ElapsedMs() const {
    return std::chrono::duration<double, std::milli>(Clock::now() - start_)
        .count();
  }

 private:
  using Clock = std::chrono::steady_clock;
  Clock::time_point start_;
};

class Profiler {
 public:
  struct Line {
    const char* label = "";
    size_t stage = 0;
    uint64_t nanos = 0;
    bool from_stage = false;

    static Line Stage(const char* label_, size_t stage_) {
      Line line;
      line.label = label_;
      line.stage = stage_;
      line.from_stage = true;
      return line;
    }

    static Line Value(const char* label_, uint64_t nanos_) {
      Line line;
      line.label = label_;
      line.nanos = nanos_;
      line.from_stage = false;
      return line;
    }
  };

  explicit Profiler(size_t stage_count = 0)
      : totals_ns_(stage_count, 0) {}

  void Resize(size_t stage_count) {
    totals_ns_.assign(stage_count, 0);
  }

  void Reset() {
    std::fill(totals_ns_.begin(), totals_ns_.end(), 0);
  }

  void Add(size_t stage, uint64_t nanos) {
    if (stage < totals_ns_.size()) {
      totals_ns_[stage] += nanos;
    }
  }

  uint64_t Get(size_t stage) const {
    return (stage < totals_ns_.size()) ? totals_ns_[stage] : 0;
  }

  void PrintLinesMs(std::ostream& os, uint64_t iterations,
                    std::initializer_list<Line> lines) const {
    const uint64_t denom = (iterations > 0) ? iterations : 1;
    for (const Line& line : lines) {
      const uint64_t nanos = line.from_stage ? (Get(line.stage) / denom) : line.nanos;
      os << line.label << ": " << static_cast<double>(nanos) / 1e6 << " ms\n";
    }
  }

  class ScopedTimer {
   public:
    ScopedTimer(Profiler& profiler, size_t stage)
        : profiler_(profiler),
          stage_(stage),
          start_(Clock::now()) {}

    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer& operator=(const ScopedTimer&) = delete;

    ~ScopedTimer() {
      if (!stopped_) {
        Stop();
      }
    }

    void Stop() {
      const auto end = Clock::now();
      const uint64_t ns = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(end - start_).count());
      profiler_.Add(stage_, ns);
      stopped_ = true;
    }

   private:
    using Clock = std::chrono::steady_clock;

    Profiler& profiler_;
    size_t stage_;
    Clock::time_point start_;
    bool stopped_ = false;
  };

 private:
  std::vector<uint64_t> totals_ns_;
};

}  // namespace emvp

#endif  // EMVP_PROFILER_H_