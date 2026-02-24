#pragma once

#include <chrono>
#include <string>

struct Timer {
  using Clock = std::chrono::high_resolution_clock;

  Timer();
  void Reset();
  double ElapsedMs() const;

  Clock::time_point start;
};

void PrintTiming(const std::string &label, double ms);
