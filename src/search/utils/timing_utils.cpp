#include "timing_utils.h"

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
