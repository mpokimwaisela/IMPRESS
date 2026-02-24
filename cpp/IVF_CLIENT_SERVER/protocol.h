#pragma once

#include <cstdint>

namespace ivf_cs {

enum class MsgType : uint32_t {
  UploadInit = 1,
  UploadList = 2,
  Search = 3,
  SearchResult = 101,
};

enum class ScoreMetric : int32_t {
  L2 = 0,
  InnerProduct = 1,
};

}  // namespace ivf_cs
