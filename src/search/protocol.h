#pragma once

#include "mvp/matrix.h"
#include "slsn_mvp.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace IMPRESS {

enum class MsgType : uint32_t {
  Search = 203,
  Load = 204,
  Result = 301,
  LoadAck = 302,
};

struct Meta {
  uint32_t m;
  uint32_t n;
  uint32_t s;
  uint32_t b;
  uint32_t p;
  uint32_t K;
  uint32_t D;
  uint32_t l;
  uint32_t k_crypto;
};

struct SearchResponse {
  int32_t n_probe = 0;
  uint32_t resp_size = 0;
  std::vector<uint32_t> responses;

  const uint32_t *ResponseData(int32_t probe_index) const {
    return responses.data() + static_cast<size_t>(probe_index) * resp_size;
  }
};

void SendLoad(int fd, const Meta &meta, const std::string &payload_path);
void SendSearch(int fd, int n_probe,
                const std::vector<emvp::SlsnQuery> &queries, uint32_t p);
void RecvResult(int fd, uint32_t resp_size, uint32_t p, SearchResponse *result);

} // namespace IMPRESS
