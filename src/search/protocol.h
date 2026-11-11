#pragma once

#include "mvp/matrix.h"
#include "slsn_mvp.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace IMPRESS {

enum class MsgType : uint32_t {
  Init = 201,   // deprecated
  Upload = 202, // metadata + matrix payload
  Search = 203,
  Result = 301,
  UploadAck = 302, // sent after server finishes preload, ready for queries
};

// Metadata sent to the server so it can reconstruct SlsnParams for Answer().
// All fields are uint32_t for trivial serialization.
struct Meta {
  uint32_t m;        // M_max (rows of payload matrix)
  uint32_t n;        // payload column count (l + k_crypto)
  uint32_t s;        // number of blocks
  uint32_t b;        // block size (n / s)
  uint32_t p;        // prime modulus
  uint32_t K;        // number of IMPRESS clusters
  uint32_t D;        // vector dimension
  uint32_t l;        // plaintext column count
  uint32_t k_crypto; // coded column count (n - l)
};

struct SearchResponse {
  int32_t n_probe = 0;
  uint32_t resp_size = 0;
  std::vector<uint32_t> responses;

  const uint32_t *ResponseData(int32_t probe_index) const {
    return responses.data() + static_cast<size_t>(probe_index) * resp_size;
  }
};

// Field-element buffers (payload, queries, responses) use the wire format of
// wire_codec.h, chosen from the prime p (meta.p for the upload).
void SendUpload(int fd, const Meta &meta, const emvp::Matrix &payload);
void SendSearch(int fd, int n_probe,
                const std::vector<emvp::SlsnQuery> &queries, uint32_t p);
SearchResponse RecvResult(int fd, uint32_t resp_size, uint32_t p);

} // namespace IMPRESS
