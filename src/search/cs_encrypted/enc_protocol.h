#pragma once

#include <cstdint>

namespace enc_ivf {

enum class MsgType : uint32_t {
  EncUploadInit   = 201,  // deprecated
  EncUploadMatrix = 202,  // metadata + encoded matrix payload
  EncSearch       = 203,
  EncSearchResult = 301,
};

// Metadata sent to the server so it can reconstruct SlsnParams for Answer().
// All fields are uint32_t for trivial serialization.
struct EncIvfMeta {
  uint32_t m;         // M_max (rows of encoded matrix)
  uint32_t n;         // encoded column count (l + k_crypto)
  uint32_t s;         // number of blocks
  uint32_t b;         // block size (n / s)
  uint32_t p;         // prime modulus
  uint32_t K;         // number of IVF clusters
  uint32_t D;         // vector dimension
  uint32_t l;         // plaintext column count
  uint32_t k_crypto;  // coded column count (n - l)
};

}  // namespace enc_ivf
