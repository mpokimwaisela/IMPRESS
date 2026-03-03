#pragma once

#include "enc_protocol.h"
#include "../IVF_CLIENT_SERVER/net_utils.h"

#include <cstddef>
#include <cstdint>

namespace enc_ivf {

inline bool SendU32Buffer(int fd, const uint32_t* data, size_t n) {
  return ivf_cs::SendAll(fd, data, n * sizeof(uint32_t));
}

inline bool RecvU32Buffer(int fd, uint32_t* data, size_t n) {
  return ivf_cs::RecvAll(fd, data, n * sizeof(uint32_t));
}

inline bool SendMeta(int fd, const EncIvfMeta& meta) {
  return SendU32Buffer(fd, reinterpret_cast<const uint32_t*>(&meta),
                       sizeof(EncIvfMeta) / sizeof(uint32_t));
}

inline bool RecvMeta(int fd, EncIvfMeta* meta) {
  return RecvU32Buffer(fd, reinterpret_cast<uint32_t*>(meta),
                       sizeof(EncIvfMeta) / sizeof(uint32_t));
}

}  // namespace enc_ivf
