#include "wire_codec.h"

#include "net_utils.h"

#include <algorithm>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace IMPRESS {

namespace {

constexpr uint32_t kEscape = 0xFFFFu;
constexpr size_t kParallelMin = size_t{1} << 16;  // below this, stay serial

}  // namespace

bool PackedWire(uint32_t p) { return p > 1u && p <= 65537u; }
bool Packed24Wire(uint32_t p) { return p > 65537u && p <= (1u << 24); }

void EncodeBlock(const uint32_t* in, size_t n, uint16_t* out,
                 std::vector<uint32_t>* escapes) {
  escapes->clear();
  // One pass: narrow to uint16 and collect escapes (rare, ~2 in 65537 for
  // uniform values) per thread, then concatenate in index order.
  auto encode_range = [&](size_t begin, size_t end, std::vector<uint32_t>* esc) {
    for (size_t i = begin; i < end; ++i) {
      const uint32_t v = in[i];
      out[i] = static_cast<uint16_t>(v < kEscape ? v : kEscape);
      if (v >= kEscape) {
        esc->push_back(static_cast<uint32_t>(i));
        esc->push_back(v);
      }
    }
  };
#if defined(_OPENMP)
  if (n >= kParallelMin) {
    const int threads = omp_get_max_threads();
    std::vector<std::vector<uint32_t>> local(threads);
#pragma omp parallel num_threads(threads)
    {
      const size_t t = static_cast<size_t>(omp_get_thread_num());
      encode_range(n * t / threads, n * (t + 1) / threads, &local[t]);
    }
    for (const auto& part : local) {
      escapes->insert(escapes->end(), part.begin(), part.end());
    }
    return;
  }
#endif
  encode_range(0, n, escapes);
}

bool DecodeBlock(const uint16_t* in, size_t n, const uint32_t* escapes,
                 size_t n_escapes, uint32_t* out) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n >= kParallelMin)
#endif
  for (size_t i = 0; i < n; ++i) {
    out[i] = in[i];
  }
  for (size_t e = 0; e < n_escapes; ++e) {
    const uint32_t index = escapes[2 * e];
    if (index >= n) return false;
    out[index] = escapes[2 * e + 1];
  }
  return true;
}

bool Encode24(const uint32_t* in, size_t n, uint8_t* out) {
  bool fits = true;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) reduction(&& : fits) if (n >= kParallelMin)
#endif
  for (size_t i = 0; i < n; ++i) {
    const uint32_t v = in[i];
    fits = fits && (v >> 24) == 0u;
    out[3 * i] = static_cast<uint8_t>(v);
    out[3 * i + 1] = static_cast<uint8_t>(v >> 8);
    out[3 * i + 2] = static_cast<uint8_t>(v >> 16);
  }
  return fits;
}

void Decode24(const uint8_t* in, size_t n, uint32_t* out) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (n >= kParallelMin)
#endif
  for (size_t i = 0; i < n; ++i) {
    out[i] = static_cast<uint32_t>(in[3 * i]) |
             (static_cast<uint32_t>(in[3 * i + 1]) << 8) |
             (static_cast<uint32_t>(in[3 * i + 2]) << 16);
  }
}

size_t WireBytes(const uint32_t* data, size_t n, uint32_t p) {
  if (Packed24Wire(p)) return 3 * n;
  if (!PackedWire(p)) return n * sizeof(uint32_t);
  size_t bytes = 0;
  for (size_t start = 0; start < n; start += kWireBlock) {
    const size_t len = std::min(kWireBlock, n - start);
    const size_t escapes = static_cast<size_t>(
        std::count_if(data + start, data + start + len,
                      [](uint32_t v) { return v >= kEscape; }));
    bytes += sizeof(uint32_t) + len * sizeof(uint16_t) + escapes * 8;
  }
  return bytes;
}

bool SendFieldBuffer(int fd, const uint32_t* data, size_t n, uint32_t p) {
  if (Packed24Wire(p)) {
    std::vector<uint8_t> packed(3 * std::min(n, kWireBlock));
    for (size_t start = 0; start < n; start += kWireBlock) {
      const size_t len = std::min(kWireBlock, n - start);
      if (!Encode24(data + start, len, packed.data()) ||
          !SendAll(fd, packed.data(), 3 * len)) {
        return false;
      }
    }
    return true;
  }
  if (!PackedWire(p)) return SendU32Buffer(fd, data, n);
  std::vector<uint16_t> packed(std::min(n, kWireBlock));
  std::vector<uint32_t> escapes;
  for (size_t start = 0; start < n; start += kWireBlock) {
    const size_t len = std::min(kWireBlock, n - start);
    EncodeBlock(data + start, len, packed.data(), &escapes);
    const uint32_t n_escapes = static_cast<uint32_t>(escapes.size() / 2);
    if (!SendU32(fd, n_escapes) ||
        !SendAll(fd, packed.data(), len * sizeof(uint16_t)) ||
        (n_escapes > 0 && !SendU32Buffer(fd, escapes.data(), escapes.size()))) {
      return false;
    }
  }
  return true;
}

bool RecvFieldBuffer(int fd, uint32_t* data, size_t n, uint32_t p) {
  if (Packed24Wire(p)) {
    std::vector<uint8_t> packed(3 * std::min(n, kWireBlock));
    for (size_t start = 0; start < n; start += kWireBlock) {
      const size_t len = std::min(kWireBlock, n - start);
      if (!RecvAll(fd, packed.data(), 3 * len)) return false;
      Decode24(packed.data(), len, data + start);
    }
    return true;
  }
  if (!PackedWire(p)) return RecvU32Buffer(fd, data, n);
  std::vector<uint16_t> packed(std::min(n, kWireBlock));
  std::vector<uint32_t> escapes;
  for (size_t start = 0; start < n; start += kWireBlock) {
    const size_t len = std::min(kWireBlock, n - start);
    uint32_t n_escapes = 0;
    if (!RecvU32(fd, &n_escapes) || n_escapes > len ||
        !RecvAll(fd, packed.data(), len * sizeof(uint16_t))) {
      return false;
    }
    escapes.resize(2 * static_cast<size_t>(n_escapes));
    if (n_escapes > 0 && !RecvU32Buffer(fd, escapes.data(), escapes.size())) {
      return false;
    }
    if (!DecodeBlock(packed.data(), len, escapes.data(), n_escapes,
                     data + start)) {
      return false;
    }
  }
  return true;
}

}  // namespace IMPRESS
