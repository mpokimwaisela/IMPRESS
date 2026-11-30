#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace IMPRESS {

constexpr size_t kWireBlock = size_t{1} << 22;

bool PackedWire(uint32_t p);
bool Packed24Wire(uint32_t p);

size_t WireBytes(const uint32_t *data, size_t n, uint32_t p);

bool SendFieldBuffer(int fd, const uint32_t *data, size_t n, uint32_t p);
bool RecvFieldBuffer(int fd, uint32_t *data, size_t n, uint32_t p);

void EncodeBlock(const uint32_t *in, size_t n, uint16_t *out,
                 std::vector<uint32_t> *escapes);
bool DecodeBlock(const uint16_t *in, size_t n, const uint32_t *escapes,
                 size_t n_escapes, uint32_t *out);
bool Encode24(const uint32_t *in, size_t n, uint8_t *out);
void Decode24(const uint8_t *in, size_t n, uint32_t *out);

} // namespace IMPRESS
