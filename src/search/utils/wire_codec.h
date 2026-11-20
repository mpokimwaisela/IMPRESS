#pragma once

// Wire format for buffers of field elements (encrypted payload, queries and
// responses). Every value is an element of F_p.
//
// For p <= 65537 a value needs 17 bits, but only 65535 and 65536 do not fit in
// 16, which for the pseudorandom encrypted data happens with probability
// 2/65537. Such buffers are sent as uint16 plus a short escape list, halving
// the bytes on the wire:
//
//   for each block of up to kWireBlock values:
//     uint32 n_escapes
//     block_len x uint16                     v, or 0xFFFF when v >= 0xFFFF
//     n_escapes x {uint32 index, uint32 v}   index within the block
//
// For 65537 < p <= 2^24 (e.g. p = 7340033) every value fits in 24 bits and is
// sent as 3 little-endian bytes, 3/4 of raw uint32. Larger primes are sent as
// raw uint32. Both ends derive the format from p: the server from Meta, the
// client from its state.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace IMPRESS {

// Values per block; bounds the encoder's temporary buffer (2 bytes/value).
constexpr size_t kWireBlock = size_t{1} << 22;

// True when buffers for prime p use the uint16 + escape format.
bool PackedWire(uint32_t p);
// True when buffers for prime p use 3 bytes per value (65537 < p <= 2^24).
bool Packed24Wire(uint32_t p);

// Bytes SendFieldBuffer puts on the wire for `data` (for reporting).
size_t WireBytes(const uint32_t* data, size_t n, uint32_t p);

bool SendFieldBuffer(int fd, const uint32_t* data, size_t n, uint32_t p);
bool RecvFieldBuffer(int fd, uint32_t* data, size_t n, uint32_t p);

// In-memory block codec (used by the functions above; exposed for tests).
// `escapes` receives {index, value} pairs flattened.
void EncodeBlock(const uint32_t* in, size_t n, uint16_t* out,
                 std::vector<uint32_t>* escapes);
// Returns false if an escape index is out of range.
bool DecodeBlock(const uint16_t* in, size_t n, const uint32_t* escapes,
                 size_t n_escapes, uint32_t* out);
// 24-bit codec: out holds 3 * n bytes. Encode24 returns false if a value does
// not fit in 24 bits (the buffer is then not sent).
bool Encode24(const uint32_t* in, size_t n, uint8_t* out);
void Decode24(const uint8_t* in, size_t n, uint32_t* out);

}  // namespace IMPRESS
