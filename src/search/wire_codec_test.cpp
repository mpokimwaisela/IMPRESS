// Round-trip test for the field-element wire format (wire_codec.h): in-memory
// block codec with forced escapes, the 24-bit codec with edge values, and
// socket transfers spanning several blocks for p = 65537 (uint16 + escapes),
// p = 7340033 (3 bytes) and a larger prime (raw uint32).
// Also prints encode/decode throughput for a response-sized buffer.

#include "wire_codec.h"

#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <thread>
#include <vector>

namespace {

std::vector<uint32_t> RandomField(size_t n, uint32_t p, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<uint32_t> dist(0u, p - 1u);
  std::vector<uint32_t> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

bool BlockRoundTrip() {
  auto values = RandomField(100000, 65537u, 1);
  // Force escapes at the edges and in the middle, including a non-field value.
  values[0] = 65536u;
  values[1] = 65535u;
  values[50000] = 65536u;
  values[99999] = 0xFFFFFFFFu;
  std::vector<uint16_t> packed(values.size());
  std::vector<uint32_t> escapes;
  IMPRESS::EncodeBlock(values.data(), values.size(), packed.data(), &escapes);
  std::vector<uint32_t> decoded(values.size());
  if (!IMPRESS::DecodeBlock(packed.data(), values.size(), escapes.data(),
                            escapes.size() / 2, decoded.data()) ||
      decoded != values) {
    std::cerr << "[FAIL] block round trip\n";
    return false;
  }
  std::cout << "[PASS] block round trip (" << escapes.size() / 2
            << " escapes)\n";
  return true;
}

bool Block24RoundTrip() {
  auto values = RandomField(100000, 7340033u, 3);
  values[0] = 0u;
  values[1] = 7340032u;          // p - 1
  values[2] = (1u << 24) - 1u;   // largest 24-bit value
  values[99999] = 0x00ABCDEFu;
  std::vector<uint8_t> packed(3 * values.size());
  std::vector<uint32_t> decoded(values.size());
  if (!IMPRESS::Encode24(values.data(), values.size(), packed.data())) {
    std::cerr << "[FAIL] 24-bit encode rejected 24-bit values\n";
    return false;
  }
  IMPRESS::Decode24(packed.data(), values.size(), decoded.data());
  if (decoded != values) {
    std::cerr << "[FAIL] 24-bit block round trip\n";
    return false;
  }
  const uint32_t too_big = 1u << 24;
  uint8_t out[3];
  if (IMPRESS::Encode24(&too_big, 1, out)) {
    std::cerr << "[FAIL] 24-bit encode accepted 2^24\n";
    return false;
  }
  std::cout << "[PASS] 24-bit block round trip\n";
  return true;
}

bool SocketRoundTrip(uint32_t p, size_t n) {
  int fds[2];
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return false;
  const auto values = RandomField(n, p, p ^ n);
  bool sent = false;
  std::thread writer([&] { sent = IMPRESS::SendFieldBuffer(fds[0], values.data(), n, p); });
  std::vector<uint32_t> received(n);
  const bool ok = IMPRESS::RecvFieldBuffer(fds[1], received.data(), n, p);
  writer.join();
  close(fds[0]);
  close(fds[1]);
  if (!ok || !sent || received != values) {
    std::cerr << "[FAIL] socket round trip p=" << p << " n=" << n << "\n";
    return false;
  }
  const size_t wire = IMPRESS::WireBytes(values.data(), n, p);
  std::cout << "[PASS] socket round trip p=" << p << " n=" << n
            << " wire=" << wire << " B (" << 100.0 * wire / (4.0 * n)
            << "% of raw uint32)\n";
  return true;
}

void Throughput(size_t n) {
  const auto values = RandomField(n, 65537u, 7);
  std::vector<uint16_t> packed(n);
  std::vector<uint32_t> escapes, decoded(n);
  const auto t0 = std::chrono::steady_clock::now();
  IMPRESS::EncodeBlock(values.data(), n, packed.data(), &escapes);
  const auto t1 = std::chrono::steady_clock::now();
  IMPRESS::DecodeBlock(packed.data(), n, escapes.data(), escapes.size() / 2,
                       decoded.data());
  const auto t2 = std::chrono::steady_clock::now();
  auto ms = [](auto a, auto b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  std::cout << "[INFO] " << n << " values: encode " << ms(t0, t1)
            << " ms, decode " << ms(t1, t2) << " ms\n";
}

}  // namespace

int main() {
  const size_t multi_block = IMPRESS::kWireBlock * 5 / 2;  // 2.5 blocks
  if (!BlockRoundTrip() || !Block24RoundTrip() || !SocketRoundTrip(65537u, multi_block) ||
      !SocketRoundTrip(65537u, 12345) || !SocketRoundTrip(7340033u, multi_block) ||
      !SocketRoundTrip(7340033u, 12345) || !SocketRoundTrip(998244353u, 300000)) {
    return 1;
  }
  Throughput(21616400);  // MS MARCO response size (80 chunks x 80 x 3378)
  std::cout << "All wire codec checks passed.\n";
  return 0;
}
