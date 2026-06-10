#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

namespace IMPRESS {

// Disable Nagle's algorithm. The protocol interleaves tiny control words
// (MsgType, n_probe) with large buffers; with Nagle on, a small write stalls
// behind the peer's delayed ACK (~40 ms on Linux), inflating per-search latency.
inline void SetTcpNoDelay(int fd) {
  int on = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
}

inline bool SendAll(int fd, const void *buf, size_t len) {
  const char *p = static_cast<const char *>(buf);
  size_t sent = 0;
  while (sent < len) {
    ssize_t n = send(fd, p + sent, len - sent, 0);
    if (n <= 0) {
      return false;
    }
    sent += static_cast<size_t>(n);
  }
  return true;
}

inline bool RecvAll(int fd, void *buf, size_t len) {
  char *p = static_cast<char *>(buf);
  size_t recvd = 0;
  while (recvd < len) {
    ssize_t n = recv(fd, p + recvd, len - recvd, 0);
    if (n <= 0) {
      return false;
    }
    recvd += static_cast<size_t>(n);
  }
  return true;
}

inline bool SendU32(int fd, uint32_t v) { return SendAll(fd, &v, sizeof(v)); }
inline bool RecvU32(int fd, uint32_t *v) { return RecvAll(fd, v, sizeof(*v)); }

inline bool SendU32Buffer(int fd, const uint32_t *data, size_t n) {
  return SendAll(fd, data, n * sizeof(uint32_t));
}

inline bool RecvU32Buffer(int fd, uint32_t *data, size_t n) {
  return RecvAll(fd, data, n * sizeof(uint32_t));
}

template <typename T>
inline bool SendU32Struct(int fd, const T &value) {
  static_assert(std::is_trivially_copyable<T>::value,
                "SendU32Struct requires a trivially copyable type");
  static_assert(sizeof(T) % sizeof(uint32_t) == 0,
                "SendU32Struct requires uint32_t-aligned size");
  return SendU32Buffer(fd, reinterpret_cast<const uint32_t *>(&value),
                       sizeof(T) / sizeof(uint32_t));
}

template <typename T>
inline bool RecvU32Struct(int fd, T *value) {
  static_assert(std::is_trivially_copyable<T>::value,
                "RecvU32Struct requires a trivially copyable type");
  static_assert(sizeof(T) % sizeof(uint32_t) == 0,
                "RecvU32Struct requires uint32_t-aligned size");
  return RecvU32Buffer(fd, reinterpret_cast<uint32_t *>(value),
                       sizeof(T) / sizeof(uint32_t));
}

inline bool SendI32(int fd, int32_t v) { return SendAll(fd, &v, sizeof(v)); }
inline bool RecvI32(int fd, int32_t *v) { return RecvAll(fd, v, sizeof(*v)); }

inline bool SendF32Buffer(int fd, const float *data, size_t n) {
  return SendAll(fd, data, n * sizeof(float));
}

inline bool RecvF32Buffer(int fd, float *data, size_t n) {
  return RecvAll(fd, data, n * sizeof(float));
}

inline bool SendI32Buffer(int fd, const int32_t *data, size_t n) {
  return SendAll(fd, data, n * sizeof(int32_t));
}

inline bool RecvI32Buffer(int fd, int32_t *data, size_t n) {
  return RecvAll(fd, data, n * sizeof(int32_t));
}

inline int ConnectTcp(const std::string &host, int port) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    return -1;
  }

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
    close(fd);
    return -1;
  }

  if (connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
    close(fd);
    return -1;
  }

  SetTcpNoDelay(fd);
  return fd;
}

inline int CreateListenSocket(const std::string &host, int port) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    return -1;
  }

  int on = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (host.empty() || host == "0.0.0.0") {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
    close(fd);
    return -1;
  }

  if (bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
    close(fd);
    return -1;
  }

  if (listen(fd, 16) != 0) {
    close(fd);
    return -1;
  }

  return fd;
}

inline int CreateListenSocket(int port) {
  return CreateListenSocket("0.0.0.0", port);
}

}  // namespace IMPRESS
