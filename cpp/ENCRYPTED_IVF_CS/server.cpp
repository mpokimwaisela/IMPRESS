#include "enc_protocol.h"
#include "enc_net_utils.h"

#include "emvp_cc/slsn_mvp.h"
#include "emvp_cc/utils.h"
#include "emvp_cc/matrix.h"

#include "net_utils.h"

#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

struct EncServerState {
  enc_ivf::EncIvfMeta meta{};
  emvpcc::SlsnParams params{3};  // dummy prime, overwritten on UploadInit
  std::unique_ptr<emvpcc::SlsnMVP> mvp;
  emvpcc::Matrix encoded_matrix;
  bool initialized = false;
};

bool HandleEncUploadInit(int fd, EncServerState* state) {
  enc_ivf::EncIvfMeta meta;
  if (!enc_ivf::RecvMeta(fd, &meta)) return false;

  state->meta = meta;

  emvpcc::SlsnParams params(meta.p);
  params.m = meta.m;
  params.n = meta.n;
  params.s = meta.s;
  params.b = meta.b;
  params.l = meta.l;
  params.k = meta.k_crypto;
  state->params = params;

  state->mvp = std::make_unique<emvpcc::SlsnMVP>(state->params);
  state->initialized = false;

  std::cout << "EncUploadInit: m=" << meta.m << " n=" << meta.n
            << " s=" << meta.s << " b=" << meta.b
            << " p=" << meta.p << " K=" << meta.K
            << " D=" << meta.D << " l=" << meta.l
            << " k_crypto=" << meta.k_crypto << "\n";
  return true;
}

bool HandleEncUploadMatrix(int fd, EncServerState* state) {
  if (!state->mvp) {
    std::cerr << "EncUploadMatrix before EncUploadInit\n";
    return false;
  }

  size_t total = static_cast<size_t>(state->meta.m) * state->meta.n;
  state->encoded_matrix = emvpcc::Matrix(state->meta.m, state->meta.n);

  std::cout << "Receiving encoded matrix: " << state->meta.m << " x "
            << state->meta.n << " (" << (total * 4.0) / (1024.0 * 1024.0)
            << " MiB)...\n";

  if (!enc_ivf::RecvU32Buffer(fd, state->encoded_matrix.data.data(), total)) {
    std::cerr << "Failed to receive encoded matrix data\n";
    return false;
  }

  state->initialized = true;
  std::cout << "Encoded matrix received successfully.\n";
  return true;
}

bool HandleEncSearch(int fd, EncServerState* state) {
  if (!state->initialized) {
    std::cerr << "EncSearch before matrix upload\n";
    return false;
  }

  int32_t n_probe = 0;
  if (!ivf_cs::RecvI32(fd, &n_probe)) return false;

  size_t query_len = state->meta.n;
  size_t resp_len = static_cast<size_t>(state->meta.s) * state->meta.m;

  // Receive and process each encrypted query.
  std::vector<std::vector<uint32_t>> responses;
  responses.reserve(n_probe);

  for (int32_t pi = 0; pi < n_probe; ++pi) {
    emvpcc::SlsnQuery query;
    query.vec.resize(query_len);
    if (!enc_ivf::RecvU32Buffer(fd, query.vec.data(), query_len)) {
      std::cerr << "Failed to receive query " << pi << "\n";
      return false;
    }

    auto response = state->mvp->Answer(state->encoded_matrix, query);
    responses.push_back(std::move(response));
  }

  // Send EncSearchResult
  if (!ivf_cs::SendU32(fd, static_cast<uint32_t>(enc_ivf::MsgType::EncSearchResult)))
    return false;
  if (!ivf_cs::SendI32(fd, n_probe))
    return false;
  for (const auto& resp : responses) {
    if (!enc_ivf::SendU32Buffer(fd, resp.data(), resp.size()))
      return false;
  }

  return true;
}

}  // namespace

int main(int argc, char** argv) {
  int port = 9091;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--port")
      port = std::stoi(argv[i + 1]);
  }

  int listen_fd = ivf_cs::CreateListenSocket(port);
  if (listen_fd < 0) {
    std::cerr << "Failed to create listen socket on port " << port << "\n";
    return 1;
  }
  std::cout << "Encrypted IVF server listening on port " << port << "\n";

  // State persists across connections so the encoded matrix survives
  // between build (upload) and search connections.
  EncServerState state;

  while (true) {
    struct sockaddr_in client_addr{};
    socklen_t addr_len = sizeof(client_addr);
    int client_fd = accept(listen_fd,
                           reinterpret_cast<struct sockaddr*>(&client_addr),
                           &addr_len);
    if (client_fd < 0) {
      std::cerr << "accept() failed\n";
      continue;
    }
    std::cout << "Client connected.\n";

    bool ok = true;

    while (ok) {
      uint32_t raw_type = 0;
      if (!ivf_cs::RecvU32(client_fd, &raw_type)) break;

      auto msg_type = static_cast<enc_ivf::MsgType>(raw_type);
      switch (msg_type) {
        case enc_ivf::MsgType::EncUploadInit:
          ok = HandleEncUploadInit(client_fd, &state);
          break;
        case enc_ivf::MsgType::EncUploadMatrix:
          ok = HandleEncUploadMatrix(client_fd, &state);
          break;
        case enc_ivf::MsgType::EncSearch:
          ok = HandleEncSearch(client_fd, &state);
          break;
        default:
          std::cerr << "Unknown message type: " << raw_type << "\n";
          ok = false;
          break;
      }
    }

    close(client_fd);
    std::cout << "Client disconnected.\n";
  }

  return 0;
}
