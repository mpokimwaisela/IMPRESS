#include "protocol.h"

#include "net_utils.h"
#include "wire_codec.h"

#include <cstddef>
#include <cstring>
#include <stdexcept>

namespace IMPRESS {

void SendUpload(int fd, const Meta& meta, const emvp::Matrix& payload) {
  const uint32_t type = static_cast<uint32_t>(MsgType::Upload);
  if (!SendU32(fd, type)) {
    throw std::runtime_error("Failed to send Upload type");
  }
  if (!SendU32Struct(fd, meta)) {
    throw std::runtime_error("Failed to send Upload meta");
  }
  const size_t total = static_cast<size_t>(payload.rows) * payload.cols;
  if (!SendFieldBuffer(fd, payload.data.data(), total, meta.p)) {
    throw std::runtime_error("Failed to send payload matrix data");
  }
  uint32_t ack = 0;
  if (!RecvU32(fd, &ack)) {
    throw std::runtime_error("Failed to read UploadAck");
  }
  if (static_cast<MsgType>(ack) != MsgType::UploadAck) {
    throw std::runtime_error("Unexpected message in place of UploadAck");
  }
}

void SendSearch(int fd, int n_probe,
                const std::vector<emvp::SlsnQuery>& queries, uint32_t p) {
  const uint32_t type = static_cast<uint32_t>(MsgType::Search);
  if (!SendU32(fd, type)) {
    throw std::runtime_error("Failed to send Search type");
  }
  if (!SendI32(fd, static_cast<int32_t>(n_probe))) {
    throw std::runtime_error("Failed to send n_probe");
  }

  if (n_probe < 0 || static_cast<size_t>(n_probe) != queries.size()) {
    throw std::runtime_error("Search query count mismatch");
  }
  if (queries.empty()) {
    return;
  }

  const size_t query_len = queries.front().vec.size();
  for (const auto& query : queries) {
    if (query.vec.size() != query_len) {
      throw std::runtime_error("Search queries must have identical lengths");
    }
  }

  std::vector<uint32_t> flat_queries(static_cast<size_t>(n_probe) *
                                     query_len);
  for (int i = 0; i < n_probe; ++i) {
    std::memcpy(flat_queries.data() + static_cast<size_t>(i) * query_len,
                queries[static_cast<size_t>(i)].vec.data(),
                query_len * sizeof(uint32_t));
  }
  if (!SendFieldBuffer(fd, flat_queries.data(), flat_queries.size(), p)) {
    throw std::runtime_error("Failed to send queries");
  }
}

SearchResponse RecvResult(int fd, uint32_t resp_size, uint32_t p) {
  uint32_t raw_type = 0;
  if (!RecvU32(fd, &raw_type)) {
    throw std::runtime_error("Failed reading Result type");
  }
  if (static_cast<MsgType>(raw_type) != MsgType::Result) {
    throw std::runtime_error("Unexpected response type");
  }

  SearchResponse result;
  if (!RecvI32(fd, &result.n_probe)) {
    throw std::runtime_error("Failed reading response n_probe");
  }

  result.resp_size = resp_size;
  if (result.n_probe < 0) {
    throw std::runtime_error("Invalid negative response n_probe");
  }
  if (result.n_probe > 0) {
    result.responses.resize(static_cast<size_t>(result.n_probe) * resp_size);
    if (!RecvFieldBuffer(fd, result.responses.data(), result.responses.size(),
                         p)) {
      throw std::runtime_error("Failed reading responses");
    }
  }
  return result;
}

}  // namespace IMPRESS
