#include "net_utils.h"
#include "protocol.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct InvertedListStorage {
  std::vector<int32_t> ids;
  std::vector<float> vectors;
};

struct ServerIndex {
  int32_t dimension = 0;
  int32_t n_clusters = 0;
  bool initialized = false;
  std::vector<InvertedListStorage> lists;
};

float Dot(const float *a, const float *b, int d) {
  float s = 0.0f;
  for (int i = 0; i < d; ++i) {
    s += a[i] * b[i];
  }
  return s;
}

float L2Sqr(const float *a, const float *b, int d) {
  float s = 0.0f;
  for (int i = 0; i < d; ++i) {
    float t = a[i] - b[i];
    s += t * t;
  }
  return s;
}

bool HandleUploadInit(int fd, ServerIndex *index) {
  int32_t dimension = 0;
  int32_t n_clusters = 0;
  if (!ivf_cs::RecvI32(fd, &dimension) || !ivf_cs::RecvI32(fd, &n_clusters)) {
    return false;
  }

  if (dimension <= 0 || n_clusters <= 0) {
    std::cerr << "Invalid UploadInit payload\n";
    return false;
  }

  index->dimension = dimension;
  index->n_clusters = n_clusters;
  index->initialized = true;
  index->lists.assign(static_cast<size_t>(n_clusters), InvertedListStorage{});

  std::cout << "Initialized server index: dim=" << dimension
            << " clusters=" << n_clusters << "\n";
  return true;
}

bool HandleUploadList(int fd, ServerIndex *index) {
  if (!index->initialized) {
    std::cerr << "UploadList before UploadInit\n";
    return false;
  }

  int32_t cluster_id = 0;
  int32_t count = 0;
  if (!ivf_cs::RecvI32(fd, &cluster_id) || !ivf_cs::RecvI32(fd, &count)) {
    return false;
  }
  if (cluster_id < 0 || cluster_id >= index->n_clusters || count < 0) {
    std::cerr << "Invalid UploadList header\n";
    return false;
  }

  std::vector<int32_t> ids(static_cast<size_t>(count));
  std::vector<float> vectors(static_cast<size_t>(count) * index->dimension);

  if (count > 0) {
    if (!ivf_cs::RecvI32Buffer(fd, ids.data(), ids.size()) ||
        !ivf_cs::RecvF32Buffer(fd, vectors.data(), vectors.size())) {
      return false;
    }
  }

  InvertedListStorage &list = index->lists[static_cast<size_t>(cluster_id)];
  list.ids = std::move(ids);
  list.vectors = std::move(vectors);
  std::cout << "Uploaded list " << cluster_id << " count=" << count << "\n";
  return true;
}

bool HandleSearch(int fd, const ServerIndex &index) {
  if (!index.initialized) {
    std::cerr << "Search before UploadInit\n";
    return false;
  }

  int32_t n_probe = 0;
  int32_t query_dim = 0;
  int32_t metric_raw = 0;
  if (!ivf_cs::RecvI32(fd, &n_probe) || !ivf_cs::RecvI32(fd, &query_dim) ||
      !ivf_cs::RecvI32(fd, &metric_raw)) {
    return false;
  }
  if (n_probe <= 0 || query_dim != index.dimension) {
    std::cerr << "Invalid Search header\n";
    return false;
  }
  ivf_cs::ScoreMetric metric = static_cast<ivf_cs::ScoreMetric>(metric_raw);
  if (metric != ivf_cs::ScoreMetric::L2 &&
      metric != ivf_cs::ScoreMetric::InnerProduct) {
    std::cerr << "Invalid Search metric\n";
    return false;
  }

  std::vector<int32_t> cluster_ids(static_cast<size_t>(n_probe));
  std::vector<float> query(static_cast<size_t>(query_dim));

  if (!ivf_cs::RecvI32Buffer(fd, cluster_ids.data(), cluster_ids.size()) ||
      !ivf_cs::RecvF32Buffer(fd, query.data(), query.size())) {
    return false;
  }

  std::vector<int32_t> out_ids;
  std::vector<float> out_scores;

  size_t reserve_count = 0;
  for (int32_t cid : cluster_ids) {
    if (cid >= 0 && cid < index.n_clusters) {
      reserve_count += index.lists[static_cast<size_t>(cid)].ids.size();
    }
  }
  out_ids.reserve(reserve_count);
  out_scores.reserve(reserve_count);

  for (int32_t cid : cluster_ids) {
    if (cid < 0 || cid >= index.n_clusters) {
      continue;
    }
    const InvertedListStorage &list = index.lists[static_cast<size_t>(cid)];
    int32_t count = static_cast<int32_t>(list.ids.size());
    for (int32_t i = 0; i < count; ++i) {
      const float *v = list.vectors.data() + static_cast<size_t>(i) * index.dimension;
      float score = 0.0f;
      if (metric == ivf_cs::ScoreMetric::InnerProduct) {
        score = Dot(v, query.data(), index.dimension);
      } else {
        score = L2Sqr(v, query.data(), index.dimension);
      }
      out_ids.push_back(list.ids[static_cast<size_t>(i)]);
      out_scores.push_back(score);
    }
  }

  uint32_t type = static_cast<uint32_t>(ivf_cs::MsgType::SearchResult);
  int32_t out_count = static_cast<int32_t>(out_ids.size());

  if (!ivf_cs::SendU32(fd, type) || !ivf_cs::SendI32(fd, out_count)) {
    return false;
  }
  if (out_count > 0) {
    if (!ivf_cs::SendI32Buffer(fd, out_ids.data(), out_ids.size()) ||
        !ivf_cs::SendF32Buffer(fd, out_scores.data(), out_scores.size())) {
      return false;
    }
  }

  return true;
}

}  // namespace

int main(int argc, char **argv) {
  int port = 9090;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--port" && i + 1 < argc) {
      port = std::stoi(argv[++i]);
    }
  }

  int listen_fd = ivf_cs::CreateListenSocket(port);
  if (listen_fd < 0) {
    std::cerr << "Failed to create listen socket on port " << port << "\n";
    return 1;
  }

  std::cout << "IVF server listening on port " << port << "\n";

  ServerIndex index;

  while (true) {
    int client_fd = accept(listen_fd, nullptr, nullptr);
    if (client_fd < 0) {
      std::cerr << "accept() failed\n";
      continue;
    }

    std::cout << "Client connected\n";

    while (true) {
      uint32_t raw_type = 0;
      if (!ivf_cs::RecvU32(client_fd, &raw_type)) {
        break;
      }

      ivf_cs::MsgType type = static_cast<ivf_cs::MsgType>(raw_type);
      bool ok = false;
      if (type == ivf_cs::MsgType::UploadInit) {
        ok = HandleUploadInit(client_fd, &index);
      } else if (type == ivf_cs::MsgType::UploadList) {
        ok = HandleUploadList(client_fd, &index);
      } else if (type == ivf_cs::MsgType::Search) {
        ok = HandleSearch(client_fd, index);
      } else {
        std::cerr << "Unknown message type: " << raw_type << "\n";
        ok = false;
      }

      if (!ok) {
        break;
      }
    }

    close(client_fd);
    std::cout << "Client disconnected\n";
  }

  close(listen_fd);
  return 0;
}
