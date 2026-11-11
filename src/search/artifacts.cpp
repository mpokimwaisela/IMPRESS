#include "artifacts.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace IMPRESS {

namespace {

constexpr uint32_t kBuildStateOptionalMagic = 0x42535432u;  // BST2
constexpr uint32_t kRouterMagic = 0x31525452u;              // RTR1 (after the IVF metric)

std::pair<int, int> ReadOgpClustersHeader(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Cannot open OGP clusters file: " + path);
  }
  int actual_shards = 0;
  int num_points = 0;
  if (!(in >> actual_shards >> num_points) ||
      actual_shards <= 0 || num_points <= 0) {
    throw std::runtime_error("Bad OGP clusters header: " + path);
  }
  return {actual_shards, num_points};
}

bool OverlapMatches(const std::string& artifact_overlap,
                    const std::string& requested_overlap) {
  if (requested_overlap.empty()) {
    return true;
  }
  try {
    return std::abs(std::stod(artifact_overlap) -
                    std::stod(requested_overlap)) < 1e-12;
  } catch (const std::exception&) {
    return artifact_overlap == requested_overlap;
  }
}

std::optional<OgpArtifact> ParseOgpClustersFilename(
    const std::filesystem::path& path,
    const std::string& gp_prefix,
    int requested_k_filter,
    const std::string& overlap_filter,
    int actual_shards_filter) {
  const std::filesystem::path prefix_path(gp_prefix);
  const std::string prefix_name = prefix_path.filename().string();
  const std::string filename = path.filename().string();
  const std::string head = prefix_name + ".k=";
  const std::string mid = ".OGP.o=";
  const std::string tail = ".clusters";

  if (filename.rfind(head, 0) != 0 ||
      filename.size() <= head.size() + mid.size() + tail.size() ||
      filename.compare(filename.size() - tail.size(), tail.size(), tail) != 0) {
    return std::nullopt;
  }

  const size_t mid_pos = filename.find(mid, head.size());
  if (mid_pos == std::string::npos) {
    return std::nullopt;
  }
  const std::string k_str =
      filename.substr(head.size(), mid_pos - head.size());
  const std::string overlap =
      filename.substr(mid_pos + mid.size(),
                      filename.size() - tail.size() -
                          (mid_pos + mid.size()));

  int requested_k = -1;
  try {
    requested_k = std::stoi(k_str);
  } catch (const std::exception&) {
    return std::nullopt;
  }
  if (requested_k_filter > 0 && requested_k != requested_k_filter) {
    return std::nullopt;
  }
  if (!OverlapMatches(overlap, overlap_filter)) {
    return std::nullopt;
  }

  auto [actual_shards, num_points] = ReadOgpClustersHeader(path.string());
  if (actual_shards_filter > 0 && actual_shards != actual_shards_filter) {
    return std::nullopt;
  }

  OgpArtifact artifact;
  artifact.clusters_path = path.string();
  artifact.base_path =
      (path.parent_path() /
       filename.substr(0, filename.size() - tail.size())).string();
  artifact.requested_k = requested_k;
  artifact.overlap = overlap;
  artifact.actual_shards = actual_shards;
  artifact.num_points = num_points;
  return artifact;
}

}  // namespace

std::string MatrixPathForState(const std::string& state_path) {
  return state_path + ".payload.bin";
}

void SaveBuildState(const std::string& path, const BuildState& state) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Failed to open state file: " + path);
  }

  out.write(reinterpret_cast<const char*>(&state.seed), sizeof(state.seed));
  out.write(reinterpret_cast<const char*>(&state.p), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.m), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.n), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.l), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.k_crypto), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.s), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.b), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.K), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.D), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.M_max), sizeof(uint32_t));

  out.write(reinterpret_cast<const char*>(state.cluster_sizes.data()),
            state.K * sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(state.id_map_flat.data()),
            static_cast<size_t>(state.K) * state.M_max * sizeof(int32_t));
  out.write(reinterpret_cast<const char*>(state.centroids.data()),
            static_cast<size_t>(state.K) * state.D * sizeof(float));
  const uint32_t optional_magic = kBuildStateOptionalMagic;
  const uint32_t protocol = static_cast<uint32_t>(state.protocol);
  out.write(reinterpret_cast<const char*>(&optional_magic), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&protocol), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.chunk_B), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.chunk_l), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.chunk_k_crypto), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.chunk_n), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.chunk_s), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.chunk_b), sizeof(uint32_t));
  if (state.protocol == BuildState::Protocol::kChunkedIvf) {
    const uint32_t metric = static_cast<uint32_t>(state.metric);
    out.write(reinterpret_cast<const char*>(&metric), sizeof(uint32_t));
    // Sub-centroid router; states written before it end after the metric.
    const uint32_t router_magic = kRouterMagic;
    out.write(reinterpret_cast<const char*>(&router_magic), sizeof(uint32_t));
    out.write(reinterpret_cast<const char*>(&state.router_R), sizeof(uint32_t));
    out.write(reinterpret_cast<const char*>(&state.router_shrink), sizeof(float));
    if (state.router_R > 0) {
      const size_t codes = static_cast<size_t>(state.K) * state.router_R * state.D;
      if (state.rep_scales.size() != state.K || state.rep_codes.size() != codes) {
        throw std::runtime_error("Router size mismatch writing " + path);
      }
      out.write(reinterpret_cast<const char*>(state.rep_scales.data()),
                state.K * sizeof(float));
      out.write(reinterpret_cast<const char*>(state.rep_codes.data()),
                static_cast<std::streamsize>(codes));
    }
  }
  if (!out) {
    throw std::runtime_error("Failed writing state file: " + path);
  }
}

BuildState LoadBuildState(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Failed to open state file: " + path);
  }

  BuildState state;
  in.read(reinterpret_cast<char*>(&state.seed), sizeof(state.seed));
  in.read(reinterpret_cast<char*>(&state.p), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.m), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.n), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.l), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.k_crypto), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.s), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.b), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.K), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.D), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.M_max), sizeof(uint32_t));
  if (!in) {
    throw std::runtime_error("Failed reading state header: " + path);
  }

  state.cluster_sizes.resize(state.K);
  in.read(reinterpret_cast<char*>(state.cluster_sizes.data()),
          state.K * sizeof(uint32_t));

  state.id_map_flat.resize(static_cast<size_t>(state.K) * state.M_max);
  in.read(reinterpret_cast<char*>(state.id_map_flat.data()),
          state.id_map_flat.size() * sizeof(int32_t));

  state.centroids.resize(static_cast<size_t>(state.K) * state.D);
  in.read(reinterpret_cast<char*>(state.centroids.data()),
          state.centroids.size() * sizeof(float));
  if (!in) {
    throw std::runtime_error("Failed reading state payload: " + path);
  }

  uint32_t optional_magic = 0;
  in.read(reinterpret_cast<char*>(&optional_magic), sizeof(uint32_t));
  if (!in) {
    if (in.eof() && in.gcount() == 0) {
      in.clear();
      return state;
    }
    throw std::runtime_error("Failed reading optional state header: " + path);
  }
  if (optional_magic != kBuildStateOptionalMagic) {
    throw std::runtime_error("Invalid optional state header in " + path);
  }

  uint32_t protocol = 0;
  in.read(reinterpret_cast<char*>(&protocol), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.chunk_B), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.chunk_l), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.chunk_k_crypto), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.chunk_n), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.chunk_s), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.chunk_b), sizeof(uint32_t));
  if (!in) {
    throw std::runtime_error("Failed reading optional state payload: " + path);
  }
  if (protocol == static_cast<uint32_t>(BuildState::Protocol::kChunked)) {
    state.protocol = BuildState::Protocol::kChunked;
  } else if (protocol == static_cast<uint32_t>(BuildState::Protocol::kChunkedIvf)) {
    state.protocol = BuildState::Protocol::kChunkedIvf;
    uint32_t metric = 0;
    in.read(reinterpret_cast<char*>(&metric), sizeof(uint32_t));
    if (!in || metric > 1u) {
      throw std::runtime_error("Failed reading IVF state metric: " + path);
    }
    state.metric = static_cast<BuildState::Metric>(metric);
    uint32_t router_magic = 0;
    in.read(reinterpret_cast<char*>(&router_magic), sizeof(uint32_t));
    if (!in) {
      if (!(in.eof() && in.gcount() == 0)) {
        throw std::runtime_error("Failed reading router header: " + path);
      }
      in.clear();  // state from before the router: centroid routing
    } else {
      if (router_magic != kRouterMagic) {
        throw std::runtime_error("Invalid router header in " + path);
      }
      in.read(reinterpret_cast<char*>(&state.router_R), sizeof(uint32_t));
      in.read(reinterpret_cast<char*>(&state.router_shrink), sizeof(float));
      if (!in || state.router_R > 4096u ||
          !(state.router_shrink >= 0.0f && state.router_shrink <= 1.0f)) {
        throw std::runtime_error("Bad router parameters in " + path);
      }
      if (state.router_R > 0) {
        state.rep_scales.resize(state.K);
        state.rep_codes.resize(static_cast<size_t>(state.K) * state.router_R * state.D);
        in.read(reinterpret_cast<char*>(state.rep_scales.data()),
                state.K * sizeof(float));
        in.read(reinterpret_cast<char*>(state.rep_codes.data()),
                static_cast<std::streamsize>(state.rep_codes.size()));
        if (!in) throw std::runtime_error("Truncated router in " + path);
      }
    }
  } else if (protocol == static_cast<uint32_t>(BuildState::Protocol::kUnchunked)) {
    state.protocol = BuildState::Protocol::kUnchunked;
  } else {
    throw std::runtime_error("Unknown BuildState protocol in " + path);
  }

  return state;
}

void SaveMatrixPayload(const std::string& path, const emvp::Matrix& payload) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Failed to open payload matrix file: " + path);
  }

  out.write(reinterpret_cast<const char*>(&payload.rows), sizeof(payload.rows));
  out.write(reinterpret_cast<const char*>(&payload.cols), sizeof(payload.cols));
  out.write(reinterpret_cast<const char*>(payload.data.data()),
            static_cast<std::streamsize>(payload.data.size() *
                                         sizeof(uint32_t)));
  if (!out) {
    throw std::runtime_error("Failed writing payload matrix file: " + path);
  }
}

emvp::Matrix LoadMatrixPayload(const std::string& path,
                               uint32_t expected_rows,
                               uint32_t expected_cols) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Failed to open payload matrix file: " + path);
  }

  uint32_t rows = 0;
  uint32_t cols = 0;
  in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
  in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
  if (!in) {
    throw std::runtime_error("Failed reading payload matrix header: " + path);
  }
  if (rows != expected_rows || cols != expected_cols) {
    throw std::runtime_error("Payload matrix shape mismatch in " + path);
  }

  emvp::Matrix payload(rows, cols);
  in.read(reinterpret_cast<char*>(payload.data.data()),
          static_cast<std::streamsize>(payload.data.size() *
                                       sizeof(uint32_t)));
  if (!in) {
    throw std::runtime_error("Failed reading payload matrix payload: " + path);
  }
  return payload;
}

Meta BuildMetaFromState(const BuildState& state) {
  Meta meta;
  meta.m = state.m;
  meta.n = state.n;
  meta.s = state.s;
  meta.b = state.b;
  meta.p = state.p;
  meta.K = state.K;
  meta.D = state.D;
  meta.l = state.l;
  meta.k_crypto = state.k_crypto;
  return meta;
}

OgpArtifact ResolveOgpArtifact(const std::string& gp_prefix,
                               const std::string& clusters_path,
                               int requested_k_filter,
                               const std::string& overlap_filter,
                               int actual_shards_filter) {
  if (!clusters_path.empty()) {
    auto [actual_shards, num_points] = ReadOgpClustersHeader(clusters_path);
    if (actual_shards_filter > 0 && actual_shards != actual_shards_filter) {
      throw std::runtime_error(
          "--ogp-clusters actual shard count does not match the state");
    }
    OgpArtifact artifact;
    artifact.clusters_path = clusters_path;
    const std::string tail = ".clusters";
    artifact.base_path = clusters_path;
    if (artifact.base_path.size() >= tail.size() &&
        artifact.base_path.compare(artifact.base_path.size() - tail.size(),
                                   tail.size(), tail) == 0) {
      artifact.base_path.resize(artifact.base_path.size() - tail.size());
    }
    artifact.actual_shards = actual_shards;
    artifact.num_points = num_points;
    const std::string filename =
        std::filesystem::path(clusters_path).filename().string();
    const std::string k_marker = ".k=";
    const std::string overlap_marker = ".OGP.o=";
    const size_t k_pos = filename.find(k_marker);
    const size_t overlap_pos = filename.find(overlap_marker);
    if (k_pos != std::string::npos &&
        overlap_pos != std::string::npos &&
        overlap_pos > k_pos + k_marker.size()) {
      try {
        artifact.requested_k = std::stoi(
            filename.substr(k_pos + k_marker.size(),
                            overlap_pos - (k_pos + k_marker.size())));
        artifact.overlap = filename.substr(
            overlap_pos + overlap_marker.size(),
            filename.size() - std::string(".clusters").size() -
                (overlap_pos + overlap_marker.size()));
      } catch (const std::exception&) {
        artifact.requested_k = -1;
        artifact.overlap.clear();
      }
    }
    return artifact;
  }

  if (gp_prefix.empty()) {
    throw std::runtime_error(
        "OGP requires --gp-prefix or --ogp-clusters");
  }

  const std::filesystem::path prefix_path(gp_prefix);
  const std::filesystem::path dir =
      prefix_path.has_parent_path() ? prefix_path.parent_path()
                                    : std::filesystem::path(".");
  std::vector<OgpArtifact> matches;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    auto parsed = ParseOgpClustersFilename(entry.path(), gp_prefix,
                                           requested_k_filter,
                                           overlap_filter,
                                           actual_shards_filter);
    if (parsed.has_value()) {
      matches.push_back(std::move(*parsed));
    }
  }

  std::sort(matches.begin(), matches.end(),
            [](const OgpArtifact& a, const OgpArtifact& b) {
              if (a.actual_shards != b.actual_shards) {
                return a.actual_shards < b.actual_shards;
              }
              return a.clusters_path < b.clusters_path;
            });

  if (matches.empty()) {
    throw std::runtime_error("No matching OGP clusters file found for prefix: " +
                             gp_prefix);
  }
  if (matches.size() > 1) {
    std::string msg =
        "Ambiguous OGP clusters for prefix " + gp_prefix +
        "; pass --ogp-clusters, or use --n-clusters/--overlap as filters. "
        "Matches:";
    for (const auto& m : matches) {
      msg += "\n  " + m.clusters_path +
             " (requested_k=" + std::to_string(m.requested_k) +
             ", overlap=" + m.overlap +
             ", actual_shards=" + std::to_string(m.actual_shards) +
             ", N=" + std::to_string(m.num_points) + ")";
    }
    throw std::runtime_error(msg);
  }
  return matches.front();
}

namespace {

template <typename T>
std::vector<T> ReadBinMatrix(const std::string& path, uint32_t* rows,
                             uint32_t* cols) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Failed to open " + path);
  int32_t header[2] = {0, 0};
  in.read(reinterpret_cast<char*>(header), sizeof(header));
  if (!in || header[0] <= 0 || header[1] <= 0) {
    throw std::runtime_error("Invalid header in " + path);
  }
  *rows = static_cast<uint32_t>(header[0]);
  *cols = static_cast<uint32_t>(header[1]);
  std::vector<T> data(static_cast<size_t>(*rows) * *cols);
  in.read(reinterpret_cast<char*>(data.data()),
          static_cast<std::streamsize>(data.size() * sizeof(T)));
  if (!in) throw std::runtime_error("Truncated file " + path);
  return data;
}

}  // namespace

std::vector<std::vector<int>> IvfIndex::ClusterLists() const {
  std::vector<std::vector<int>> lists(K);
  for (uint32_t c = 0; c < K; ++c) {
    const int32_t* row = rows.data() + static_cast<size_t>(c) * M;
    for (uint32_t r = 0; r < M; ++r) {
      if (row[r] >= 0) lists[c].push_back(row[r]);
    }
  }
  return lists;
}

IvfIndex LoadIvfIndex(const std::string& dir) {
  const std::filesystem::path base(dir);
  IvfIndex idx;
  std::ifstream txt(base / "index.txt");
  if (!txt) throw std::runtime_error("Missing " + (base / "index.txt").string());
  std::string key, value;
  while (txt >> key >> value) {
    if (key == "metric") {
      if (value == "l2") idx.metric = BuildState::Metric::kL2;
      else if (value == "ip") idx.metric = BuildState::Metric::kInnerProduct;
      else throw std::runtime_error("Unknown IVF metric: " + value);
    } else if (key == "chunks") {
      idx.chunks = static_cast<uint32_t>(std::stoul(value));
    } else if (key == "chunk_B") {
      idx.chunk_B = static_cast<uint32_t>(std::stoul(value));
    } else if (key == "points") {
      idx.points = std::stoll(value);
    } else if (key == "radius") {
      idx.radius = std::stod(value);
    } else if (key == "router_reps") {
      idx.router_R = static_cast<uint32_t>(std::stoul(value));
    } else if (key == "router_shrink") {
      idx.router_shrink = std::stof(value);
    }
  }
  uint32_t K = 0, D = 0, K2 = 0;
  idx.rows = ReadBinMatrix<int32_t>((base / "clusters.ibin").string(), &K, &idx.M);
  idx.centroids = ReadBinMatrix<float>((base / "centroids.fbin").string(), &K2, &D);
  idx.K = K;
  idx.D = D;
  if (std::filesystem::exists(base / "center.fbin")) {
    uint32_t one = 0, Dc = 0;
    idx.center = ReadBinMatrix<float>((base / "center.fbin").string(), &one, &Dc);
    if (one != 1 || Dc != D) throw std::runtime_error("Bad center.fbin in " + dir);
  }
  if (idx.router_R > 0) {
    uint32_t rows_r = 0, Dr = 0, Ks = 0, one = 0;
    idx.rep_codes =
        ReadBinMatrix<int8_t>((base / "subcentroids.i8bin").string(), &rows_r, &Dr);
    idx.rep_scales =
        ReadBinMatrix<float>((base / "subcentroid_scales.fbin").string(), &Ks, &one);
    if (rows_r != K * idx.router_R || Dr != D || Ks != K || one != 1 ||
        !(idx.router_shrink >= 0.0f && idx.router_shrink <= 1.0f)) {
      throw std::runtime_error("Inconsistent sub-centroid router in " + dir);
    }
  }
  if (K2 != K || idx.chunk_B == 0 || idx.chunks == 0 ||
      (K + idx.chunk_B - 1) / idx.chunk_B != idx.chunks || idx.points <= 0 ||
      !(idx.radius > 0.0 && idx.radius <= 2.0)) {
    throw std::runtime_error("Inconsistent IVF index in " + dir);
  }
  for (int32_t id : idx.rows) {
    if (id >= idx.points) throw std::runtime_error("IVF row id out of range in " + dir);
  }
  return idx;
}

}  // namespace IMPRESS
