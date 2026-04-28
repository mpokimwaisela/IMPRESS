#include "io_utils.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace {

bool HasSuffix(const std::string &value, const std::string &suffix) {
  return value.size() >= suffix.size() &&
         value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace

std::vector<float> LoadF32Matrix(const std::string &path, int *out_rows, int *out_dim,
                                 int max_rows) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Failed to open embeddings file: " + path);
  }
  int32_t rows = 0;
  int32_t dim = 0;
  in.read(reinterpret_cast<char *>(&rows), sizeof(int32_t));
  in.read(reinterpret_cast<char *>(&dim), sizeof(int32_t));
  if (!in || rows <= 0 || dim <= 0) {
    throw std::runtime_error("Invalid header in embeddings file: " + path);
  }
  if (max_rows > 0 && max_rows < rows) {
    rows = max_rows;
  }
  size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
  std::vector<float> data(total);
  in.read(reinterpret_cast<char *>(data.data()),
          static_cast<std::streamsize>(total * sizeof(float)));
  if (!in) {
    throw std::runtime_error("Failed to read embeddings data from: " + path);
  }
  if (out_rows) {
    *out_rows = rows;
  }
  if (out_dim) {
    *out_dim = dim;
  }
  return data;
}

void WriteF32Matrix(const std::string &path,
                    const std::vector<float> &data,
                    int rows,
                    int dim) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Failed to open output: " + path);
  }

  int32_t rows32 = rows;
  int32_t dim32 = dim;
  out.write(reinterpret_cast<const char *>(&rows32), sizeof(rows32));
  out.write(reinterpret_cast<const char *>(&dim32), sizeof(dim32));
  out.write(reinterpret_cast<const char *>(data.data()),
            static_cast<std::streamsize>(data.size() * sizeof(float)));
  if (!out) {
    throw std::runtime_error("Failed to write matrix: " + path);
  }
}

std::vector<std::vector<int>> LoadQrelsInt(const std::string &path, int n_queries) {
  if (HasSuffix(path, ".ibin")) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      throw std::runtime_error("Failed to open groundtruth file: " + path);
    }

    int32_t rows = 0;
    int32_t dim = 0;
    in.read(reinterpret_cast<char *>(&rows), sizeof(int32_t));
    in.read(reinterpret_cast<char *>(&dim), sizeof(int32_t));
    if (!in || rows <= 0 || dim <= 0) {
      throw std::runtime_error("Invalid header in groundtruth file: " + path);
    }

    if (n_queries > 0 && n_queries < rows) {
      rows = n_queries;
    }

    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(dim);
    std::vector<int32_t> data(total);
    in.read(reinterpret_cast<char *>(data.data()),
            static_cast<std::streamsize>(total * sizeof(int32_t)));
    if (!in) {
      throw std::runtime_error("Failed to read groundtruth data from: " + path);
    }

    std::vector<std::vector<int>> qrels(static_cast<size_t>(rows));
    for (int32_t row = 0; row < rows; ++row) {
      const int32_t *src = data.data() + static_cast<size_t>(row) * dim;
      auto &dst = qrels[static_cast<size_t>(row)];
      dst.reserve(static_cast<size_t>(dim));
      for (int32_t col = 0; col < dim; ++col) {
        if (src[col] >= 0) {
          dst.push_back(static_cast<int>(src[col]));
        }
      }
    }
    return qrels;
  }

  std::vector<std::vector<int>> qrels(static_cast<size_t>(n_queries));
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Failed to open qrels file: " + path);
  }
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    std::stringstream ss(line);
    int qid = -1;
    int docid = -1;
    int rel = 0;
    ss >> qid >> docid >> rel;
    if (!ss) {
      continue;
    }
    if (qid >= 0 && qid < n_queries && rel > 0) {
      qrels[static_cast<size_t>(qid)].push_back(docid);
    }
  }
  return qrels;
}
