#include "io_utils.h"

#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>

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

std::vector<std::vector<int>> LoadQrelsInt(const std::string &path, int n_queries) {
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
