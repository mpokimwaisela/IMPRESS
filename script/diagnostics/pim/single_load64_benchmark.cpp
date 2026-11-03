// Isolated 64-bit-load experiment; uses the unchanged production PimContext.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>
#include "pim_accelerator.h"
#include "utils.h"

namespace {
constexpr uint32_t P = 65537;
struct Options {
  uint32_t dpus=0, rows=16384, blocks=54, cols=385, queries=8, repetitions=5, seed=1;
  bool cpu=false, edges=false;
  std::string binary, baseline="build/dpu_gemv_fermat.bin", out;
};
uint32_t integer(const std::string& s) {
  if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
    throw std::runtime_error("invalid unsigned integer: " + s);
  const auto n=std::stoull(s);
  if (n>UINT32_MAX) throw std::runtime_error("integer overflow");
  return n;
}
Options parse(int argc,char** argv) {
  Options o;
  for (int i=1;i<argc;++i) {
    std::string a=argv[i];
    auto val=[&](){if (++i>=argc) throw std::runtime_error("missing value: "+a); return std::string(argv[i]);};
    if (a=="--binary") o.binary=val();
    else if (a=="--baseline-binary") o.baseline=val();
    else if (a=="--out") o.out=val();
    else if (a=="--dpus") o.dpus=integer(val());
    else if (a=="--rows") o.rows=integer(val());
    else if (a=="--blocks") o.blocks=integer(val());
    else if (a=="--block-cols") o.cols=integer(val());
    else if (a=="--queries") o.queries=integer(val());
    else if (a=="--repetitions") o.repetitions=integer(val());
    else if (a=="--seed") o.seed=integer(val());
    else if (a=="--cpu-check") o.cpu=true;
    else if (a=="--edge-values") o.edges=true;
    else if (a=="--help") {
      std::cout<<"--binary PATH --out PATH [--dpus N (0=all)]\n"
        "[--rows N --blocks N --block-cols N] [--queries N --repetitions N]\n"
        "[--seed N --cpu-check --edge-values --baseline-binary PATH]\n";
      std::exit(0);
    } else throw std::runtime_error("unknown option: "+a);
  }
  if (o.binary.empty() || o.out.empty() || !o.rows || !o.blocks || !o.cols || o.cols>65536 ||
      o.blocks>65536 || !o.queries || o.queries>128 || !o.repetitions || o.repetitions>1000 ||
      uint64_t(o.rows)*o.blocks*o.cols>UINT32_MAX/4)
    throw std::runtime_error("missing required binary/output or invalid dimensions/counts");
  return o;
}
void guard_output(const std::string& path,const Options& o) {
  if (path.empty()) return;
  namespace fs=std::filesystem;
  const auto absolute=fs::absolute(path).lexically_normal();
  if (fs::exists(absolute) || fs::is_symlink(absolute)) throw std::runtime_error("output already exists: "+path);
  for (auto p=absolute.parent_path(); !p.empty() && p!=p.root_path(); p=p.parent_path())
    if (fs::is_symlink(p)) throw std::runtime_error("linked output directory");
  if (absolute==fs::absolute(o.binary).lexically_normal() || absolute==fs::absolute(o.baseline).lexically_normal())
    throw std::runtime_error("output collides with binary");
  if (!fs::is_directory(absolute.parent_path())) throw std::runtime_error("output directory does not exist");
}
uint64_t fingerprint(const std::vector<uint32_t>& x) {
  uint64_t h=14695981039346656037ull;
  for (auto v:x) for (int b=0;b<4;++b) {h^=(v>>(8*b))&255; h*=1099511628211ull;}
  return h;
}
size_t packed_index(uint32_t row,uint32_t block,uint32_t blocks,uint32_t per,uint32_t padded) {
  return (size_t(row/per)*blocks+block)*padded+row%per;
}
void check(const std::vector<uint32_t>& got,const std::vector<uint32_t>& expected,
           const Options& o,uint32_t dpus,uint32_t q) {
  if (got.size()!=expected.size()) throw std::runtime_error("result size mismatch");
  const uint32_t per=(o.rows+dpus-1)/dpus, padded=(per+1)&~1u;
  for (uint32_t b=0;b<o.blocks;++b) for (uint32_t r=0;r<o.rows;++r) {
    const size_t i=packed_index(r,b,o.blocks,per,padded);
    if (got[i]!=expected[i]) throw std::runtime_error("result mismatch query="+std::to_string(q)+
      " DPU="+std::to_string(r/per)+" row="+std::to_string(r)+" block="+std::to_string(b)+
      " got="+std::to_string(got[i])+" expected="+std::to_string(expected[i]));
  }
}
void check_cpu(const std::vector<uint32_t>& got,const emvp::Matrix& matrix,
               const std::vector<uint32_t>& query,const Options& o,uint32_t dpus) {
  const uint32_t per=(o.rows+dpus-1)/dpus,padded=(per+1)&~1u;
  for (uint32_t b=0;b<o.blocks;++b) for (uint32_t r=0;r<o.rows;++r) {
    uint64_t sum=0;
    for (uint32_t j=0;j<o.cols;++j)
      sum+=uint64_t(matrix.data[(size_t(b)*o.rows+r)*o.cols+j])*query[size_t(b)*o.cols+j];
    if (got[packed_index(r,b,o.blocks,per,padded)]!=sum%P)
      throw std::runtime_error("baseline disagrees with independent CPU reference");
  }
}

}
int main(int argc,char** argv) {
  try {
    const auto o=parse(argc,argv);
    guard_output(o.out,o);
    omp_set_dynamic(0); omp_set_num_threads(1);
    auto matrix=emvp::GeneratePrimeFieldMatrix(o.rows,o.blocks*o.cols,P,o.seed);
    if (o.edges) {
      const uint32_t edges[]={0,1,65535,65536};
      for (size_t i=0;i<matrix.data.size();++i) if (i%17<4) matrix.data[i]=edges[i%17];
    }
    std::mt19937 rng(o.seed ^ 0xa5419e37u);
    std::vector<std::vector<uint32_t>> queries(o.queries,std::vector<uint32_t>(o.blocks*o.cols));
    for (uint32_t q=0;q<o.queries;++q) for (size_t j=0;j<queries[q].size();++j) {
      queries[q][j]=rng()%P;
      if (o.edges && j%19<4) {
        const uint32_t edges[]={65536,0,65535,1}; queries[q][j]=edges[(j+q)%4];
      }
    }
    const uint64_t matrix_hash=fingerprint(matrix.data);
    std::vector<uint64_t> query_hashes;
    for (const auto& q:queries) query_hashes.push_back(fingerprint(q));
    std::cerr<<"shape="<<o.rows<<'x'<<o.blocks<<'x'<<o.cols<<" seed="<<o.seed
             <<" matrix_fnv1a64="<<matrix_hash<<" candidate="<<o.binary<<'\n';
    std::vector<std::vector<uint32_t>> expected(o.queries);
    uint32_t actual=0;
    {
      emvp::PimContext baseline(o.dpus,o.baseline.c_str());
      baseline.LoadMatrix(matrix,o.blocks,P); actual=baseline.NumDpus();
      for (uint32_t q=0;q<o.queries;++q) {
        expected[q]=baseline.AnswerPacked(queries[q].data());
        if (o.cpu) check_cpu(expected[q],matrix,queries[q],o,actual);
      }
    }
    emvp::PimContext candidate(o.dpus,o.binary.c_str());
    if (candidate.NumDpus()!=actual) throw std::runtime_error("DPU allocation count changed");
    candidate.LoadMatrix(matrix,o.blocks,P);
    for (uint32_t q=0;q<o.queries;++q) {
      const auto got=candidate.AnswerPacked(queries[q].data());
      check(got,expected[q],o,actual,q);
    }
    std::ofstream output(o.out);
    if (!output) throw std::runtime_error("cannot open timing output");
    output<<"repetition,query,nr_dpus,rows,blocks,block_cols,seed,edge_values,cpu_checked,verified,verified_outputs,pack_ms,h2d_ms,kernel_ms,d2h_ms,total_ms,api_total_ms,matrix_fnv1a64,query_fnv1a64\n";
    output<<std::fixed<<std::setprecision(9);
    for (uint32_t rep=1;rep<=o.repetitions;++rep) for (uint32_t q=0;q<o.queries;++q) {
      const auto got=candidate.AnswerPacked(queries[q].data());
      const auto t=candidate.LastAnswerTiming();
      check(got,expected[q],o,actual,q);
      const double pack=t.pack_query_ns/1e6, h2d=t.h2d_query_ns/1e6, kernel=t.kernel_ns/1e6,
        d2h=(t.d2h_prepare_ns+t.d2h_result_ns)/1e6;
      output<<rep<<','<<q<<','<<actual<<','<<o.rows<<','<<o.blocks<<','<<o.cols<<','<<o.seed<<','
        <<o.edges<<','<<o.cpu<<",1,"<<uint64_t(o.rows)*o.blocks<<','<<pack<<','<<h2d<<','
        <<kernel<<','<<d2h<<','<<pack+h2d+kernel+d2h<<','<<t.total_ns/1e6<<','<<matrix_hash<<','<<query_hashes[q]<<'\n';
      output.flush(); if (!output) throw std::runtime_error("timing output write failure");
    }
    std::cerr<<"PASS dpus="<<actual<<" measured_queries="<<o.queries*o.repetitions
             <<" outputs="<<uint64_t(o.rows)*o.blocks*o.queries*o.repetitions
<<'\n';
    return 0;
  } catch (const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
