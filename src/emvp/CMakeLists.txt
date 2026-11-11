cmake_minimum_required(VERSION 3.16)
project(EMVP LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BUILD_BENCHMARKS "Build EMVP benchmarks and DPU tasklet sweeps" OFF)
option(BUILD_EXPERIMENTS "Enable standalone PIM experiment targets" OFF)

add_library(emvp_core STATIC
  src/internal/field.cpp
  src/utils/utils.cpp
  src/internal/evaluation_code.cpp
  src/internal/tdm.cpp
  src/slsn_mvp.cpp
  src/ring_slsn_mvp.cpp
  src/internal/fields.cpp
  src/utils/rnd_api.cpp
  src/internal/NTT.cpp
  src/mvp/mvp.cpp
)

set_source_files_properties(
  src/utils/rnd_api.cpp
  PROPERTIES COMPILE_OPTIONS "-maes;-msse2"
)

target_include_directories(emvp_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/pim
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/pim
    ${CMAKE_CURRENT_SOURCE_DIR}/src/internal
    ${CMAKE_CURRENT_SOURCE_DIR}/src/mvp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/utils
)

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(emvp_core PRIVATE -O3 -march=native)
  # Strip asserts in hot paths (field/mvp bounds checks).
  target_compile_definitions(emvp_core PRIVATE NDEBUG)
endif()

find_package(OpenMP)
if (OpenMP_CXX_FOUND)
  target_link_libraries(emvp_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# Optional fflas-ffpack MatVec baseline (system fflas-ffpack + givaro via
# pkg-config). `make fflas` builds this variant into build/fflas.
option(ENABLE_FFLAS "Use fflas-ffpack for MatVecProduct (slower baseline)" OFF)
if (ENABLE_FFLAS)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(FFLAS REQUIRED fflas-ffpack)
  target_sources(emvp_core PRIVATE src/mvp/mvp_fflas.cpp)
  target_compile_definitions(emvp_core PRIVATE HAVE_FFLAS)
  target_include_directories(emvp_core PRIVATE ${FFLAS_INCLUDE_DIRS})
  target_compile_options(emvp_core PRIVATE ${FFLAS_CFLAGS_OTHER})
  target_link_libraries(emvp_core PUBLIC ${FFLAS_LINK_LIBRARIES})
  message(STATUS "fflas-ffpack ${FFLAS_VERSION} enabled for MatVecProduct")
endif()

# Helper macro to reduce DPU kernel boilerplate.
# Usage: add_dpu_kernel(<target> <source> [flags...])
# The output binary is named after the target: <target_name>.bin
macro(add_dpu_kernel target_name source_file)
  set(_extra_flags ${ARGN})
  add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/${target_name}.bin
    COMMAND dpu-upmem-dpurte-clang ${_extra_flags} -O2
      -I${CMAKE_CURRENT_SOURCE_DIR}/pim/dpu
      ${CMAKE_CURRENT_SOURCE_DIR}/pim/dpu/${source_file}
            -o ${CMAKE_BINARY_DIR}/${target_name}.bin
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/pim/dpu/${source_file}
      ${CMAKE_CURRENT_SOURCE_DIR}/pim/dpu/common.h
  )
  add_custom_target(${target_name} ALL DEPENDS ${CMAKE_BINARY_DIR}/${target_name}.bin)
endmacro()

# Auto-detect the UPMEM DPU SDK and enable PIM acceleration if present.
# ENABLE_PIM is honored as an optional override: set to OFF to force-disable
# even when the SDK is detected, ON to require it.
find_package(PkgConfig)
if (PkgConfig_FOUND)
  pkg_check_modules(DPU dpu)
endif()

if (DEFINED ENABLE_PIM)
  if (ENABLE_PIM AND NOT DPU_FOUND)
    message(FATAL_ERROR "ENABLE_PIM=ON but the UPMEM DPU SDK was not found via pkg-config")
  endif()
  if (NOT ENABLE_PIM)
    set(DPU_FOUND FALSE)
  endif()
endif()

if (DPU_FOUND)
  message(STATUS "UPMEM DPU SDK found (version ${DPU_VERSION}) — enabling PIM acceleration")

  target_sources(emvp_core PRIVATE pim/rns.cpp pim/pim_accelerator.cpp)
  target_compile_definitions(emvp_core PUBLIC ENABLE_PIM)
  target_include_directories(emvp_core PRIVATE
    ${DPU_INCLUDE_DIRS})
  target_link_libraries(emvp_core PUBLIC ${DPU_LIBRARIES})
  target_link_directories(emvp_core PUBLIC ${DPU_LIBRARY_DIRS})

  # Default kernels.
  add_dpu_kernel(dpu_gemv                dpu_gemv.c                -DNR_TASKLETS=16 -DBL=10)
  add_dpu_kernel(dpu_gemv_fermat         dpu_gemv_fermat.c         -DNR_TASKLETS=12 -DBL=10)
  add_dpu_kernel(dpu_gemv_rns            dpu_gemv_rns.c            -DNR_TASKLETS=16)
  add_dpu_kernel(dpu_gemv_rns_crt        dpu_gemv_rns_crt.c        -DNR_TASKLETS=16)
  add_dpu_kernel(dpu_gemv_fermat16       dpu_gemv_fermat16.c       -DNR_TASKLETS=12 -DBL=10)
  add_dpu_kernel(dpu_gemv_p24            dpu_gemv_p24.c            -DNR_TASKLETS=12 -DBL=10)

  if (BUILD_EXPERIMENTS)
    add_dpu_kernel(dpu_gemv_fermat_batch   dpu_gemv_fermat_batch.c   -DNR_TASKLETS=12 -DBL=10 -DMAX_BATCH_SIZE=16)
    set_target_properties(dpu_gemv_fermat_batch PROPERTIES EXCLUDE_FROM_ALL TRUE)
    add_dpu_kernel(dpu_gemv_fermat_batch_qps dpu_gemv_fermat_batch_qps.c -DNR_TASKLETS=12 -DBL=9 -DMAX_BATCH_SIZE=16)
    set_target_properties(dpu_gemv_fermat_batch_qps PROPERTIES EXCLUDE_FROM_ALL TRUE)
  endif()

  if (BUILD_BENCHMARKS)
    # Tasklet-sweep variants for benchmarking (naive, fermat, rns).
    foreach(_nt 1 2 4 8 12)
      add_dpu_kernel(dpu_gemv_t${_nt}          dpu_gemv.c          -DNR_TASKLETS=${_nt} -DBL=10)
      add_dpu_kernel(dpu_gemv_fermat_t${_nt}   dpu_gemv_fermat.c   -DNR_TASKLETS=${_nt} -DBL=10)
      add_dpu_kernel(dpu_gemv_rns_t${_nt}      dpu_gemv_rns.c      -DNR_TASKLETS=${_nt})
    endforeach()
    # ... and for the uint16 Fermat and Limb (p24) kernels, up to their default
    # 12 tasklets (16 overflow WRAM). Run with `impress.py run pim-kernels`.
    foreach(_nt 1 2 4 8 12)
      add_dpu_kernel(dpu_gemv_fermat16_t${_nt} dpu_gemv_fermat16.c -DNR_TASKLETS=${_nt} -DBL=10)
      add_dpu_kernel(dpu_gemv_p24_t${_nt}      dpu_gemv_p24.c      -DNR_TASKLETS=${_nt} -DBL=10)
    endforeach()
  endif()

else()
  message(STATUS "UPMEM DPU SDK not found — PIM acceleration disabled")
  target_sources(emvp_core PRIVATE pim/pim_accelerator.cpp)
endif()


# Apps (demo, benchmark, tests)
add_executable(slsn_mvp_demo apps/demo.cpp)
target_link_libraries(slsn_mvp_demo PRIVATE emvp_core)
target_compile_definitions(slsn_mvp_demo PRIVATE
  DPU_BINARY_DIR="${CMAKE_BINARY_DIR}"
)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(slsn_mvp_demo PRIVATE -O3 -march=native)
endif()

if (BUILD_BENCHMARKS)
  include(FetchContent)
  FetchContent_Declare(
    benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG        v1.8.3
  )
  set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
  set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(benchmark)

  add_executable(slsn_mvp_bench apps/benchmark.cpp)
  target_link_libraries(slsn_mvp_bench PRIVATE emvp_core benchmark::benchmark benchmark::benchmark_main)
  target_include_directories(slsn_mvp_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
  )
  target_compile_definitions(slsn_mvp_bench PRIVATE
    DPU_BINARY_DIR="${CMAKE_BINARY_DIR}"
  )
  if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(slsn_mvp_bench PRIVATE -O3 -march=native)
  endif()
endif()

# Standalone PIM concurrency experiment. It is deliberately excluded from the
# default build so it does not affect the production search or benchmark paths.
if (BUILD_EXPERIMENTS)
  add_executable(pim_concurrency_bench EXCLUDE_FROM_ALL
    apps/pim_concurrency_benchmark.cpp)
  target_link_libraries(pim_concurrency_bench PRIVATE emvp_core)
  target_compile_definitions(pim_concurrency_bench PRIVATE
    DPU_BINARY_DIR="${CMAKE_BINARY_DIR}"
  )
  if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(pim_concurrency_bench PRIVATE -O3 -march=native)
  endif()
endif()

# Standalone experiment for the separate multi-query Fermat DPU kernel.  It is
# excluded from the default host build and does not alter the production PIM
# or search paths.
if (DPU_FOUND AND BUILD_EXPERIMENTS)
  add_executable(pim_batch_bench EXCLUDE_FROM_ALL
    apps/pim_batch_benchmark.cpp)
  target_link_libraries(pim_batch_bench PRIVATE emvp_core)
  target_include_directories(pim_batch_bench PRIVATE ${DPU_INCLUDE_DIRS})
  target_compile_definitions(pim_batch_bench PRIVATE
    DPU_BINARY_DIR="${CMAKE_BINARY_DIR}"
  )
  if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(pim_batch_bench PRIVATE -O3 -march=native)
  endif()
endif()


# Roofline inputs (impress.py run roofline): CPU EMVP phases, DRAM bandwidth
# and the peak throughput of Answer's AVX2 loop, under one OpenMP setup.
add_executable(emvp_roofline apps/roofline.cpp)
target_link_libraries(emvp_roofline PRIVATE emvp_core)
find_package(OpenMP REQUIRED)
target_link_libraries(emvp_roofline PRIVATE OpenMP::OpenMP_CXX)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(emvp_roofline PRIVATE -O3 -march=native)
endif()

# Tests
add_executable(emvp_test apps/test.cpp)
target_link_libraries(emvp_test PRIVATE emvp_core)

if (DPU_FOUND)
  add_executable(rns_correctness_test apps/rns_correctness_test.cpp)
  target_link_libraries(rns_correctness_test PRIVATE emvp_core)
  target_compile_definitions(rns_correctness_test PRIVATE
    DPU_BINARY_DIR="${CMAKE_BINARY_DIR}"
  )
  add_dependencies(rns_correctness_test dpu_gemv_rns)

  # uint16-matrix Fermat kernel vs the uint32 one (same data, timed).
  add_executable(pim_u16_compare apps/pim_u16_compare.cpp)
  target_link_libraries(pim_u16_compare PRIVATE emvp_core)
  target_compile_definitions(pim_u16_compare PRIVATE
    DPU_BINARY_DIR="${CMAKE_BINARY_DIR}")
  add_dependencies(pim_u16_compare dpu_gemv_fermat dpu_gemv_fermat16 dpu_gemv_rns dpu_gemv_rns_crt dpu_gemv_p24)
endif()

add_executable(rns_equivalence apps/rns_equivalence.cpp)
target_link_libraries(rns_equivalence PRIVATE emvp_core)
target_compile_definitions(rns_equivalence PRIVATE
  DPU_BINARY_DIR="${CMAKE_BINARY_DIR}"
)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(rns_equivalence PRIVATE -O3 -march=native)
endif()

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(emvp_test PRIVATE -O3 -march=native)
endif()

# DPU binary dependencies
if (DPU_FOUND AND TARGET dpu_gemv)
  set(_common_dpu_targets
      dpu_gemv
      dpu_gemv_fermat)
  add_dependencies(slsn_mvp_demo ${_common_dpu_targets})
  add_dependencies(emvp_test dpu_gemv)
  if (BUILD_EXPERIMENTS)
    add_dependencies(pim_concurrency_bench dpu_gemv_fermat)
    add_dependencies(pim_batch_bench dpu_gemv_fermat dpu_gemv_fermat_batch dpu_gemv_fermat_batch_qps)
  endif()
  add_dependencies(rns_equivalence dpu_gemv_fermat dpu_gemv_rns)

  if (BUILD_BENCHMARKS)
    # Bench depends on default kernels + all tasklet-sweep variants.
    set(_bench_dpu_targets dpu_gemv dpu_gemv_fermat dpu_gemv_rns)
    foreach(_nt 1 2 4 8 12)
      list(APPEND _bench_dpu_targets dpu_gemv_t${_nt} dpu_gemv_fermat_t${_nt}
           dpu_gemv_rns_t${_nt})
    endforeach()
    add_dependencies(slsn_mvp_bench ${_bench_dpu_targets})
  endif()
endif()
