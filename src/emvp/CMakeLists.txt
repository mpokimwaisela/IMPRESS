cmake_minimum_required(VERSION 3.16)
project(EMVP LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(emvp_core STATIC
  src/internal/field.cpp
  src/utils/utils.cpp
  src/internal/linear_code.cpp
  src/internal/evaluation_code.cpp
  src/internal/tdm.cpp
  src/slsn_mvp.cpp
  src/ring_slsn_mvp.cpp
  src/internal/fields.cpp
  src/utils/rnd_api.cpp
  src/internal/NTT.cpp
  src/mvp/mvp.cpp
  src/mvp/matrixShapeTransform.cpp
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
  # Strip asserts in hot paths — fflas headers have many internal precondition
  # checks (FFLASFFPACK_check, assert) that fire on every fgemv call.
  target_compile_definitions(emvp_core PRIVATE NDEBUG)
endif()

find_package(OpenMP)
if (OpenMP_CXX_FOUND)
  target_link_libraries(emvp_core PUBLIC OpenMP::OpenMP_CXX)
endif()


option(ENABLE_FFLAS "Enable fflas-ffpack modular GEMV" OFF)
if (ENABLE_FFLAS)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(FFLAS fflas-ffpack)
  if (FFLAS_FOUND)
    target_compile_definitions(emvp_core PUBLIC HAVE_FFLAS)
    target_include_directories(emvp_core PUBLIC ${FFLAS_INCLUDE_DIRS})
    target_link_libraries(emvp_core PUBLIC ${FFLAS_LIBRARIES})
  else()
    message(WARNING "fflas-ffpack not found; falling back to AVX2 kernel only")
  endif()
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
      ${CMAKE_CURRENT_SOURCE_DIR}/pim/dpu/dpu_perf_common.h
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
  add_dpu_kernel(dpu_gemv_fermat_rowblock dpu_gemv_fermat_rowblock.c -DNR_TASKLETS=12 -DBL=10)
  add_dpu_kernel(dpu_gemv_fermat_pack8   dpu_gemv_fermat_pack8.c   -DNR_TASKLETS=12 -DBL=10)
  add_dpu_kernel(dpu_gemv_rns            dpu_gemv_rns.c            -DNR_TASKLETS=16)

  # Tasklet-sweep variants for benchmarking (naive, fermat, rns)
  foreach(_nt 1 2 4 8 12)
    add_dpu_kernel(dpu_gemv_t${_nt}          dpu_gemv.c          -DNR_TASKLETS=${_nt} -DBL=10)
    add_dpu_kernel(dpu_gemv_fermat_t${_nt}   dpu_gemv_fermat.c   -DNR_TASKLETS=${_nt} -DBL=10)
    add_dpu_kernel(dpu_gemv_fermat_rowblock_t${_nt} dpu_gemv_fermat_rowblock.c -DNR_TASKLETS=${_nt} -DBL=10)
    add_dpu_kernel(dpu_gemv_fermat_pack8_t${_nt} dpu_gemv_fermat_pack8.c -DNR_TASKLETS=${_nt} -DBL=10)
    add_dpu_kernel(dpu_gemv_rns_t${_nt}      dpu_gemv_rns.c      -DNR_TASKLETS=${_nt})
  endforeach()

  if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/pim/dpu/dpu_gemv_profile.c)
    add_dpu_kernel(dpu_gemv_profile      dpu_gemv_profile.c        -DNR_TASKLETS=16 -DBL=10)
  endif()

  # Perf-instrumented kernels (efficiency characterization; do NOT use for
  # wall-clock comparisons — the MAC/MRAM counters add overhead).
  add_dpu_kernel(dpu_gemv_perf        dpu_gemv_perf.c        -DNR_TASKLETS=16 -DBL=10)
  add_dpu_kernel(dpu_gemv_fermat_perf dpu_gemv_fermat_perf.c -DNR_TASKLETS=12 -DBL=10)
  add_dpu_kernel(dpu_gemv_rns_perf    dpu_gemv_rns_perf.c    -DNR_TASKLETS=16)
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


# Tests
add_executable(slsn_mvp_correctness apps/correctness_test.cpp)
target_link_libraries(slsn_mvp_correctness PRIVATE emvp_core)

add_executable(pim_kernel_test apps/pim_kernel_test.cpp)
target_link_libraries(pim_kernel_test PRIVATE emvp_core)

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(slsn_mvp_correctness PRIVATE -O3 -march=native)
  target_compile_options(pim_kernel_test       PRIVATE -O3 -march=native)
endif()

option(DPU_PROFILE_LOG "Use profiling DPU kernel and dump DPU logs" OFF)
if (DPU_PROFILE_LOG)
  target_compile_definitions(emvp_core PUBLIC DPU_PROFILE_LOG)
  target_compile_definitions(pim_kernel_test PRIVATE DPU_PROFILE_LOG)
endif()


# DPU binary dependencies
if (DPU_FOUND AND TARGET dpu_gemv)
  set(_common_dpu_targets
      dpu_gemv
      dpu_gemv_fermat
      dpu_gemv_fermat_rowblock
      dpu_gemv_fermat_pack8)
  if (TARGET dpu_gemv_profile)
    list(APPEND _common_dpu_targets dpu_gemv_profile)
  endif()
  add_dependencies(slsn_mvp_demo ${_common_dpu_targets})
  add_dependencies(slsn_mvp_correctness ${_common_dpu_targets})
  set(_pim_kernel_test_targets ${_common_dpu_targets} dpu_gemv_rns)
  add_dependencies(pim_kernel_test ${_pim_kernel_test_targets})

  # Bench depends on default kernels + all tasklet-sweep variants + perf kernels
  set(_bench_dpu_targets dpu_gemv dpu_gemv_fermat dpu_gemv_fermat_rowblock
      dpu_gemv_fermat_pack8 dpu_gemv_rns
      dpu_gemv_perf dpu_gemv_fermat_perf dpu_gemv_rns_perf)
  foreach(_nt 1 2 4 8 12)
    list(APPEND _bench_dpu_targets dpu_gemv_t${_nt} dpu_gemv_fermat_t${_nt}
         dpu_gemv_fermat_rowblock_t${_nt} dpu_gemv_fermat_pack8_t${_nt}
         dpu_gemv_rns_t${_nt})
  endforeach()
  add_dependencies(slsn_mvp_bench ${_bench_dpu_targets})
endif()

enable_testing()
add_test(NAME slsn_mvp_correctness COMMAND slsn_mvp_correctness)
add_test(NAME pim_kernel_test COMMAND pim_kernel_test)
