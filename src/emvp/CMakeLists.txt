cmake_minimum_required(VERSION 3.16)
project(EMVP LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BUILD_BENCHMARKS "Build the DPU tasklet-sweep kernels (impress.py run pim-kernels)" OFF)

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
  target_compile_definitions(emvp_core PRIVATE NDEBUG)
endif()

find_package(OpenMP)
if (OpenMP_CXX_FOUND)
  target_link_libraries(emvp_core PUBLIC OpenMP::OpenMP_CXX)
endif()

option(ENABLE_FFLAS "fflas-ffpack CPU Answer baseline (BlockMatVecProductF64)" OFF)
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

  target_sources(emvp_core PRIVATE pim/rns.cpp pim/pim_host.cpp)
  target_compile_definitions(emvp_core PUBLIC ENABLE_PIM)
  target_include_directories(emvp_core PRIVATE
    ${DPU_INCLUDE_DIRS})
  target_link_libraries(emvp_core PUBLIC ${DPU_LIBRARIES})
  target_link_directories(emvp_core PUBLIC ${DPU_LIBRARY_DIRS})

  add_dpu_kernel(dpu_gemv                dpu_gemv.c                -DNR_TASKLETS=16 -DBL=10)
  add_dpu_kernel(dpu_gemv_rns            dpu_gemv_rns.c            -DNR_TASKLETS=16)
  add_dpu_kernel(dpu_gemv_fermat16       dpu_gemv_fermat16.c       -DNR_TASKLETS=12 -DBL=10)
  add_dpu_kernel(dpu_gemv_fermat16_batch dpu_gemv_fermat16_batch.c -DNR_TASKLETS=12 -DMAX_BATCH=8)
  add_dpu_kernel(dpu_gemv_p24            dpu_gemv_p24.c            -DNR_TASKLETS=12 -DBL=10)

  if (BUILD_BENCHMARKS)
    foreach(_nt 1 2 4 8 12)
      add_dpu_kernel(dpu_gemv_t${_nt}          dpu_gemv.c          -DNR_TASKLETS=${_nt} -DBL=10)
      add_dpu_kernel(dpu_gemv_rns_t${_nt}      dpu_gemv_rns.c      -DNR_TASKLETS=${_nt})
      add_dpu_kernel(dpu_gemv_fermat16_t${_nt} dpu_gemv_fermat16.c -DNR_TASKLETS=${_nt} -DBL=10)
      add_dpu_kernel(dpu_gemv_p24_t${_nt}      dpu_gemv_p24.c      -DNR_TASKLETS=${_nt} -DBL=10)
    endforeach()
  endif()

else()
  message(STATUS "UPMEM DPU SDK not found — PIM acceleration disabled")
  target_sources(emvp_core PRIVATE pim/pim_host.cpp)
endif()

add_executable(emvp_roofline apps/roofline.cpp)
target_link_libraries(emvp_roofline PRIVATE emvp_core)
find_package(OpenMP REQUIRED)
target_link_libraries(emvp_roofline PRIVATE OpenMP::OpenMP_CXX)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(emvp_roofline PRIVATE -O3 -march=native)
endif()

add_executable(emvp_test apps/test.cpp)
target_link_libraries(emvp_test PRIVATE emvp_core)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(emvp_test PRIVATE -O3 -march=native)
endif()

if (DPU_FOUND)
  add_dependencies(emvp_test dpu_gemv)

  add_executable(rns_correctness_test apps/rns_correctness_test.cpp)
  target_link_libraries(rns_correctness_test PRIVATE emvp_core)
  target_compile_definitions(rns_correctness_test PRIVATE
    DPU_BINARY_DIR="${CMAKE_BINARY_DIR}"
  )
  add_dependencies(rns_correctness_test dpu_gemv_rns)

  add_executable(pim_u16_compare apps/pim_u16_compare.cpp)
  target_link_libraries(pim_u16_compare PRIVATE emvp_core)
  target_compile_definitions(pim_u16_compare PRIVATE
    DPU_BINARY_DIR="${CMAKE_BINARY_DIR}")
  add_dependencies(pim_u16_compare dpu_gemv dpu_gemv_fermat16 dpu_gemv_rns dpu_gemv_p24)
endif()
