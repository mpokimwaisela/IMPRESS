cmake_minimum_required(VERSION 3.16)
project(EMVP LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_library(emvp_core STATIC
  src/field.cpp
  src/utils.cpp
  src/linear_code.cpp
  src/tdm.cpp
  src/slsn_mvp.cpp
  native/dataobjects/fields.cpp
  native/utils/rnd_api.cpp
  native/tdm/NTT.cpp
  native/mvp/mvp.cpp
  native/mvp/matrixShapeTransform.cpp
)

set_source_files_properties(
  native/utils/rnd_api.cpp
  PROPERTIES COMPILE_OPTIONS "-maes;-msse2"
)

target_include_directories(emvp_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/native/dataobjects
    ${CMAKE_CURRENT_SOURCE_DIR}/native/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/native/tdm
    ${CMAKE_CURRENT_SOURCE_DIR}/native/mvp
)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(emvp_core PRIVATE -O3 -march=native)
endif()

find_package(OpenMP)
if (OpenMP_CXX_FOUND)
  target_link_libraries(emvp_core PUBLIC OpenMP::OpenMP_CXX)
endif()

option(ENABLE_PIM "Enable UPMEM PIM acceleration" OFF)
if (ENABLE_PIM)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(DPU REQUIRED dpu)

  target_sources(emvp_core PRIVATE src/pim_accelerator.cpp)
  target_compile_definitions(emvp_core PUBLIC ENABLE_PIM)
  target_include_directories(emvp_core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/dpu
    ${DPU_INCLUDE_DIRS})
  target_link_libraries(emvp_core PUBLIC ${DPU_LIBRARIES})
  target_link_directories(emvp_core PUBLIC ${DPU_LIBRARY_DIRS})

  add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/dpu_gemv.bin
    COMMAND dpu-upmem-dpurte-clang -DNR_TASKLETS=16 -DBL=10 -O2
            -I${CMAKE_CURRENT_SOURCE_DIR}/dpu
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv.c
            -o ${CMAKE_BINARY_DIR}/dpu_gemv.bin
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv.c
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/common.h
  )
  add_custom_target(dpu_binary ALL DEPENDS ${CMAKE_BINARY_DIR}/dpu_gemv.bin)

  add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/dpu_gemv_fermat.bin
    COMMAND dpu-upmem-dpurte-clang -DNR_TASKLETS=16 -DBL=10 -O2 
            -I${CMAKE_CURRENT_SOURCE_DIR}/dpu
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv_fermat.c
            -o ${CMAKE_BINARY_DIR}/dpu_gemv_fermat.bin  
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv_fermat.c
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/common.h
  )
  add_custom_target(dpu_binary_fermat ALL DEPENDS ${CMAKE_BINARY_DIR}/dpu_gemv_fermat.bin)

  add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/dpu_gemv_dlog.bin
    COMMAND dpu-upmem-dpurte-clang -DNR_TASKLETS=16 -DBL=8 -O2 
            -I${CMAKE_CURRENT_SOURCE_DIR}/dpu
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv_dlog.c
            -o ${CMAKE_BINARY_DIR}/dpu_gemv_dlog.bin
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv_dlog.c
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/common.h
  )
  add_custom_target(dpu_binary_dlog ALL DEPENDS ${CMAKE_BINARY_DIR}/dpu_gemv_dlog.bin)

  add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/dpu_gemv_rns.bin
    COMMAND dpu-upmem-dpurte-clang -DNR_TASKLETS=16 -DBL=10 -O2
            -I${CMAKE_CURRENT_SOURCE_DIR}/dpu
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv_rns.c
            -o ${CMAKE_BINARY_DIR}/dpu_gemv_rns.bin
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv_rns.c
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/common.h
  )
  add_custom_target(dpu_binary_rns ALL DEPENDS ${CMAKE_BINARY_DIR}/dpu_gemv_rns.bin)

  add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/dpu_gemv_rns_pack8.bin
    COMMAND dpu-upmem-dpurte-clang -DNR_TASKLETS=16 -DBL=8 -O2
            -I${CMAKE_CURRENT_SOURCE_DIR}/dpu
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv_rns_pack8.c
            -o ${CMAKE_BINARY_DIR}/dpu_gemv_rns_pack8.bin
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv_rns_pack8.c
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/common.h
  )
  add_custom_target(dpu_binary_rns_pack8 ALL DEPENDS ${CMAKE_BINARY_DIR}/dpu_gemv_rns_pack8.bin)

  add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/dpu_gemv_rns_pack8_seqread.bin
    COMMAND dpu-upmem-dpurte-clang -DNR_TASKLETS=16 -O2
            -I${CMAKE_CURRENT_SOURCE_DIR}/dpu
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv_rns_pack8_seqread.c
            -o ${CMAKE_BINARY_DIR}/dpu_gemv_rns_pack8_seqread.bin
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv_rns_pack8_seqread.c
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/common.h
  )
  add_custom_target(dpu_binary_rns_pack8_seqread DEPENDS ${CMAKE_BINARY_DIR}/dpu_gemv_rns_pack8_seqread.bin)

  add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/dpu_gemv_profile.bin
    COMMAND dpu-upmem-dpurte-clang -DNR_TASKLETS=16 -DBL=10 -O2
            -I${CMAKE_CURRENT_SOURCE_DIR}/dpu
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv_profile.c
            -o ${CMAKE_BINARY_DIR}/dpu_gemv_profile.bin 
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv_profile.c
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/common.h
  )
  add_custom_target(dpu_binary_profile ALL DEPENDS ${CMAKE_BINARY_DIR}/dpu_gemv_profile.bin)

  # add_custom_command(
  #   OUTPUT ${CMAKE_BINARY_DIR}/dpu_gemv_simple
  #   COMMAND dpu-upmem-dpurte-clang -DNR_TASKLETS=16 -DBL=10 -O2
  #           -I${CMAKE_CURRENT_SOURCE_DIR}/dpu
  #           ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv_simple.c
  #           -o ${CMAKE_BINARY_DIR}/dpu_gemv_simple
  #   DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv_simple.c
  #           ${CMAKE_CURRENT_SOURCE_DIR}/dpu/common.h
  # )
  # add_custom_target(dpu_binary_simple ALL DEPENDS ${CMAKE_BINARY_DIR}/dpu_gemv_simple)
else()
  target_sources(emvp_core PRIVATE src/pim_accelerator.cpp)
  target_include_directories(emvp_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/dpu)
endif()

add_executable(slsn_mvp_demo src/main.cpp)
target_link_libraries(slsn_mvp_demo PRIVATE emvp_core)

add_executable(slsn_mvp_correctness src/correctness_test.cpp)
target_link_libraries(slsn_mvp_correctness PRIVATE emvp_core)

add_executable(pim_kernel_test src/pim_kernel_test.cpp)
target_link_libraries(pim_kernel_test PRIVATE emvp_core)

option(DPU_PROFILE_LOG "Use profiling DPU kernel and dump DPU logs" OFF)
if (DPU_PROFILE_LOG)
  target_compile_definitions(emvp_core PUBLIC DPU_PROFILE_LOG)
  target_compile_definitions(pim_kernel_test PRIVATE DPU_PROFILE_LOG)
endif()

if (ENABLE_PIM AND TARGET dpu_binary)
  add_dependencies(slsn_mvp_demo dpu_binary dpu_binary_fermat dpu_binary_dlog dpu_binary_rns dpu_binary_rns_pack8 dpu_binary_profile)
  add_dependencies(slsn_mvp_correctness dpu_binary dpu_binary_fermat dpu_binary_dlog dpu_binary_rns dpu_binary_rns_pack8 dpu_binary_profile)
  add_dependencies(pim_kernel_test dpu_binary dpu_binary_fermat dpu_binary_dlog dpu_binary_rns dpu_binary_rns_pack8 dpu_binary_rns_pack8_seqread dpu_binary_profile)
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

add_executable(slsn_mvp_bench src/benchmark.cpp)
target_link_libraries(slsn_mvp_bench PRIVATE emvp_core benchmark::benchmark benchmark::benchmark_main)
target_include_directories(slsn_mvp_bench PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/native/mvp
)
target_compile_definitions(slsn_mvp_bench PRIVATE
  DPU_BINARY_DIR="${CMAKE_BINARY_DIR}"
)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(slsn_mvp_bench PRIVATE -O3 -march=native)
endif()
if (ENABLE_PIM AND TARGET dpu_binary)
  add_dependencies(slsn_mvp_bench dpu_binary dpu_binary_fermat dpu_binary_dlog dpu_binary_rns dpu_binary_rns_pack8 dpu_binary_rns_pack8_seqread)
endif()

enable_testing()
add_test(NAME slsn_mvp_correctness COMMAND slsn_mvp_correctness)
add_test(NAME pim_kernel_test COMMAND pim_kernel_test)
