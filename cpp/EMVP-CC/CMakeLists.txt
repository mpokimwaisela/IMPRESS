cmake_minimum_required(VERSION 3.16)
project(EMVP_CC LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(emvp_cc_core STATIC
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

target_include_directories(emvp_cc_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/native/dataobjects
    ${CMAKE_CURRENT_SOURCE_DIR}/native/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/native/tdm
    ${CMAKE_CURRENT_SOURCE_DIR}/native/mvp
)

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(emvp_cc_core PRIVATE -O3 -march=native)
endif()

find_package(OpenMP)
if (OpenMP_CXX_FOUND)
  target_link_libraries(emvp_cc_core PUBLIC OpenMP::OpenMP_CXX)
endif()

option(ENABLE_PIM "Enable UPMEM PIM acceleration" OFF)
if (ENABLE_PIM)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(DPU REQUIRED dpu)

  target_sources(emvp_cc_core PRIVATE src/pim_accelerator.cpp)
  target_compile_definitions(emvp_cc_core PUBLIC ENABLE_PIM)
  target_include_directories(emvp_cc_core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/dpu
    ${DPU_INCLUDE_DIRS})
  target_link_libraries(emvp_cc_core PUBLIC ${DPU_LIBRARIES})
  target_link_directories(emvp_cc_core PUBLIC ${DPU_LIBRARY_DIRS})

  add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/dpu_gemv
    COMMAND dpu-upmem-dpurte-clang -O2 -DNR_TASKLETS=16 -DBL=10
            -I${CMAKE_CURRENT_SOURCE_DIR}/dpu
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv.c
            -o ${CMAKE_BINARY_DIR}/dpu_gemv
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/dpu/dpu_gemv.c
            ${CMAKE_CURRENT_SOURCE_DIR}/dpu/common.h
  )
  add_custom_target(dpu_binary ALL DEPENDS ${CMAKE_BINARY_DIR}/dpu_gemv)
else()
  target_sources(emvp_cc_core PRIVATE src/pim_accelerator.cpp)
  target_include_directories(emvp_cc_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/dpu)
endif()

add_executable(slsn_mvp_demo src/main.cpp)
target_link_libraries(slsn_mvp_demo PRIVATE emvp_cc_core)

add_executable(slsn_mvp_correctness src/correctness_test.cpp)
target_link_libraries(slsn_mvp_correctness PRIVATE emvp_cc_core)

if (ENABLE_PIM AND TARGET dpu_binary)
  add_dependencies(slsn_mvp_demo dpu_binary)
  add_dependencies(slsn_mvp_correctness dpu_binary)
endif()

enable_testing()
add_test(NAME slsn_mvp_correctness COMMAND slsn_mvp_correctness)
