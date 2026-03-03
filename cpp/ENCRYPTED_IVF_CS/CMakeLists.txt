cmake_minimum_required(VERSION 3.16)
project(ENCRYPTED_IVF_CS LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- EMVP-CC library (provides emvp_cc_core target) ----
add_subdirectory(
  ${CMAKE_CURRENT_SOURCE_DIR}/../EMVP-CC
  ${CMAKE_BINARY_DIR}/EMVP-CC-build
)

# ---- Shared sources used by client and verify ----
set(COMMON_SRCS
  quantize.cpp
  matrix_builder.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../ivf/k_means.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../ivf/ivf_utils.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../utils/io_utils.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../utils/metrics.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../utils/bruteforce.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/../utils/timing_utils.cpp
)

set(COMMON_INCLUDES
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../IVF_CLIENT_SERVER
  ${CMAKE_CURRENT_SOURCE_DIR}/../ivf
  ${CMAKE_CURRENT_SOURCE_DIR}/../utils
)

# ---- Client ----
add_executable(enc_ivf_client client.cpp ${COMMON_SRCS})
target_include_directories(enc_ivf_client PRIVATE ${COMMON_INCLUDES})
target_link_libraries(enc_ivf_client PRIVATE emvp_cc_core)

# ---- Server ----
add_executable(enc_ivf_server server.cpp)
target_include_directories(enc_ivf_server PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../IVF_CLIENT_SERVER
)
target_link_libraries(enc_ivf_server PRIVATE emvp_cc_core)

# ---- Verify (standalone, no networking) ----
add_executable(enc_ivf_verify verify.cpp ${COMMON_SRCS})
target_include_directories(enc_ivf_verify PRIVATE ${COMMON_INCLUDES})
target_link_libraries(enc_ivf_verify PRIVATE emvp_cc_core)

# ---- Compiler flags ----
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(enc_ivf_client PRIVATE -O2 -march=native)
  target_compile_options(enc_ivf_server PRIVATE -O2 -march=native)
  target_compile_options(enc_ivf_verify PRIVATE -O2 -march=native)
endif()

find_package(OpenMP)
if (OpenMP_CXX_FOUND)
  target_link_libraries(enc_ivf_client PRIVATE OpenMP::OpenMP_CXX)
  target_link_libraries(enc_ivf_server PRIVATE OpenMP::OpenMP_CXX)
  target_link_libraries(enc_ivf_verify PRIVATE OpenMP::OpenMP_CXX)
endif()
