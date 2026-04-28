set(SEARCH_CORE_SRCS
  core/assignment.cpp
  core/balanced_kmeans.cpp
  core/centroid_index.cpp
  core/graph_partitioner.cpp
  core/hnsw_router.cpp
  core/inverted_list_builder.cpp
  core/ivf_index.cpp
)

set(SEARCH_UTILS_SRCS
  utils/bruteforce.cpp
  utils/io_utils.cpp
  utils/metrics.cpp
  utils/timing_utils.cpp
)

set(CS_ENCRYPTED_SUPPORT_SRCS
  cs_encrypted/matrix_builder.cpp
  cs_encrypted/quantize.cpp
)

add_library(search_utils STATIC ${SEARCH_UTILS_SRCS})
target_include_directories(search_utils PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/utils
)

add_library(search_core STATIC ${SEARCH_CORE_SRCS})
target_include_directories(search_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core
  ${CMAKE_CURRENT_SOURCE_DIR}/external
)

add_library(cs_encrypted_support STATIC ${CS_ENCRYPTED_SUPPORT_SRCS})
target_include_directories(cs_encrypted_support PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/cs_encrypted
)
target_link_libraries(cs_encrypted_support PUBLIC search_core search_utils)

add_executable(local_search local/main.cpp)
target_link_libraries(local_search PRIVATE search_core search_utils)

add_executable(cs_plain_client cs_plain/client.cpp)
target_link_libraries(cs_plain_client PRIVATE search_core search_utils)

add_executable(cs_plain_server cs_plain/server.cpp)
target_link_libraries(cs_plain_server PRIVATE search_core search_utils)

add_executable(cs_encrypted_client cs_encrypted/client.cpp)
target_link_libraries(cs_encrypted_client PRIVATE
  cs_encrypted_support
  search_core
  search_utils
  emvp_core
)

add_executable(cs_encrypted_server cs_encrypted/server.cpp)
target_link_libraries(cs_encrypted_server PRIVATE search_utils emvp_core)

add_executable(cs_encrypted_verify cs_encrypted/verify.cpp)
target_link_libraries(cs_encrypted_verify PRIVATE
  cs_encrypted_support
  search_core
  search_utils
  emvp_core
)

find_package(OpenMP)

function(configure_search_target target)
  target_compile_features(${target} PRIVATE cxx_std_17)
  if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -O2 -Wall -Wextra -march=native -ffast-math)
  endif()
  if (OpenMP_CXX_FOUND)
    target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
  endif()
endfunction()

foreach(target
    search_utils
    search_core
    cs_encrypted_support
    local_search
    cs_plain_client
    cs_plain_server
    cs_encrypted_client
    cs_encrypted_server
    cs_encrypted_verify)
  configure_search_target(${target})
endforeach()
