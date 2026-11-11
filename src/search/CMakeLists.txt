set(SEARCH_CORE_SRCS
  core/graph_partitioner.cpp
  core/hnsw_router.cpp
)

set(SEARCH_UTILS_SRCS
  utils/io_utils.cpp
  utils/search_utils.cpp
  utils/timing_utils.cpp
  utils/wire_codec.cpp
)

set(SEARCH_SUPPORT_SRCS
  artifacts.cpp
  emvp_adapter.cpp
  matrix_builder.cpp
  protocol.cpp
  quantize.cpp
)

add_library(search_utils STATIC ${SEARCH_UTILS_SRCS})
target_include_directories(search_utils PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/utils
)

add_library(search_core STATIC ${SEARCH_CORE_SRCS})
target_include_directories(search_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/core
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/utils
)

add_library(search_support STATIC ${SEARCH_SUPPORT_SRCS})
target_include_directories(search_support PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(search_support PUBLIC
  search_core
  search_utils
  emvp_core
)

add_executable(client client.cpp)
target_link_libraries(client PRIVATE search_support)

add_executable(server server.cpp)
target_link_libraries(server PRIVATE search_utils emvp_core)

add_executable(verify verify.cpp)
target_link_libraries(verify PRIVATE search_support)

add_executable(eval_ogp eval_ogp.cpp)
target_link_libraries(eval_ogp PRIVATE search_support)

add_executable(eval_approximations eval_approximations.cpp)
target_link_libraries(eval_approximations PRIVATE search_support)

add_executable(wire_codec_test wire_codec_test.cpp)
target_link_libraries(wire_codec_test PRIVATE search_support)

add_executable(chunked_correctness_test chunked_correctness_test.cpp)
target_link_libraries(chunked_correctness_test PRIVATE search_support)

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
    search_support
    client
    server
    verify
    eval_ogp
    eval_approximations
    wire_codec_test
    chunked_correctness_test)
  configure_search_target(${target})
endforeach()
