# Builds IMPRESS's offline GP/OGP index tool (BuildGPIndex) against the
# unmodified upstream gp-ann submodule in third_party/gp-ann.
#
#   cmake -S tools/gp_index -B build/gp-ann/mips -DCMAKE_BUILD_TYPE=Release -DMIPS_DISTANCE=ON
#   cmake --build build/gp-ann/mips --target BuildGPIndex
#
# Use MIPS_DISTANCE=ON for inner-product datasets (ms_marco, tripclick) and
# OFF (L2) for deep1b. Compile flags mirror gp-ann's own targets.
cmake_minimum_required(VERSION 3.16)
project(impress_gp_index CXX)

option(MIPS_DISTANCE "Use MIPS distance instead of L2" OFF)

set(GP_ANN_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/gp-ann)
if (NOT EXISTS ${GP_ANN_DIR}/CMakeLists.txt)
  message(FATAL_ERROR
    "gp-ann submodule missing; run: make submodules")
endif()

# Pulls in parlay, kaminpar_shm and hnswlib. EXCLUDE_FROM_ALL keeps gp-ann's
# own experiment binaries out of the default build.
add_subdirectory(${GP_ANN_DIR} gp-ann EXCLUDE_FROM_ALL)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wpedantic -Wunused")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -mtune=native -march=native -ffast-math")

add_executable(BuildGPIndex
  build_gp_index.cpp
  ${GP_ANN_DIR}/src/defs.cpp
  ${GP_ANN_DIR}/src/dist.cpp
  ${GP_ANN_DIR}/src/kmeans.cpp
  ${GP_ANN_DIR}/src/points_io.cpp
  ${GP_ANN_DIR}/src/metis_io.cpp
  ${GP_ANN_DIR}/src/partitioning.cpp
  ${GP_ANN_DIR}/src/overlapping_partitioning.cpp
  ${GP_ANN_DIR}/src/kmeans_tree_router.cpp
)
target_include_directories(BuildGPIndex PRIVATE ${GP_ANN_DIR}/src)
target_link_libraries(BuildGPIndex PRIVATE parlay kaminpar_shm -lm)
if (MIPS_DISTANCE)
  target_compile_definitions(BuildGPIndex PRIVATE MIPS_DISTANCE)
endif()
