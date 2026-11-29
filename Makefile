SRC_DIR ?= src
BUILD_DIR ?= build
CMAKE ?= cmake
JOBS ?= $(shell nproc)

CMAKE_ARGS :=
ifdef ENABLE_PIM
  CMAKE_ARGS += -DENABLE_PIM=$(ENABLE_PIM)
endif

COMPASS_DIR := third_party/compass
COMPASS_UPSTREAM := $(COMPASS_DIR)/upstream
COMPASS_TARGETS := compass_init test_compass_ring test_compass_accuracy kmeans_cluster test_cluster_search

.PHONY: all configure bench fflas compass submodules clean

all: configure
	$(CMAKE) --build $(BUILD_DIR) -j $(JOBS)

configure:
	$(CMAKE) -S $(SRC_DIR) -B $(BUILD_DIR) $(CMAKE_ARGS)

bench:
	$(CMAKE) -S $(SRC_DIR) -B $(BUILD_DIR)/bench $(CMAKE_ARGS) -DCMAKE_BUILD_TYPE=Release \
	  -DBUILD_BENCHMARKS=ON -DENABLE_FFLAS=ON
	$(CMAKE) --build $(BUILD_DIR)/bench -j $(JOBS)

fflas:
	$(CMAKE) -S $(SRC_DIR) -B $(BUILD_DIR)/fflas $(CMAKE_ARGS) -DENABLE_FFLAS=ON
	$(CMAKE) --build $(BUILD_DIR)/fflas -j $(JOBS)

submodules:
	git -c url."https://github.com/".insteadOf="git@github.com:" \
	  submodule update --init --recursive $(COMPASS_UPSTREAM)

compass: $(COMPASS_UPSTREAM)/CMakeLists.txt
	mkdir -p $(BUILD_DIR)/compass/src
	rsync -a --delete --exclude .git $(COMPASS_UPSTREAM)/ $(BUILD_DIR)/compass/src/
	patch -s -d $(BUILD_DIR)/compass/src -p1 < $(COMPASS_DIR)/patches/compass.patch
	patch -s -d $(BUILD_DIR)/compass/src -p1 < $(COMPASS_DIR)/patches/index-overflow.patch
	patch -s -d $(BUILD_DIR)/compass/src -p1 < $(COMPASS_DIR)/patches/tmp-mult.patch
	patch -s -d $(BUILD_DIR)/compass/src/third_party/faiss -p1 < $(COMPASS_DIR)/patches/faiss.patch
	$(CMAKE) -S $(BUILD_DIR)/compass/src -B $(BUILD_DIR)/compass/build -DCMAKE_BUILD_TYPE=Release
	$(CMAKE) --build $(BUILD_DIR)/compass/build --target $(COMPASS_TARGETS) -j $(JOBS)

$(COMPASS_UPSTREAM)/CMakeLists.txt:
	$(MAKE) submodules

clean:
	rm -rf $(BUILD_DIR)
