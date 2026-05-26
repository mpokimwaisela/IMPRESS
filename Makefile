SRC_DIR ?= src
BUILD_DIR ?= build
CMAKE ?= cmake

# Forward ENABLE_PIM to CMake only if the user explicitly sets it
# (via env or `make ENABLE_PIM=...`). Otherwise CMake auto-detects the
# UPMEM DPU SDK via pkg-config.
CMAKE_ARGS :=
ifdef ENABLE_PIM
  CMAKE_ARGS += -DENABLE_PIM=$(ENABLE_PIM)
endif

.PHONY: all configure clean

all: configure
	$(CMAKE) --build $(BUILD_DIR)

configure:
	$(CMAKE) -S $(SRC_DIR) -B $(BUILD_DIR) $(CMAKE_ARGS)

clean:
	rm -rf $(BUILD_DIR)
