SRC_DIR ?= src
BUILD_DIR ?= build
CMAKE ?= cmake
ENABLE_PIM ?= OFF

.PHONY: all configure clean

all: configure
	$(CMAKE) --build $(BUILD_DIR)

configure:
	$(CMAKE) -S $(SRC_DIR) -B $(BUILD_DIR) -DENABLE_PIM=$(ENABLE_PIM)

clean:
	rm -rf $(BUILD_DIR)
