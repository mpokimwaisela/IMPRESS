SRC_DIR ?= src
BUILD_DIR ?= build
CMAKE ?= cmake

.PHONY: all configure clean

all: configure
	$(CMAKE) --build $(BUILD_DIR)

configure:
	$(CMAKE) -S $(SRC_DIR) -B $(BUILD_DIR)

clean:
	rm -rf $(BUILD_DIR)
