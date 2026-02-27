CXX := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -fopenmp -march=native -ffast-math

TARGET := hnsw_demo
SRCS := main.cpp hnsw_index.cpp ../utils/bruteforce.cpp ../utils/io_utils.cpp ../utils/metrics.cpp ../utils/timing_utils.cpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) -o $@ $^

clean:
	rm -f $(TARGET)
