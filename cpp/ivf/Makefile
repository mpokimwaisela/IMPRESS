CXX := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -fopenmp -march=native -ffast-math

TARGET := ivf_demo
SRCS := main.cpp \
	k_means.cpp \
	ivf_utils.cpp \
	ivf_index.cpp \
	../utils/bruteforce.cpp \
	../utils/metrics.cpp \
	../utils/io_utils.cpp \
	../utils/timing_utils.cpp

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) -o $@ $^

clean:
	rm -f $(TARGET)
