CXX := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -fopenmp -march=native -ffast-math

SERVER_TARGET := ivf_cs_server
CLIENT_TARGET := ivf_cs_client

SERVER_SRCS := server.cpp
CLIENT_SRCS := client.cpp \
	../ivf/k_means.cpp \
	../ivf/ivf_utils.cpp \
	../utils/bruteforce.cpp \
	../utils/io_utils.cpp \
	../utils/metrics.cpp

.PHONY: all clean

all: $(SERVER_TARGET) $(CLIENT_TARGET)

$(SERVER_TARGET): $(SERVER_SRCS)
	$(CXX) $(CXXFLAGS) -o $@ $^

$(CLIENT_TARGET): $(CLIENT_SRCS)
	$(CXX) $(CXXFLAGS) -o $@ $^

clean:
	rm -f $(SERVER_TARGET) $(CLIENT_TARGET)
