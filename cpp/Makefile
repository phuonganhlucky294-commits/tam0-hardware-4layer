CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -march=native -Wall -Wextra
TARGET    = tam0_layer12_bench
SRC       = bench_main.cpp tam0_layer12.cpp
HDR       = tam0_layer12.hpp

all: $(TARGET)

$(TARGET): $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) -o $@ $(SRC)

clean:
	rm -f $(TARGET) *.o

.PHONY: all clean
