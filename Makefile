# armlfm3.cpp - Makefile
# Builds: armlfm-convert, armlfm-cli, armlfm-server, plus tests and benchmarks.
#
# Targets:
#   make native            build for the host (x86_64 dev / scalar kernels)
#   make aarch64           static AArch64 build (RK3399: -march=armv8-a, NEON on)
#   make tests             build unit tests (host)
#   make test              run host unit tests
#   make test-qemu         run aarch64 tests under qemu-aarch64-static
#   make clean

CXX ?= g++
CC  ?= gcc

BUILD_DIR ?= build

# ---- common flags ----
CXXFLAGS_COMMON := -std=c++17 -fno-exceptions -fno-rtti -Wall -Wextra -Wno-unused-parameter \
                   -Wno-missing-field-initializers -O3 -fno-math-errno -fno-trapping-math
LDFLAGS_COMMON  := -lm -lpthread

# exceptions are used for error handling in the loader/tokenizer; keep them on
CXXFLAGS_COMMON := $(filter-out -fno-exceptions -fno-rtti,$(CXXFLAGS_COMMON))

NATIVE_DIR := $(BUILD_DIR)/native
ARM_DIR    := $(BUILD_DIR)/aarch64

SRC_LIB := src/common.cpp src/json.cpp src/gguf.cpp src/quant.cpp src/format.cpp src/tokenizer.cpp \
           src/kernels_scalar.cpp src/kernels.cpp src/threadpool.cpp src/model.cpp \
           src/sampler.cpp

# NEON kernels are compiled only on aarch64
SRC_LIB_ARM := src/kernels_neon.cpp
SRC_LIB_NATIVE :=

INC := -Isrc

# ---- native build ----
NATIVE_CXXFLAGS := $(CXXFLAGS_COMMON) -march=native -DAF3_NATIVE
NATIVE_LDFLAGS  := $(LDFLAGS_COMMON)

# ---- aarch64 static build ----
CROSS_PREFIX ?= aarch64-linux-gnu-
ARM_CXX ?= $(CROSS_PREFIX)g++
ARM_CC  ?= $(CROSS_PREFIX)gcc
# RK3399 = Cortex-A72/A53, ARMv8.0-A: NEON (ASIMD) but no dotprod, no fp16 arithmetic
ARM_CXXFLAGS := $(CXXFLAGS_COMMON) -march=armv8-a+simd -mtune=cortex-a72 -DAF3_AARCH64 \
                -fno-asynchronous-unwind-tables -fno-unwind-tables
ARM_LDFLAGS  := -static -lm -lpthread

# ---- object rules ----
define build_lib
$(1)/%.o: %.cpp
	@mkdir -p $$(dir $$@)
	$$(CXX_CMD) $$(CXX_FLAGS) -c $$< -o $$@
endef

# native objects
$(NATIVE_DIR)/src/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(NATIVE_CXXFLAGS) $(INC) -c $< -o $@
$(NATIVE_DIR)/tools/%.o: tools/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(NATIVE_CXXFLAGS) $(INC) -c $< -o $@
$(NATIVE_DIR)/tests/%.o: tests/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(NATIVE_CXXFLAGS) $(INC) -c $< -o $@

# aarch64 objects
$(ARM_DIR)/src/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(ARM_CXX) $(ARM_CXXFLAGS) $(INC) -c $< -o $@
$(ARM_DIR)/tools/%.o: tools/%.cpp
	@mkdir -p $(dir $@)
	$(ARM_CXX) $(ARM_CXXFLAGS) $(INC) -c $< -o $@
$(ARM_DIR)/tests/%.o: tests/%.cpp
	@mkdir -p $(dir $@)
	$(ARM_CXX) $(ARM_CXXFLAGS) $(INC) -c $< -o $@

COMMON_HDRS := $(wildcard src/*.h)

NATIVE_LIB_OBJS := $(patsubst %.cpp,$(NATIVE_DIR)/%.o,$(SRC_LIB) $(SRC_LIB_NATIVE))
ARM_LIB_OBJS    := $(patsubst %.cpp,$(ARM_DIR)/%.o,$(SRC_LIB) $(SRC_LIB_ARM))

.PHONY: all native aarch64 tests test test-qemu clean

all: native

native: $(NATIVE_DIR)/bin/armlfm-convert $(NATIVE_DIR)/bin/armlfm-cli $(NATIVE_DIR)/bin/armlfm-server \
        $(NATIVE_DIR)/bin/armlfm-test

$(NATIVE_DIR)/bin/armlfm-convert: $(NATIVE_LIB_OBJS) $(NATIVE_DIR)/tools/armlfm-convert.o
	@mkdir -p $(dir $@)
	$(CXX) $^ -o $@ $(NATIVE_LDFLAGS)

$(NATIVE_DIR)/bin/armlfm-cli: $(NATIVE_LIB_OBJS) $(NATIVE_DIR)/tools/armlfm-cli.o
	@mkdir -p $(dir $@)
	$(CXX) $^ -o $@ $(NATIVE_LDFLAGS)

$(NATIVE_DIR)/bin/armlfm-server: $(NATIVE_LIB_OBJS) $(NATIVE_DIR)/tools/armlfm-server.o $(NATIVE_DIR)/tools/http.o
	@mkdir -p $(dir $@)
	$(CXX) $^ -o $@ $(NATIVE_LDFLAGS)

$(NATIVE_DIR)/bin/armlfm-test: $(NATIVE_LIB_OBJS) $(NATIVE_DIR)/tests/test_main.o
	@mkdir -p $(dir $@)
	$(CXX) $^ -o $@ $(NATIVE_LDFLAGS)

aarch64: $(ARM_DIR)/bin/armlfm-convert $(ARM_DIR)/bin/armlfm-cli $(ARM_DIR)/bin/armlfm-server \
         $(ARM_DIR)/bin/armlfm-test

$(ARM_DIR)/bin/armlfm-convert: $(ARM_LIB_OBJS) $(ARM_DIR)/tools/armlfm-convert.o
	@mkdir -p $(dir $@)
	$(ARM_CXX) $^ -o $@ $(ARM_LDFLAGS)
	$(CROSS_PREFIX)strip $@ || true

$(ARM_DIR)/bin/armlfm-cli: $(ARM_LIB_OBJS) $(ARM_DIR)/tools/armlfm-cli.o
	@mkdir -p $(dir $@)
	$(ARM_CXX) $^ -o $@ $(ARM_LDFLAGS)
	$(CROSS_PREFIX)strip $@ || true

$(ARM_DIR)/bin/armlfm-server: $(ARM_LIB_OBJS) $(ARM_DIR)/tools/armlfm-server.o $(ARM_DIR)/tools/http.o
	@mkdir -p $(dir $@)
	$(ARM_CXX) $^ -o $@ $(ARM_LDFLAGS)
	$(CROSS_PREFIX)strip $@ || true

$(ARM_DIR)/bin/armlfm-test: $(ARM_LIB_OBJS) $(ARM_DIR)/tests/test_main.o
	@mkdir -p $(dir $@)
	$(ARM_CXX) $^ -o $@ $(ARM_LDFLAGS)
	$(CROSS_PREFIX)strip $@ || true

tests: $(NATIVE_DIR)/bin/armlfm-test

test: $(NATIVE_DIR)/bin/armlfm-test
	$(NATIVE_DIR)/bin/armlfm-test

test-qemu: $(ARM_DIR)/bin/armlfm-test
	qemu-aarch64-static $(ARM_DIR)/bin/armlfm-test

clean:
	rm -rf $(BUILD_DIR)
