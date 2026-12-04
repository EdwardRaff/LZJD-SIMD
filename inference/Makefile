CMAKE ?= cmake
BUILD_DIR ?= build
DIGEST_VARIANT ?= native
INTERSECTION_VARIANT ?= native
CMAKE_BUILD_TYPE ?= Release
SIMDE_INCLUDE ?=

CMAKE_OPTIONS = \
	-DCMAKE_BUILD_TYPE=$(CMAKE_BUILD_TYPE) \
	-DLZJD_DIGEST_VARIANT=$(DIGEST_VARIANT) \
	-DLZJD_INTERSECTION_VARIANT=$(INTERSECTION_VARIANT)
ifneq ($(strip $(SIMDE_INCLUDE)),)
CMAKE_OPTIONS += -DSIMDE_INCLUDE_DIR=$(SIMDE_INCLUDE)
endif

.PHONY: all native configure variants benchmarks tools test check clean

all: native

native: configure
	$(CMAKE) --build $(BUILD_DIR) --target lzjd --parallel

configure:
	$(CMAKE) -S . -B $(BUILD_DIR) $(CMAKE_OPTIONS)

variants: configure
	$(CMAKE) --build $(BUILD_DIR) --target digest_variants --parallel

benchmarks: configure
	$(CMAKE) --build $(BUILD_DIR) \
		--target lzjd_intersection_bench lzjd_corpus_pairs --parallel

tools:
	$(CMAKE) -S . -B $(BUILD_DIR) $(CMAKE_OPTIONS) -DLZJD_BUILD_TOOLS=ON
	$(CMAKE) --build $(BUILD_DIR) --target research_tools --parallel

test: configure
	$(CMAKE) --build $(BUILD_DIR) \
		--target lzjd lzjd_intersection_test lzjd_known_answer_test --parallel
	$(CMAKE) --build $(BUILD_DIR) --target test

check: test
	$(BUILD_DIR)/bin/lzjd --show-config

clean:
	$(CMAKE) -E remove_directory $(BUILD_DIR)
	$(CMAKE) -E remove_directory __pycache__
