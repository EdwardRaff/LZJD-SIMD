CMAKE ?= cmake
UV ?= uv
BUILD_DIR ?= build
OUTPUT_DIR ?= review-output
RUN_DIR ?= local-run
CPUS ?= 1,2,4,8
REPETITIONS ?= 3
CORPUS_ROOT ?=
JLZJD_JAR ?=
AFFINITY ?=

SIMDE_ROOT := $(CURDIR)/vendor/simde
export SIMDE_ROOT
UV_CACHE_DIR ?= /tmp/lzjd-uv-cache
export UV_CACHE_DIR
export PATH := $(HOME)/.local/bin:$(PATH)

.PHONY: all configure check reproduce replay benchmark controls manifest scaling

all: configure
	$(CMAKE) --build "$(BUILD_DIR)" --parallel --target lzjd

configure:
	$(CMAKE) -S inference -B "$(BUILD_DIR)" -DCMAKE_BUILD_TYPE=Release \
		-DLZJD_FETCH_SIMDE=OFF -DSIMDE_INCLUDE_DIR="$(SIMDE_ROOT)/include"

check: configure
	$(CMAKE) --build "$(BUILD_DIR)" --parallel --target \
		lzjd lzjd_intersection_test lzjd_known_answer_test
	ctest --test-dir "$(BUILD_DIR)" --output-on-failure

reproduce:
	sh reproduce.sh all "$(OUTPUT_DIR)"

replay:
	sh reproduce.sh replay "$(OUTPUT_DIR)"

benchmark:
	sh reproduce.sh benchmark "$(OUTPUT_DIR)"

controls:
	sh controls.sh

manifest:
	@test -n "$(CORPUS_ROOT)" || { echo "Set CORPUS_ROOT to your local EMBER2024 directory."; exit 2; }
	@mkdir -p "$(RUN_DIR)"
	$(UV) run --no-project --offline python replay.py manifest \
		"$(CORPUS_ROOT)" "$(RUN_DIR)/workload.txt"

scaling: manifest
	@test -f "$(JLZJD_JAR)" || { echo "Set JLZJD_JAR to the unmodified reference JAR."; exit 2; }
	$(UV) run --no-project --offline python experiments/run_scaling.py \
		--host-label local --manifest "$(RUN_DIR)/workload.txt" \
		--data-root "$(CORPUS_ROOT)" --jar "$(JLZJD_JAR)" \
		--source-dir inference --output-dir "$(RUN_DIR)/native" \
		--cpu-counts "$(CPUS)" --repetitions "$(REPETITIONS)" \
		$(if $(AFFINITY),--affinity-cpus "$(AFFINITY)")
	$(UV) run --no-project --offline python experiments/run_java_reference_scaling.py \
		--host-label local --manifest "$(RUN_DIR)/workload.txt" \
		--digest-counts "$(RUN_DIR)/native/rep01/lzjd_set_scalar_sentinel/p01/timings.tsv" \
		--jar "$(JLZJD_JAR)" --output-dir "$(RUN_DIR)/java" \
		--worker-counts "$(CPUS)" --repetitions "$(REPETITIONS)" \
		$(if $(AFFINITY),--affinity-cpus "$(AFFINITY)")
	$(UV) run --no-project --offline python experiments/analyze_scaling.py \
		--host "local=$(RUN_DIR)/native" \
		--java-reference "local=$(RUN_DIR)/java/measurements.tsv" \
		--output-dir "$(RUN_DIR)/summary"
	$(UV) run --no-project --offline python experiments/analyze_single_worker.py \
		--host "local=$(RUN_DIR)/native" --entropy data/entropy.tsv \
		--output-dir "$(RUN_DIR)/summary"
