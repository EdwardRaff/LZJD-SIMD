#!/bin/sh
set -eu

cd "$(dirname "$0")"
root=$PWD
mode=${1:-all}
output=${2:-review-output}
case "$output" in /*) ;; *) output="$root/$output" ;; esac
case "$mode" in
    all|replay|benchmark) ;;
    *) echo "Usage: sh reproduce.sh [all|replay|benchmark] [OUTPUT_DIRECTORY]" >&2
       exit 2 ;;
esac
mkdir -p "$output"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${TMPDIR:-/tmp}/lzjd-uv-cache}"

if [ "$mode" != benchmark ]; then
    replay="$output/tables"
    uv run --no-project --offline python experiments/analyze_single_worker.py \
        --host nasdev=data/nasdev --host apple_m2max=data/apple_m2max \
        --entropy data/entropy.tsv --output-dir "$replay"
    uv run --no-project --offline python experiments/analyze_scaling.py \
        --host nasdev=data/nasdev --host apple_m2max=data/apple_m2max \
        --java-reference nasdev=data/nasdev/java_reference.tsv \
        --java-reference apple_m2max=data/apple_m2max/java_reference.tsv \
        --output-dir "$replay"
    uv run --no-project --offline python inference/build_comparison_paper_assets.py \
        --output-dir "$replay"
    uv run --no-project --offline python inference/analyze_inference.py \
        --histogram inference/results/nasdev_large/lzjd_pairs_natural_full.histogram.tsv \
        --output-dir "$replay"
    uv run --no-project --offline python replay.py verify "$replay"
fi

if [ "$mode" != replay ]; then
    build="$output/build"
    cmake -S inference -B "$build" -DCMAKE_BUILD_TYPE=Release \
        -DLZJD_FETCH_SIMDE=OFF -DSIMDE_INCLUDE_DIR="$root/vendor/simde/include"
    cmake --build "$build" --config Release --parallel --target \
        lzjd lzjd_intersection_test lzjd_known_answer_test lzjd_intersection_bench
    ctest --test-dir "$build" -C Release --output-on-failure
    "$build/bin/lzjd" --show-config
    "$build/bin/lzjd_intersection_bench" \
        inference/results/nasdev_large/lzjd_pairs_natural_full.pairs.bin \
        "$(uname -m)" natural "$output/local-pair-timings.tsv"
fi
echo "Results: $output"
