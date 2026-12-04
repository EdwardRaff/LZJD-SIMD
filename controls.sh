#!/bin/sh
set -eu
cd "$(dirname "$0")"
root=$PWD
output=${1:-control-output}
case "$output" in /*) ;; *) output="$root/$output" ;; esac
pairs=${2:-inference/results/nasdev_large/lzjd_pairs_natural_full.pairs.bin}
sample=${3:-natural}
build="$output/build"
machine=$(uname -m)
case "$machine" in
    arm64|aarch64) native=-mcpu=native ;;
    x86_64|amd64) native=-march=native ;;
    *) echo "The original comparison controls require Arm64 or x86-64." >&2; exit 2 ;;
esac

cmake -S inference -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DLZJD_FETCH_SIMDE=OFF -DSIMDE_INCLUDE_DIR="$root/vendor/simde/include"
cmake --build "$build" --parallel --target lzjd_intersections
fastpack="$root/handoff/third_party/fastpack"
case "$machine" in
    arm64|aarch64)
        "${CXX:-c++}" -O3 -DNDEBUG -std=c++20 "$native" \
            -I "$fastpack/include" -I inference \
            inference/lzjd_portable_comparison_bench.cpp "$fastpack/src/intersection.cpp" \
            "$build/liblzjd_intersections.a" -o "$output/controls"
        ;;
    *)
        "${CXX:-c++}" -O3 -DNDEBUG -std=c++20 "$native" \
            -I handoff/src -I "$fastpack/include" \
            inference/lzjd_handoff_bench.cpp "$fastpack/src/intersection.cpp" \
            -o "$output/controls"
        ;;
esac

VERIFY_ONLY=1 "$output/controls" "$pairs" "$machine" "$sample" "$output/unused.tsv"
if [ -z "${VERIFY_ONLY:-}" ]; then
    "$output/controls" "$pairs" "$machine" "$sample" "$output/rep1.tsv"
    REVERSE_ALGORITHMS=1 "$output/controls" "$pairs" "$machine" "$sample" "$output/rep2.tsv"
    "$output/controls" "$pairs" "$machine" "$sample" "$output/rep3.tsv"
fi
