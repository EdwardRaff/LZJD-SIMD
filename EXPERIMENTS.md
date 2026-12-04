# LZJD SIMD reproducibility artifact

The artifact rebuilds the paper's numerical results from recorded
measurements. It also builds the C tool, checks digest and intersection
correctness, and times the saved natural-overlap digest pairs locally.

## Start here

Clone the source repository on Linux or macOS. Install CMake 3.20 or newer, a C compiler and
build tools, and uv with a local Python 3.11 or newer. The archive includes
SIMDe 0.8.2 and its license. The default run needs no network, Java, TeX,
or malware files once the prerequisites are installed.

~~~sh
cd LZJD-SIMD
shasum -a 256 -c SHA256SUMS
sh reproduce.sh
~~~

The script runs two C tests and writes `review-output/local-pair-timings.tsv`.
Each intersection kernel checks all 4,096 saved pair labels before
timing. Use `sh reproduce.sh replay` for the paper results or
`sh reproduce.sh benchmark` for the build, tests, and fresh pair timings.
Pass a second argument to pick another output directory.

## Map the outputs to the paper

| Paper result | Rebuilt output in `review-output/tables/` |
|---|---|
| Table 1, digest comparison | `inference_comparison_table.tex` |
| Figures 2 and 3, overlap sensitivity and distribution | `real_overlap_nasdev_mean.tsv`, `intersection_distribution.tsv` |
| Table 2 and Figure 4, digest construction | `ablation_summary.tsv`, `runtime_by_size.tsv`, `plots/` |
| Tables 3 and 4 and Figure 5, scaling and memory | `scaling_summary.tsv`, `scaling_plots/` |
| Appendix, size-adjusted entropy | `entropy_regression.tsv` |

Replay verifies Table 1 against the manuscript and the other numerical
results against the archived table and plot inputs. Comparisons involving
the original Intel, Apple, and Xeon VM environments use archived timings.
The current C source implements the counter-based completed-length filter.
New timings measure this source and depend on the hardware, compiler, and
cache state.

## Rerun the comparison controls

With a C++20 compiler, run `sh controls.sh`. It validates the available
controls against every natural pair, then performs three runs in
forward, reverse, and forward method order. Output goes to
`control-output/rep1.tsv` through `rep3.tsv`. Set `VERIFY_ONLY=1` for
just the label checks. The archive includes the pinned FastPFor source
and its Apache 2.0 license. Instruction-specific controls require the
corresponding hardware and compiler target.

To rerun the Figure 2 overlap bands on AVX2, use the equalized sample
and the original one-percentage-point grouping:

~~~sh
FINE_PERCENT_GROUPS=1 sh controls.sh overlap-output \
  inference/results/nasdev_large/lzjd_pairs_equalized_full.pairs.bin equalized
~~~

For the Xeon VM's natural-pair subset, pass
`inference/results/colab_input/lzjd_pairs_natural_10pct.pairs.bin` as
the second argument on an AVX-512 machine. The C++ entry point measures
native controls. The default C benchmark measures the portable kernels.

## Rerun file-level scaling

A fresh file-level run requires the 1,200 original EMBER2024 files (6.66
GB) on your local drive and an unmodified jLZJD JAR. Downloading the
binaries from VirusTotal requires a license with premium file-download
privileges. The manifest lists the SHA-256, size, and path
of each file below the corpus root (`train/CLASS/FORMAT/SHA256`).
The public EMBER2024 release provides metadata and features.
See the [dataset paper](https://doi.org/10.1145/3711896.3737431) and the
[jLZJD revision](https://github.com/EdwardRaff/jLZJD/tree/b9c7ba482b742e11e71323d39e795a64c3c37c47).

Run from the repository root. Use corpus, JAR, and output paths without
whitespace for the Java argument files. Choose worker counts for your
machine.

~~~sh
uv run --no-project --offline python replay.py manifest /path/to/EMBER2024 workload.txt
export SIMDE_ROOT="$PWD/vendor/simde"
uv run --no-project --offline python experiments/run_scaling.py \
  --host-label local --manifest workload.txt --data-root /path/to/EMBER2024 \
  --jar /path/to/jlzjd.jar --source-dir inference --output-dir local-scaling \
  --cpu-counts 1,2,4,8 --repetitions 3
uv run --no-project --offline python experiments/run_java_reference_scaling.py \
  --host-label local --manifest workload.txt \
  --digest-counts local-scaling/rep01/lzjd_set_scalar_sentinel/p01/timings.tsv \
  --jar /path/to/jlzjd.jar --output-dir local-java \
  --worker-counts 1,2,4,8 --repetitions 3
uv run --no-project --offline python experiments/analyze_scaling.py \
  --host local=local-scaling --java-reference local=local-java/measurements.tsv \
  --output-dir local-summary
~~~

The manifest step verifies every input by streaming its SHA-256. The
benchmark validates native digests and records elapsed time and peak RSS.
The separate Java harness measures the reference CLI at the same worker
counts. The original Intel runs also used 12, 16, and 20 workers and pinned
them in performance-core-first order. To reproduce that setup, pass the
ordered list using `--affinity-cpus` to both runners on Linux. The Apple
runs also used 12 workers and relied on the OS scheduler. Allow several
GiB of memory and tens of minutes for the full run.
