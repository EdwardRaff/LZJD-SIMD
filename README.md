# LZJD-SIMD

Portable C implementations of LZJD digest construction and digest
comparison, with the recorded measurements and scripts used in the paper.
SIMDe 0.8.2 and the comparison-control dependencies are included with their
license notices.

## Build and reproduce the paper results

Install a C compiler, Make, CMake 3.20 or newer, and uv with Python 3.11 or
newer available locally. A C++20 compiler is needed for the additional
comparison controls.

~~~sh
git clone https://github.com/EdwardRaff/LZJD-SIMD.git
cd LZJD-SIMD
make reproduce
~~~

This command regenerates the paper's numerical results from the saved
measurements, checks them against the published table and plot inputs,
builds the current C code, runs the correctness tests, and benchmarks the
4,096 saved natural-overlap digest pairs on your machine. The default
workflow runs offline after the prerequisites are installed.

Other entry points are available.

| Command | Output |
|---|---|
| `make` | C CLI at `build/bin/lzjd` |
| `make check` | Signed-order kernel and known-answer digest tests |
| `make replay` | Regenerated and verified paper data in `review-output/tables/` |
| `make benchmark` | Tests and fresh timings in `review-output/local-pair-timings.tsv` |
| `make controls` | Three runs of the comparison controls in `control-output/` |
| `make manifest CORPUS_ROOT=/your/local/EMBER2024` | Verified manifest for the original 1,200-file workload |
| `make scaling CORPUS_ROOT=/your/local/EMBER2024 JLZJD_JAR=/your/local/jlzjd.jar` | Fresh C and Java file-level experiments |

## Obtain the original EMBER2024 binaries

The full file-level experiments read the actual bytes of 1,200 files,
totaling 6,661,948,050 bytes. Downloading the public EMBER2024 features and
metadata alone does not provide those bytes.

**Downloading the original binaries from VirusTotal requires a VirusTotal
license/account with premium file-download privileges. A free API key does
not grant file-download access.** Use your licensed VirusTotal access and
the SHA-256 values in `data/ember2024_cohort.tsv` to obtain this exact
cohort. The EMBER2024 project provides download tooling. Follow its
instructions and your organization's sample-handling practices.

Store the binaries on your own local drive. Point `CORPUS_ROOT` at the
directory containing `train/`. The expected layout is

~~~text
/your/local/EMBER2024/
  train/
    benign/
      APK/<sha256>
      Dot/<sha256>
      ELF/<sha256>
      PDF/<sha256>
      Win32/<sha256>
      Win64/<sha256>
    malicious/
      APK/<sha256>
      Dot/<sha256>
      ELF/<sha256>
      PDF/<sha256>
      Win32/<sha256>
      Win64/<sha256>
~~~

Each row in `data/ember2024_cohort.tsv` gives the precise relative path,
SHA-256, and size for one input. `make manifest` verifies all three before
the file-level experiments run. If you already have these files on a local
drive, point the command at that existing collection.

The current C CLI treats input files as byte streams. Run the experimental
commands in this README to hash and compare the files.

- [EMBER2024 source and download instructions](https://github.com/FutureComputing4AI/EMBER2024)
- [EMBER2024 dataset paper, Section 3](https://arxiv.org/html/2506.05074v1#S3)
- [VirusTotal file-download privilege requirements](https://docs.virustotal.com/reference/files-download)

## Run the same file-level experiments on your machine

Use the unmodified jLZJD reference JAR built from revision
`b9c7ba482b742e11e71323d39e795a64c3c37c47`. Java is required to run it.
Choose local corpus, JAR, and output paths without whitespace because the
reference benchmark uses Java argument files.

~~~sh
make scaling \
  CORPUS_ROOT=/your/local/EMBER2024 \
  JLZJD_JAR=/your/local/jlzjd.jar \
  CPUS=1,2,4,8 \
  REPETITIONS=3 \
  RUN_DIR=local-run
~~~

The target validates the exact 1,200-file cohort, builds all five C
configurations with optimization, runs the C ablation and scaling
measurements, runs the original Java CLI at the same worker counts, and
regenerates runtime, self-speedup, memory, size-bin, and entropy results.
Use a new `RUN_DIR` for each experiment. Results appear below that
directory, with summaries in `RUN_DIR/summary/`.

The Intel paper experiment used `CPUS=1,2,4,8,12,16,20` with the CPU order
`AFFINITY=0-19`. The Apple experiment used `CPUS=1,2,4,8,12` and the OS
scheduler. Choose CPU counts supported by your machine. Allow several
GiB of memory and tens of minutes for a complete run.

Runtime figures will vary with hardware, compiler, OS, and cache state.
The archived measurements describe the measured revisions. The current
source uses successful-insertion counters for completed short lengths.
Fresh runs measure this source revision.

[jLZJD reference source](https://github.com/EdwardRaff/jLZJD/tree/b9c7ba482b742e11e71323d39e795a64c3c37c47)

## Paper outputs and comparison experiments

See [the experiment guide](EXPERIMENTS.md) for the table/figure mapping and
commands for the native comparison controls, overlap bands, and AVX-512
pair subset. The source tree contains the portable C implementation in
`inference/src/` and the analysis and measurement scripts in `experiments/`.
Saved pair inputs contain digests and exact intersection labels.
