#!/usr/bin/env python3
"""Aggregate inference benchmarks into LaTeX tables and PGFPlots data."""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


METHODS = [
    ("Scalar merge (count only)", "Prior", "M0_scalar_count", "M0_scalar_count", "scalar_merge"),
    ("Scalar merge (materialized)", "Prior", None, "M0_scalar_materialize", None),
    (r"Inoue blocked $3\!\times\!3$", "Prior", None, "M1_inoue_scalar_3x3", None),
    (r"Inoue hierarchical $4\!\times\!4$", "Prior", "M2_inoue_hierarchical_simde128", "M2_inoue_hierarchical_4x4", None),
    (r"Inoue low-16 filter $8\!\times\!8$", "Modified", "M3_low16_filter_simde128", "M3_inoue_sttni_8x8", None),
    (r"Saturating-rebase filter $8\!\times\!8$", "Modified", "M4_rebased_sat16_simde", "M4_rebased_sat16_8x8", None),
    (r"Exact equality $2\!\times\!2$/128", "This work", "M5a_exact_simde128_2x2", "M5a_exact_sse_2x2", None),
    (r"Exact equality $4\!\times\!4$/128", "This work", "M5b_exact_simde128_4x4", "M5b_exact_sse_4x4", "simde128_exact4"),
    (r"Exact equality $4\!\times\!4$/256", "This work", "M6a_exact_simde256_4x4", "M6a_exact_avx2_4x4", None),
    (r"Exact equality $8\!\times\!8$/256", "This work", "M6b_exact_simde256_8x8", "M6b_exact_avx2_8x8", "simde256_exact8"),
    (r"Exact equality $8\!\times\!8$/256, two-step", "This work", None, "M11a_exact_avx2_8x8_u2", None),
    (r"Exact equality $8\!\times\!8$/512 (portable)", "This work", "M7_exact_simde512_8x8", None, "simde512_exact8"),
    (r"Exact equality $8\!\times\!8$/512 (native permute)", "This work", None, None, "M7_exact_avx512_8x8"),
    (r"Exact equality $8\!\times\!8$/512, two-step", "This work", None, None, "M11b_exact_avx512_8x8_u2"),
    (r"Exact equality $16\!\times\!16$/512", "This work", None, None, "M7b_exact_avx512_16x16"),
    (r"Batcher odd--even merge $8\!\times\!8$", "Prior", "M9_odd_even_network_simde512", "M9_odd_even_network_avx2_split_8x8", "M9_odd_even_network_avx512_8x8"),
    (r"Batcher odd--even merge $16\!\times\!16$", "Prior", None, None, "M9b_odd_even_network_avx512_16x16"),
    (r"Conflict-detection control $8\!\times\!8$", "Modified", "M8_conflict_simde512", None, "M8_conflict_avx512_8x8"),
    ("FastPFor scalar", "Prior", "M10_fastpack_scalar", "M10_fastpack_scalar", None),
    ("FastPFor V1/128", "Prior", "M10_fastpack_neon", "M10_fastpack_sse", None),
    ("FastPFor V1/256", "Prior", None, "M10_fastpack_avx2", None),
    ("Official jLZJD Java similarity", "Prior", None, "jlzjd_similarity", "jlzjd_similarity"),
]


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def natural_means(paths: list[Path]) -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    for path in paths:
        for row in read_tsv(path):
            if row["stratum"] == "all":
                values[row["algorithm"]].append(float(row["ns_per_pair"]))
    return {method: statistics.fmean(samples) for method, samples in values.items()}


def fmt(value: float | None, best: bool = False) -> str:
    if value is None:
        return "--"
    rendered = f"{value:,.1f}"
    return rf"\textbf{{{rendered}}}" if best else rendered


def write_main_table(output_path: Path) -> None:
    apple = natural_means(sorted((ROOT / "inference/results/apple_large_comparisons").glob("portable_natural_rep*.tsv")))

    nasdev_paths = sorted((ROOT / "inference/results/nasdev_comparisons").glob("*natural_rep*.tsv"))
    nasdev_paths.append(ROOT / "inference/results/nasdev/benchmark_java_natural_raw.tsv")
    nasdev = natural_means(nasdev_paths)

    colab_dir = ROOT / "inference/results/colab_avx512/full_complete/results"
    colab_paths = sorted(colab_dir.glob("10pct_handoff_natural_*.tsv"))
    colab_paths.extend([colab_dir / "10pct_portable_c_natural.tsv", colab_dir / "10pct_official_java_natural.tsv"])
    colab = natural_means(colab_paths)

    apple_best = min(apple.values())
    nasdev_best = min(nasdev.values())
    colab_best = min(colab.values())
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Hardware and mean time per comparison for natural LZJD digest pairs. A dash denotes a method that was not measured or not applicable on that host.}",
        r"\label{tab:intersection-methods}",
        r"\begin{tabular}{@{}p{0.13\textwidth}p{0.25\textwidth}p{0.25\textwidth}p{0.27\textwidth}@{}}",
        r"\toprule",
        r" & M2 Max & nasdev & Google Colab \\",
        r"\midrule",
        r"CPU & Apple M2 Max & Intel Core Ultra 7 265K & Intel Xeon family 6, model 85 at 2.00 GHz (KVM guest) \\",
        r"CPU topology & 12 cores (8 performance, 4 efficiency) & 20 cores (8 performance, 12 efficiency) & 2 vCPUs (1 core, 2 SMT threads) \\",
        r"Vector ISA & Arm NEON; wider SIMDe vectors split or emulated & SSE4.2 and AVX2 & AVX2 and AVX-512F/CD/BW/DQ/VL \\",
        r"Toolchain & LLVM Clang 21.0.0; OpenJDK 25.0.1 & GCC 14.2.0; OpenJDK 21.0.9 & GCC 11.4.0; OpenJDK 21.0.11 \\",
        r"Benchmark execution & single-threaded; no affinity & single-threaded; pinned to one performance core & single-threaded in the 2-vCPU guest \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\medskip",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}llrrr@{}}",
        r"\toprule",
        r"Method & Class & M2 Max (ns) & nasdev (ns) & Colab (ns) \\",
        r"\midrule",
    ]
    for label, category, apple_id, nasdev_id, colab_id in METHODS:
        apple_value = apple.get(apple_id) if apple_id else None
        nasdev_value = nasdev.get(nasdev_id) if nasdev_id else None
        colab_value = colab.get(colab_id) if colab_id else None
        lines.append(
            f"{label} & {category} & {fmt(apple_value, apple_value == apple_best)} & "
            f"{fmt(nasdev_value, nasdev_value == nasdev_best)} & "
            f"{fmt(colab_value, colab_value == colab_best)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    output_path.write_text("\n".join(lines))


def write_synthetic_means() -> None:
    rows = read_tsv(ROOT / "paper_data/inference_large/synthetic_overlap_m2_raw.tsv")
    grouped: dict[tuple[int, str], list[float]] = defaultdict(list)
    algorithms: set[str] = set()
    for row in rows:
        if row["stratum"] == "all":
            continue
        overlap = int(row["intersection_min"])
        algorithm = row["algorithm"]
        algorithms.add(algorithm)
        grouped[(overlap, algorithm)].append(float(row["ns_per_pair"]))
    ordered_algorithms = [method_id for _, _, method_id, _, _ in METHODS if method_id in algorithms]
    output_path = ROOT / "paper_data/inference_large/synthetic_overlap_m2_mean.tsv"
    with output_path.open("w", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(["overlap_percent", *ordered_algorithms])
        for overlap in sorted({key[0] for key in grouped}):
            writer.writerow([
                100.0 * overlap / 1024.0,
                *(statistics.fmean(grouped[(overlap, algorithm)]) for algorithm in ordered_algorithms),
            ])


def write_real_overlap_means(output_path: Path) -> None:
    result_dir = ROOT / "inference/results/nasdev_fine_overlap_v2"
    method_files = [
        ("M0_scalar_count", result_dir / "M0_scalar_count.tsv"),
        ("M3_inoue_sttni_8x8", result_dir / "M3_inoue_sttni_8x8.tsv"),
        ("M6b_exact_avx2_8x8", result_dir / "M6b_exact_avx2_8x8.tsv"),
        (
            "M9_odd_even_network_avx2_split_8x8",
            result_dir / "M9_odd_even_network_avx2_split_8x8.tsv",
        ),
        ("M10_fastpack_avx2", result_dir / "M10_fastpack_avx2.tsv"),
    ]
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    bounds: dict[str, tuple[int, int]] = {}
    pair_counts: dict[str, int] = {}
    for method, path in method_files:
        for row in read_tsv(path):
            stratum = row["stratum"]
            if stratum == "all":
                continue
            values[(stratum, method)].append(float(row["ns_per_pair"]))
            current_bounds = (
                int(row["intersection_min"]),
                int(row["intersection_max"]),
            )
            current_count = int(row["pair_count"])
            if stratum in bounds and bounds[stratum] != current_bounds:
                raise ValueError(f"inconsistent bounds for {stratum}")
            if stratum in pair_counts and pair_counts[stratum] != current_count:
                raise ValueError(f"inconsistent pair count for {stratum}")
            bounds[stratum] = current_bounds
            pair_counts[stratum] = current_count

    ordered_methods = [method for method, _ in method_files]
    ordered_strata = sorted(
        bounds, key=lambda stratum: (bounds[stratum][0], bounds[stratum][1])
    )
    with output_path.open("w", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(["intersection_percent", "pair_count", *ordered_methods])
        for stratum in ordered_strata:
            minimum, maximum = bounds[stratum]
            midpoint_percent = 100.0 * (minimum + maximum) / (2.0 * 1024.0)
            writer.writerow([
                midpoint_percent,
                pair_counts[stratum],
                *(statistics.fmean(values[(stratum, method)]) for method in ordered_methods),
            ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "paper_data")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.output_dir == ROOT / "paper_data":
        overlap_dir = args.output_dir / "inference_large"
        overlap_dir.mkdir(exist_ok=True)
    else:
        overlap_dir = args.output_dir
    write_main_table(args.output_dir / "inference_comparison_table.tex")
    write_real_overlap_means(overlap_dir / "real_overlap_nasdev_mean.tsv")


if __name__ == "__main__":
    main()
