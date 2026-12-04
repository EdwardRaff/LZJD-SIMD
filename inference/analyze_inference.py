#!/usr/bin/env python3
"""Create paper-ready distribution and benchmark tables for LZJD inference."""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def distribution_rows(histogram_path: Path) -> list[dict[str, object]]:
    source = read_tsv(histogram_path)
    total = sum(int(row["pair_count"]) for row in source)
    cumulative = 0
    rows: list[dict[str, object]] = []
    for row in source:
        count = int(row["pair_count"])
        cumulative += count
        rows.append({
            "intersection": int(row["intersection"]),
            "jaccard_similarity": float(row["jaccard_similarity"]),
            "jaccard_distance": float(row["jaccard_distance"]),
            "pair_count": count,
            "probability": count / total,
            "cdf": cumulative / total,
            "survival_probability": (total - cumulative + count) / total,
            "selected_count": int(row["selected_count"]),
        })
    return rows


def distribution_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    total = sum(int(row["pair_count"]) for row in rows)
    quantiles = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    result: list[dict[str, object]] = []
    cumulative = 0
    position = 0
    for quantile in quantiles:
        target = quantile * total
        while position < len(rows):
            cumulative += int(rows[position]["pair_count"])
            if cumulative >= target:
                row = rows[position]
                result.append({
                    "statistic": f"p{round(quantile * 100):02d}",
                    "intersection": row["intersection"],
                    "jaccard_similarity": row["jaccard_similarity"],
                    "pair_count": total,
                })
                break
            position += 1
        # Do not add the current score twice for the next quantile.
        if position < len(rows):
            current_count = int(rows[position]["pair_count"])
            cumulative -= current_count
    mode = max(rows, key=lambda row: int(row["pair_count"]))
    result.append({
        "statistic": "mode",
        "intersection": mode["intersection"],
        "jaccard_similarity": mode["jaccard_similarity"],
        "pair_count": mode["pair_count"],
    })
    return result


def benchmark_rows(paths: list[Path]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, ...], list[float]] = defaultdict(list)
    pair_counts: dict[tuple[str, ...], int] = {}
    bounds: dict[tuple[str, ...], tuple[int, int]] = {}
    for path in paths:
        for row in read_tsv(path):
            key = (row["host"], row.get("sample_set", "legacy"), row["algorithm"],
                   row["backend"], row["stratum"])
            grouped[key].append(float(row["ns_per_pair"]))
            pair_counts[key] = int(row["pair_count"])
            bounds[key] = (int(row["intersection_min"]), int(row["intersection_max"]))

    rows: list[dict[str, object]] = []
    for key in sorted(grouped):
        host, sample_set, algorithm, backend, stratum = key
        values = grouped[key]
        minimum, maximum = bounds[key]
        midpoint = (minimum + maximum) / 2
        similarity: object = "" if stratum == "all" else midpoint / (2048 - midpoint)
        rows.append({
            "host": host,
            "sample_set": sample_set,
            "algorithm": algorithm,
            "backend": backend,
            "stratum": stratum,
            "intersection_min": minimum,
            "intersection_max": maximum,
            "jaccard_midpoint": similarity,
            "pair_count": pair_counts[key],
            "samples": len(values),
            "median_ns_per_pair": statistics.median(values),
            "minimum_ns_per_pair": min(values),
            "maximum_ns_per_pair": max(values),
        })
    scalar: dict[tuple[object, object, object], float] = {}
    for baseline_name in ("M0_scalar_count", "scalar_merge"):
        for row in rows:
            if row["algorithm"] == baseline_name:
                scalar[(row["host"], row["sample_set"], row["stratum"])] = \
                    float(row["median_ns_per_pair"])
    for row in rows:
        baseline = scalar[(row["host"], row["sample_set"], row["stratum"])]
        row["speedup_vs_scalar"] = baseline / float(row["median_ns_per_pair"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--histogram", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    distribution = distribution_rows(args.histogram)
    write_tsv(
        args.output_dir / "intersection_distribution.tsv",
        ["intersection", "jaccard_similarity", "jaccard_distance", "pair_count",
         "probability", "cdf", "survival_probability", "selected_count"],
        distribution,
    )
    write_tsv(
        args.output_dir / "intersection_distribution_summary.tsv",
        ["statistic", "intersection", "jaccard_similarity", "pair_count"],
        distribution_summary(distribution),
    )
    if args.benchmark:
        benchmarks = benchmark_rows(args.benchmark)
        write_tsv(
            args.output_dir / "intersection_benchmark_summary.tsv",
            ["host", "sample_set", "algorithm", "backend", "stratum", "intersection_min",
             "intersection_max", "jaccard_midpoint", "pair_count", "samples",
             "median_ns_per_pair", "minimum_ns_per_pair", "maximum_ns_per_pair",
             "speedup_vs_scalar"],
            benchmarks,
        )


if __name__ == "__main__":
    main()
