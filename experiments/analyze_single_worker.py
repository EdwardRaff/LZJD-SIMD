#!/usr/bin/env python3
"""Create C ablation, size, and entropy results from scaling measurements."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
import statistics


PROGRAMS = (
    "lzjd_set_scalar_sentinel",
    "lzjd_set_bucketed_quotient_avx2",
    "lzjd_set_bucketed_quotient_prefix_skip_avx2",
    "lzjd_set_bucketed_quotient_prefix_skip_speculative_scalar_pack_avx2",
    "lzjd_set_bucketed_quotient_prefix_skip_speculative_single_load_avx2",
)
LABELS = {
    "java": "Java jLZJD",
    "lzjd_set_scalar_sentinel": "Native scalar",
    "lzjd_set_bucketed_quotient_avx2": "Quotient set",
    "lzjd_set_bucketed_quotient_prefix_skip_avx2":
        "Quotient + completed-$k$",
    "lzjd_set_bucketed_quotient_prefix_skip_speculative_scalar_pack_avx2":
        "Quotient + completed-$k$ + speculation",
    "lzjd_set_bucketed_quotient_prefix_skip_speculative_single_load_avx2":
        "All optimizations",
}
FEATURES = {
    "java": (False, False, False, False),
    "lzjd_set_scalar_sentinel": (False, False, False, False),
    "lzjd_set_bucketed_quotient_avx2": (True, False, False, False),
    "lzjd_set_bucketed_quotient_prefix_skip_avx2": (True, True, False, False),
    "lzjd_set_bucketed_quotient_prefix_skip_speculative_scalar_pack_avx2":
        (True, True, True, False),
    "lzjd_set_bucketed_quotient_prefix_skip_speculative_single_load_avx2":
        (True, True, True, True),
}
HOSTS = {"nasdev": "Intel", "apple_m2max": "Apple"}


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def parse_hosts(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        label, separator, directory = value.partition("=")
        if not separator or not label or label in result:
            raise ValueError(f"invalid host: {value}")
        result[label] = Path(directory)
    return result


def read_entropy(path: Path) -> dict[str, tuple[int, float]]:
    result: dict[str, tuple[int, float]] = {}
    for row in read_tsv(path):
        identity = Path(row["path"]).name
        value = (int(row["size_bytes"]), float(row["entropy_bits_per_byte"]))
        if identity in result and result[identity] != value:
            raise ValueError(f"duplicate entropy identity: {identity}")
        result[identity] = value
    return result


def invert(matrix: list[list[float]]) -> list[list[float]]:
    size = len(matrix)
    augmented = [row[:] + [float(i == j) for j in range(size)]
                 for i, row in enumerate(matrix)]
    for column in range(size):
        pivot = max(range(column, size),
                    key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-14:
            raise ValueError("singular regression matrix")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        scale = augmented[column][column]
        augmented[column] = [value / scale for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            scale = augmented[row][column]
            augmented[row] = [
                left - scale * right
                for left, right in zip(augmented[row], augmented[column])
            ]
    return [row[size:] for row in augmented]


def ols_hc3(rows: list[tuple[int, float, float]]) -> dict[str, float]:
    x = [[1.0, math.log(size), entropy] for size, entropy, _ in rows]
    y = [math.log(runtime) for _, _, runtime in rows]
    columns = len(x[0])
    xtx = [[sum(row[i] * row[j] for row in x) for j in range(columns)]
           for i in range(columns)]
    inverse = invert(xtx)
    xty = [sum(row[i] * value for row, value in zip(x, y))
           for i in range(columns)]
    beta = [sum(left * right for left, right in zip(row, xty))
            for row in inverse]
    residuals = [
        observed - sum(value * coefficient for value, coefficient in zip(row, beta))
        for row, observed in zip(x, y)
    ]
    meat = [[0.0] * columns for _ in range(columns)]
    for row, residual in zip(x, residuals):
        leverage = sum(row[i] * inverse[i][j] * row[j]
                       for i in range(columns) for j in range(columns))
        adjusted = residual / max(1e-12, 1.0 - leverage)
        for i in range(columns):
            for j in range(columns):
                meat[i][j] += adjusted * adjusted * row[i] * row[j]
    left = [[sum(inverse[i][k] * meat[k][j] for k in range(columns))
             for j in range(columns)] for i in range(columns)]
    covariance = [[sum(left[i][k] * inverse[k][j] for k in range(columns))
                   for j in range(columns)] for i in range(columns)]
    standard_error = math.sqrt(max(0.0, covariance[2][2]))
    coefficient = beta[2]
    z_value = coefficient / standard_error if standard_error else math.inf
    p_value = math.erfc(abs(z_value) / math.sqrt(2.0))
    mean_y = sum(y) / len(y)
    total = sum((value - mean_y) ** 2 for value in y)
    residual = sum(value * value for value in residuals)
    return {
        "percent_per_bit": 100.0 * math.expm1(coefficient),
        "percent_low": 100.0 * math.expm1(coefficient - 1.96 * standard_error),
        "percent_high": 100.0 * math.expm1(coefficient + 1.96 * standard_error),
        "p_value": p_value,
        "r_squared": 1.0 - residual / total if total else 0.0,
    }


def load_native_file_times(root: Path, strategy: str) -> dict[str, tuple[int, float]]:
    values: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for repetition in sorted(root.glob("rep*")):
        timing = repetition / strategy / "p01" / "timings.tsv"
        if not timing.is_file():
            continue
        for row in read_tsv(timing):
            identity = Path(row["path"]).name
            elapsed = (int(row["read_wall_ns"]) + int(row["update_wall_ns"])
                       + int(row["finalize_wall_ns"]))
            values[identity].append((int(row["size_bytes"]), elapsed))
    result: dict[str, tuple[int, float]] = {}
    for identity, observations in values.items():
        sizes = {size for size, _ in observations}
        if len(sizes) != 1:
            raise ValueError(f"size changed: {identity}")
        result[identity] = (
            sizes.pop(), median([float(elapsed) for _, elapsed in observations]))
    return result


def write_tsv(path: Path, fields: list[str],
              rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as destination:
        writer = csv.DictWriter(
            destination, delimiter="\t", fieldnames=fields, lineterminator="\n",
            extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_ablation(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "\\begin{table}[H]", "\\centering", "\\small",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{llcccccc}", "\\toprule",
        "host & implementation & quotient & completed-$k$ & speculation & "
        "bulk load & minimum (s) & median (s) \\\\", "\\midrule",
    ]
    previous = None
    for row in rows:
        host = str(row["host"])
        if previous is not None and host != previous:
            lines.append("\\midrule")
        previous = host
        flags = ["yes" if enabled else "--"
                 for enabled in FEATURES[str(row["strategy"])]]
        lines.append(
            f"{HOSTS.get(host, host)} & {row['label']} & "
            + " & ".join(flags)
            + f" & {float(row['min_seconds']):.2f} "
            + f"& {float(row['median_seconds']):.2f} \\\\"
        )
    lines.extend([
        "\\bottomrule", "\\end{tabular}%", "}",
        "\\caption{Single-worker end-to-end runtime over three repetitions.  "
        "Java is the unmodified reference JAR.}",
        "\\label{tab:ablation}", "\\end{table}",
    ])
    path.write_text("\n".join(lines) + "\n")


def write_entropy(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "\\begin{table}[H]", "\\centering", "\\small",
        "\\resizebox{\\linewidth}{!}{%",
        "\\begin{tabular}{llrrr}", "\\toprule",
        "host & implementation & runtime change per bit (\\%) & $p$ & $R^2$ \\\\",
        "\\midrule",
    ]
    previous = None
    for row in rows:
        host = str(row["host"])
        if previous is not None and host != previous:
            lines.append("\\midrule")
        previous = host
        lines.append(
            f"{HOSTS.get(host, host)} & {row['label']} & "
            f"{float(row['percent_per_bit']):.2f} "
            f"[{float(row['percent_low']):.2f}, "
            f"{float(row['percent_high']):.2f}] & "
            f"{float(row['p_value']):.3g} & "
            f"{float(row['r_squared']):.3f} \\\\"
        )
    lines.extend([
        "\\bottomrule", "\\end{tabular}%", "}",
        "\\caption{Association between byte entropy and native C runtime after "
        "adjustment for file size.  Intervals are 95\\% HC3 intervals.}",
        "\\label{tab:entropy}", "\\end{table}",
    ])
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", action="append", required=True)
    parser.add_argument("--entropy", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    hosts = parse_hosts(args.host)
    entropy = read_entropy(args.entropy)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ablation_rows: list[dict[str, object]] = []
    size_rows: list[dict[str, object]] = []
    entropy_rows: list[dict[str, object]] = []
    for host, root in hosts.items():
        measurements = [
            row for row in read_tsv(root / "measurements.tsv")
            if int(row["cpus"]) == 1
        ]
        grouped: dict[str, list[float]] = defaultdict(list)
        for row in measurements:
            grouped[row["strategy"]].append(int(row["external_wall_ns"]) / 1e9)
        java_median = median(grouped["java"])
        for strategy in ("java", *PROGRAMS):
            observed = grouped[strategy]
            ablation_rows.append({
                "host": host, "strategy": strategy, "label": LABELS[strategy],
                "min_seconds": min(observed), "median_seconds": median(observed),
                "max_seconds": max(observed),
                "speedup_vs_java": java_median / median(observed),
            })
        for strategy in PROGRAMS:
            files = load_native_file_times(root, strategy)
            if set(files) != set(entropy):
                raise ValueError(f"{host} {strategy}: entropy/file identities differ")
            bins: dict[int, list[float]] = defaultdict(list)
            bin_sizes: dict[int, list[int]] = defaultdict(list)
            regression: list[tuple[int, float, float]] = []
            for identity, (size, elapsed) in files.items():
                metadata_size, value = entropy[identity]
                if metadata_size != size:
                    raise ValueError(f"entropy size mismatch: {identity}")
                exponent = int(math.floor(math.log2(max(1, size))))
                bins[exponent].append(elapsed / 1e6)
                bin_sizes[exponent].append(size)
                regression.append((size, value, elapsed))
            for exponent in sorted(bins):
                values = bins[exponent]
                sizes = bin_sizes[exponent]
                center = median(values)
                size_rows.append({
                    "host": host, "strategy": strategy,
                    "size_bin_geomean": math.exp(
                        sum(math.log(value) for value in sizes) / len(sizes)),
                    "file_count": len(values), "min_ms": min(values),
                    "median_ms": center, "max_ms": max(values),
                    "minus_ms": center - min(values),
                    "plus_ms": max(values) - center,
                })
            result = ols_hc3(regression)
            entropy_rows.append({
                "host": host, "strategy": strategy, "label": LABELS[strategy],
                **result,
            })

    write_tsv(args.output_dir / "ablation_summary.tsv",
              ["host", "strategy", "label", "min_seconds", "median_seconds",
               "max_seconds", "speedup_vs_java"], ablation_rows)
    write_tsv(args.output_dir / "runtime_by_size.tsv",
              ["host", "strategy", "size_bin_geomean", "file_count", "min_ms",
               "median_ms", "max_ms", "minus_ms", "plus_ms"], size_rows)
    write_tsv(args.output_dir / "entropy_regression.tsv",
              ["host", "strategy", "label", "percent_per_bit", "percent_low",
               "percent_high", "p_value", "r_squared"], entropy_rows)
    plot_dir = args.output_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    for host in hosts:
        for strategy in PROGRAMS:
            selected = [row for row in size_rows
                        if row["host"] == host and row["strategy"] == strategy]
            write_tsv(plot_dir / f"{host}_{strategy}.tsv",
                      ["size_bin_geomean", "file_count", "min_ms", "median_ms",
                       "max_ms", "minus_ms", "plus_ms"], selected)
    write_ablation(args.output_dir / "ablation_table.tex", ablation_rows)
    write_entropy(args.output_dir / "entropy_table.tex", entropy_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
