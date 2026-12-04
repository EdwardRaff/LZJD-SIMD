#!/usr/bin/env python3
"""Summarize threaded CPU scaling, native work inflation, and process RSS."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
import statistics


DISPLAY = {
    "java": "Java",
    "lzjd_set_scalar_sentinel": "native scalar",
    "lzjd_set_bucketed_quotient_avx2": "quotient",
    "lzjd_set_bucketed_quotient_prefix_skip_avx2": "+ completed-$k$",
    "lzjd_set_bucketed_quotient_prefix_skip_speculative_scalar_pack_avx2":
        "+ speculation",
    "lzjd_set_bucketed_quotient_prefix_skip_speculative_single_load_avx2":
        "all optimizations",
}
HOST_DISPLAY = {"nasdev": "Intel", "apple_m2max": "Apple"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--host", action="append", required=True, metavar="LABEL=DIR",
        help="completed scaling result directory",
    )
    parser.add_argument(
        "--java-reference", action="append", default=[],
        metavar="LABEL=MEASUREMENTS.tsv",
        help="unmodified Java CLI scaling measurements for one host",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def parse_hosts(values: list[str]) -> dict[str, Path]:
    hosts: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"invalid host specification: {value}")
        label, path_text = value.split("=", 1)
        if not label or label in hosts:
            raise ValueError(f"invalid or duplicate host label: {label}")
        path = Path(path_text)
        if not (path / "measurements.tsv").is_file():
            raise FileNotFoundError(path / "measurements.tsv")
        hosts[label] = path
    return hosts


def parse_java_references(values: list[str]) -> dict[str, Path]:
    references: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"invalid Java reference specification: {value}")
        label, path_text = value.split("=", 1)
        path = Path(path_text)
        if not label or label in references or not path.is_file():
            raise ValueError(f"invalid Java reference specification: {value}")
        references[label] = path
    return references


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def native_worker_balance(path: Path) -> tuple[float, int, int]:
    work: dict[int, int] = defaultdict(int)
    files: dict[int, int] = defaultdict(int)
    for row in read_rows(path):
        worker = int(row["worker_id"])
        work[worker] += (int(row["read_wall_ns"]) + int(row["update_wall_ns"])
                         + int(row["finalize_wall_ns"]))
        files[worker] += 1
    balance = sum(work.values()) / (len(work) * max(work.values()))
    return balance, min(files.values()), max(files.values())


def java_scaling_rows(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for source in read_rows(path):
        rows.append({
            "repetition": source["repetition"],
            "strategy": "java",
            "cpus": source["workers"],
            "external_wall_ns": source["external_wall_ns"],
            "comparable_makespan_ns": source["external_wall_ns"],
            "comparable_work_ns": "",
            "peak_aggregate_rss_kib": source["peak_rss_kib"],
            "files": source["files"],
            "bytes": source["bytes"],
            "digest_sha256": source["digest_file_sha256"],
        })
    return rows


def summarize_host(label: str, base: Path, java_reference: Path | None = None
                   ) -> list[dict[str, float | int | str]]:
    rows = read_rows(base / "measurements.tsv")
    if java_reference is not None:
        rows = [row for row in rows if row["strategy"] != "java"]
        rows.extend(java_scaling_rows(java_reference))
    native_digests = {
        row["digest_sha256"] for row in rows if row["strategy"] != "java"
    }
    if len(native_digests) != 1:
        raise ValueError(f"{label}: native digest checksums differ")
    identities = {(int(row["files"]), int(row["bytes"])) for row in rows}
    if len(identities) != 1:
        raise ValueError(f"{label}: workload identities differ")

    grouped: dict[tuple[str, int], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["strategy"], int(row["cpus"]))].append(row)
    by_rep = {(row["strategy"], int(row["cpus"]), int(row["repetition"])): row
              for row in rows}
    java_by_rep = {
        int(row["repetition"]): row
        for row in rows
        if row["strategy"] == "java" and int(row["cpus"]) == 1
    }
    summaries: list[dict[str, float | int | str]] = []
    for (strategy, cpus), group in sorted(grouped.items()):
        times = [int(row["external_wall_ns"]) / 1e9 for row in group]
        rss = [int(row["peak_aggregate_rss_kib"]) / 1048576 for row in group]
        speedups: list[float] = []
        speedups_vs_java: list[float] = []
        rss_multipliers: list[float] = []
        work_inflations: list[float] = []
        balance_efficiencies: list[float] = []
        minimum_worker_files: list[float] = []
        maximum_worker_files: list[float] = []
        for row in group:
            repetition = int(row["repetition"])
            baseline = by_rep[(strategy, 1, repetition)]
            speedups.append(int(baseline["external_wall_ns"])
                            / int(row["external_wall_ns"]))
            speedups_vs_java.append(
                int(java_by_rep[repetition]["external_wall_ns"])
                / int(row["external_wall_ns"])
            )
            rss_multipliers.append(int(row["peak_aggregate_rss_kib"])
                                   / int(baseline["peak_aggregate_rss_kib"]))
            if row["comparable_work_ns"] and baseline["comparable_work_ns"]:
                work_inflations.append(int(row["comparable_work_ns"])
                                       / int(baseline["comparable_work_ns"]))
            if strategy != "java":
                balance, minimum_files, maximum_files = native_worker_balance(
                    base / f"rep{repetition:02d}" / strategy
                    / f"p{cpus:02d}" / "timings.tsv")
                balance_efficiencies.append(balance)
                minimum_worker_files.append(float(minimum_files))
                maximum_worker_files.append(float(maximum_files))
        summaries.append({
            "host": label,
            "strategy": strategy,
            "display": DISPLAY[strategy],
            "cpus": cpus,
            "min_time_s": min(times),
            "median_time_s": median(times),
            "max_time_s": max(times),
            "median_speedup": median(speedups),
            "median_speedup_vs_java": median(speedups_vs_java),
            "median_efficiency": median(speedups) / cpus,
            "median_peak_rss_gib": median(rss),
            "median_rss_multiplier": median(rss_multipliers),
            "median_work_inflation": (median(work_inflations)
                                      if work_inflations else math.nan),
            "median_balance_efficiency": (
                median(balance_efficiencies)
                if balance_efficiencies else math.nan
            ),
            "median_min_worker_files": (
                median(minimum_worker_files)
                if minimum_worker_files else math.nan
            ),
            "median_max_worker_files": (
                median(maximum_worker_files)
                if maximum_worker_files else math.nan
            ),
        })
    return summaries


def write_tsv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", newline="") as destination:
        writer = csv.DictWriter(destination, delimiter="\t", fieldnames=fields,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


def fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def lookup(rows: list[dict[str, float | int | str]], host: str, strategy: str,
           cpus: int) -> dict[str, float | int | str]:
    return next(row for row in rows if row["host"] == host
                and row["strategy"] == strategy and row["cpus"] == cpus)


def write_scaling_table(path: Path, rows: list[dict[str, float | int | str]],
                        hosts: list[str]) -> None:
    final_c = "lzjd_set_bucketed_quotient_prefix_skip_speculative_single_load_avx2"
    worker_columns = sorted({int(row["cpus"]) for row in rows})
    lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{ll" + "r" * len(worker_columns) + "}",
        "\\toprule",
        "host & implementation & "
        + " & ".join(f"$T_{{{workers}}}$" for workers in worker_columns)
        + " \\\\",
        "\\midrule",
    ]
    for host_index, host in enumerate(hosts):
        host_name = HOST_DISPLAY.get(host, host.replace("_", r"\_"))
        for strategy, implementation in (("java", "Java jLZJD"),
                                         (final_c, "final C")):
            available = {
                int(row["cpus"]): row for row in rows
                if row["host"] == host and row["strategy"] == strategy
            }
            times = [
                (fmt(float(available[workers]["median_time_s"]), 3)
                 if workers in available else "--")
                for workers in worker_columns
            ]
            lines.append(
                f"{host_name} & {implementation} & "
                + " & ".join(times) + " \\\\"
            )
        if host_index + 1 < len(hosts):
            lines.append("\\midrule")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Median end-to-end runtime $T_p$ in seconds over three "
        "repetitions for the 1,200-file workload.  Java uses the unmodified "
        "jLZJD work-stealing implementation.  Final C contains all "
        "optimizations.}",
        "\\label{tab:scaling}",
        "\\end{table}",
    ])
    path.write_text("\n".join(lines) + "\n")


def write_memory_table(path: Path, rows: list[dict[str, float | int | str]],
                       hosts: list[str]) -> None:
    lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "host & implementation & RSS$_1$ (GiB) & RSS$_8$ (GiB) & "
        "RSS$_{p_{max}}$ (GiB) & RSS ratio \\\\",
        "\\midrule",
    ]
    for host_index, host in enumerate(hosts):
        maximum = max(int(row["cpus"]) for row in rows if row["host"] == host)
        for strategy in DISPLAY:
            one = lookup(rows, host, strategy, 1)
            eight = lookup(rows, host, strategy, 8)
            high = lookup(rows, host, strategy, maximum)
            lines.append(
                f"{HOST_DISPLAY.get(host, host.replace('_', r'\_'))} & "
                f"{DISPLAY[strategy]} & "
                f"{fmt(float(one['median_peak_rss_gib']), 3)} & "
                f"{fmt(float(eight['median_peak_rss_gib']), 3)} & "
                f"{fmt(float(high['median_peak_rss_gib']), 3)} & "
                f"{fmt(float(high['median_rss_multiplier']), 2)} \\\\"
            )
        if host_index + 1 < len(hosts):
            lines.append("\\midrule")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Median peak sampled resident memory for one threaded process. "
        "Here $p_{max}=20$ on nasdev and 12 on Apple.  RSS counts shared pages "
        "once and excludes the operating-system file cache.}",
        "\\label{tab:scaling-memory}",
        "\\end{table}",
    ])
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    args = parse_args()
    hosts = parse_hosts(args.host)
    java_references = parse_java_references(args.java_reference)
    if set(java_references) - set(hosts):
        raise ValueError("Java reference label has no matching host")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, float | int | str]] = []
    for label, path in hosts.items():
        summaries.extend(summarize_host(label, path,
                                        java_references.get(label)))
    fields = [
        "host", "strategy", "display", "cpus", "min_time_s", "median_time_s",
        "max_time_s", "median_speedup", "median_speedup_vs_java",
        "median_efficiency",
        "median_peak_rss_gib", "median_rss_multiplier", "median_work_inflation",
        "median_balance_efficiency", "median_min_worker_files",
        "median_max_worker_files",
    ]
    write_tsv(args.output_dir / "scaling_summary.tsv", summaries, fields)
    plot_dir = args.output_dir / "scaling_plots"
    plot_dir.mkdir(exist_ok=True)
    for host in hosts:
        for strategy in DISPLAY:
            selected = [row for row in summaries if row["host"] == host
                        and row["strategy"] == strategy]
            write_tsv(plot_dir / f"{host}_{strategy}.tsv", selected,
                      ["cpus", "median_speedup", "median_speedup_vs_java",
                       "median_efficiency",
                       "median_peak_rss_gib", "median_work_inflation"])
    write_scaling_table(args.output_dir / "scaling_table.tex", summaries,
                        list(hosts))
    write_memory_table(args.output_dir / "memory_table.tex", summaries,
                       list(hosts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
