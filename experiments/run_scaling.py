#!/usr/bin/env python3
"""Measure LZJD file-level scaling with a balanced, fine-grained workload.

The native programs sort files from largest to smallest and execute one-file
tasks in persistent C worker threads with work stealing.  The Java comparison
invokes the unmodified reference JAR at one worker on the same descending-size
file list.  No Java source is compiled by this harness.  The JAR is not run at
multiple workers because its released CLI produces nondeterministic digests
when files are hashed concurrently.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time


PROGRAMS = (
    "lzjd_set_scalar_sentinel",
    "lzjd_set_bucketed_quotient_avx2",
    "lzjd_set_bucketed_quotient_prefix_skip_avx2",
    "lzjd_set_bucketed_quotient_prefix_skip_speculative_scalar_pack_avx2",
    "lzjd_set_bucketed_quotient_prefix_skip_speculative_single_load_avx2",
)
STRATEGIES = ("java",) + PROGRAMS


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def integer_list(value: str) -> list[int]:
    result: list[int] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            first_text, last_text = item.split("-", 1)
            first, last = int(first_text), int(last_text)
            if first > last:
                raise argparse.ArgumentTypeError("invalid descending range")
            result.extend(range(first, last + 1))
        else:
            result.append(int(item))
    if not result or any(number < 0 for number in result):
        raise argparse.ArgumentTypeError("expected nonnegative integers")
    if len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("duplicate integer")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host-label", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--jar", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cpu-counts", type=integer_list, required=True)
    parser.add_argument("--repetitions", type=positive_int, default=3)
    parser.add_argument(
        "--affinity-cpus", type=integer_list,
        help="ordered Linux CPU IDs; the first p IDs constrain the process",
    )
    parser.add_argument("--rss-sample-ms", type=positive_int, default=20)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path, data_root: Path) -> list[Path]:
    root = data_root.resolve()
    entries = [Path(os.path.abspath(line.strip())) for line in path.read_text().splitlines()
               if line.strip()]
    if not entries:
        raise ValueError("manifest is empty")
    for entry in entries:
        if not entry.is_file():
            raise FileNotFoundError(entry)
        if root not in entry.parents:
            raise ValueError(f"manifest path is outside data root: {entry}")
        if len(entry.name) != 64 or any(
                character not in "0123456789abcdef" for character in entry.name):
            raise ValueError(f"manifest basename is not lowercase SHA-256: {entry}")
    return sorted(entries, key=lambda entry: (-entry.stat().st_size, str(entry)))


def rss_kib_linux(pid: int) -> int:
    try:
        with Path(f"/proc/{pid}/status").open() as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except FileNotFoundError:
        pass
    return 0


def rss_kib_ps(pid: int) -> int:
    completed = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(pid)], check=False,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return sum(int(line.strip()) for line in completed.stdout.splitlines()
               if line.strip())


def parse_digest_file(path: Path) -> tuple[str, dict[str, str]]:
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        if not line:
            continue
        if not line.startswith("lzjd:"):
            raise ValueError(f"invalid digest line in {path}")
        file_path, encoded = line[5:].rsplit(":", 1)
        key = Path(file_path).name
        if key in values:
            raise ValueError(f"duplicate digest for {key}")
        values[key] = encoded
    canonical = "".join(f"{key}\t{values[key]}\n" for key in sorted(values))
    return hashlib.sha256(canonical.encode()).hexdigest(), values


def parse_native_timings(
        path: Path) -> tuple[int, int, int, int, dict[str, int]]:
    worker_times: dict[int, int] = {}
    total_files = 0
    total_bytes = 0
    digest_counts: dict[str, int] = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            total_files += 1
            total_bytes += int(row["size_bytes"])
            digest_counts[Path(row["path"]).name] = int(row["digest_values"])
            duration = (int(row["read_wall_ns"]) + int(row["update_wall_ns"])
                        + int(row["finalize_wall_ns"]))
            worker = int(row["worker_id"])
            worker_times[worker] = worker_times.get(worker, 0) + duration
    if not worker_times:
        raise ValueError(f"no timing rows in {path}")
    return (max(worker_times.values()), sum(worker_times.values()),
            total_files, total_bytes, digest_counts)


def validate_java_prefixes(java_values: dict[str, str],
                           native_values: dict[str, str],
                           digest_counts: dict[str, int]) -> None:
    if set(java_values) != set(native_values) or set(native_values) != set(digest_counts):
        raise RuntimeError("Java/native file identities differ")
    stale_tails = 0
    for identity, count in digest_counts.items():
        java_digest = base64.b64decode(java_values[identity])
        native_digest = base64.b64decode(native_values[identity])
        meaningful = count * 4
        if java_digest[:meaningful] != native_digest[:meaningful]:
            raise RuntimeError(f"Java/native digest values differ: {identity}")
        if any(native_digest[meaningful:]):
            raise RuntimeError(f"native digest has nonzero padding: {identity}")
        if java_digest != native_digest:
            stale_tails += 1
    print(f"validated Java digest values; stale_serialization_tails={stale_tails}",
          flush=True)


def compile_programs(source_dir: Path) -> None:
    if not (source_dir / "CMakeLists.txt").is_file():
        raise FileNotFoundError(
            f"--source-dir must be the canonical inference directory: {source_dir}")
    subprocess.run(["make", "-C", str(source_dir), "variants"], check=True)


def write_java_argfile(path: Path, jar: Path, workers: int,
                       digest: Path, entries: list[Path]) -> None:
    # Benchmark paths contain no whitespace; rejecting it avoids silently
    # changing the reference JAR's positional file arguments.
    values = [f"-XX:ActiveProcessorCount={workers}", "-jar", str(jar),
              "-p", str(workers), "-o", str(digest),
              *(str(entry) for entry in entries)]
    if any(any(character.isspace() for character in value) for value in values):
        raise ValueError("Java argument-file paths must not contain whitespace")
    path.write_text("\n".join(values) + "\n")


def strategy_command(strategy: str, workers: int, sorted_manifest: Path,
                     digest: Path, timing: Path, java_args: Path,
                     args: argparse.Namespace, entries: list[Path]) -> list[str]:
    if strategy == "java":
        write_java_argfile(java_args, args.jar, workers, digest, entries)
        command = ["java", f"@{java_args}"]
    else:
        command = [str(args.source_dir / "build" / "bin" / strategy),
                   "--benchmark", str(workers), str(sorted_manifest),
                   str(digest), str(timing)]
    if args.affinity_cpus is not None:
        selected = ",".join(str(cpu) for cpu in args.affinity_cpus[:workers])
        command = ["taskset", "-c", selected, *command]
    return command


def run_one(strategy: str, workers: int, repetition: int,
            sorted_manifest: Path, args: argparse.Namespace,
            entries: list[Path]) -> dict[str, object]:
    run_dir = args.output_dir / f"rep{repetition:02d}" / strategy / f"p{workers:02d}"
    run_dir.mkdir(parents=True)
    digest = run_dir / "digests.txt"
    timing = run_dir / "timings.tsv"
    stderr = run_dir / "stderr.txt"
    java_args = run_dir / "java.args"
    command = strategy_command(
        strategy, workers, sorted_manifest, digest, timing, java_args, args, entries)

    start_ns = time.perf_counter_ns()
    with stderr.open("wb") as stream:
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=stream)
        peak_rss_kib = 0
        rss_reader = rss_kib_linux if sys.platform.startswith("linux") else rss_kib_ps
        while process.poll() is None:
            peak_rss_kib = max(peak_rss_kib, rss_reader(process.pid))
            time.sleep(args.rss_sample_ms / 1000.0)
    external_wall_ns = time.perf_counter_ns() - start_ns
    if process.returncode != 0:
        raise RuntimeError(f"{strategy} p={workers} failed: {process.returncode}")

    digest_sha256, digest_values = parse_digest_file(digest)
    if strategy == "java":
        makespan_ns = external_wall_ns
        work_ns: int | str = ""
        files = len(entries)
        bytes_processed = sum(entry.stat().st_size for entry in entries)
    else:
        (makespan_ns, work_ns, files, bytes_processed,
         digest_counts) = parse_native_timings(timing)
    return {
        "repetition": repetition,
        "strategy": strategy,
        "cpus": workers,
        "external_wall_ns": external_wall_ns,
        "comparable_makespan_ns": makespan_ns,
        "comparable_work_ns": work_ns,
        "peak_aggregate_rss_kib": peak_rss_kib,
        "files": files,
        "bytes": bytes_processed,
        "digest_sha256": digest_sha256,
        "digest_values": digest_values,
        "digest_counts": ({} if strategy == "java" else digest_counts),
    }


def write_metadata(args: argparse.Namespace, entries: list[Path],
                   sorted_manifest: Path) -> None:
    sizes = [entry.stat().st_size for entry in entries]
    with (args.output_dir / "host_metadata.tsv").open("w", newline="") as destination:
        writer = csv.writer(destination, delimiter="\t", lineterminator="\n")
        writer.writerow(("field", "value"))
        fields = {
            "host_label": args.host_label,
            "hostname": platform.node(),
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "input_manifest_sha256": sha256_file(args.manifest),
            "sorted_manifest_sha256": sha256_file(sorted_manifest),
            "jar_sha256": sha256_file(args.jar),
            "file_count": len(entries),
            "total_bytes": sum(sizes),
            "maximum_file_bytes": max(sizes),
            "maximum_file_share": max(sizes) / sum(sizes),
            "cpu_counts": ",".join(str(value) for value in args.cpu_counts),
            "repetitions": args.repetitions,
            "rss_sample_ms": args.rss_sample_ms,
            "affinity_cpus": ("none" if args.affinity_cpus is None else
                              ",".join(str(value) for value in args.affinity_cpus)),
            "native_scheduler": "descending-size one-file tasks with work stealing",
            "java_implementation": "unmodified reference JAR CLI, one worker",
            "java_parallel_exclusion": (
                "released CLI changes some digests when hashing files concurrently"
            ),
            "java_serialization_validation": (
                "meaningful sorted values match C; stale JAR buffer tails are ignored"
            ),
            "rss_definition": "sampled resident set of one threaded process",
            "primary_timing_definition": "end-to-end process wall time",
        }
        for key, value in fields.items():
            writer.writerow((key, value))


def main() -> int:
    args = parse_args()
    args.manifest = args.manifest.resolve()
    args.data_root = args.data_root.resolve()
    args.jar = args.jar.resolve()
    args.source_dir = args.source_dir.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.exists():
        raise FileExistsError(f"output directory already exists: {args.output_dir}")
    if args.affinity_cpus is not None:
        if not sys.platform.startswith("linux"):
            raise ValueError("--affinity-cpus is supported only on Linux")
        if len(args.affinity_cpus) < max(args.cpu_counts):
            raise ValueError("not enough affinity CPU IDs")
        if shutil.which("taskset") is None:
            raise FileNotFoundError("taskset")

    entries = read_manifest(args.manifest, args.data_root)
    if max(args.cpu_counts) > len(entries):
        raise ValueError("CPU count exceeds file count")
    args.output_dir.mkdir(parents=True)
    sorted_manifest = args.output_dir / "manifest_descending_size.txt"
    sorted_manifest.write_text("".join(f"{entry}\n" for entry in entries))
    compile_programs(args.source_dir)
    write_metadata(args, entries, sorted_manifest)

    result_path = args.output_dir / "measurements.tsv"
    fields = ["repetition", "strategy", "cpus", "external_wall_ns",
              "comparable_makespan_ns", "comparable_work_ns",
              "peak_aggregate_rss_kib", "files", "bytes", "digest_sha256"]
    canonical_native_digests: dict[str, str] | None = None
    canonical_digest_counts: dict[str, int] | None = None
    java_digests: dict[str, str] | None = None
    java_needs_validation = False
    with result_path.open("w", newline="") as destination:
        writer = csv.DictWriter(destination, delimiter="\t", fieldnames=fields,
                                lineterminator="\n")
        writer.writeheader()
        for repetition in range(1, args.repetitions + 1):
            strategies = list(STRATEGIES)
            counts = list(args.cpu_counts)
            if repetition % 2 == 0:
                strategies.reverse()
                counts.reverse()
            for strategy in strategies:
                strategy_counts = [1] if strategy == "java" else counts
                for workers in strategy_counts:
                    print(f"start rep={repetition} strategy={strategy} cpus={workers}",
                          flush=True)
                    result = run_one(
                        strategy, workers, repetition, sorted_manifest, args, entries)
                    digest_values = result.pop("digest_values")
                    digest_counts = result.pop("digest_counts")
                    if strategy == "java":
                        java_digests = digest_values  # type: ignore[assignment]
                        java_needs_validation = True
                    elif canonical_native_digests is None:
                        canonical_native_digests = digest_values  # type: ignore[assignment]
                        canonical_digest_counts = digest_counts  # type: ignore[assignment]
                    elif digest_values != canonical_native_digests:
                        raise RuntimeError(
                            f"native digest mismatch: rep={repetition} "
                            f"strategy={strategy} cpus={workers}")
                    if (java_needs_validation and java_digests is not None
                            and canonical_native_digests is not None
                            and canonical_digest_counts is not None):
                        validate_java_prefixes(
                            java_digests, canonical_native_digests,
                            canonical_digest_counts)
                        java_needs_validation = False
                    writer.writerow(result)
                    destination.flush()
                    print(
                        f"done rep={repetition} strategy={strategy} cpus={workers} "
                        f"wall={int(result['external_wall_ns']) / 1e9:.6f}s "
                        f"rss={int(result['peak_aggregate_rss_kib']) / 1048576:.3f}GiB",
                        flush=True)
    print(f"completed host={args.host_label} output={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
