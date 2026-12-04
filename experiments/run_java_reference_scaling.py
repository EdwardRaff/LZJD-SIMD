#!/usr/bin/env python3
"""Benchmark the unmodified jLZJD CLI's own work-stealing thread pool."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def integer_list(value: str) -> list[int]:
    result: list[int] = []
    for item in value.split(","):
        if "-" in item:
            first, last = (int(part) for part in item.split("-", 1))
            result.extend(range(first, last + 1))
        else:
            result.append(int(item))
    if not result or any(item < 1 for item in result) or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("worker counts must be unique positive integers")
    return result


def zero_based_integer_list(value: str) -> list[int]:
    result: list[int] = []
    for item in value.split(","):
        if "-" in item:
            first, last = (int(part) for part in item.split("-", 1))
            result.extend(range(first, last + 1))
        else:
            result.append(int(item))
    if not result or any(item < 0 for item in result) or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("CPU IDs must be unique nonnegative integers")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host-label", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--digest-counts", type=Path, required=True,
                        help="validated C timing TSV containing digest_values")
    parser.add_argument("--jar", type=Path, required=True)
    parser.add_argument("--worker-counts", type=integer_list, required=True)
    parser.add_argument("--affinity-cpus", type=zero_based_integer_list)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--rss-sample-ms", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_entries(path: Path) -> list[Path]:
    entries = [Path(line.strip()) for line in path.read_text().splitlines()
               if line.strip()]
    if not entries or any(not entry.is_file() for entry in entries):
        raise ValueError("manifest contains a missing file")
    if entries != sorted(entries, key=lambda item: (-item.stat().st_size, str(item))):
        raise ValueError("manifest is not sorted by descending size")
    return entries


def read_digest_counts(path: Path) -> dict[str, int]:
    result: dict[str, int] = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            identity = Path(row["path"]).name
            count = int(row["digest_values"])
            if identity in result and result[identity] != count:
                raise ValueError(f"inconsistent digest count for {identity}")
            result[identity] = count
    return result


def parse_digests(path: Path) -> dict[str, bytes]:
    result: dict[str, bytes] = {}
    with path.open() as source:
        for line in source:
            prefix, file_path, encoded = line.rstrip("\n").split(":", 2)
            if prefix != "lzjd":
                raise ValueError("unexpected digest prefix")
            identity = Path(file_path).name
            if identity in result:
                raise ValueError(f"duplicate digest: {identity}")
            payload = base64.b64decode(encoded, validate=True)
            if len(payload) != 4096:
                raise ValueError(f"unexpected digest length: {identity}")
            result[identity] = payload
    return result


def meaningful_mismatches(reference: dict[str, bytes], observed: dict[str, bytes],
                          counts: dict[str, int]) -> list[str]:
    if set(reference) != set(observed) or set(reference) != set(counts):
        raise ValueError("digest identities differ")
    return [identity for identity in reference
            if reference[identity][:counts[identity] * 4]
            != observed[identity][:counts[identity] * 4]]


def rss_kib_linux(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError):
        pass
    return 0


def rss_kib_ps(pid: int) -> int:
    result = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(pid)], check=False,
        capture_output=True, text=True)
    text = result.stdout.strip()
    return int(text) if text else 0


def write_argfile(path: Path, jar: Path, workers: int, digest: Path,
                  entries: list[Path]) -> None:
    values = [f"-XX:ActiveProcessorCount={workers}", "-jar", str(jar),
              "-p", str(workers), "-o", str(digest),
              *(str(entry) for entry in entries)]
    if any(any(character.isspace() for character in value) for value in values):
        raise ValueError("Java argument-file paths must not contain whitespace")
    path.write_text("\n".join(values) + "\n")


def run_one(args: argparse.Namespace, entries: list[Path], repetition: int,
            workers: int) -> tuple[dict[str, object], dict[str, bytes]]:
    run_dir = args.output_dir / f"rep{repetition:02d}" / f"p{workers:02d}"
    run_dir.mkdir(parents=True)
    digest = run_dir / "digests.txt"
    stderr = run_dir / "stderr.txt"
    java_args = run_dir / "java.args"
    write_argfile(java_args, args.jar, workers, digest, entries)
    command = ["java", f"@{java_args}"]
    if args.affinity_cpus is not None:
        selected = ",".join(str(cpu) for cpu in args.affinity_cpus[:workers])
        command = ["taskset", "-c", selected, *command]

    rss_reader = rss_kib_linux if sys.platform.startswith("linux") else rss_kib_ps
    start_ns = time.perf_counter_ns()
    with stderr.open("wb") as stream:
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=stream)
        peak_rss_kib = 0
        while process.poll() is None:
            peak_rss_kib = max(peak_rss_kib, rss_reader(process.pid))
            time.sleep(args.rss_sample_ms / 1000.0)
    elapsed_ns = time.perf_counter_ns() - start_ns
    if process.returncode != 0:
        raise RuntimeError(f"Java reference failed at p={workers}")
    parsed = parse_digests(digest)
    row: dict[str, object] = {
        "repetition": repetition,
        "workers": workers,
        "external_wall_ns": elapsed_ns,
        "peak_rss_kib": peak_rss_kib,
        "files": len(entries),
        "bytes": sum(entry.stat().st_size for entry in entries),
        "digest_file_sha256": sha256_file(digest),
    }
    return row, parsed


def main() -> int:
    args = parse_args()
    if args.repetitions < 1 or args.rss_sample_ms < 1:
        raise ValueError("repetitions and sample interval must be positive")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if args.affinity_cpus is not None:
        if not sys.platform.startswith("linux") or len(args.affinity_cpus) < max(args.worker_counts):
            raise ValueError("invalid Linux affinity CPU list")
    args.manifest = args.manifest.resolve()
    args.digest_counts = args.digest_counts.resolve()
    args.jar = args.jar.resolve()
    args.output_dir = args.output_dir.resolve()
    entries = read_entries(args.manifest)
    counts = read_digest_counts(args.digest_counts)
    if {entry.name for entry in entries} != set(counts):
        raise ValueError("manifest and digest-count identities differ")
    args.output_dir.mkdir(parents=True)

    fields = ["repetition", "workers", "external_wall_ns", "peak_rss_kib",
              "files", "bytes", "digest_file_sha256", "meaningful_mismatches"]
    reference: dict[str, bytes] | None = None
    with (args.output_dir / "measurements.tsv").open("w", newline="") as destination:
        writer = csv.DictWriter(destination, delimiter="\t", fieldnames=fields,
                                lineterminator="\n")
        writer.writeheader()
        for repetition in range(1, args.repetitions + 1):
            worker_counts = list(args.worker_counts)
            if repetition % 2 == 0:
                worker_counts.reverse()
            for workers in worker_counts:
                print(f"start rep={repetition} java_reference_p={workers}", flush=True)
                row, digests = run_one(args, entries, repetition, workers)
                if reference is None:
                    if workers != 1:
                        raise RuntimeError("first measurement must use one worker")
                    reference = digests
                mismatches = meaningful_mismatches(reference, digests, counts)
                row["meaningful_mismatches"] = len(mismatches)
                writer.writerow(row)
                destination.flush()
                if mismatches:
                    mismatch_path = (args.output_dir / f"rep{repetition:02d}"
                                     / f"p{workers:02d}" / "mismatches.txt")
                    mismatch_path.write_text("\n".join(mismatches) + "\n")
                print(f"done rep={repetition} p={workers} "
                      f"wall={int(row['external_wall_ns']) / 1e9:.6f}s "
                      f"mismatches={len(mismatches)}", flush=True)

    with (args.output_dir / "host_metadata.tsv").open("w", newline="") as destination:
        writer = csv.writer(destination, delimiter="\t", lineterminator="\n")
        writer.writerows([
            ("field", "value"), ("host_label", args.host_label),
            ("hostname", platform.node()), ("platform", platform.platform()),
            ("architecture", platform.machine()),
            ("jar_sha256", sha256_file(args.jar)),
            ("manifest_sha256", sha256_file(args.manifest)),
            ("worker_counts", ",".join(map(str, args.worker_counts))),
            ("repetitions", args.repetitions),
            ("entry_point", "unmodified jLZJD CLI -p/--threads work-stealing pool"),
            ("validation", "meaningful values versus repetition-1 p=1 output"),
        ])
    print(f"completed host={args.host_label} output={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
