"""Verify reproduced values or resolve the original cohort against local files."""

import argparse
from collections import Counter
import csv
import hashlib
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def same_value(expected, actual):
    if expected == actual:
        return True
    try:
        return math.isclose(float(expected), float(actual), rel_tol=1e-7,
                            abs_tol=1e-10)
    except ValueError:
        return False


def compare_tsv(expected, actual):
    def read(path):
        with path.open(newline="") as handle:
            return list(csv.reader(handle, delimiter="\t"))

    original, reproduced = read(expected), read(actual)
    if len(original) != len(reproduced):
        raise ValueError(f"{actual.name}: row counts differ")
    for line, (left, right) in enumerate(zip(original, reproduced), start=1):
        if len(left) != len(right) or not all(
                same_value(a, b) for a, b in zip(left, right)):
            raise ValueError(f"{actual.name}:{line}: expected {left}, got {right}")


def comparison_values(latex):
    result = Counter()
    for line in latex.splitlines():
        cells = line.strip().removesuffix(r"\\").split("&")
        if len(cells) not in (4, 5):
            continue
        values = tuple(re.sub(r"\\textbf\{([^}]+)\}", r"\1", item.strip())
                       for item in cells[-3:])
        if all(re.fullmatch(r"--|[\d,]+\.\d", value) for value in values):
            result[values] += 1
    return result


def verify(output):
    expected = ROOT / "paper_data"
    for name in ("ablation_summary.tsv", "entropy_regression.tsv",
                 "runtime_by_size.tsv", "scaling_summary.tsv"):
        compare_tsv(expected / name, output / name)
    for name in ("real_overlap_nasdev_mean.tsv", "intersection_distribution.tsv"):
        compare_tsv(expected / "plots" / name, output / name)
    manuscript = (ROOT / "main.tex").read_text()
    comparison = manuscript.split(r"\label{tab:intersection-methods}", 1)[1]
    original = comparison_values(comparison.split(r"\end{table}", 1)[0])
    regenerated = comparison_values((output / "inference_comparison_table.tex").read_text())
    if not original or original != regenerated:
        raise ValueError(f"Table 1 differs: missing {original - regenerated}, extra {regenerated - original}")
    with (ROOT / "data/completed_prefix.tsv").open(newline="") as handle:
        counters = list(csv.DictReader(handle, delimiter="\t"))
    lengths = [int(row["complete_prefix"]) for row in counters]
    checked = sum(int(row["checked_queries"]) for row in counters)
    skipped = sum(int(row["skipped_queries"]) for row in counters)
    totals = (len(lengths), sum(k >= 1 for k in lengths), sum(k >= 2 for k in lengths),
              skipped, checked + skipped)
    if totals != (1200, 1014, 180, 2897055504, 6661948050):
        raise ValueError(f"Unexpected completed-length counts: {totals}")
    print(f"Completed-length filter: {totals[1]} k=1, {totals[2]} k=2, "
          f"{skipped / (checked + skipped):.1%} skipped lookups.")
    print("Verified Table 1, Figure 2, Figure 3, ablation, scaling, RSS, and entropy inputs.")


def manifest(root, output):
    root = root.resolve()
    files = []
    cohort = ROOT / "data/ember2024_cohort.tsv"
    with cohort.open(newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            path = root / row["relative_path"]
            if not path.is_file() or path.stat().st_size != int(row["size_bytes"]):
                raise ValueError(f"Missing workload file or incorrect size: {path}")
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if digest != row["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {path}")
            files.append(path)
    with output.open("x") as handle:
        handle.writelines(f"{path}\n" for path in files)
    print(f"Verified {len(files)} original inputs and wrote {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    check = subcommands.add_parser("verify")
    check.add_argument("output", type=Path)
    prepare = subcommands.add_parser("manifest")
    prepare.add_argument("corpus_root", type=Path)
    prepare.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.output)
    else:
        manifest(args.corpus_root, args.output)


if __name__ == "__main__":
    main()
