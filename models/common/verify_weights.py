"""Verify the neural checkpoints directly in the model directories with Python 3.10+."""
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "models" / "common" / "index"


def read_inventory():
    with (INDEX / "weights.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    expected = {row["path"]: row["sha256"] for row in rows}
    with (INDEX / "SHA256SUMS.txt").open(encoding="utf8") as f:
        sums = [line.rstrip().split("  ", 1) for line in f]
    if len(rows) != 3663 or len(expected) != len(rows) or len(sums) != len(rows):
        raise ValueError("Incomplete or duplicate checkpoint inventory")
    if {name: digest for digest, name in sums} != expected:
        raise ValueError("SHA256SUMS.txt does not match weights.csv")
    return rows


def check_file(row):
    name = row["path"]
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT / "models") or path.suffix != ".pt":
        raise ValueError(f"Invalid checkpoint path: {name}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {name}")
    if path.stat().st_size != int(row["bytes"]):
        raise ValueError(f"File size mismatch: {name}")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != row["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {name}")
    return path


if __name__ == "__main__":
    entries = read_inventory()
    for entry in entries:
        check_file(entry)
    print(f"Verified sizes and SHA-256 hashes for all {len(entries):,} checkpoints.")
