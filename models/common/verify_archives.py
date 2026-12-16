"""Check one or more local checkpoint archives against the inventory, without extracting them."""
import argparse
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile

INDEX = Path(__file__).resolve().parent / "index"


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        h.update(block)
    return h.hexdigest()


def verify(path, checksums, entries):
    expected = {item["path"]: item for item in entries if item["archive"] == path.name}
    if not expected:
        raise ValueError(f"Unknown archive {path.name}")
    with path.open("rb") as src:
        if digest(src) != checksums[path.name]:
            raise ValueError(f"Archive checksum failed for {path.name}")
    with ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(expected):
            raise ValueError(f"Unexpected file list in {path.name}")
        for name, item in expected.items():
            with z.open(name) as src:
                if z.getinfo(name).file_size != int(item["bytes"]) or digest(src) != item["sha256"]:
                    raise ValueError(f"Checkpoint mismatch in {name}")
    print(f"{path.name}  OK  {len(expected)} checkpoints")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()
    checksums = {name: value for value, name in (s.split() for s in (INDEX / "SHA256SUMS.txt").read_text().splitlines())}
    with (INDEX / "weights.csv").open(encoding="utf8") as f:
        entries = list(csv.DictReader(f))
    for path in args.archives:
        if path.is_dir():
            for name in checksums:
                verify(path / name, checksums, entries)
        else:
            verify(path, checksums, entries)
