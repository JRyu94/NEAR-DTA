"""Offline input integrity check for NEAR-DTA, using the Python standard library."""
import argparse
import csv
import hashlib
import lzma
import re
import sys
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "data" / "inputs" / "inputs.csv"


def digest(path, normalization):
    sha = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        if normalization == "CRLF to LF":
            chunks = (line.replace(b"\r\n", b"\n") for line in stream)
        elif normalization == "none":
            chunks = iter(lambda: stream.read(1024 * 1024), b"")
        else:
            raise ValueError("unknown normalization")
        for chunk in chunks:
            sha.update(chunk)
            size += len(chunk)
    return size, sha.hexdigest()


def verify(path, record):
    size, sha = digest(path, record["normalization"])
    if size != int(record["bytes"]) or sha != record["sha256"]:
        raise ValueError(f"found {size} bytes, SHA-256 {sha}")
    if record["member_sha256"]:
        # This exact archive contains one contiguous raw LZMA2 stream at offset 32.
        # Verify the archive first. No paths are extracted and no data are executed.
        if record["id"] != "kiba_table":
            raise ValueError("unexpected compressed member")
        codec = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=[
            {"id": lzma.FILTER_LZMA2, "dict_size": 32 * 1024 * 1024}
        ])
        unpacked = codec.decompress(path.read_bytes()[32:], max_length=64 * 1024 * 1024)
        if not codec.eof or hashlib.sha256(unpacked).hexdigest() != record["member_sha256"]:
            raise ValueError("decompressed KIBA table digest mismatch")


def main():
    with MANIFEST.open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Root directory containing the manifest's relative paths")
    parser.add_argument("--dataset", choices=sorted({r["dataset"] for r in rows}),
                        action="append", help="Repeat for multiple panels. Default checks every file.")
    opt = parser.parse_args()
    root = opt.root.resolve()
    wanted = [r for r in rows if not opt.dataset or r["dataset"] in opt.dataset]
    if not wanted or len({r["relative_path"] for r in wanted}) != len(wanted):
        parser.error("empty selection or duplicate manifest paths")
    failed = 0
    for row in wanted:
        name = row["relative_path"]
        try:
            path = (root / name).resolve()
            if root not in path.parents or not re.fullmatch("[0-9a-f]{64}", row["sha256"]):
                raise ValueError("invalid manifest path or digest")
            if not path.is_file():
                raise ValueError("missing file")
            verify(path, row)
        except (OSError, RuntimeError, ValueError, lzma.LZMAError) as exc:
            print(f"FAIL {name} ({exc})", file=sys.stderr)
            failed += 1
        else:
            print(f"OK   {name}")
    print(f"{len(wanted) - failed}/{len(wanted)} source files verified")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
