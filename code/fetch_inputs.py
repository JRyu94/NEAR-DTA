"""Fetch the selected public inputs into a local workspace outside the repository."""
import argparse
from urllib.error import HTTPError
import csv
from hashlib import file_digest
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
import time
from urllib.parse import urlsplit
from urllib.request import urlopen

from verify_inputs import MANIFEST, verify

PROJECT = Path(__file__).resolve().parents[1]
PANELS = ("davis", "kiba", "metz")
REV = "08e4846e537177426273712802403f7ba8261b6c"
ESM = {
    "config.json": "539095c22efc52a09d6147074ba4ca119f76a890df5901213b2b55f7d2f96b2b",
    "tokenizer_config.json": "7e9161ecdb548ec45a41cbc6b24aa4476fdd418461f491c4207baa99419a29ad",
    "special_tokens_map.json": "3aedcd4211c0d43aec4e607ff60a63255f3174ead795e997350f09a5f8cd9ee1",
    "vocab.txt": "0b82cc0a7c7cf9e567b1e5892d793285b9fbae822c964ca48696f7db44598e03",
    "model.safetensors": "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0",
}


def resources(group, panels):
    if group == "panels":
        with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                # The three kinase reference sequences come from the KIBA dictionary.
                if row["id"] == "kiba_proteins" or (row["dataset"] in panels and row["id"] != "metz_primary"):
                    yield "sources/" + row["relative_path"], row["upstream_url"], row
    elif group == "esm":
        base = f"https://huggingface.co/facebook/esm2_t33_650M_UR50D/resolve/{REV}/"
        for name, expected in ESM.items():
            yield "weights/" + name, base + name, {"sha256": expected}
    elif group == "structures":
        with (PROJECT / "protein/structures.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if set(panels).intersection(row["panels"].split()):
                    name = Path(urlsplit(row["url"]).path).name
                    yield "structures/" + name, row["url"], row


def validate(path, row):
    if "normalization" in row:
        verify(path, row)
    else:
        with path.open("rb") as f:
            digest = file_digest(f, "sha256").hexdigest()
        if digest != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path.name}: {digest}")


def obtain(root, item):
    name, url, row = item
    dest = (root / name).resolve()
    if root not in dest.parents or dest.is_relative_to(PROJECT) or urlsplit(url).scheme != "https":
        raise ValueError(f"Unsafe input location: {name}")
    if dest.exists():
        validate(dest, row)
        return name
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        with NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            with urlopen(url, timeout=120) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            validate(tmp, row)
            if dest.exists():
                validate(dest, row)
            else:
                tmp.replace(dest)
            return name
        except OSError as exc:
            if attempt == 4:
                raise
            if isinstance(exc, HTTPError) and exc.code == 429:
                retry = exc.headers.get("Retry-After", "")
                time.sleep(int(retry) if retry.isdigit() else 30 * (attempt + 1))
            elif isinstance(exc, HTTPError) and exc.code < 500:
                raise
            else:
                time.sleep(2 ** attempt)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Private directory outside this checkout")
    cli.add_argument("group", choices=("panels", "structures", "esm"))
    cli.add_argument("--panel", action="append", choices=PANELS)
    args = cli.parse_args()
    root = args.root.resolve()
    items = list(resources(args.group, args.panel or PANELS))
    if not items or len({name for name, _, _ in items}) != len(items):
        cli.error("Empty or duplicated download list")
    for item in items:
        if args.group == "structures" and not (root / item[0]).exists():
            time.sleep(0.6)
        print("Verified", obtain(root, item), flush=True)
    print(f"Checked {len(items)} files")


if __name__ == "__main__":
    main()
