"""Rebuild the October 2026 BindingDB Kd cohort locally. No fitting or downloads."""
import argparse
from collections import defaultdict, Counter
from hashlib import file_digest
import json
import math
from pathlib import Path
import re
from statistics import median
from zipfile import ZipFile

import numpy as np
from rdkit import Chem, rdBase

SOURCE = "e968f90e900c7833d5e6eceae282d0ca3b75201448bccaf4df6b09cc410f7d76"
COHORT = "949c57f6dec861a5a35feacd0a42449c07948eb7f2a419a928543ff9912e8e42"
KEY = re.compile(rb"[A-Z]{14}-[A-Z]{10}-[A-Z]")
SEQ = re.compile(rb"[ACDEFGHIKLMNPQRSTVWY]+")
NUMBER = re.compile(rb"[+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def digest(p):
    with p.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def jsonline(value):
    return (json.dumps(value, separators=(",", ":")) + "\n").encode()


def panels(root):
    known, davis = set(), []
    for name in ("davis", "kiba", "metz"):
        folder = root / name
        meta = json.loads((folder / "provenance.json").read_bytes())
        if meta["dataset"] != name or meta["cohort"] != "original":
            raise ValueError("All three panels must use the original partitions")
        def read_verified(path):
            path = folder / path
            if digest(path) != meta["sha256"][path.relative_to(folder).as_posix()]:
                raise ValueError("Modified panel input")
            return np.load(path, allow_pickle=False)

        with read_verified("roster.npz") as z:
            keys = [Chem.MolToInchiKey(Chem.MolFromSmiles(str(s))).encode() for s in z["drugs"]]
            if not all(KEY.fullmatch(k) for k in keys):
                raise ValueError("Invalid panel molecule")
            seqs = [s.encode() for s in z["sequences"]]
        for mode in ("warm", "cold_drug", "cold_target", "cold_both"):
            with read_verified(mode + "/roles.npz") as a:
                for role in ("train", "valid", "test"):
                    for d, t in zip(a[role+"_d"], a[role+"_t"], strict=True):
                        pair = keys[d][:14], seqs[t]
                        known.add(pair)
                        if name == "davis" and mode == "warm":
                            davis.append(dict(drug=pair[0].decode(), seq=pair[1].decode(), role=role))
    return known, davis


def documents(row):
    ids = []
    doi = re.sub(rb"^(https?://(dx\.)?doi.org/|doi:\s*)", b"", row[17].strip().lower())
    if re.fullmatch(rb"10\.\d{4,9}/\S+", doi):
        ids.append("doi:" + doi.decode("utf8", errors="replace"))
    pmid = row[19].strip()
    if pmid.isdigit() and int(pmid) > 0:
        ids.append("pmid:" + str(int(pmid)))
    patent = re.sub(rb"[^a-z0-9]", b"", row[21].strip().lower())
    if re.search(rb"\d{4,}", patent):
        ids.append("patent:" + patent.decode())
    return tuple(ids)


def curate(archive, known):
    blocked, aliases, ambiguous = set(), set(), set()
    key, smiles, records = {}, {}, defaultdict(list)
    with ZipFile(archive) as z, z.open("BindingDB_All.tsv") as stream:
        header = next(stream).split(b"\t")
        if [header[i] for i in (8, 10, 17, 19, 21)] != [
                b"Ki (nM)", b"Kd (nM)", b"Article DOI", b"PMID", b"Patent Number"]:
            raise ValueError("Unexpected source header")
        for n, line in enumerate(stream, 1):
            r = line.split(b"\t", 50)
            if r[39].strip() != b"1":
                continue
            full, seq, structure = r[3].strip(), r[40].strip(), r[1].strip()
            d = full[:14]
            seen = (d, seq) in known
            if seen:
                blocked.update(documents(r))
            if not structure or not KEY.fullmatch(full) or not SEQ.fullmatch(seq):
                continue
            for j in (10, 8):
                v = r[j].strip()
                if not NUMBER.fullmatch(v) or not 0 < float(v) < math.inf:
                    continue
                if key.setdefault(d, full) != full:
                    ambiguous.add(d)
                if seen:
                    continue
                smiles[d] = min(smiles.get(d, structure), structure)
                ids = documents(r)
                if not ids:
                    continue
                aliases.add(ids)
                # Ki contributes only to identity and provenance screening.
                if j == 10:
                    acc = tuple(a.strip() for a in (r[44], r[49]) if a.strip())
                    records[d, seq].append((9 - math.log10(float(v)), ids, acc))
    if n != 3243660:
        raise ValueError("Unexpected source row count")
    while True:
        before = len(blocked)
        for ids in aliases:
            if not blocked.isdisjoint(ids):
                blocked.update(ids)
        if before == len(blocked):
            break

    status, counts = {}, Counter()
    for d, seq in sorted(records):
        rows = records[d, seq]
        if d in ambiguous:
            counts["ambiguous"] += 1
            continue
        if any(not blocked.isdisjoint(ids) for _, ids, _ in rows):
            counts["linked"] += 1
            continue
        if d not in status:
            try:
                mol = Chem.MolFromSmiles(smiles[d].decode("utf8", errors="replace"))
                if mol is None or not mol.GetNumAtoms():
                    status[d] = "parse"
                else:
                    status[d] = "keep" if Chem.MolToInchiKey(mol).encode() == key[d] else "key"
            except Exception:
                status[d] = "exception"
        counts[status[d]] += 1
        if status[d] != "keep":
            continue
        yield dict(drug=d.decode(), seq=seq.decode(), smiles=smiles[d].decode(),
                   full_key=key[d].decode(), y=median(v[0] for v in rows),
                   docs=sorted({i for v in rows for i in v[1]}),
                   acc=sorted({a.decode() for v in rows for a in v[2]}), n=len(rows))
    print("Candidate pairs by disposition", dict(counts))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("panels", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if digest(args.archive) != SOURCE:
        raise ValueError("Expected the October 2026 BindingDB TSV archive")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    with rdBase.BlockLogs():
        known, davis = panels(args.panels)
        rows = list(curate(args.archive, known))
    private = out / "study.private.jsonl"
    private.write_bytes(b"".join(map(jsonline, rows)))
    got = digest(private)
    print("RDKit", rdBase.rdkitVersion, "records", sum(r["n"] for r in rows),
          "pairs", len(rows), "cohort SHA-256", got)
    if got != COHORT:
        raise ValueError("Cohort digest mismatch. Do not proceed to splitting.")
    (out / "kd.jsonl").write_bytes(b"".join(
        jsonline({k: row[k] for k in ("drug", "seq", "docs")}) for row in rows))
    (out / "davis.jsonl").write_bytes(b"".join(map(jsonline, davis)))


if __name__ == "__main__":
    main()
