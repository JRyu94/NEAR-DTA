"""Assign document folds and bidirectional Kd transfer roles from curated metadata."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import argparse
import csv
import json
import re

MODES = ("warm", "cold_drug", "cold_target", "cold_both")
ROLES = ("train", "valid", "test")


def read_rows(path, davis=False):
    rows = []
    keys = set()
    required = {"drug", "seq", "role" if davis else "docs"}
    with Path(path).open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) != required:
                raise ValueError(f"Unexpected metadata fields on row {i}")
            if not re.fullmatch("[A-Z]{14}", row["drug"]) or not re.fullmatch("[A-Z]+", row["seq"]):
                raise ValueError(f"Invalid connectivity or sequence on row {i}")
            if davis:
                if row["role"] not in ROLES:
                    raise ValueError(f"Invalid Davis source role on row {i}")
            else:
                ids = row["docs"]
                if not isinstance(ids, list) or not ids or not all(
                    isinstance(d, str) and re.fullmatch(r"(doi|pmid|patent):.+", d) and d == d.strip()
                    for d in ids
                ):
                    raise ValueError(f"Invalid citation list on row {i}")
            key = row["drug"], row["seq"]
            if key in keys:
                raise ValueError(f"Duplicate pair on row {i}")
            keys.add(key)
            rows.append(row)
    if not rows:
        raise ValueError("Empty input")
    return rows


def components(rows):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        docs = r["docs"]
        for other in docs[1:]:
            a, b = find(docs[0]), find(other)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return [find(row["docs"][0]) for row in rows]


def axes(rows):
    return {r["drug"] for r in rows}, {r["seq"] for r in rows}


def exposure(r, train):
    return MODES[int(r["drug"] not in train[0]) + 2 * int(r["seq"] not in train[1])]


def document_roles(rows):
    identifiers = components(rows)
    groups = {key: i for i, key in enumerate(sorted(set(identifiers)))}
    assignment = [int.from_bytes(sha256(("NEAR-document-v1|" + key).encode()).digest(), "big") % 5
                  for key in identifiers]
    for test in range(5):
        valid = (test + 1) % 5
        tr = axes([r for r, f in zip(rows, assignment) if f not in (test, valid)])
        va = axes([r for r, f in zip(rows, assignment) if f == valid])
        for i, (r, f) in enumerate(zip(rows, assignment)):
            role = "train"
            if f == valid:
                role = "valid"
            elif f == test:
                omit = ((r["drug"] in va[0] and r["drug"] not in tr[0]) or
                        (r["seq"] in va[1] and r["seq"] not in tr[1]))
                role = "omit" if omit else "test"
            yield test, i, role, exposure(r, tr) if role in ("test", "valid") else "", groups[identifiers[i]]


def kd_warm(rows):
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    n = len(rows)
    order = sorted(range(n), key=lambda i: (rows[i]["drug"], rows[i]["seq"]))
    drugs, targets = ({v: k for k, v in enumerate(sorted(vals))} for vals in axes(rows))
    d, t = np.array([(drugs[rows[i]["drug"]], targets[rows[i]["seq"]]) for i in order], dtype="i4").T
    graph = csr_matrix((np.ones(n, dtype="i1"), (d, t)), shape=(len(drugs), len(targets)))
    matches = maximum_bipartite_matching(graph, perm_type="column")
    fixed = matches[d] == t
    for axis in (d, t):
        values, first = np.unique(axis, return_index=True)
        fixed[first[~np.isin(values, axis[fixed])]] = True
    free = np.random.default_rng(20261210).permutation(np.flatnonzero(~fixed))
    held = min(len(free), round(.3 * n))
    roles = ["train"] * n
    for j, k in enumerate(free[:held]):
        roles[order[k]] = "unused" if j < round(held * 2 / 3) else "valid"
    return roles


def transfer_roles(kd, davis):
    identities = {(r["drug"], r["seq"]) for r in kd}
    if any((r["drug"], r["seq"]) in identities for r in davis):
        raise ValueError("Pair overlap. Rebuild the curated Kd roster before splitting.")
    if {r["role"] for r in davis} != set(ROLES):
        raise ValueError("The Davis warm metadata must include all three roles")
    d_roles = [r["role"] if r["role"] != "test" else "unused" for r in davis]
    for source, source_rows, roles, destination, queries in (
        ("davis", davis, d_roles, "kd", kd),
        ("kd", kd, kd_warm(kd), "davis", davis),
    ):
        name = source + "_to_" + destination
        seen = axes([r for r, role in zip(source_rows, roles) if role == "train"])
        for i, role in enumerate(roles):
            yield name, source, i, role, ""
        for i, r in enumerate(queries):
            if destination == "kd" or r["role"] == "test":
                yield name, destination, i, "test", exposure(r, seen)


def save(path, header, records):
    counts = Counter()
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for rec in records:
            writer.writerow(rec)
            counts[(str(rec[0]), rec[header.index("role")], rec[header.index("mode")])] += 1
    return {"|".join(k): v for k, v in sorted(counts.items())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kd", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--davis", type=Path)
    args = parser.parse_args()
    kd = read_rows(args.kd)
    transfer = list(transfer_roles(kd, read_rows(args.davis, True))) if args.davis else None
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {"documents": save(args.output / "document_roles.csv",
        ("fold", "row", "role", "mode", "component"), document_roles(kd))}
    if transfer is not None:
        summary["transfer"] = save(args.output / "transfer_roles.csv",
            ("direction", "panel", "row", "role", "mode"), transfer)
    (args.output / "counts.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
