"""Rebuild the 24 development-panel partitions from private local source files."""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import io
import json
import lzma
from pathlib import Path
from verify_inputs import verify

import numpy as np
from rdkit import Chem

EXPECTED = {
    "davis": "da53e5fa91757aeb5d930e3e986e09cf96191ba97cdfabdd183a257c1b88f555",
    "kiba": "87aaffb959943d84ba68e406f91e686ad50829dd3eaee48d648a73194fa7c34e",
    "metz": "dc7ab12d16ea2137111e3f464bf8f710c7394b7d700ed437ce0a2e360c58701b",
}
NEEDED = {
    "davis": ("davis_drugs_curated", "davis_proteins_curated",
              "davis_drug_protein_affinity_curated", "davis_train_fold_setting1",
              "davis_test_fold_setting1"),
    "kiba": ("kiba_proteins", "kiba_table"),
    "metz": ("metz_pairs",),
}
MODES = ("warm", "cold_drug", "cold_target", "cold_both")
ROLES = ("train", "valid", "test")
COHORTS = ("original", "sensitivity")


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=None)
def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("RDKit could not parse a compound")
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def original_order(ds, axis, keys, value):
    prefix = f"pocket-v2-{axis}|20261203|{ds}|"
    order = sorted(keys, key=lambda k: (digest(prefix + str(value(k))), value(k)))
    a, b = round(.7 * len(order)), round(.8 * len(order))
    return {key: int(i >= a) + int(i >= b) for i, key in enumerate(order)}


def source(ds, files):
    def table(name):
        with files[name].open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)

    rows, seq, warm = [], {}, {}
    if ds == "davis":
        drugs = {int(r["Drug_Index"]): canonical(r["Isomeric_SMILES"])
                 for r in table("davis_drugs_curated")}
        target = {}
        for r in table("davis_proteins_curated"):
            s = r["Sequence"]
            key = "s_" + digest(s)
            seq[key] = s
            target[int(r["Protein_Index"])] = key
        folds = json.loads(files["davis_train_fold_setting1"].read_bytes())
        roles = {j: int(i == 0) for i, fold in enumerate(folds) for j in fold}
        for j in json.loads(files["davis_test_fold_setting1"].read_bytes()):
            roles[j] = 2
        for r in table("davis_drug_protein_affinity_curated"):
            d, t = int(r["Drug_Index"]), int(r["Protein_Index"])
            rows.append((drugs[d], target[t]))
            warm[rows[-1]] = roles[442 * d + t]
    elif ds == "kiba":
        from sklearn.model_selection import KFold
        import torch
        seq = json.loads(files["kiba_proteins"].read_bytes())
        # Only for the exact one-member archive checked against inputs.csv.
        dec = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=[
            {"id": lzma.FILTER_LZMA2, "dict_size": 32 * 1024**2}])
        raw = dec.decompress(files["kiba_table"].read_bytes()[32:], max_length=64 * 1024**2)
        if not dec.eof or sha256(raw).hexdigest() != "8c1f66c0e6d18be332320f9888c979d0b7a518197822243e9d01174b921adaf5":
            raise ValueError("Unexpected KIBA member")
        for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")):
            rows.append((canonical(r["compound_iso_smiles"]), r["target_key"]))
        outer, test = next(KFold(5, shuffle=True, random_state=0).split(rows))
        generator = torch.Generator(device="cpu").manual_seed(0)
        ix = torch.randperm(len(outer), device="cpu", generator=generator).tolist()
        roles = np.zeros(len(rows), dtype=np.int8)
        roles[outer[ix[82658:]]] = 1
        roles[test] = 2
        for pair, role in zip(rows, roles.tolist()):
            warm[pair] = role if warm.get(pair, role) == role else -1
    elif ds == "metz":
        with files["metz_pairs"].open(encoding="utf-8-sig") as f:
            for line in f:
                _, _, smi, s, _ = line.split()
                key = "s_" + digest(s)
                seq[key] = s
                rows.append((canonical(smi), key))
        warm = original_order(ds, "warm", set(rows), lambda k: k)
    else:
        raise ValueError("Unknown panel")
    return rows, seq, warm


def resample(ds, kind, space, eligible):
    prefix = f"NEAR-DTA/exposure-v1/20261218|{ds}:{kind}|"
    order = sorted(eligible, key=lambda x: digest(prefix + str(x)))
    n = len(space)
    nt, nv = n - round(.8 * n), round(.8 * n) - round(.7 * n)
    if nt + nv >= len(order):
        raise ValueError("Too few eligible training IDs")
    out = dict.fromkeys(space, 0)
    out.update(dict.fromkeys(order[:nt], 2))
    out.update(dict.fromkeys(order[nt:nt+nv], 1))
    return out


def split(pairs, warm, drug, target):
    both = {p: drug[d] if drug[d] == target[t] else -1 for p in pairs for d, t in [p]}
    codes = (warm, {p: drug[p[0]] for p in pairs}, {p: target[p[1]] for p in pairs}, both)
    result = {}
    for mode, roles in zip(MODES, codes):
        fit = [p for p in pairs if roles[p] == 0]
        seen_d, seen_t = map(set, zip(*fit))
        want = (mode in ("warm", "cold_target"), mode in ("warm", "cold_drug"))
        result[mode] = {"train": fit}
        for role, name in enumerate(ROLES[1:], 1):
            result[mode][name] = [p for p in pairs if roles[p] == role
                                  and (p[0] in seen_d, p[1] in seen_t) == want]
    return result


def build(ds, files):
    """files maps source IDs to verified local Path objects. Return only integer indices."""
    rows, seq, warm = source(ds, files)
    drugs = sorted({d for d, _ in rows})
    targets = sorted(seq)  # includes the unmeasured KIBA dictionary entry
    dr = {d: i for i, d in enumerate(drugs)}
    tr = {t: i for i, t in enumerate(targets)}
    raw = [(dr[d], tr[t]) for d, t in rows]
    pairs = sorted(set(raw))
    dset, tset = map(set, zip(*pairs))
    original = split(pairs, {(dr[d], tr[t]): r for (d, t), r in warm.items()},
                     original_order(ds, "cold-drug", dset, lambda i: drugs[i]),
                     original_order(ds, "cold-target", tset, lambda i: seq[targets[i]]))
    sensitivity = split(
        pairs, resample(ds, "pair", pairs, original["warm"]["train"]),
        resample(ds, "drug", dset, {d for d, _ in original["cold_drug"]["train"]}),
        resample(ds, "target", tset, {t for _, t in original["cold_target"]["train"]}))
    arrays = {"source_rows": np.asarray(raw, dtype="<i4")}
    h = sha256()
    for cohort, block in zip(COHORTS, (original, sensitivity)):
        for mode in MODES:
            for role in ROLES:
                a = np.asarray(block[mode][role], dtype="<i4")
                arrays[f"{cohort}__{mode}__{role}"] = a
                for col in a.T:
                    h.update(col.tobytes())
    if h.hexdigest() != EXPECTED[ds]:
        raise ValueError(f"{ds} partition identity mismatch: {h.hexdigest()}")
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Private source directory")
    parser.add_argument("out", type=Path, help="Private directory for local index files")
    parser.add_argument("--dataset", action="append", choices=list(NEEDED))
    parser.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "inputs",
                        help="Directory containing inputs.csv")
    args = parser.parse_args()
    with (args.inputs / "inputs.csv").open(encoding="utf-8", newline="") as f:
        manifest = {r["id"]: r for r in csv.DictReader(f)}
    root = args.root.resolve()
    for ds in dict.fromkeys(args.dataset or NEEDED):
        files = {}
        for key in NEEDED[ds]:
            record = manifest[key]
            path = (root / record["relative_path"]).resolve()
            if root not in path.parents:
                raise ValueError("Invalid source path")
            verify(path, record)
            files[key] = path
        arrays = build(ds, files)
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / f"{ds}.npz").open("xb") as dest:
            np.savez_compressed(dest, **arrays)
        print(ds, EXPECTED[ds])
        for cohort in COHORTS:
            for mode in MODES:
                print(cohort, mode, *[len(arrays[f"{cohort}__{mode}__{r}"]) for r in ROLES])


if __name__ == "__main__":
    main()
