"""Prepare local protein tensors from source metadata, AFDB v6, 1ATP and frozen ESM-2."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

from map_pocket import pocket, template
from protein_kernels import ANCHORS, embed, read_record

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
STRUCTURES = HERE / "structures.csv"
REV = "08e4846e537177426273712802403f7ba8261b6c"
WEIGHT_SHA = "a08adabb949fa67ad3c14b509d04fd60368b35007b0095e3358f81200c4f4db0"
STRUCTURE_SHA = "9b0b280bac1f950d42edeab3dada027af25399e64ff5a5b7f2a1d45e014fdac7"
COVERAGE = {"davis": (433, 195), "kiba": (229, 178), "metz": (170, 113)}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sequence_key(seq):
    return hashlib.sha256(seq.encode("ascii")).hexdigest()


def frozen_encoder(weights, device="cpu"):
    import torch
    from transformers import EsmModel, EsmTokenizer
    from fetch_inputs import ESM
    for name, expected in ESM.items():
        if sha(Path(weights) / name) != expected:
            raise ValueError("Unexpected ESM-2 resource " + name)
    tokenizer = EsmTokenizer.from_pretrained(str(weights), local_files_only=True)
    model = EsmModel.from_pretrained(str(weights), local_files_only=True,
                                      use_safetensors=True, add_pooling_layer=False).eval().to(device)

    @torch.inference_mode()
    def infer(piece):
        batch = tokenizer(piece, return_tensors="pt", add_special_tokens=True).to(device)
        ids = batch.input_ids[0,1:-1].cpu().tolist()
        if tokenizer.convert_ids_to_tokens(ids) != list(piece):
            raise ValueError("ESM residue tokenization failed")
        return model(**batch).last_hidden_state[0,1:-1].cpu().float().numpy()

    return infer


def ambiguous(aliases, seq):
    for alias in aliases:
        if alias.endswith("p") or "phosph" in alias.lower():
            return True
        for note in re.findall(r"\(([^()]*)\)", alias):
            for position, alt in re.findall(r"[A-Z]([0-9]+)([A-Z])", note):
                i = int(position) - 1
                if i < 0 or i >= len(seq) or seq[i] != alt:
                    return True
    return False


def roster_map(roster):
    keys, values = roster["targets"].tolist(), roster["sequences"].tolist()
    if len(set(keys)) != len(keys) or not all(re.fullmatch("[A-Z]+", s) for s in values):
        raise ValueError("Invalid protein roster")
    return dict(zip(keys, values, strict=True))


def plan(panel, sources, roster):
    """Rejoin pinned public PDBs to the ordered roster. Preserve assay-state exclusions."""
    from verify_inputs import MANIFEST, verify
    with MANIFEST.open(encoding="utf8", newline="") as f:
        inputs = {r["id"]: r for r in csv.DictReader(f)}

    def provider(key):
        row = inputs[key]
        path = Path(sources) / row["relative_path"]
        verify(path, row)
        return path

    kiba = json.loads(provider("kiba_proteins").read_bytes())
    targets = roster_map(roster)
    if panel == "kiba" and targets != kiba:
        raise ValueError("KIBA target dictionary mismatch")
    aliases = defaultdict(set)
    if panel == "davis":
        names = list(json.loads(provider("davis_proteins").read_bytes()))
        with provider("davis_proteins_curated").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                key = "s_" + sequence_key(row["Sequence"])
                aliases[key].add(names[int(row["Protein_Index"])])
        if set(aliases) != set(targets):
            raise ValueError("Davis curated target mismatch")
    if panel != "kiba" and any(k != "s_" + sequence_key(seq) for k,seq in targets.items()):
        raise ValueError("Sequence identifier mismatch")
    if sha(STRUCTURES) != STRUCTURE_SHA:
        raise ValueError("Unexpected structure metadata")
    with STRUCTURES.open(encoding="ascii", newline="") as f:
        metadata = [r for r in csv.DictReader(f) if panel in r["panels"].split()]
    rows = {r["sequence_sha256"]: r for r in metadata}
    if len(rows) != len(metadata):
        raise ValueError("Ambiguous AFDB source")
    ref = rows.pop("")
    plans = {}
    for key, seq in targets.items():
        source = None if ambiguous(aliases[key], seq) else rows.get(sequence_key(seq))
        plans[key] = (seq, source)
    if (len(targets), sum(r is not None for _, r in plans.values())) != COVERAGE[panel]:
        raise ValueError("Historical pocket coverage changed")
    for anchor in ANCHORS:
        seq = kiba[anchor]
        row = rows[sequence_key(seq)]
        if row["accession"] != anchor:
            raise ValueError("Anchor identity mismatch")
        plans["anchor:" + anchor] = (seq, row)
    return ref, plans


def verified_structure(directory, row):
    path = Path(directory) / row["url"].rsplit("/", 1)[1]
    if sha(path) != row["sha256"]:
        raise ValueError("Unexpected PDB checksum for " + row["accession"])
    return path


def prepare(panel, directory, structures, ref, plans, infer):
    """Write each unique record once. Expose a manifest only after all checks."""
    directory = Path(directory).resolve()
    if directory.is_relative_to(HERE.parent):
        raise ValueError("Write private protein features outside the source repository")
    directory.mkdir(parents=True, exist_ok=False)
    reference = template(verified_structure(structures, ref))
    paths, hashes, unique = {}, {}, {}
    for i, (key, (seq, row)) in enumerate(plans.items(), 1):
        source = row["accession"] if row else "proxy"
        signature = (sequence_key(seq), source)
        if signature not in unique:
            fields = {}
            if row:
                if row["sequence_sha256"] != signature[0]:
                    raise ValueError("Mismatched structure source")
                fields = pocket(verified_structure(structures, row), seq, reference)
            name = "_".join(signature) + ".npz"
            path = directory / name
            with path.open("xb") as f:
                np.savez(f, sequence=seq, tokens=embed(seq, infer), **fields)
            hashes[name] = sha(path)
            unique[signature] = name
        paths[key] = unique[signature]
        if i % 10 == 0 or i == len(plans):
            print(panel, i, "/", len(plans), "including anchors", flush=True)
    anchors = {a: paths.pop("anchor:" + a) for a in ANCHORS}
    manifest = {"panel": panel, "anchors": anchors, "targets": paths, "sha256": hashes,
                "esm_revision": REV, "weights_sha256": WEIGHT_SHA, "sources_sha256": sha(STRUCTURES)}
    with (directory / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


def load_maps(protein_dir, roster):
    """Maps for code/build_features.py, in roster order plus the three anchors."""
    directory = Path(protein_dir).resolve()
    manifest = json.loads((directory / "manifest.json").read_bytes())
    targets = roster_map(roster)
    if (set(manifest["targets"]) != set(targets) or set(manifest["anchors"]) != set(ANCHORS)
            or manifest["sources_sha256"] != STRUCTURE_SHA or sha(STRUCTURES) != STRUCTURE_SHA
            or manifest["weights_sha256"] != WEIGHT_SHA or manifest["esm_revision"] != REV):
        raise ValueError("Protein roster, structure or ESM input mismatch")
    with STRUCTURES.open(encoding="ascii", newline="") as f:
        anchor_ids = {"anchor:" + r["accession"]: r["sequence_sha256"]
                      for r in csv.DictReader(f) if r["accession"] in ANCHORS}
    records = [(k, manifest["targets"][k]) for k in targets]
    records.extend(("anchor:" + a, manifest["anchors"][a]) for a in ANCHORS)
    sequences, cores, descriptors, embeddings = {}, {}, {}, {}
    for key, name in records:
        path = (directory / name).resolve()
        if directory not in path.parents or sha(path) != manifest["sha256"][name]:
            raise ValueError("Unverified local protein record")
        seq, tokens, core, desc = read_record(path)
        if ((key in targets and seq != targets[key]) or
                (key not in targets and (core is None or sequence_key(seq) != anchor_ids[key]))):
            raise ValueError("Protein identity mismatch or absent reference pocket")
        sequences[key], cores[key] = seq, core
        descriptors[key], embeddings[key] = desc, tokens
    return sequences, cores, descriptors, embeddings


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", choices=tuple(COVERAGE))
    cli.add_argument("sources", type=Path, help="Verified provider files")
    cli.add_argument("prepared", type=Path, help="Panel directory from prepare_panel.py")
    cli.add_argument("output", type=Path, help="New directory for local protein tensors")
    cli.add_argument("--structures", type=Path, required=True)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--device", default="cpu", help="PyTorch device for ESM-2 only")
    cli.add_argument("--threads", type=int, default=2)
    args = cli.parse_args()
    if args.threads < 1:
        cli.error("Expected a positive thread count")
    if args.output.exists():
        cli.error("Output already exists. Supply a new directory.")
    with np.load(args.prepared / "roster.npz", allow_pickle=False) as roster:
        ref, plans = plan(args.panel, args.sources, roster)
    verified_structure(args.structures, ref)
    for _, row in plans.values():
        if row:
            verified_structure(args.structures, row)
    import torch
    torch.set_num_threads(args.threads)
    infer = frozen_encoder(args.weights, args.device)
    prepare(args.panel, args.output, args.structures, ref, plans, infer)


if __name__ == "__main__":
    main()
