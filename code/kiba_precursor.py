"""Train the supervised KIBA geometry precursor from the original study roles.

The final NEAR-DTA fit consumes only the two ordered prediction vectors per
setting. This entry point never opens evaluation labels or historical weights.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random

import numpy as np
from rdkit import rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold
import torch

import prepare_conformers as conformers
import study_io as study
from partitions import MODES
from precursor.batches import epoch_batches, group_rows, metrics
from precursor.pocket_v2 import Pocket
from precursor.readout import TrainingAffinity
from precursor.training_batch import minibatch, prepare_ligand


CONFIG = dict(seed=20261203, epochs=200, batch_max_pairs=64, batch_max_triples=18000,
              batch_max_arms=5500, lr=0.0003, warmup_epochs=5, weight_decay=0.01, clip=1.)
POCKET_KEYS = {"scalar", "region", "confidence", "residue_index", "ca"}
# Hash of sorted target IDs having a verified pocket in the reference KIBA fit.
POCKET_DIGEST = "7c5d741910b3467e643465117eaa759fd2ae43add236b1d026d1e901fcfb8076"


def read_protein(root, relative, sequence, device, hashes):
    path = (root / relative).resolve()
    if root.resolve() not in path.parents:
        raise ValueError("Protein record outside the manifest directory")
    if sha256(path.read_bytes()).hexdigest() != hashes[relative]:
        raise ValueError("Protein tensor differs from the preparation manifest")
    with np.load(path, allow_pickle=False) as z:
        if z["sequence"].item() != sequence:
            raise ValueError("Target sequence differs from the panel roster")
        tokens = torch.from_numpy(z["tokens"]).float()
        if tokens.shape != (len(sequence), 1280) or not torch.isfinite(tokens).all():
            raise ValueError("Invalid per-residue ESM representation")
        present = POCKET_KEYS.intersection(z.files)
        pocket = None
        if present:
            if present != POCKET_KEYS:
                raise ValueError("Incomplete pocket")
            data = {k: torch.from_numpy(z[k]) for k in POCKET_KEYS}
            for k in ("residue_index", "region"):
                if data[k].dtype not in (torch.int32, torch.int64):
                    raise ValueError("Expected integer pocket indices and regions")
                data[k] = data[k].long()
            for k in ("scalar", "ca", "confidence"):
                data[k] = data[k].float()
            idx = data["residue_index"]
            if (data["scalar"].shape != (len(idx), 48) or data["ca"].shape != (len(idx), 3)
                    or data["confidence"].shape != idx.shape or data["region"].shape != idx.shape
                    or any(not torch.isfinite(v).all() for v in data.values())):
                raise ValueError("Invalid pocket features")
            if ((idx < 0).any() or (idx >= len(sequence)).any() or
                    len(idx) == 0 or len(idx.unique()) != len(idx)):
                raise ValueError("Invalid pocket positions")
            pocket = Pocket(**{k: v.to(device) for k, v in data.items()})
    return tokens.to(device), pocket


def make_rows(roster, roles):
    expected = {"train_y", "valid_y"} | {
        f"{r}_{k}" for r in ("train", "valid", "test") for k in ("d", "t")}
    if set(roles) != expected:
        raise ValueError("Supply train and validation responses and test IDs only")
    drugs, targets = roster["drugs"].tolist(), roster["targets"].tolist()
    rows, used = {}, set()
    for role in ("train", "valid", "test"):
        d, t = roles[role + "_d"], roles[role + "_t"]
        for a, n in ((d, len(drugs)), (t, len(targets))):
            if a.ndim != 1 or a.dtype.kind not in "iu" or not len(a) or a.min() < 0 or a.max() >= n:
                raise ValueError("Invalid role indices")
        pairs = [(drugs[i], targets[j]) for i, j in zip(d, t, strict=True)]
        if used.intersection(pairs) or len(set(pairs)) != len(pairs):
            raise ValueError("Overlapping or repeated pairs")
        used.update(pairs)
        if role == "test":
            rows[role] = pairs
        else:
            y = roles[role + "_y"]
            if y.shape != d.shape or not np.isfinite(y).all():
                raise ValueError("Invalid response vector")
            rows[role] = [(*pair, float(v)) for pair, v in zip(pairs, y, strict=True)]
    return rows


def inputs(rows, roster, protein_root, ligand_cache, device):
    manifest = json.loads((protein_root / "manifest.json").read_bytes())
    sequences = dict(zip(roster["targets"].tolist(), roster["sequences"].tolist(), strict=True))
    used = sorted({r[1] for records in rows.values() for r in records})
    if manifest["panel"] != "kiba" or set(sequences) != set(manifest["targets"]):
        raise ValueError("Expected the full KIBA target roster")
    proteins = {k: read_protein(protein_root, manifest["targets"][k], sequences[k], device, manifest["sha256"])
                for k in used}
    ligands = {}
    scaffolds = {}
    for s in sorted({r[0] for records in rows.values() for r in records}):
        meta = conformers.prepare_ligand(s, ligand_cache)
        if meta["canonical_smiles"] != s:
            raise ValueError("Ligand canonicalization differs from the roster")
        ligands[s] = prepare_ligand(conformers.load_cached_ligand(s, ligand_cache))
        scaffolds[s] = (MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=False)
                        or "ACYCLIC:" + s)
    return ligands, proteins, scaffolds


def fit(rows, ligands, proteins, scaffolds, device, cfg):
    """Fit the v3 architecture, retaining the earliest validation minimum."""
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = TrainingAffinity("proposed").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    train, valid = rows["train"], rows["valid"]
    y = np.asarray([r[2] for r in train], dtype=np.float64)
    mean, sd = float(y.mean()), float(y.std())
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Invalid training response scale")
    train_groups = group_rows(train)

    def forward(records, target, ids):
        batch = minibatch([ligands[records[i][0]] for i in ids], device)
        return model.forward_batch(batch, *proteins[target])

    @torch.no_grad()
    def predict(records):
        model.eval()
        output = np.full(len(records), np.nan, dtype=np.float64)
        for target, ids in epoch_batches(group_rows(records), records, ligands, cfg, None):
            output[ids] = forward(records, target, ids).cpu().numpy() * sd + mean
        if not np.isfinite(output).all():
            raise ValueError("Incomplete or nonfinite predictions")
        return output

    best = math.inf
    best_epoch, checkpoint = None, None
    warmup, epochs = cfg["warmup_epochs"], cfg["epochs"]
    for epoch in range(1, epochs + 1):
        model.train()
        lr = cfg["lr"] * (min(epoch / warmup, 1.) *
                          (.1 + .9 * .5 * (1 + math.cos(math.pi * max(0, epoch - warmup)
                                                       / (epochs - warmup)))))
        for group in opt.param_groups:
            group["lr"] = lr
        seen = 0
        batches = epoch_batches(train_groups, train, ligands, cfg, random.Random(seed + epoch))
        for target, ids in batches:
            opt.zero_grad(set_to_none=True)
            pred = forward(train, target, ids)
            label = torch.tensor([(train[i][2] - mean) / sd for i in ids], device=device)
            loss = (pred - label).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"], error_if_nonfinite=True)
            opt.step()
            seen += len(ids)
        if seen != len(train):
            raise ValueError("Incomplete training epoch")
        score = metrics(valid, predict(valid), scaffolds)["scaffold_macro_mse"]
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation score")
        if score < best:
            best, best_epoch = score, epoch
            checkpoint = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch}/{epochs}  validation scaffold MSE {score:.8g}  best epoch {best_epoch}",
              flush=True)
    model.load_state_dict(checkpoint)
    vectors = {"valid": predict(valid), "test": predict(rows["test"])}
    return vectors, dict(best_epoch=best_epoch, best_validation_scaffold_mse=best,
                         parameters=sum(p.numel() for p in model.parameters()))


def run_mode(mode, roster, roles, protein_root, ligand_cache, output, device, cfg):
    dest, report = output / f"{mode}.npz", output / f"{mode}.precursor.json"
    if dest.exists() or report.exists():
        raise FileExistsError(f"Use a fresh output directory for {mode}")
    rows = make_rows(roster, roles)
    manifest = protein_root / "manifest.json"
    manifest_hash = sha256(manifest.read_bytes()).hexdigest()
    ligands, proteins, scaffolds = inputs(rows, roster, protein_root, ligand_cache, device)
    if sha256(manifest.read_bytes()).hexdigest() != manifest_hash:
        raise ValueError("Protein manifest changed during preparation")
    pockets = sorted(k for k, (_, pocket) in proteins.items() if pocket is not None)
    coverage = sha256(json.dumps(pockets, separators=(",", ":")).encode()).hexdigest()
    if coverage != POCKET_DIGEST:
        print("Warning: pocket coverage differs from the historical KIBA fit", flush=True)
    vectors, info = fit(rows, ligands, proteins, scaffolds, device, cfg)
    receipt = dict(info, mode=mode, config=cfg, roster_digest=study.digest(roster),
                   role_digest=study.digest(roles), prediction_digest=study.digest(vectors),
                   protein_manifest_sha256=manifest_hash,
                   device=str(device), torch=str(torch.__version__), rdkit=rdBase.rdkitVersion,
                   numpy=np.__version__, targets=len(proteins), pockets=len(pockets),
                   pocket_digest=coverage, reference_pocket_set=(coverage == POCKET_DIGEST))
    study.save(dest, **vectors)
    with report.open("x", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"{mode} predictions written to {dest}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared", type=Path, help="Original prepared KIBA directory")
    p.add_argument("proteins", type=Path, help="Directory containing the protein manifest")
    p.add_argument("ligand_cache", type=Path, help="Local conformer cache, populated as needed")
    p.add_argument("output", type=Path, help="Local study kernel and prediction directory")
    p.add_argument("--mode", choices=(*MODES, "all"), default="all")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    modes = MODES if args.mode == "all" else [args.mode]
    checks = study.CHECKS["kiba"]
    roster = study.read(args.prepared / "roster.npz", checks["roster"])
    roles = {m: study.read(args.prepared / m / "roles.npz", checks["roles"][m]) for m in modes}
    for mode in modes:
        print(f"Preparing {mode}", flush=True)
        run_mode(mode, roster, roles[mode], args.proteins, args.ligand_cache,
                 args.output, device, CONFIG)


if __name__ == "__main__":
    main()
