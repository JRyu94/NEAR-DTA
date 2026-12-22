"""Aggregate aligned private test losses into the input used by check_intervals.py."""
import argparse
from pathlib import Path
import numpy as np
import openpyxl
from check_intervals import PANELS, SPLITS, GROUPS, keyed, check


def compare(y, near, peers):
    """Rows index pairs. The second axis indexes fits for each method."""
    def losses(pred):
        pred = np.asarray(pred, dtype=np.float64)
        if pred.ndim == 1:
            pred = pred[:, None]
        check(pred.ndim == 2 and len(pred) == len(y) and pred.shape[1] > 0, "prediction shape")
        check(np.isfinite(pred).all(), "invalid predictions")
        err = pred - y[:, None]
        return np.column_stack([(err**2).mean(1), np.abs(err).mean(1)])
    y = np.asarray(y, dtype=np.float64)
    check(y.ndim == 1 and len(y) > 0 and np.isfinite(y).all(), "target values")
    baseline = losses(near)
    return np.column_stack([baseline - losses(p) for p in peers])


def build(workbook, directory):
    book = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    try:
        inventory = keyed(book["Peer errors"], 3)
    finally:
        book.close()
    output = {}
    for i, (dataset, split) in enumerate((d, s) for d in PANELS for s in SPLITS):
        ordered = sorted(key[2] for key, row in inventory.items()
                         if key[:2] == (dataset, split) and row[0] == "Primary" and row[8] == "Paired")
        path = directory / (dataset.lower() + "_" + split.replace("-", "_") + ".npz")
        with np.load(path, allow_pickle=False) as x:
            check(x["models"].tolist() == ordered, f"{dataset} {split} comparator order")
            if "deltas" in x:
                delta = x["deltas"]
            else:
                delta = compare(x["y"], x["near"], (x[f"peer_{k}"] for k in range(len(ordered))))
            check(delta.ndim == 2 and delta.shape[1] == 2*len(ordered) and
                  np.isfinite(delta).all(), "paired losses")
            check(all(len(delta) == inventory[dataset, split, model][1] for model in ordered),
                  "unexpected test size")
            for j, rule in enumerate(GROUPS):
                members = x[rule.lower()]
                check(members.shape == (len(delta),) and members.dtype.kind in "iuU", "group labels")
                ix = np.unique(members, return_inverse=True)[1].ravel()
                sums = [np.bincount(ix, weights=col) for col in delta.T]
                output[f"x{i}_{j}"] = np.column_stack([np.bincount(ix)] + sums)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workbook", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = build(args.workbook, args.directory)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **data)
    print(f"Wrote {len(data)} grouped matrices. Keep this file private.")
