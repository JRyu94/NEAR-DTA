"""Validate the paired comparisons in NEAR-DTA Additional file 1."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import platform
import time
from zipfile import ZipFile
import numpy as np
import openpyxl

PANELS = ("Davis", "KIBA", "Metz")
SPLITS = ("warm", "cold-drug", "cold-target", "cold-both")
GROUPS = ("Connectivity", "Scaffold", "Sequence")
LOSSES = ("MSE", "MAE")
DRAWS, FAMILIES, SEED = 100000, 36, 20261220


def check(valid, reason):
    if not valid:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def keyed(sheet, number):
    rows = {}
    for row in sheet.iter_rows(min_row=9, values_only=True):
        key = row[1:1 + number]
        if key[0] not in PANELS:
            continue
        check(key[1] in SPLITS and key not in rows, f"unexpected key {key}")
        rows[key] = row[1 + number:]
    return rows


def draw_stats(matrix, i, j):
    """A draw uses identical group multiplicities for every error contrast."""
    g, width = matrix.shape
    theta = matrix[:, 1:].sum(axis=0) / matrix[:, 0].sum()
    rng = np.random.default_rng(np.random.SeedSequence([SEED, i, j]))
    effects = np.empty((DRAWS, width - 1))
    for start in range(0, DRAWS, 1024):
        n = min(DRAWS - start, 1024)
        ids = rng.integers(g, size=(n, g)) + g * np.arange(n)[:, None]
        weights = np.bincount(ids.ravel(), minlength=n * g).reshape(n, g)
        totals = weights.astype('float64') @ matrix
        effects[start:start + n] = totals[:, 1:] / totals[:, :1]
    se = effects.std(axis=0, ddof=1)
    check(np.all(se > 1e-14), "degenerate standard error")
    lo, hi = np.quantile(effects, [0.025, 0.975], axis=0)
    z = np.abs((effects - theta) / se).max(axis=1)
    critical = np.quantile(z, 1 - 0.05/FAMILIES, method="higher")
    return np.column_stack([theta, lo, hi, theta - se*critical,
                            theta + se*critical, se, np.full_like(se, critical)])


def run(book, inputs):
    start = time.monotonic()
    stamp = datetime.now(timezone.utc).isoformat()
    wb = openpyxl.load_workbook(book, read_only=True, data_only=True)
    try:
        peers = keyed(wb["Peer errors"], 3)
        data = keyed(wb["Peer intervals"], 5)
        summary = keyed(wb["Peer summary"], 2)
    finally:
        wb.close()
    counts = Counter(row[8] for row in peers.values())
    check(counts == {"Paired": 160, "Aggregate only": 4, "Later, descriptive": 8,
                     "Recovered, descriptive": 8},
          "comparison eligibility")
    check(len(data) == 960 and len(summary) == 12, "worksheet size")
    settings = [(panel, split) for panel in PANELS for split in SPLITS]
    observed = {}
    paired_leaders = mse_leads = both_leads = 0
    for cell in settings:
        primary = {key[2]: row for key, row in peers.items()
                   if key[:2] == cell and row[0] == "Primary"}
        leader = min(primary, key=lambda key: primary[key][3])
        check(leader == summary[cell][0], "leading comparator")
        eligible = sorted(k for k, row in primary.items() if row[8] == "Paired")
        for group in GROUPS:
            group_rows = []
            for model in eligible:
                e = primary[model]
                for k, metric in enumerate(LOSSES):
                    ix = (*cell, model, metric, group)
                    groups, share, delta, lo, hi, adj_lo, adj_hi, se, crit, scope = data[ix]
                    check(0 < groups <= e[1] and 0 < share <= 1, "group counts")
                    check(scope == ("Conditional" if groups >= 20 else "Descriptive"),
                          "scope")
                    check(se > 0 and crit > 0 and lo <= hi, "interval limits")
                    left, right, diff = e[2 + 3*k:5 + 3*k]
                    np.testing.assert_allclose([delta, diff, adj_lo, adj_hi],
                                               [left-right, left-right,
                                                delta-crit*se, delta+crit*se],
                                               rtol=1e-11, atol=1e-11)
                    group_rows.append([e[1], groups, share, delta, lo, hi, adj_lo,
                                       adj_hi, se, crit])
            observed[cell, group] = np.array(group_rows)
        if leader in eligible:
            paired_leaders += 1
            wins = [all(data[*cell, leader, metric, group][6] < 0 for group in GROUPS)
                    for metric in LOSSES]
            mse_leads += int(wins[0])
            both_leads += int(all(wins))
            labels = ["Yes" if x else "No" for x in wins]
        else:
            labels = ["Unavailable", "Unavailable"]
        check(list(summary[cell][-2:]) == labels, "leader summary")
    result = {"started_utc": stamp, "python": platform.python_version(),
              "numpy": np.__version__, "openpyxl": openpyxl.__version__,
              "verifier_sha256": digest(Path(__file__).read_bytes()),
              "workbook_sha256": digest(book.read_bytes()),
              "comparison_counts": dict(counts), "intervals": len(data),
              "settings_with_paired_primary_MSE_leader": paired_leaders,
              "settings_favoring_NEAR_all_groupings_MSE": mse_leads,
              "settings_favoring_NEAR_all_groupings_MSE_and_MAE": both_leads,
              "training": False, "bootstrap_recomputed": inputs is not None}
    if inputs is not None:
        if inputs.suffix.lower() == ".zip":
            with ZipFile(inputs) as z:
                raw = z.read("group_sums.npz")
        else:
            raw = inputs.read_bytes()
        maxerr = 0.
        with np.load(BytesIO(raw), allow_pickle=False) as arrays:
            check(len(arrays.files) == FAMILIES, "number of matrices")
            for i, cell in enumerate(settings):
                for j, group in enumerate(GROUPS):
                    mat = arrays[f"x{i}_{j}"]
                    ref = observed[cell, group]
                    check(mat.ndim == 2 and mat.shape[1] == 1+len(ref)
                          and np.isfinite(mat).all(), "matrix shape or values")
                    size = mat[:, 0]
                    check(np.all(size >= 1) and np.all(size == np.floor(size))
                          and np.all(size.sum() == ref[:, 0])
                          and np.all(len(size) == ref[:, 1]), "counts")
                    np.testing.assert_allclose(size.max()/size.sum(), ref[:, 2],
                                               rtol=0, atol=1e-11)
                    vals = draw_stats(mat, i, j)
                    np.testing.assert_allclose(vals, ref[:, 3:], atol=2e-10, rtol=1e-10)
                    maxerr = max(maxerr, float(np.abs(vals-ref[:, 3:]).max()))
        result.update(input_digest=digest(raw), draws_per_family=DRAWS, seed=SEED,
                      families=FAMILIES, max_abs_difference=maxerr)
    result.update(status="PASS", elapsed_seconds=round(time.monotonic()-start, 3),
                  finished_utc=datetime.now(timezone.utc).isoformat())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--group-sums", type=Path, help="Authorized aggregate NPZ or ZIP")
    parser.add_argument("--receipt", type=Path, help="Optional JSON verification output")
    args = parser.parse_args()
    outcome = json.dumps(run(args.workbook, args.group_sums), indent=2)
    if args.receipt:
        args.receipt.write_text(outcome + "\n", encoding="utf8")
    print(outcome)
