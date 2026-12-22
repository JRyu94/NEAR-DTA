"""Check and assemble private study kernels and geometry predictions in roster order."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from prepare_panel import save
from partitions import MODES

# CHECKS holds content hashes over sorted field names, shapes, dtypes and
# uncompressed C-order bytes. Recompressing an NPZ cannot change this digest.
CHECKS = {'davis': {'parts': {'circular': 'f3a4a24604c68898c4cce00435dd716da4c34f9da5f66b0b882f70c1b9231509',
                     'domain': '767e0984ac990ba331ccb1d59b951709dce471d653df01b172e8b1715860415d',
                     'extra_ligand': 'fa996e120bc64ee5a559e087069192e64a73d230e2cb2a46f42b57ff58631c01',
                     'extra_target': 'dea7e3741ba41b220967d41d26daf4e2d9562aafd7eb31fcacfe38c75aed6b9d',
                     'geometry': 'd4f4b19cfa1d516fc8099fb9735acd0bf70aa66adbec11692cab2020bd4190d1',
                     'kd': '63b649cff277ba82e102807284db3727b41dfe33fcc37a8dd75e12c49d38ec50',
                     'pharmacophore': 'cc628364398b6439a0d24b2aaaf7a9fca9109d1221f1ed5ae0425919610f9dd2',
                     'pocket': 'fa6eeafdd2fd02e10bda901fd69b36cca808549a5e19f9b3229bc1d48ea5d919',
                     'topology': '14a56aed109b33045dd0897bb634ca73f352fded45fc4dfc9b109c7427c43496'},
           'roles': {'cold_both': '52315aced70be3b4cb650641ee135d6a297393962b470aa0fb5e0a7196f31f01',
                     'cold_drug': '01ba4bd237216d639543de319d916f78077daa681a3a510ed6989753bb9ce028',
                     'cold_target': '5d2dbb84379065a92d2a3a5d7945b7b7cd9434496ec6e095933ebc603894f817',
                     'warm': '898818e83f89da30f5fb4a5c39b691ad4515fce710546f8ba8d96b8049b332e8'},
           'roster': '5ee18f55a21031fe387143f0c8ba698a0aaaf63f0c140e5bac22261ad47e6352'},
 'kiba': {'parts': {'chem': '73a189bd0104dc9b4cab1ff0fd6a12abf0030e4a774fb945eeb689949c8d365b',
                    'circular': '1295df76ece36afde1fbe0b039629850c88c1288b5b4b9670fd5dd0537141156',
                    'cold_both': 'f83927faf42c4ef0346bcbee2e83edde9ea09c7b8f1ca87173462a8b826a913b',
                    'cold_drug': '982cbbb5fc7808f37c2aad0cf5859a6dc0757b96642fe81d31ab3c8aab6ea1a0',
                    'cold_target': '0aa031a1044f458ff4bfb15044390f42c4e587d31f75fdf390d5cfe51e4b88ad',
                    'domain': '136fc3d40f685000912a48456375f4f997b8fed71235cf24b7843ad8b470d5f4',
                    'extra_ligand': '59b817901b534ba38946785bf4ba72533f482848e36b945e45c72bde52c182aa',
                    'extra_target': 'c121031674c9f116c336352dca38e57a83293da57e27caaf6b7c5005f5988e4b',
                    'geometry': '7c3f801a2b22f7c5580dc4b3a4af74f775222f1413dc88690058d6c9d76b6537',
                    'kd': '56dbfbaa229fe571aaa26bd892ac32003285a8438ded1aa1c2f2a873ff31b40c',
                    'pharmacophore': 'b4549492c0deb3a945f9815bbd0020fdc6d62fd0cdac651c18422ab886f22e16',
                    'pocket': 'b8a4d977138b097c39df81c4feb6f8da2359e4b06314d7419b3cd19c8aba2439',
                    'topology': '7c74d33dbfbc5e0abce4583a87fd800743e2728065d0874d469f7172c5afb14e',
                    'warm': '1684f7bfd44e432690ed15d733892fe5cea726ea97849eaffe74968c019510c6'},
          'roles': {'cold_both': 'b4e2d11a3704fc547b68f669e8657fd376f410462ce1cee859562ab0166e1222',
                    'cold_drug': 'cc16ba2eb69c5099aa6ce7eb00039ae0e60ae9f5ae24c45a190ab439526968d6',
                    'cold_target': 'f1ef43c8ef41aa6d1403ac01c9ebc0f3f47d1ffe8db404d3b1079728e977ee5a',
                    'warm': '503179d4cbdce3ecdf8b997d45989be8e317bb67866cc6b39aa3872511da476d'},
          'roster': 'db00a87f36b2e2e8dfda422d230ac9d35a9cd092484e3eae23dfd5d629c3bcaf'},
 'metz': {'parts': {'circular': 'b68975653025fc4ac5bb599e6873b18f664f6ecf4a2c29f4d21b18f8bbb48287',
                    'domain': '65b1149ea28b4e1da9650207f15bef84d2fbe5c9407370e390b828cfae3f0371',
                    'extra_ligand': '64f9d0c7258358a6d8974a1721d23ef142e51484ebabd0bb0c7d5e2ca36e4a8b',
                    'extra_target': 'cf6bfede1892e7bb159d86ebdf07cef891c9f5fc1c74b4dd1bafb113eb99d672',
                    'geometry': 'ff2048005ff332a39fdb6aab75828a5da0e5880697ed7c1837b29e1f30b36b1e',
                    'kd': '916ec7b1a5995f974e971a23c1531e3e934cd07f488c5657e80e2014bdf35b08',
                    'pharmacophore': 'f3c5c51f2b1c9769df90d6139e333d1a83fe3d01c9bdbe4a26b752204472903c',
                    'pocket': '2ed951099fff2151de5d9f02b12893ed9442ebbd0041755d2c21946bea4beecb',
                    'topology': 'cbe74925fe431f46528d99df0a146f5d6b459173990594c030f14cd41249e8a8'},
          'roles': {'cold_both': '32e6a0be0eb27727ac5139ae985ab3cd9d9990efa8ec7a7bb8b8f63f697c206c',
                    'cold_drug': '6882b8fe9359ac541549284b424735ab0cc6b199ce4a452142fcdbe24349fdda',
                    'cold_target': 'c4effd195044d521dc3308ed9c5c1c8966c7a706e3b5b3a87366024675a4aa94',
                    'warm': 'a32d62f9ab01b9aec52a52cd9cf7406a9536ab4080b2b8825fc252e24b30be7a'},
          'roster': '19e14a0628ecf059f2fb53e28a81982f1bad981f21523bc5dccf1997a574802e'}}


def digest(arrays):
    h = sha256()
    for key, a in sorted(arrays.items()):
        if a.dtype.kind not in "Uifu":
            raise ValueError("Unexpected dtype")
        h.update(json.dumps([key, a.shape, a.dtype.str], separators=(",", ":")).encode())
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def read(path, expected):
    with np.load(path, allow_pickle=False) as record:
        fields = dict(record)
    if digest(fields) != expected:
        raise ValueError(f"Study data identity mismatch for {path.name}")
    return fields


def collect(panel, directory, roster, roles):
    """Check private study caches and detach numeric fields from source identities."""
    def load(name):
        with np.load(directory / (name + ".npz"), allow_pickle=False) as f:
            for key in ("drugs", "targets"):
                if key in f.files:
                    np.testing.assert_array_equal(f[key], roster[key])
            return dict(f)

    extra = load("extra")
    shared = dict(extra_ligand=extra["ligand"], extra_target=extra["target"])
    parts = {}
    if panel == "kiba":
        shared.update(kd=load("drug")["kernel"], geometry=load("geometry")["geometry"])
        target, ligand = load("target"), load("ligand")
        shared.update(domain=target["domain"], pocket=target["pocket"])
        for mode in MODES:
            parts[mode] = {}
            for role in ("valid", "test"):
                src = load(mode + "_" + role)
                if set(src) != {"drug","target","prediction"}:
                    raise ValueError("Predecessor must contain only IDs and predictions")
                for axis, key in (("d", "drug"), ("t", "target")):
                    indices = roles[mode][role + "_" + axis]
                    np.testing.assert_array_equal(src[key], roster[key + "s"][indices])
                parts[mode][role] = src["prediction"]
    else:
        ligand = load("panel")
        shared.update({k: ligand[k] for k in ("geometry", "domain", "pocket", "kd")})
    shared.update({k: ligand[k] for k in ("circular","topology","pharmacophore")})
    # Each numeric file stays well below hosting limits, even without compression.
    parts.update({k: {k: a} for k, a in shared.items()})
    return parts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("davis", "kiba", "metz"))
    p.add_argument("prepared", type=Path, help="Output of prepare_panel.py, original cohort")
    p.add_argument("cache", type=Path, help="Directory of study-derived numeric files")
    p.add_argument("--from-archive", type=Path, help="Create a fresh numeric cache from private inputs")
    args = p.parse_args()
    checks = CHECKS[args.panel]
    roster = read(args.prepared/"roster.npz", checks["roster"])
    roles = {m: read(args.prepared/m/"roles.npz", checks["roles"][m]) for m in MODES}
    expected = {k:v for k,v in checks["parts"].items() if k != "chem"}
    if args.from_archive:
        parts = collect(args.panel, args.from_archive, roster, roles)
        if {k: digest(v) for k,v in parts.items()} != expected:
            raise ValueError("Unrecognized study kernels or precursor vectors")
        args.cache.mkdir(parents=True, exist_ok=False)
        for k, arrays in parts.items():
            save(args.cache/(k+".npz"), **arrays)
    parts = {k: read(args.cache/(k+".npz"), h) for k,h in expected.items()}
    if args.panel == "kiba":
        from build_features import fingerprints
        parts["chem"] = fingerprints(roster["drugs"].tolist())
        if digest(parts["chem"]) != checks["parts"]["chem"]:
            raise ValueError("Recomputed KIBA fingerprints differ from the archived features")
    features = {k: v[k] for k,v in parts.items() if k not in (*MODES, "chem")}
    for mode in MODES:
        dest = args.prepared/mode
        if args.panel == "kiba":
            z = {k: roles[mode][k] for k in ("valid_d", "valid_t", "test_d", "test_t")}
            if mode in ("warm", "cold_drug"):
                z.update(parts["chem"])
            save(dest/"kiba.npz", **parts[mode], **z)
        save(dest/"features.npz", **roster, **features)
        print(args.panel, mode, "assembled")


if __name__ == "__main__":
    main()
