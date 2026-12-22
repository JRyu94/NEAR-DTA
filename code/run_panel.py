"""Show or run the NEAR-DTA study commands locally. Default is a dry run."""
import argparse
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parent
PROJECT = CODE.parent
PANELS = ("davis", "kiba", "metz")
MODES = ("warm", "cold_drug", "cold_target", "cold_both")
SEEDS = (20261204, 20261205, 20261206)
STAGES = ("prepare", "ligands", "proteins", "precursor", "assemble", "check", "fit", "score")


def commands(work, panel, ligand_python, device):
    """All model commands have separate processes. Only score receives test responses."""
    main = sys.executable
    prep = work / "prepared" / panel
    cache = work / "cache" / panel
    proteins = work / "proteins" / panel
    yield "prepare", [main, "-B", CODE / "prepare_panel.py", panel, work / "sources", prep]
    yield "ligands", [ligand_python, "-B", CODE / "ligand_rebuild.py", prep, cache]
    yield "proteins", [main, "-B", PROJECT / "protein/prepare_sources.py", panel, work / "sources",
                       prep, proteins, "--structures", work / "structures", "--weights", work / "weights",
                       "--device", device]
    yield "proteins", [main, "-B", CODE / "protein_rebuild.py", panel, prep, proteins, cache]
    if panel == "kiba":
        yield "precursor", [main, "-B", CODE / "kiba_precursor.py", prep, proteins,
                            work / "conformers" / panel, cache, "--mode", "all", "--device", device]
    yield "assemble", [main, "-B", CODE / "assemble_study.py", panel, prep, cache, "--rebuilt"]
    for mode in MODES:
        yield "check", [main, "-B", CODE / "fit_prepared.py", panel, mode, prep / mode]
    for stage in ("fit", "score"):
        for mode in MODES:
            for seed in SEEDS:
                out = work / "fits" / panel / f"{mode}-{seed}.npz"
                if stage == "fit":
                    yield stage, [main, "-B", CODE / "fit_prepared.py", panel, mode, prep / mode,
                                  "--seed", str(seed), "--output", out]
                else:
                    yield stage, [main, "-B", CODE / "score.py", out, prep / "evaluation" / f"{mode}.npz"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path, help="Private root containing sources, structures and weights")
    cli.add_argument("panel", choices=PANELS)
    cli.add_argument("--ligand-python", type=Path, help="Python 3.12 with requirements-ligands.txt")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                     help="ESM and KIBA precursor device. The final estimator runs on CPU.")
    cli.add_argument("--stage", action="append", choices=STAGES, help="Repeat to select stages")
    cli.add_argument("--execute", action="store_true", help="Run selected stages. Default prints commands.")
    args = cli.parse_args()
    work = args.work.resolve()
    if work.is_relative_to(PROJECT):
        cli.error("Choose a work directory outside this repository")
    stages = args.stage or STAGES
    if args.stage and "precursor" in stages and args.panel != "kiba":
        cli.error("Only KIBA needs a precursor")
    if "ligands" in stages and not args.ligand_python:
        cli.error("Specify --ligand-python for the 2D kernels")
    for stage, command in commands(work, args.panel, args.ligand_python, args.device):
        if stage not in stages:
            continue
        print(f"[{stage}]", subprocess.list2cmdline(list(map(str, command))), flush=True)
        if args.execute:
            if stage == "fit":
                (work / "fits" / args.panel).mkdir(parents=True, exist_ok=True)
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
