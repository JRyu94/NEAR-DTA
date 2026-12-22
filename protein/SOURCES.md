# Protein inputs from public sources

Run these commands from the repository root in the training environment.
Use a private directory outside the checkout for all downloads and generated tensors.
The example uses KIBA. Substitute `davis` or `metz` for the other panels.
Reuse existing downloads and prepared rosters when available.

```sh
python -m pip install -r protein/requirements-protein.txt
python -B code/fetch_inputs.py ../work panels --panel kiba
python -B code/fetch_inputs.py ../work structures --panel kiba
python -B code/fetch_inputs.py ../work esm
python -B code/prepare_panel.py kiba ../work/sources ../work/prepared/kiba
python -B protein/prepare_sources.py kiba ../work/sources ../work/prepared/kiba ../work/proteins/kiba --structures ../work/structures --weights ../work/weights
```

The last command expects a new output directory. It defaults to CPU and two
PyTorch threads. Use `--device cuda` with a compatible PyTorch installation
for GPU inference. No fitting or evaluation labels enter this stage.
The download helper checks existing files by SHA-256 and can be rerun after
a transfer failure. Allow several GB of disk space for weights and residue
tensors. The full panel can take considerable time on CPU.

## Structural inputs

[structures.csv](structures.csv) lists the source URLs and SHA-256 digests
for the [1ATP reference](https://www.rcsb.org/structure/1ATP) and 277
[AlphaFold DB](https://alphafold.ebi.ac.uk/) version 6 models. The sequence
digest is for the uppercase sequence without a header or a trailing newline.
The `panels` column includes reference anchors. A listed model may be used only
as an anchor in a given panel. The metadata fixes the study's structure
selection so reproducing a run does not depend on a live gene-name lookup.
It contains no coordinates, embeddings, affinities or fitted predictions.

The study screened the original Davis and KIBA sequences for exact coordinate
matches and compatible assay aliases. It checked the kinase sequence window
and required an alignable ATP region. The current reconstruction takes the
selected AlphaFold accessions from the source list and verifies their original
PDB files and C-alpha sequences. It does not repeat the original accession
search. Davis uses the original protein names by index with the curated
sequences. Unresolved phosphorylation or a substitution inconsistent with
the sequence disables the mapped pocket for that assay. For example, ABL1p
uses a proxy even though the ABL1 reference remains available. Metz reuses
verified exact sequence matches from the Davis and KIBA sources.

| Panel | Target sequences | Mapped pockets | Proxies |
|---|---:|---:|---:|
| Davis | 433 | 195 | 238 |
| KIBA | 229 | 178 | 51 |
| Metz | 170 | 113 | 57 |

The KIBA roster includes one unmeasured dictionary entry. It stays in the
feature matrices. The original training roles use 228 measured targets.

[map_pocket.py](map_pocket.py) aligns chain E of 1ATP to chain A of each
model with local BLOSUM62 alignment. It uses 512 deterministic eight-residue
samples and up to four rounds of C-alpha trimming at 3.5 Å. It transfers ATP
coordinates and the positions of reference residues 120 and 185. Residues
are assigned once in priority order.

1. The core contains residues within 6 Å of transferred ATP.
2. The extension adds residues within 8 Å of the midpoint between the
   heavy-atom centroids of the two mapped residues.
3. The shell adds the remaining residues within 10 Å of transferred ATP.

All three distance tests use residue heavy atoms. For mapped proteins the
script stores positions in the input sequence, C-alpha coordinates, pLDDT
divided by 100, region labels and the 48 scalar features used by the
[KIBA precursor](../code/KIBA_PRECURSOR.md). Those features include residue
identity, chemical classes and properties, distance to the ATP centroid,
backbone and side-chain angle terms, charge and a charge-over-distance term.
Unmapped proteins have no fabricated atom coordinates. The target kernel
uses a weighted combination of ABL1, CDK2 and AKT1 histograms for them.
The mapping represents predicted structural context. It does not establish
an experimental construct, pose or physical contact.

## Residue embeddings and output

The frozen [ESM-2 checkpoint](https://huggingface.co/facebook/esm2_t33_650M_UR50D/tree/08e4846e537177426273712802403f7ba8261b6c)
is loaded from the verified local files in evaluation mode. The script
checks token identities, removes special tokens and averages overlapping
final-layer outputs with windows of 1,000 residues and stride 872.
Each sequence has one float32 vector of length 1,280 per residue. Device
and library differences can affect the last digits of these representations.

`manifest.json` maps targets and anchors to local NPZ files and records
the file checksums. Keep the manifest and records together. Pass this
directory to the [kernel and training workflow](../code/REPRODUCE.md).
The same records feed the KIBA precursor. No historical numerical cache is
required to generate these inputs.

## Verification

```sh
python -B protein/test_sources.py
python -B protein/test_sources.py --work ../work
python -B protein/test_sources.py --work ../work --real-esm
```

The first command runs offline metadata and window checks. The next two
require all three prepared rosters, their source files, 1ATP and the three
anchor PDBs. They verify the pocket counts in the source plan and exercise
the three anchor structures, a proxy and a corrupted record. The second
uses synthetic tokens. The third runs frozen ESM on those four proteins
and passes the records through the KIBA training input reader. None of the
checks retrains a model.
