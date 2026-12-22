# Train the KIBA geometry precursor

KIBA uses a supervised prediction from a separate model as one of its inputs.
Each setting has its own independently initialized model. The final NEAR-DTA
fits reuse that setting's validation and test prediction vectors across seeds.
Davis and Metz do not run this step.

## Run

Use the [training environment](requirements-engine.txt) from the repository
root. Follow the [reproduction guide](REPRODUCE.md) for the original KIBA
roles and [protein preparation](../protein/SOURCES.md). Substitute local paths
outside the checkout for all four directories in the example.

```sh
python -B code/kiba_precursor_test.py
python -B code/prepare_conformers.py ../work/prepared/kiba ../work/conformers/kiba --workers 1
python -B code/kiba_precursor.py ../work/prepared/kiba ../work/proteins/kiba ../work/conformers/kiba ../work/cache/kiba --mode all --device cpu
```

The first command is a synthetic two-epoch check. The second command prepares
the full ligand roster and is optional. The trainer creates missing entries
as needed. The last command runs **four complete 200-epoch fits** sequentially.
For a single fit, replace `all` with `warm`, `cold_drug`, `cold_target` or
`cold_both`. A CUDA-enabled PyTorch installation supports `--device cuda` on
the current visible device. The original study used GPU training. Full CPU
retraining can take considerably longer.

1. `../work/prepared/kiba` contains `roster.npz` and the original per-setting
   `roles.npz` files. Their content hashes must match the reference cohort.
   The trainer reads training and validation responses, plus the ordered test
   drug and target indices. Test responses stay in the separate evaluation
   directory and are never passed to the trainer.
2. `../work/proteins/kiba/manifest.json` associates target IDs with relative NPZ
   paths in its `targets` dictionary. Each record provides `sequence` and
   `tokens` (one 1,280-dimensional vector per residue). A mapped pocket also
   provides `scalar`, `region`, `confidence`, `residue_index` and `ca`.
   The reference run used 178 mapped pockets among the 228 observed targets.
   A warning and the receipt flag `reference_pocket_set=false` identify a
   different set of mapped targets. The pocket set alone cannot establish
   equality of coordinates, residue features or token values.
3. `../work/conformers/kiba` is a local [ligand cache](prepare_conformers.py) used
   for all settings. The 2D graph remains available when a ligand lacks
   eligible 3D pharmacophore triplets.
4. `../work/cache/kiba` can already contain the nine similarity matrices. The trainer
   writes `SETTING.npz` with two ordered float64 prediction vectors,
   `valid` and `test`, and `SETTING.precursor.json` with the input and
   prediction hashes, software versions, configuration and selected epoch.
   It refuses to overwrite either file. After an interruption, launch only
   the missing settings. Each unfinished fit starts at epoch one.

## Training and selection

The [v3 model](precursor/readout.py) adds an atom-environment and
pocket-residue readout to the [geometry network](precursor/training_batch.py).
The study used this same v3 architecture for all four precursor vectors.
Its parameters are fitted on training responses standardized with the training
mean and population standard deviation. Mini-batches group examples by target.
The [batcher](precursor/batches.py) starts a new batch before adding a further
pair would exceed 64 pairs, 18,000 triplets or 5,500 distinct arms.

The seed is 20261203. AdamW uses weight decay 0.01, global gradient clipping at
1.0 and a five-epoch warmup to 0.0003 followed by cosine decay to 10% of the
peak learning rate. At each epoch, native-scale validation errors are averaged
within nonchiral Bemis–Murcko scaffolds and then across scaffolds with equal
weight. Each acyclic compound forms its own group. The earliest epoch at the
minimum validation scaffold MSE supplies the two prediction vectors. Validation
predictions therefore reflect checkpoint selection and are not out-of-fold
training predictions.

Use the assembly instructions in [REPRODUCE.md](REPRODUCE.md) after all four
fits. Changing hardware, floating-point kernels, structural inputs or RDKit
can change the numerical predictions and the selected epoch. The smoke test
checks the training path, output schema, data separation and hashes. It does
not establish numerical agreement with four full historical fits.
