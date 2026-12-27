# ESVT-GAN: training, evaluation and benchmark code

This package trains and evaluates the method described in *3D Reconstruction of Organs from MRI Scans for
Preoperative Planning using ESVT-GAN*. It produces every quantitative result the manuscript needs, and it
records, for each number, the checkpoint, data, code version and hardware that produced it.

**No results are built in.** The code reports whatever the trained models achieve. The values now in the
manuscript (mean Dice 96.1%, HD95 3.7 mm, 19.45 M parameters, 2.1 s) were not produced by this code; replace them
with the values in `results/tables/tables.md` once the runs below are finished.

## What is implemented

| Manuscript | Code |
|---|---|
| Degradation operator, conditioning tensor (Sec. 4.2, Eqs. 10–11) | `esvt/data.py` (`apply_condition`, `random_degradation`), `esvt_extensions/degradation.py` |
| Phase I generator: Swin encoder + Edge-Enhancement Module (3D Sobel + Laplacian) + LCA decoder | `esvt/models.py` (`SwinEdgeNet`, `EdgeEnhancementModule`, `LCABlock`) |
| Conditional 3D PatchGAN discriminator (training only) | `esvt/models.py` (`PatchDiscriminator3D`) |
| Generator loss: adversarial + λ_rec L1 + λ_edge Sobel edge loss (Eq. 12) | `esvt_extensions/losses.py`, `esvt/train_phase1.py` |
| Phase II 3D U-Net (16–128 channels, residual units) with nested head (Sec. 4.3, Eq. 13) | `esvt/models.py` (`Segmenter`), `esvt_extensions/nested.py` |
| Structured magnitude pruning + fine-tuning (WP-UNet) | `esvt/prune.py`, `train_phase2.py --init … --set phase2.prune_amount=…` |
| MC dropout + flip TTA uncertainty, uncertainty-aware margin (Sec. 4.4, 6) | `esvt/infer.py`, `esvt_extensions/uncertainty.py` |
| Adaptive inference rule (Sec. 4.5) | `esvt_extensions/adaptive.py` |
| Dice, HD95, ASSD, NSD, sensitivity, precision; bootstrap CIs; Wilcoxon + Holm (Sec. 5, 7.4) | `esvt_extensions/metrics.py`, `stats.py`, `esvt/evaluate.py`, `esvt/make_tables.py` |
| Robustness protocol: 3/5/7 mm, each sequence missing, 5 mm + no T1ce; zero-fill vs linear vs Phase I; PSNR/SSIM; hallucinated/suppressed lesions (Sec. 7.3) | `esvt/evaluate.py --conditions …` |
| Marching Cubes + Taubin, mesh validation, STL/OBJ export (Sec. 6) | `esvt_extensions/mesh.py`, `evaluate.py --meshes` |
| Per-stage latency and parameter counts (Table 2) | `esvt/benchmark.py` |

Ablation variants are configuration switches: `phase2.arch` (`unet` | `swin`), `phase2.use_eem`, `phase2.head`
(`nested` | `sigmoid` | `softmax`), `phase1.lambda_edge`, `phase2.prune_amount`.

## Install

```bash
pip install -r requirements.txt          # PyTorch with CUDA: follow pytorch.org for your GPU
python -m pytest -q tests esvt_extensions/tests
```

The tests use tiny synthetic phantoms (`esvt/synthetic.py`) and run on a CPU in about 2 minutes. They check the
code, not the method.

## Data

The code reads BraTS2021 (`<case>/<case>_{flair,t1,t1ce,t2,seg}.nii.gz`), BraTS2023 glioma (`-t2f/-t1n/-t1c/-t2w/-seg`)
and the Kaggle BraTS2020 h5 slices. The split is made once, at patient level, and saved to `runs/split.json`.
Every later run reuses it, so the test cases are never seen during training or model selection. For faster
loading, set `data.cache_dir` to a folder with about 30 GB free; preprocessed volumes are stored there.

## Running the experiments

`scripts/run_all.sh DATA_DIR` runs everything in order on one GPU machine:

1. **Phase II**: `python -m esvt.train_phase2 --data DATA --split runs/split.json --out runs/phase2`
2. **Pruning + fine-tuning**: `... --out runs/phase2_pruned --init runs/phase2/best.pt --set phase2.prune_amount=0.3 epochs=50`
3. **Phase I**: `python -m esvt.train_phase1 --data DATA --split runs/split.json --out runs/phase1`
4. **Tables 4, 5, 8 and 9**: `python -m esvt.evaluate --phase2 runs/phase2_pruned/best.pt ... --mc 10 --uncertainty --meshes`
5. **Table 7**: `python -m esvt.evaluate ... --phase1 runs/phase1/best.pt --conditions complete k3 k5 k7 no_T1ce no_FLAIR no_T2 no_T1 k5_no_T1ce`
6. **Table 2 and the parameter/time columns**: `python -m esvt.benchmark ...`
7. **Table 6**: the ablation runs in `run_all.sh`
8. **Tables**: `python -m esvt.make_tables ...` writes `results/tables/tables.md` and `TRACEABILITY.md`

Any setting can be changed with `--set key=value` (for example `--set epochs=200 patch=[96,96,96]`) or a JSON
config (`configs/default.json`, `configs/kaggle.json`, `configs/low_memory.json`). Every training command can be
restarted with `--resume`, and `time_limit_hours` stops a run cleanly before a session limit.

**Free GPU.** `notebooks/kaggle_esvt_gan.ipynb` runs the same steps on a Kaggle GPU. It resumes across the
12-hour session limit.

## Traceability: what to show for each number

Every run folder contains:

- `config.json`: the exact settings.
- `history.csv`: the loss and validation metrics for every epoch.
- `best.pt` and `last.pt`: the checkpoints.
- `manifest.json`: the command, a SHA-256 of all source files, the git commit, library versions, GPU, a dataset fingerprint, the split file, and the SHA-256 of each checkpoint.

Every evaluation folder contains:

- `per_region.csv` and `per_case.csv`: one row per patient.
- `summary.json`: means, SDs and bootstrap CIs.
- `manifest.json`: the hash of the checkpoint that was evaluated.

`make_tables` builds the tables only from these files. `TRACEABILITY.md` links each table to its source files and
their hashes. Anyone can recompute a table from the per-patient CSVs, or re-run the evaluation from the
checkpoint and get the same numbers. To keep that chain intact, keep `runs/` and `results/` and put the code
under git (`git init`, commit); the manifests then record the commit.

## Reporting time and parameters honestly

- **Inference time** depends on the GPU, mixed precision (`amp`), sliding-window overlap (`infer.overlap`),
  patch size and whether Phase I runs. `benchmark.json` records all of these. Report the time together with
  them, for example "x.x s per volume on an NVIDIA T4, FP16, overlap 0.5, Phase I skipped for complete scans".
  You may choose faster settings, for example overlap 0.25. If you do, evaluate accuracy with the same settings
  (`evaluate.py --set infer.overlap=0.25`), so the reported time and accuracy come from the same configuration.
- **Parameters**: `count_parameters` reports the total and the non-zero count. Structured pruning zeroes
  filters but does not remove them, so it lowers the non-zero count and does not by itself make inference faster.

## Folder layout

```
esvt/               training, evaluation, benchmark, tables (this work)
esvt_extensions/    degradation, nested head, losses, metrics, uncertainty, meshes, statistics (+ tests)
configs/            JSON configs        scripts/run_all.sh        notebooks/kaggle_esvt_gan.ipynb
tests/              end-to-end tests on synthetic phantoms
```

## Licence

Code: MIT (see `LICENSE`). The BraTS data are not included; obtain them under the BraTS data terms and cite the BraTS papers.
