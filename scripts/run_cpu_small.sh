#!/usr/bin/env bash
# Small-scale ESVT-GAN run that fits on a laptop CPU overnight (25 BraTS cases, reduced patch sizes and epochs).
# Results are real but small-scale: they are NOT comparable with full BraTS2021 training on a GPU.
# Usage: PY=python bash scripts/run_cpu_small.sh DATA_DIR CACHE_DIR SPLIT_JSON
set -euo pipefail
DATA="$1"; CACHE="$2"; SPLIT="$3"
PY="${PY:-python}"
R=runs_cpu25; O=results_cpu25
mkdir -p $R $O
stamp() { echo "=== $(date '+%Y-%m-%d %H:%M:%S') $*"; }

COMMON="data.cache_dir=$CACHE num_workers=2 memory_cache=20 amp=false"
P2="patch=[96,96,96] cases_per_batch=2 samples_per_case=2 grad_accum=1 iters_per_epoch=40 val_every=5 patience=40"
P1="patch=[64,64,64] cases_per_batch=2 samples_per_case=1 grad_accum=1 iters_per_epoch=30 val_every=5 patience=100 max_val_cases=2"

stamp "Phase II training"
$PY -m esvt.train_phase2 --data "$DATA" --split "$SPLIT" --out $R/phase2 \
    --set $COMMON $P2 epochs=100 lr=0.001 lr_schedule=cosine time_limit_hours=5
stamp "Phase II pruning (30% of filters) + fine-tuning"
$PY -m esvt.train_phase2 --data "$DATA" --split "$SPLIT" --out $R/phase2_pruned --init $R/phase2/best.pt \
    --set $COMMON $P2 epochs=15 lr=0.0001 phase2.prune_amount=0.3 time_limit_hours=1
stamp "Phase I training"
$PY -m esvt.train_phase1 --data "$DATA" --split "$SPLIT" --out $R/phase1 \
    --set $COMMON $P1 epochs=20 lr=0.0002 time_limit_hours=3.5

stamp "Evaluation: complete scans, MC uncertainty, meshes"
$PY -m esvt.evaluate --phase2 $R/phase2_pruned/best.pt --split "$SPLIT" --data "$DATA" --out $O/final \
    --mc 10 --uncertainty --meshes
$PY -m esvt.evaluate --phase2 $R/phase2/best.pt --split "$SPLIT" --data "$DATA" --out $O/unpruned
$PY -m esvt.evaluate --phase2 $R/phase2_pruned/best.pt --split "$SPLIT" --data "$DATA" --out $O/pruned
stamp "Evaluation: robustness to incomplete MRI"
$PY -m esvt.evaluate --phase2 $R/phase2_pruned/best.pt --phase1 $R/phase1/best.pt --split "$SPLIT" --data "$DATA" \
    --out $O/robustness --conditions complete k3 k5 k7 no_T1ce no_FLAIR no_T2 no_T1 k5_no_T1ce
stamp "Benchmark"
$PY -m esvt.benchmark --phase2 $R/phase2_pruned/best.pt --phase1 $R/phase1/best.pt --split "$SPLIT" --data "$DATA" \
    --out $O/benchmark.json --cases 2 --repeats 3 --warmup 1 --mc 10
stamp "Tables"
$PY -m esvt.make_tables --final $O/final --robustness $O/robustness --benchmark $O/benchmark.json --out $O/tables \
    --ablation "Full model, unpruned=$O/unpruned" "ESVT-GAN (pruned)=$O/pruned"
stamp "Finished: $O/tables/tables.md"
