#!/usr/bin/env bash
# Full ESVT-GAN experiment sequence on one GPU machine. Every step writes a manifest; make_tables collects them.
# Usage: bash scripts/run_all.sh /path/to/BraTS2021_Training_Data [configs/default.json]
# Each training command can be re-run with --resume after an interruption.
set -euo pipefail
DATA="$1"
CFG="${2:-configs/default.json}"
R=runs
OUT=results
SPLIT=$R/split.json
mkdir -p $R $OUT

python -m pytest -q tests                                                   # check the code before spending GPU time

# ---- final model (manuscript Sections 4.2–4.3) -------------------------------------------------------------------
python -m esvt.train_phase2 --config $CFG --data "$DATA" --split $SPLIT --out $R/phase2
python -m esvt.train_phase2 --config $CFG --data "$DATA" --split $SPLIT --out $R/phase2_pruned \
    --init $R/phase2/best.pt --set phase2.prune_amount=0.3 epochs=50
python -m esvt.train_phase1 --config $CFG --data "$DATA" --split $SPLIT --out $R/phase1

# ---- Tables 4, 5, 8, 9: complete scans, MC uncertainty, meshes ---------------------------------------------------
python -m esvt.evaluate --phase2 $R/phase2_pruned/best.pt --split $SPLIT --data "$DATA" --out $OUT/final \
    --mc 10 --uncertainty --meshes
# ---- Table 7: robustness to incomplete MRI ------------------------------------------------------------------------
python -m esvt.evaluate --phase2 $R/phase2_pruned/best.pt --phase1 $R/phase1/best.pt --split $SPLIT --data "$DATA" \
    --out $OUT/robustness --conditions complete k3 k5 k7 no_T1ce no_FLAIR no_T2 no_T1 k5_no_T1ce
# ---- Table 2 and the parameter / time columns ----------------------------------------------------------------------
python -m esvt.benchmark --phase2 $R/phase2_pruned/best.pt --phase1 $R/phase1/best.pt --split $SPLIT --data "$DATA" \
    --out $OUT/benchmark.json --cases 5 --repeats 10 --mc 10 --cpu-phase2

# ---- Table 6: ablation (all variants on the same split) ------------------------------------------------------------
# NOTE: rows 1–3 of Table 6 describe a Swin backbone for Phase II, while Section 4.3 describes a 3D U-Net.
# Decide which backbone the paper uses and keep the ablation consistent with it.
python -m esvt.train_phase2 --config $CFG --data "$DATA" --split $SPLIT --out $R/abl_swin_softmax \
    --set phase2.arch=swin phase2.use_eem=false phase2.head=softmax
python -m esvt.train_phase2 --config $CFG --data "$DATA" --split $SPLIT --out $R/abl_swin_eem_softmax \
    --set phase2.arch=swin phase2.use_eem=true phase2.head=softmax
python -m esvt.train_phase2 --config $CFG --data "$DATA" --split $SPLIT --out $R/abl_swin_eem_nested \
    --set phase2.arch=swin phase2.use_eem=true phase2.head=nested
python -m esvt.train_phase1 --config $CFG --data "$DATA" --split $SPLIT --out $R/phase1_noedge --set phase1.lambda_edge=0
for v in abl_swin_softmax abl_swin_eem_softmax abl_swin_eem_nested; do
  python -m esvt.evaluate --phase2 $R/$v/best.pt --split $SPLIT --data "$DATA" --out $OUT/$v
done
python -m esvt.evaluate --phase2 $R/abl_swin_eem_nested/best.pt --phase1 $R/phase1_noedge/best.pt --force-phase1 \
    --split $SPLIT --data "$DATA" --out $OUT/abl_phase1_noedge
python -m esvt.evaluate --phase2 $R/abl_swin_eem_nested/best.pt --phase1 $R/phase1/best.pt --force-phase1 \
    --split $SPLIT --data "$DATA" --out $OUT/abl_phase1_edge
python -m esvt.evaluate --phase2 $R/phase2/best.pt --split $SPLIT --data "$DATA" --out $OUT/abl_unpruned
python -m esvt.evaluate --phase2 $R/phase2_pruned/best.pt --split $SPLIT --data "$DATA" --out $OUT/abl_pruned

python -m esvt.make_tables --final $OUT/final --robustness $OUT/robustness --benchmark $OUT/benchmark.json \
    --out $OUT/tables --ablation \
    "Swin backbone + softmax head=$OUT/abl_swin_softmax" \
    "+ Edge-Enhancement Module=$OUT/abl_swin_eem_softmax" \
    "+ nested region head=$OUT/abl_swin_eem_nested" \
    "+ Phase I completion (no edge loss)=$OUT/abl_phase1_noedge" \
    "+ edge-consistency loss=$OUT/abl_phase1_edge" \
    "Full model, unpruned=$OUT/abl_unpruned" \
    "ESVT-GAN (pruned)=$OUT/abl_pruned"
echo "Done: see $OUT/tables/tables.md and $OUT/tables/TRACEABILITY.md"
