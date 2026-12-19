#!/bin/bash
set -euo pipefail
ROOT=/volume1/thomas/ai_models/mongreldb-neural-memory
EXP="$ROOT/runs/mindfall/manifests/_p2_git_export"
UIDGID="$(id -u):$(id -g)"

mkdir -p "$EXP" \
  "$ROOT/runs/mindfall/manifests/p2_contrastive_v1" \
  "$ROOT/runs/mindfall/manifests/p2_approach1_sft_v1" \
  "$ROOT/runs/mindfall/manifests/p2_locked_eval_v1"

if [ ! -f "$EXP/snapshots_meta.jsonl" ]; then
  echo "=== STEP 1/5: Git Export ==="
  docker run --rm --user "$UIDGID" \
    -v "$ROOT/repos/commercial:/repos:ro" \
    -v /volume1/thomas/ai_models/google-deepmind__formal-papers:/formal-papers:ro \
    -v "$ROOT/scripts:/scripts:ro" \
    -v "$EXP:/exp" \
    --entrypoint /bin/sh alpine/git:latest /scripts/build_p2_git_export.sh
else
  echo "=== STEP 1/5: Reusing existing _p2_git_export ==="
fi

echo "=== STEP 2/5: Build p2_contrastive_v1 ==="
bash "$ROOT/scripts/build_p2_contrastive.sh"

echo "=== STEP 3/5: Build p2_approach1_sft_v1 ==="
bash "$ROOT/scripts/build_p2_approach1_sft.sh"

echo "=== STEP 4/5: Build p2_locked_eval_v1 ==="
bash "$ROOT/scripts/build_p2_locked_eval.sh"

echo "=== STEP 5/5: Cross-Bundle Anti-Leakage & SHA-256 Audit ==="
docker run --rm --user "$UIDGID" \
  -v "$ROOT/datasets:/work/datasets:ro" \
  -v "$ROOT/runs/mindfall/manifests:/work/runs/mindfall/manifests:ro" \
  -v "$ROOT/scripts:/scripts:ro" \
  -e PYTHONPATH=/scripts \
  mongrel-hydrator:py312 \
  python3 -u /scripts/audit_p2_bundles.py

rm -rf "$EXP"
echo "ALL_P2_BUNDLES_COMPLETE"
