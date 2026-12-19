#!/bin/bash
set -euo pipefail
ROOT=/volume1/thomas/ai_models/mongreldb-neural-memory
EXP="$ROOT/runs/mindfall/manifests/_p2_git_export"
OUT="$ROOT/runs/mindfall/manifests/p2_approach1_sft_v1"
UIDGID="$(id -u):$(id -g)"

mkdir -p "$EXP" "$OUT"

if [ ! -f "$EXP/snapshots_meta.jsonl" ]; then
  docker run --rm --user "$UIDGID" \
    -v "$ROOT/repos/commercial:/repos:ro" \
    -v /volume1/thomas/ai_models/google-deepmind__formal-papers:/formal-papers:ro \
    -v "$ROOT/scripts:/scripts:ro" \
    -v "$EXP:/exp" \
    --entrypoint /bin/sh alpine/git:latest /scripts/build_p2_git_export.sh
fi

docker run --rm --user "$UIDGID" \
  -v "$ROOT/datasets:/work/datasets:ro" \
  -v "$ROOT/runs/mindfall/manifests/p1_v1:/work/runs/mindfall/manifests/p1_v1:ro" \
  -v "$EXP:/work/runs/mindfall/manifests/_p2_git_export:ro" \
  -v "$OUT:/work/runs/mindfall/manifests/p2_approach1_sft_v1" \
  -v "$ROOT/scripts:/scripts:ro" \
  -e PYTHONPATH=/scripts \
  mongrel-hydrator:py312 \
  python3 -u /scripts/build_p2_approach1_sft.py

ls -lh "$OUT"
