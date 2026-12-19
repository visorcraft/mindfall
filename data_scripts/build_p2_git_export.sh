#!/bin/sh
# Export bounded, commercial-clean git snapshots & bi-temporal commit histories
# for Mindfall P2 manifests (p2_contrastive_v1, p2_approach1_sft_v1, p2_locked_eval_v1).
# Runs inside alpine/git:latest with :ro mounts on /repos (repos/commercial) and /formal-papers.
set -eu
export HOME=/tmp
git config --global --add safe.directory "*"

mkdir -p /exp/snapshots /exp/train_history /exp/eval_history

# Helper: export up to MAX_FILES source files from a bare repo at REF into DEST
export_snapshot() {
  repo_path="$1"
  ref="$2"
  name="$3"
  ext_re="$4"
  max_files="$5"
  dest="/exp/snapshots/${name}"
  mkdir -p "$dest"
  sha=$(git --git-dir="$repo_path" rev-parse "$ref")
  ts=$(git --git-dir="$repo_path" show -s --format=%ct "$sha")
  git --git-dir="$repo_path" ls-tree -r --name-only "$sha" \
    | grep -E "$ext_re" \
    | grep -Ev '(^\.|(^|/)(node_modules|vendor|dist|build|target|__pycache__|\.git|\.github|fixtures|testdata|snapshots)/)' \
    | head -n "$max_files" > "/tmp/files_${name}.txt" || true
  if [ -s "/tmp/files_${name}.txt" ]; then
    # Archive only the selected paths (BusyBox-compatible xargs -0 with shift 3)
    tr '\n' '\0' < "/tmp/files_${name}.txt" \
      | xargs -0 sh -c 'repo="$1"; sha="$2"; dest="$3"; shift 3; git --git-dir="$repo" archive "$sha" -- "$@" | tar -x -C "$dest"' _ "$repo_path" "$sha" "$dest"
  fi
  printf '{"name":"%s","repo":"%s","ref":"%s","sha":"%s","ts_sec":%s}\n' \
    "$name" "$(basename "$repo_path")" "$ref" "$sha" "$ts" >> /exp/snapshots_meta.jsonl
}

# Helper: export bi-temporal commit sequence BASE..HEAD with old & new file blobs
export_history() {
  repo_path="$1"
  base_ref="$2"
  head_ref="$3"
  name="$4"
  ext_re="$5"
  out_base="$6"
  max_commits="$7"
  dest="${out_base}/${name}"
  mkdir -p "${dest}/blobs"
  base_sha=$(git --git-dir="$repo_path" rev-parse "$base_ref")
  head_sha=$(git --git-dir="$repo_path" rev-parse "$head_ref")
  base_ts=$(git --git-dir="$repo_path" show -s --format=%ct "$base_sha")
  rm -f "${dest}/commits.jsonl"
  idx=0
  c_cnt=0
  for sha in $(git --git-dir="$repo_path" rev-list --reverse "${base_sha}..${head_sha}"); do
    c_cnt=$((c_cnt + 1))
    if [ "$c_cnt" -gt "$max_commits" ]; then
      break
    fi
    parent=$(git --git-dir="$repo_path" rev-parse "${sha}^" 2>/dev/null || echo "")
    if [ -z "$parent" ]; then continue; fi
    ts=$(git --git-dir="$repo_path" show -s --format=%ct "$sha")
    subj=$(git --git-dir="$repo_path" show -s --format=%s "$sha" | sed 's/\\/ /g; s/"/ /g' | tr '\n\r\t' '   ')
    files_json=""
    for p in $(git --git-dir="$repo_path" diff-tree --no-commit-id --name-only -r --diff-filter=M "$sha" | grep -E "$ext_re" | head -n 6 || true); do
      idx=$((idx + 1))
      old_bf="old_${idx}.txt"
      new_bf="new_${idx}.txt"
      if git --git-dir="$repo_path" show "${parent}:${p}" > "${dest}/blobs/${old_bf}" 2>/dev/null \
         && git --git-dir="$repo_path" show "${sha}:${p}" > "${dest}/blobs/${new_bf}" 2>/dev/null; then
        ep=$(printf '%s' "$p" | sed 's/"//g')
        entry="{\"path\":\"${ep}\",\"old_blob\":\"${old_bf}\",\"new_blob\":\"${new_bf}\"}"
        if [ -z "$files_json" ]; then files_json="$entry"; else files_json="${files_json},${entry}"; fi
      else
        rm -f "${dest}/blobs/${old_bf}" "${dest}/blobs/${new_bf}"
      fi
    done
    if [ -n "$files_json" ]; then
      printf '{"sha":"%s","parent":"%s","ts_sec":%s,"subject":"%s","files":[%s]}\n' \
        "$sha" "$parent" "$ts" "$subj" "$files_json" >> "${dest}/commits.jsonl"
    fi
  done
  printf '{"name":"%s","repo":"%s","base_sha":"%s","head_sha":"%s","base_ts_sec":%s}\n' \
    "$name" "$(basename "$repo_path")" "$base_sha" "$head_sha" "$base_ts" >> "${out_base}/history_meta.jsonl"
}

rm -f /exp/snapshots_meta.jsonl /exp/train_history/history_meta.jsonl /exp/eval_history/history_meta.jsonl

echo "[git-export] Exporting commercial train snapshots..."
export_snapshot /repos/visorcraft__MongrelDB.git "HEAD~220" "mongreldb" '\.(rs|md|toml)$' 250
export_snapshot /repos/laravel__framework.git "HEAD~100" "laravel" '\.php$' 250
export_snapshot /repos/tokio-rs__tokio.git "HEAD~100" "tokio" '\.rs$' 250
export_snapshot /repos/vitejs__vite.git "HEAD~41" "vite" '\.(ts|js|mjs|md)$' 220
export_snapshot /repos/webpack__webpack.git "HEAD~41" "webpack" '\.(js|ts|md)$' 220
export_snapshot /repos/fastapi__fastapi.git "HEAD~41" "fastapi" '\.(py|md)$' 220
export_snapshot /repos/cloudflare__workers-sdk.git "HEAD" "cf_workers_sdk" '\.(ts|js|md)$' 220
export_snapshot /repos/cloudflare__workerd.git "HEAD~41" "cf_workerd" '\.(c\+\+|cpp|h|ts|capnp|md)$' 220
export_snapshot /repos/cloudflare__cloudflare-docs.git "HEAD" "cf_docs" '\.(md|mdx)$' 250
export_snapshot /repos/cloudflare__agents.git "HEAD" "cf_agents" '\.(ts|js|md)$' 180
export_snapshot /repos/cloudflare__terraform-provider-cloudflare.git "HEAD" "cf_terraform" '\.(go|md)$' 200
export_snapshot /repos/cloudflare__templates.git "HEAD" "cf_templates" '\.(ts|js|md|toml)$' 150
export_snapshot /repos/awsdocs__aws-doc-sdk-examples.git "HEAD" "aws_sdk" '\.(rs|py|ts|go)$' 250
export_snapshot /repos/aws-samples__aws-cdk-examples.git "HEAD" "aws_cdk" '\.(ts|py|md)$' 200
export_snapshot /repos/hashicorp__terraform-provider-aws.git "HEAD" "aws_terraform" '\.(go|md)$' 220

echo "[git-export] Exporting formal-papers (train: 2019-2022, eval: 2023)..."
for yr in 2019 2020 2021 2022; do
  if [ -d "/formal-papers/formal-papers-${yr}.git" ]; then
    export_snapshot "/formal-papers/formal-papers-${yr}.git" "HEAD" "formal_papers_${yr}" '\.(lean|md)$' 180
  fi
done
if [ -d "/formal-papers/formal-papers-2023.git" ]; then
  export_snapshot "/formal-papers/formal-papers-2023.git" "HEAD" "formal_papers_2023_eval" '\.(lean|md)$' 200
fi

echo "[git-export] Exporting train bi-temporal git histories (strictly disjoint from P1 & P2 locked eval)..."
# MongrelDB P1 used HEAD~60..HEAD; P2 train uses HEAD~220..HEAD~61
export_history /repos/visorcraft__MongrelDB.git "HEAD~220" "HEAD~61" "mongreldb" '\.(rs|md|toml)$' /exp/train_history 120
export_history /repos/laravel__framework.git "HEAD~100" "HEAD~21" "laravel" '\.php$' /exp/train_history 60
export_history /repos/tokio-rs__tokio.git "HEAD~100" "HEAD~21" "tokio" '\.rs$' /exp/train_history 60

echo "[git-export] Exporting locked-eval bi-temporal git histories (HEAD~40..HEAD)..."
export_history /repos/vitejs__vite.git "HEAD~40" "HEAD" "vite" '\.(ts|js|mjs|md)$' /exp/eval_history 40
export_history /repos/webpack__webpack.git "HEAD~40" "HEAD" "webpack" '\.(js|ts|md)$' /exp/eval_history 40
export_history /repos/fastapi__fastapi.git "HEAD~40" "HEAD" "fastapi" '\.(py|md)$' /exp/eval_history 40
export_history /repos/cloudflare__workerd.git "HEAD~40" "HEAD" "cf_workerd" '\.(c\+\+|cpp|h|ts|capnp|md)$' /exp/eval_history 40

echo "P2_GIT_EXPORT_OK"
