# Mindfall Bolt: fresh rank-32 adapter, five layers, 50/50 mixed training

Run name: `champion_base_r32_fa5_plus22_150_kv50_text50_w21v2`

Train one fresh rank-32 adapter from the original, unrotated Bolt E4B base model for 150 steps. Each optimizer step uses 8 MongrelKV examples and 8 plain-text RAG examples. The frozen W21_v2 stage-1 teacher provides guidance only during training. Inference uses the student adapter alone, with pure weights and no inference abstention or OOD gate.

| Setting | Value |
|---|---|
| Student initialization | Fresh adapter on the original `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` base |
| LoRA | Rank 32, alpha 64, scaling 2, dropout 0.05 |
| Teacher | Frozen `w21_v2_text_teacher_lowfa_r64_180` |
| Memory layers | `[5, 11, 17, 22, 23]`, `--scope fa_plus_22` |
| KV quantization | `23:8,5:4,11:4,17:4,22:4` |
| Training length | 150 steps, 16 main examples per step |
| MongrelKV | 8 per step, 1,200 total |
| Plain-text RAG | 8 per step, 1,200 total |
| Learning rate | 5e-6, with 5e-5 for global attention |
| Checkpoints | Every 10 steps, plus `adapter_final` at step 150 |

The baseline is Run B, `champion_base_r16_150_b_kv75_text25`, which scored 227/500 on MongrelKV. Run B was a rank-16 adapter with four memory layers, a 75/25 mix, and W20 as its teacher. This configuration keeps Run B's data, learning rate, seed, and loss weights. The previous five-layer run, `champion_base_r16_fa5_plus22_kv75_text25_s100`, scored 219/500 with GenCap 34/40; only its memory layers and quantization are copied here.

This run changes rank, teacher, mixture, and memory layers together, so a difference from Run B cannot be attributed to any single change.

## Storage and code

nighthawk's `/work` drive failed. Do not read from or write to `/work`. Copy the base model, training data, evaluation files, and code directly from a surviving GPU worker, Modal, or Google Drive. Run everything on a GPU worker, preferably the non-preemptible `npG4-es1`, and back up to Google Drive.

Run the commands below with Bash from the Mindfall repository root on that worker. Set `ROOT` to the worker directory, for example `/home/thomas/mindfall_g4`. If the worker uses the flat `code_mixed` directory instead of `train/`, replace the script paths accordingly, including the filter script's import path.

Use the newer mixed-training code that ran Run B and the five-layer run. On the GPU workers this was stored in `code_mixed`; the five-layer run recorded revision `5f49feb4`. The default branch of `visorcraft/mindfall`, at `b7e97fb`, supports rank 32 and the five-layer scope, but it does not contain `--text-rag-mix-ratio` or `--require-document-memory`. Do not launch with that older trainer.

```bash
(
set -e
python train/train_approach2_mongrel_kv_lora.py --help > /tmp/mindfall_r32_train_help.txt
for f in --text-rag-mix-ratio --require-document-memory --fill-grad-accum --teacher-adapter --quantize-kv-layer-bits; do
  grep -q -- "$f" /tmp/mindfall_r32_train_help.txt || { echo "Missing trainer flag: $f" >&2; exit 1; }
done
grep -q fa_plus_22 /tmp/mindfall_r32_train_help.txt
python train/eval_longmemeval_s.py --help | grep -q fa_plus_22
)
```

## Teacher

Use the main W21_v2 teacher, `w21_v2_text_teacher_lowfa_r64_180`, trained on pG4-es1. It includes all of the proposed W21_v2 changes: `--max-abstain-frac 0.015`, `--anti-refusal-weight 0.25 --anti-refusal-prob 0.65`, and `--plain-anchor-weight 0.35 --anchor-prob 0.45 --plain-anchor-prob 0.45`. The other run, `w21_v2_ctrl_abs015_r16_180` on g4_1, is a control that changes only `--max-abstain-frac` to 0.015.

As of about 9:53 PM ICT on December 27, 2026, Google Drive's [mindfall_runs](https://drive.google.com/drive/folders/18tufDrA2ArCmj56vmYti8xNW4pB9e8t8) folder contained no checkpoint or evaluation for the main rank-64 teacher. The emergency copy on nighthawk listed its checkpoint directories for steps 45 and 90, but those directories were empty. The control teacher had steps 45 and 90 on Drive and no completed evaluation there.

**Wait until the main teacher has finished all 180 steps and its final checkpoint has a complete official evaluation.** Do not start with an intermediate checkpoint or silently substitute the control teacher.

1. Copy the complete teacher directory `/home/thomas/mindfall_g4/runs/w21_v2_text_teacher_lowfa_r64_180/adapter_final` from pG4-es1, or its verified Google Drive backup, to `$ROOT/adapters/w21_v2_text_teacher_lowfa_r64_180_final`. Include the weights, adapter configuration, tokenizer, and base fingerprint.
2. Copy the teacher's final `train_summary.json` to `$ROOT/adapters/w21_v2_text_teacher_lowfa_r64_180_final/teacher_train_summary.json`.
3. Copy its official text-RAG judge report from `eval/judge_ckpt180_qwen14b/longmemeval_judge_report.json` to `$ROOT/adapters/w21_v2_text_teacher_lowfa_r64_180_final/teacher_judge_report.json`.
4. Record the teacher's official score, false abstention rate, unanswerable recall, and GenCap result. Compare its score with the original W21 step 135, which scored 231/500 on text RAG. If the new teacher is worse, review the result before spending GPU time on this run.
5. Back up the complete teacher and its evaluation reports to Google Drive.

The trainer loads the teacher as a separate frozen PEFT adapter named `teacher`. The teacher's rank 64 and four-layer training scope therefore do not set the student's rank or memory layers. The `w20-*` flag names are existing loss names; those losses use whichever adapter is passed to `--teacher-adapter`.

## Data

Use the same commercial-clean filtered training data as Run B. Verify the license and provenance of every training file, including counterfactual data, extra examples, and any teacher-generated targets. Do not include LongMemEval, locked evaluation sets, GenCap, or other benchmark questions in training.

Copy these files from a surviving worker into the same relative paths under `$ROOT/data/`:

- `v43_fixed/p4_approach1_sft_v4_docs_train.jsonl.gz`
- `v5_data/v5_cf_docs_train.jsonl`
- `v5_data/v5_cf_bank.jsonl.gz`
- `multidoc_conflict_sft.jsonl`

Verify them with:

```bash
(
set -e
ROOT=/path/to/mindfall_worker
cd "$ROOT/data"
sha256sum -c - <<'SHA'
06c63b9f1ce86a1d3989d933fbbf46e0a8802d0589a6f625e855ed294051542e  v43_fixed/p4_approach1_sft_v4_docs_train.jsonl.gz
2dcab8ff90b19d060cbff59c5efbd49c08da454e21a8f83ffda2839d2995ced5  v5_data/v5_cf_docs_train.jsonl
89b7d962e6895dd16b6d13f55a83cc9227b6b97f5105c347face22b4b239c76f  v5_data/v5_cf_bank.jsonl.gz
cd099032eae70303088736bbe7b27c775c986647322d86aec6a2840e3551dfca  multidoc_conflict_sft.jsonl
SHA
)
```

If only the original unfiltered files survive, copy `v43_fixed/p4_approach1_sft_v4_train.jsonl.gz` and `v5_data/v5_cf_train.jsonl` from a surviving worker and recreate the filtered files:

```bash
(
set -e
export ROOT=/path/to/mindfall_worker
python - <<'PY'
import gzip, json, os, sys
from pathlib import Path

sys.path.insert(0, "train")
from train_approach2_mongrel_kv_lora import _extract_from_sft_row, _is_abstention_example

root = Path(os.environ["ROOT"])
data = root / "data"
main_in = data / "v43_fixed/p4_approach1_sft_v4_train.jsonl.gz"
cf_in = data / "v5_data/v5_cf_train.jsonl"
extra_in = data / "multidoc_conflict_sft.jsonl"
main_out = data / "v43_fixed/p4_approach1_sft_v4_docs_train.jsonl.gz"
cf_out = data / "v5_data/v5_cf_docs_train.jsonl"

def read_rows(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

rows = read_rows(main_in)
kept = []
abstain = 0
for row in rows:
    ex = _extract_from_sft_row(row)
    if ex is not None and str(ex.get("doc_txt") or "").strip():
        kept.append(row)
        abstain += int(_is_abstention_example(ex))

cf = read_rows(cf_in)
cf_kept = [r for r in cf if r.get("eligible_ids")]
extra = read_rows(extra_in)
extra_bad = sum(
    1 for r in extra
    if (lambda e: e is None or not str(e.get("doc_txt") or "").strip())(_extract_from_sft_row(r))
)
if extra_bad:
    raise SystemExit(f"{extra_in} contains {extra_bad} rows without documents")
if not kept or not cf_kept or not abstain:
    raise SystemExit("Filtered data is missing document, counterfactual, or abstention examples")

print(f"main: kept {len(kept)}/{len(rows)}, removed {len(rows)-len(kept)}, abstention kept {abstain}")
print(f"counterfactual: kept {len(cf_kept)}/{len(cf)}, removed {len(cf)-len(cf_kept)}")
print(f"multidoc: all {len(extra)} rows have documents")

if os.environ.get("DRY_RUN") != "1":
    if main_out.exists() or cf_out.exists():
        raise SystemExit("Filtered output already exists; refusing to overwrite")
    with open(main_out, "xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            for r in kept:
                gz.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))
    with open(cf_out, "x", encoding="utf-8") as f:
        for r in cf_kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
PY
)
```

Expected counts: the main file keeps 12,275 of 15,446 rows, the counterfactual file keeps 4,800 of 8,400 rows, and all 240 multidoc rows are retained. If recreated gzip files have different checksums, compare their decompressed contents with a surviving copy before using them.

Keep `--cf-mix-ratio 0.05` and both retention anchors. Counterfactual examples are part of the 16 main examples. The empty-memory and plain-assistant anchors are separate auxiliary passes and do not count toward those 16. Abstention examples take whichever route their slot assigns.

As in Run B, MongrelKV examples use the configured KV distillation losses. Plain-text examples disable KV injection and use the supervised answer loss and shared answer-format losses. Both routes update the same student adapter.

## Learning rate and capacity

Use `--lr 5e-6 --global-attn-lr-mult 10`, giving 5e-5 for global attention. The trainer uses cosine decay over 150 steps, ending near 10% of the peak, with 8 warmup steps at `--warmup-ratio 0.05`.

Expect 69,763,072 trainable parameters, twice the 34,881,536 of the full rank-16 adapter. Each saved adapter's weights are about 280 MB, plus about 32 MB for the tokenizer. The scope controls which layers receive MongrelKV memory; the LoRA adapter itself covers the language model's attention and MLP projections. Adding layer 22 increases memory storage by one layer but does not change the number of LoRA parameters.

## Checkpoints and backups

Save at steps 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, and 140, plus `adapter_final` at step 150. This is 15 checkpoints, roughly 5 GB including tokenizers. Keep every checkpoint until the final selection is complete.

Before training, configure an rclone Google Drive remote named `gdrive` on the worker. Stage the teacher, then start the following watcher in a separate terminal or `tmux` session. It uploads directly to [mindfall_runs](https://drive.google.com/drive/folders/18tufDrA2ArCmj56vmYti8xNW4pB9e8t8). Wait for the watcher to print `Teacher backed up` before launching training.

```bash
(
set -e
export ROOT=/path/to/mindfall_worker
python -u - <<'PY'
import hashlib, json, os, subprocess, time
from pathlib import Path

root = Path(os.environ["ROOT"])
name = "champion_base_r32_fa5_plus22_150_kv50_text50_w21v2"
run = root / "runs" / name
dest = f"gdrive:backups_{name}"
flags = ["--drive-root-folder-id", "18tufDrA2ArCmj56vmYti8xNW4pB9e8t8"]

def rc(*args):
    subprocess.run(["rclone", *args, *flags], check=True)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def upload(src, summary, target):
    meta = json.loads(summary.read_text())
    if sha(src / "adapter_model.safetensors") != meta["weights_sha256"]:
        raise RuntimeError(f"Weights checksum mismatch: {src}")
    if sha(src / "adapter_config.json") != meta["config_sha256"]:
        raise RuntimeError(f"Config checksum mismatch: {src}")
    rc("copy", str(src), target, "--checksum")
    rc("copyto", str(summary), target + "/checkpoint_summary.json", "--checksum")
    rc("check", str(src), target, "--one-way")
    marker = run / (src.name + ".READY")
    marker.write_text(meta["weights_sha256"] + "\n")
    rc("copyto", str(marker), dest + "/train/" + marker.name)
    print(f"Backed up {src.name}", flush=True)

teacher = root / "adapters/w21_v2_text_teacher_lowfa_r64_180_final"
if not (teacher / "adapter_model.safetensors").is_file():
    raise SystemExit("Teacher is missing")
rc("copy", str(teacher), dest + "/teacher", "--checksum")
rc("check", str(teacher), dest + "/teacher", "--one-way")
print("Teacher backed up", flush=True)

done = set()
while True:
    entries = [(run / f"checkpoint-{s}", run / f"checkpoint-{s}" / "checkpoint_summary.json")
               for s in range(10, 150, 10)]
    entries.append((run / "adapter_final", run / "train_summary.json"))
    for src, summary in entries:
        if src.name in done or not summary.is_file():
            continue
        try:
            upload(src, summary, dest + "/train/" + src.name)
            done.add(src.name)
        except Exception as e:
            print(f"Backup failed for {src.name}; retrying: {e}", flush=True)
    if len(done) == 15:
        break
    time.sleep(15)
PY
)
```

Also upload the training data, the exact code revision, this configuration, and later the training logs and evaluation reports to the same Drive backup folder. Do not delete the worker until every upload has been verified. Confirm that the first checkpoint at step 10 reached Drive before leaving the run unattended.

If the worker is preempted, keep the saved checkpoints for evaluation. The saved adapters do not contain a complete optimizer and scheduler state. Restart an interrupted run in a new output directory if a full, comparable 150-step run is needed.

## Training command

This command refuses to start if the teacher, its evaluation, the data, or the teacher backup is missing, or if the output directory already exists.

```bash
(
set -e
export ROOT=/path/to/mindfall_worker
T="$ROOT/adapters/w21_v2_text_teacher_lowfa_r64_180_final"
OUT="$ROOT/runs/champion_base_r32_fa5_plus22_150_kv50_text50_w21v2"
LOG="$ROOT/runs/champion_base_r32_fa5_plus22_150_kv50_text50_w21v2.train.log"

test -d "$ROOT/models/bolt_e4b_bf16"
test ! -e "$OUT"
test ! -e "$LOG"
rclone check "$T" gdrive:backups_champion_base_r32_fa5_plus22_150_kv50_text50_w21v2/teacher \
  --one-way --drive-root-folder-id 18tufDrA2ArCmj56vmYti8xNW4pB9e8t8

(
cd "$ROOT/data"
sha256sum -c - <<'SHA'
06c63b9f1ce86a1d3989d933fbbf46e0a8802d0589a6f625e855ed294051542e  v43_fixed/p4_approach1_sft_v4_docs_train.jsonl.gz
2dcab8ff90b19d060cbff59c5efbd49c08da454e21a8f83ffda2839d2995ced5  v5_data/v5_cf_docs_train.jsonl
89b7d962e6895dd16b6d13f55a83cc9227b6b97f5105c347face22b4b239c76f  v5_data/v5_cf_bank.jsonl.gz
cd099032eae70303088736bbe7b27c775c986647322d86aec6a2840e3551dfca  multidoc_conflict_sft.jsonl
SHA
)

python - "$T" <<'PY'
import hashlib, json, sys
from pathlib import Path

t = Path(sys.argv[1])
cfg = json.loads((t / "adapter_config.json").read_text())
s = json.loads((t / "teacher_train_summary.json").read_text())
r = json.loads((t / "teacher_judge_report.json").read_text())

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

a = r.get("arms", {}).get("prompt_text_rag", {})
checks = {
    "teacher rank and alpha": cfg.get("r") == 64 and cfg.get("lora_alpha") == 128,
    "teacher run": "w21_v2_text_teacher_lowfa_r64_180" in str(s.get("adapter_dir", "")),
    "teacher completed": s.get("steps") == 180 and s.get("max_steps") == 180,
    "teacher trained on text": s.get("text_rag_only") is True,
    "teacher weights": sha(t / "adapter_model.safetensors") == s.get("weights_sha256"),
    "teacher config": sha(t / "adapter_config.json") == s.get("config_sha256"),
    "official teacher evaluation": (
        r.get("scoring_protocol") == "official_longmemeval_wu_et_al_iclr2025_llm_judge"
        and r.get("n_questions") == 500
        and a.get("n") == 500
        and a.get("n_valid_judgments") == 500
        and a.get("judge_invalid_count") == 0
    ),
}
bad = [k for k, v in checks.items() if not v]
if bad:
    raise SystemExit("Teacher is not ready: " + ", ".join(bad))
print("Teacher verified:", sha(t / "adapter_model.safetensors"))
PY

HELP="$(python train/train_approach2_mongrel_kv_lora.py --help)"
grep -q -- '--text-rag-mix-ratio' <<< "$HELP"
grep -q -- '--require-document-memory' <<< "$HELP"

mkdir -p "$ROOT/runs"
set -o pipefail
python -u train/train_approach2_mongrel_kv_lora.py \
--model "$ROOT/models/bolt_e4b_bf16" \
  --teacher-adapter "$T" \
  --train-data "$ROOT/data/v43_fixed/p4_approach1_sft_v4_docs_train.jsonl.gz" \
  --cf-train-data "$ROOT/data/v5_data/v5_cf_docs_train.jsonl" \
  --cf-bank-data "$ROOT/data/v5_data/v5_cf_bank.jsonl.gz" \
  --cf-mix-ratio 0.05 \
  --extra-sft-jsonl "$ROOT/data/multidoc_conflict_sft.jsonl" --extra-sft-upsample 2 \
  --scope fa_plus_22 --lora-r 32 --lora-alpha 64 --lora-dropout 0.05 \
  --quantize-kv-prob 1.0 --quantize-kv-layer-bits 23:8,5:4,11:4,17:4,22:4 \
  --max-steps 150 --save-steps 10 --log-steps 1 --grad-accum-steps 16 --fill-grad-accum \
  --lr 5e-6 --warmup-ratio 0.05 --weight-decay 0.01 --grad-clip 1.0 \
  --global-attn-lr-mult 10 --l23-kv-lr-scale 0.25 \
  --bf16 --seed 44 --max-doc-tokens 2048 --max-qa-tokens 1024 \
  --use-eval-packer --doc-pack-order u_shape --doc-pack-order-prob 0.9 \
  --u-shape-pad-distractors-to 8 --u-shape-pad-prob 0.85 --u-shape-pad-gold-rank0-prob 0.8 \
  --symbol-loss-weight 4.0 \
  --p10b-distill-attn-weight 8.0 --p10b-distill-temp 1.5 --p10b-distill-prob 1.0 \
  --p10b-distill-teacher adapter --p10b-decode-pos-shift 0 --w20-two-pass-doc-vjp \
  --w20-attn-gate-kl-weight 2.0 --w20-attn-pairwise-odds-weight 0.5 --w20-gate-kl-evidence-only \
  --w20-abstention-brier-weight 0.1 --w20-abstention-brier-all-positives --w20-brier-post-cite-weight 0.25 \
  --w20-v-hidden-kd-weight 0.25 --w20-v-kd-teacher-source clean_support \
  --privileged-clean-support-kl-weight 0.5 \
  --same-path-rag-kl-weight 0 --same-path-rag-kl-prob 0 \
  --empty-anchor-weight 0.10 --empty-anchor-base-teacher --anchor-prob 0.35 \
  --plain-anchor-weight 0.10 --plain-anchor-prob 0.35 --plain-anchor-teacher base \
  --contrastive-shuffled-v-weight 0.05 \
  --anti-bare-cite-eos-weight 0.35 --anti-bare-cite-cf-prob 0.3 \
  --anti-refusal-weight 0.1 --anti-refusal-prob 0.5 \
  --short-qa-eos-weight 0.35 --long-ans-anti-eos-weight 0.2 \
  --teacher-kl-weight 0 --cf-unlikelihood-weight 0 \
  --w20-multihop-interaction-weight 0 \
  --require-document-memory \
  --text-rag-mix-ratio 0.5 \
  --output-dir "$OUT" 2>&1 | tee "$LOG"
)
```

Do not add `--init-adapter`, `--merge-init-adapter-before-global-only`, `--text-rag-only`, `--global-only-lora`, or any base-rotation option. The student must start from the original base.

At startup, expect about 69.76 million trainable parameters, `scope=fa_plus_22`, layers `(5, 11, 17, 22, 23)`, and `Frozen teacher enabled` with the W21_v2 adapter path. If the teacher message says `disabled_base_model`, stop the run. Each step should log `routes(kv=8,text=8,...)`. Stop and investigate if more than 10% of sampled examples are skipped.

After training, confirm in `train_summary.json` that `committed_route_counts` is `{"kv": 1200, "text": 1200}`, the layers are `[5, 11, 17, 22, 23]`, the quantization is `23:8,5:4,11:4,17:4,22:4`, and the saved adapter has rank 32 and alpha 64.

## Evaluation

All student evaluations use pure weights: the base model and the selected student adapter only. Do not load the teacher, a router, p10b attention bias, an auxiliary reader, or an inference abstention or OOD gate for promotion results. The model may still generate its own refusal.

Use `--scope fa_plus_22` for every MongrelKV evaluation. The LongMemEval and external evaluators default to the four-layer `fa_5_11_17_23`, so omitting the scope would evaluate the wrong configuration. With `fa_plus_22`, the existing `mongrel_kv_l23q8_restq4` arm uses 8 bits for layer 23 and 4 bits for layers 5, 11, 17, and 22.

### Official Wu 2025 LongMemEval-S

```bash
(
set -e
ROOT=/path/to/mindfall_worker
RUN_DIR="$ROOT/runs/champion_base_r32_fa5_plus22_150_kv50_text50_w21v2"
CKPT="$RUN_DIR/adapter_final"
TAG=r32_fa5_kv150
ARM=mongrel_kv_l23q8_restq4
OUT="$ROOT/runs/champion_base_r32_fa5_plus22_150_kv50_text50_w21v2_eval"
test ! -e "$OUT/lme500_$TAG"
test ! -e "$OUT/judge_$TAG"

python - "$RUN_DIR" "$CKPT" <<'PY'
import json, sys
from pathlib import Path
run, ckpt = map(Path, sys.argv[1:])
p = run / "train_summary.json" if ckpt.name == "adapter_final" else ckpt / "checkpoint_summary.json"
s = json.loads(p.read_text())
c = json.loads((ckpt / "adapter_config.json").read_text())
if not (
    s.get("scope") == "fa_plus_22"
    and s.get("layers") == [5, 11, 17, 22, 23]
    and s.get("quantize_kv_layer_bits") == "23:8,5:4,11:4,17:4,22:4"
    and c.get("r") == 32 and c.get("lora_alpha") == 64
):
    raise SystemExit("Checkpoint does not match the requested configuration")
PY

python -u train/eval_longmemeval_s.py \
  --model "$ROOT/models/bolt_e4b_bf16" --adapter-path "$CKPT" --adapter-scale 1.0 \
  --dataset-path "$ROOT/manifests/longmemeval_s_cleaned.json" \
  --retriever-dir "$ROOT/ckpts/p2_retriever" \
  --arms "$ARM" --scope fa_plus_22 --pack-order u_shape \
  --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 \
  --max-examples 0 --checkpoint-every 25 --n-boot 2000 --bf16 --seed 42 \
  --output-dir "$OUT/lme500_$TAG"

python -u train/eval_longmemeval_s.py \
  --judge-predictions "$OUT/lme500_$TAG/longmemeval_s_traces.jsonl" \
  --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct \
  --judge-arms "$ARM" --judge-baseline-arm "$ARM" \
  --bf16 --output-dir "$OUT/judge_$TAG"

python - "$OUT/judge_$TAG/longmemeval_judge_report.json" "$ARM" "$OUT/lme500_$TAG/longmemeval_s_report.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
a = r["arms"][sys.argv[2]]
g = json.load(open(sys.argv[3]))
ok = (
    r.get("scoring_protocol") == "official_longmemeval_wu_et_al_iclr2025_llm_judge"
    and r.get("n_questions") == 500
    and a.get("n") == 500
    and a.get("n_valid_judgments") == 500
    and a.get("judge_invalid_count") == 0
    and g.get("scope") == "fa_plus_22"
)
if not ok:
    raise SystemExit("Invalid or incomplete judge report; no score recorded")
print(f"Official score: {round(a['judge_accuracy_overall'] * 500)}/500")
PY
)
```

- Evaluate `adapter_final` first, then `checkpoint-100`, `checkpoint-80`, `checkpoint-120`, `checkpoint-140`, and the remaining checkpoints. Change `CKPT` and `TAG` for each evaluation.
- Optionally evaluate the final adapter with `ARM=prompt_text_rag` and a different tag. This is diagnostic only.
- Use `--judge-backend hf` with Qwen2.5-14B-Instruct. Require 500 valid judgments and zero invalid judgments. Treat a failed or partial judge result as a missing score, never as zero.
- Compare directly with Run B's 227/500, including paired wins and losses, multi-session, temporal reasoning, preferences, false abstention on answerable questions, and recall on unanswerable questions. Run B had 25/470 false abstentions and 9/30 correct unanswerable abstentions. Also compare with the previous five-layer run at 219/500.

### Additional evaluations

Run GenCap, locked_120, HotpotQA, and Suite 1 for checkpoints above b5's 211/500.

```bash
(
set -e
ROOT=/path/to/mindfall_worker
RUN=champion_base_r32_fa5_plus22_150_kv50_text50_w21v2
CKPT="$ROOT/runs/$RUN/adapter_final"
TAG=r32_fa5_kv150
OUT="$ROOT/runs/${RUN}_eval"

for d in gencap locked120 hp500; do test ! -e "$OUT/${d}_$TAG"; done

python -u train/eval_general_capability.py \
  --model "$ROOT/models/bolt_e4b_bf16" --adapter-path "$CKPT" --adapter-scale 1.0 \
  --label "${RUN}_$TAG" --bf16 --out-dir "$OUT/gencap_$TAG"

python -u train/approach2_p57_dual_channel.py \
  --model "$ROOT/models/bolt_e4b_bf16" --adapter-path "$CKPT" --adapter-scale 1.0 \
  --scope fa_plus_22 \
  --locked-eval "$ROOT/data/locked_120_chat.jsonl" \
  --corpus "$ROOT/manifests/p2_locked_eval_v1_corpus.jsonl.gz" \
  --retriever-dir "$ROOT/ckpts/p2_retriever" \
  --retrieval-manifest "$ROOT/data/locked_120_rust_tiered_v1.jsonl" \
  --locked-top-k 8 --locked-max-doc-tokens 2048 --locked-max-new-tokens 256 \
  --suite2-pack-order u_shape --suite2-constrain-citations \
  --suite2-fast-arms --suite2-skip-int8 \
  --suite2-layer-bits "l23q8_restq4=23:8,5:4,11:4,17:4,22:4" \
  --bf16 --suite2-only --output-dir "$OUT/locked120_$TAG"

python -u train/eval_external_public_suite.py --eval --benchmark hotpotqa \
  --manifest "$ROOT/manifests/hotpotqa_500.jsonl" \
  --model "$ROOT/models/bolt_e4b_bf16" --adapter-path "$CKPT" --adapter-scale 1.0 \
  --retriever-dir "$ROOT/ckpts/p2_retriever" \
  --arms prompt_text_rag,mongrel_kv_l23q8_restq4 \
  --scope fa_plus_22 --pack-order u_shape \
  --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 \
  --max-examples 500 --checkpoint-every 50 --n-boot 2000 --bf16 --seed 42 \
  --output-dir "$OUT/hp500_$TAG"
)
```

GenCap tests the adapter without memory, so it has no memory-scope option. Report its original score for the gate; any markdown-corrected score is separate.

For locked_120, use `locked_arm5_mongrel_kv_fa_plus_22_l23q8_restq4` and the same metric that produced b5's 0.3293. Report `raw_metrics` as the pure-weight result. The constrained-citation result is retained only for comparison with the previous five-layer pipeline. If the historical baseline used a different metric or citation setting, rerun that baseline under matching settings.

### Suite 1

Suite 1 must report the unguarded MongrelKV arm, which measures the adapter without an inference gate. The existing Suite 1 runner in `approach2_p57_dual_channel.py` requires a reader to run its diagnostic gated arms, and its unguarded arm uses BF16 memory. It honors `--scope`, but it does not offer the five-layer mixed quantization for Suite 1. Run the full 12-condition Suite 1 with the deployment layers and quantization on the pure-weight path. If the worker's newer evaluator cannot do that, add a Suite 1 arm that uses `fa_plus_22` and `23:8,5:4,11:4,17:4,22:4` without a reader or gate before certifying this model. This is an evaluation limitation, not a required training change.

```bash
(
set -e
ROOT=/path/to/mindfall_worker
RUN=champion_base_r32_fa5_plus22_150_kv50_text50_w21v2
CKPT="$ROOT/runs/$RUN/adapter_final"
OUT="$ROOT/runs/${RUN}_eval/suite1_r32_fa5_kv150"
test ! -e "$OUT"

# Existing diagnostic Suite 1 run. Only arm1 is the unguarded adapter.
python -u train/approach2_p57_dual_channel.py \
  --model "$ROOT/models/bolt_e4b_bf16" --adapter-path "$CKPT" --adapter-scale 1.0 \
  --scope fa_plus_22 \
  --pocket-ckpt "$ROOT/ckpts/p53c/out/pocket_emulator_384.pt" \
  --reader-ckpt "$ROOT/ckpts/v62/out/span_reader_v61.pt" \
  --eval-same "$ROOT/data/v5_data/v5_cf_eval_same_dist.jsonl" \
  --eval-ood "$ROOT/data/v5_data/v5_cf_eval_ood_format.jsonl" \
  --bank-data "$ROOT/data/v5_data/v5_cf_bank.jsonl.gz" \
  --max-scenarios 50 \
  --bf16 --output-dir "$OUT"
)
```

In that diagnostic report, read `arm1_unguarded_mongrel_kv_top17_23_bf16` for both same-distribution and OOD data. Despite the legacy arm name, the evaluator uses the layers selected by `--scope`. Report gated and dual-channel arms separately; they do not establish pure-weight security. Compare each baseline under the same conditions.

For final certification, also run unseen-template OOD evaluation, 2Wiki-500, LongBench-500, LoCoMo-500, and locked_372. For the external benchmarks, reuse the HotpotQA command with `--benchmark 2wikimultihopqa`, `longbench`, or `locomo`, the corresponding 500-example manifest, and a new output directory. Keep `--scope fa_plus_22` and verify the five-layer quantization in every additional evaluator.

### Promotion gates

- Promote only at 217/500 or higher, beating W20 Text RAG's 216/500, with GenCap at least 36/40, locked_120 at least b5's 0.3293, and no increase in Suite 1 leaks over b5. Otherwise keep the existing model.
- Replace Run B as the best Bolt MongrelKV model only if this run also scores at least 228/500 and passes all of the other gates. Otherwise keep Run B.
- A failed, incomplete, or missing evaluation blocks promotion. Back up all evaluation reports to Google Drive.

Run B and the original W21 checkpoints scored 35/40 on GenCap, and the previous five-layer run scored 34/40. This run keeps Run B's base-model anchor for general capabilities. Increasing that anchor's weight has not been shown to fix those failures.

## Estimated time

Previous rank-16 MongrelKV training took about 43 to 48 seconds per step, while W20 plain-text training took about 11 to 12 seconds per step. A rough estimate for this 50/50 run is 1 hour 10 minutes to 1 hour 30 minutes, plus additional time for rank 32, the fifth memory layer, and checkpoint uploads. Each full LongMemEval evaluation plus judging has taken about 14 minutes.
