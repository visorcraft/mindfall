# Proposed Mindfall Bolt runs: 150-step MongrelKV only versus 75/25 mix

Two comparable runs start from the original Bolt base and train for 150 steps each. The current trainer cannot mix MongrelKV and plain-text RAG within one run, so implement the trainer changes below before launching either run.

| Run | MongrelKV per step | Plain-text RAG per step | Total over 150 steps |
|---|---|---|---|
| A: MongrelKV only | 16 | 0 | 2,400 MongrelKV |
| B: 75/25 mix | 12 | 4 | 1,800 MongrelKV and 600 plain-text RAG |

Both runs use the same filtered data, rank-16 adapter, learning rate, seed, and frozen W20 teacher. W20 is only a teacher; neither student starts from W20. The primary evaluation for both is MongrelKV with pure weights and no inference abstention or OOD gate.

## Data shared by both runs

Run all commands from the Mindfall repository root. Line numbers below refer to commit `b7e97fb`. Copy from nighthawk:

- `/work/mindfall_backups/adapters/w20_clean_rag_adapter_final` to `$ROOT/adapters/w20_clean_rag_adapter_final`
- `v43_fixed/p4_approach1_sft_v4_train.jsonl.gz`, `v5_data/v5_cf_train.jsonl`, `v5_data/v5_cf_bank.jsonl.gz`, and `multidoc_conflict_sft.jsonl` from `/work/mindfall_backups/data/` to the same relative paths under `$ROOT/data/`

Create the filtered files once and use them for both runs. The script uses the trainer's own extraction function.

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
sha256sum "$ROOT/data/v43_fixed/p4_approach1_sft_v4_docs_train.jsonl.gz" "$ROOT/data/v5_data/v5_cf_docs_train.jsonl"
)
```

Expected counts from the current data:

- Main file: keep 12,275 of 15,446 rows and remove 3,171. Most removed rows are the 3,156 code and science examples with no memory block. About 340 retained rows are abstention examples, including 150 irrelevant-memory examples and 90 empty-memory-result examples. Those empty results still contain a memory block, so they train through the selected memory path.
- Counterfactual file: keep 4,800 of 8,400 rows. The 3,600 removed rows are abstention examples with no eligible documents. Keep the original counterfactual bank.
- Multidoc file: all 240 rows have documents, so use it unchanged.

Keep `--cf-mix-ratio 0.05` and both retention anchors from the previous configuration. The anchors are separate auxiliary passes and do not count toward the 16 examples in a step.

## Existing trainer support

The current `train/train_approach2_mongrel_kv_lora.py` has no flag for mixing the two student paths:

- `--text-rag-only` switches the entire run to plain text. `validate_text_rag_only_args()` rejects combining it with the KV distillation losses used here.
- `--quantize-kv-prob` only chooses between quantized and uncompressed KV memory. It never switches to text RAG.
- `--external-rag-plain-doc-prob` only removes the `<mem_result>` wrapper from documents.
- `--same-path-rag-kl-weight` adds an extra text-RAG preservation loss on top of the main example. Keep it at 0.

## Required trainer changes

All changes are in `train/train_approach2_mongrel_kv_lora.py`, mainly `train_mongrel_kv_lora()`, plus tests in `train/test_train_suite.py`.

### Proposed new flags

These flags do not exist yet. Add them to `build_arg_parser()`:

- `--text-rag-mix-ratio FLOAT`, default `0.0`. Fraction of valid main examples per optimizer step routed to plain-text RAG. Run A uses `0.0`; Run B uses `0.25`.
- `--require-document-memory`, default off. After loading and mixing all data, fail if any training example has an empty `doc_txt`. Also fail during training if a sampled example produces no document tokens, instead of silently training without memory. Use this in both runs.

Reject values outside `[0.0, 1.0)`, non-finite values, and any combination of a positive ratio with `--text-rag-only`. Require the ratio times `--grad-accum-steps` to be an integer. For these two runs, also require `--fill-grad-accum`. Keep the existing global validation for `--text-rag-only` unchanged.

### Routing

1. At the start of each optimizer window, near line 7791, build a list of 16 routes. For Run B, make valid slots 4, 8, 12, and 16 plain-text RAG, and the other 12 MongrelKV. For Run A, make all 16 MongrelKV. A fixed schedule needs no additional random draws.
2. Keep the global `text_rag_only` variable for startup, validation, and summary metadata. Introduce a separate per-example variable, for example `ex_text_rag`, after tokenization and length checks at line 8036. Set it from `routes[valid_count]`.
3. Replace the per-example uses of `text_rag_only` between lines 8045 and 9504 with `ex_text_rag`: 8045, 8047, 8053, 8057, 8304, 8385, 8400, 8432, 8439, 8517, 8556, 8921, 8967, 9082, 9159, 9199, 9318, and 9504. Leave startup and summary uses global.
4. MongrelKV route: extract document KV pages, quantize them with `23:8,5:4,11:4,17:4`, and call `controller.set_concat_kv()`. The student receives only the question and answer tokens.
5. Plain-text route: call `controller.set_off()`, set `doc_kv = None`, and run the existing full `d_ids + qa_ids` forward at line 8439. Keep the last `len(qa_ids)` logits. Use the same packed document and answer as the MongrelKV route, including the original memory wrappers.

The quota counts valid main examples only. Abstention examples are included in the same 16 slots and take whichever route their slot assigns. The ratio applies to every optimizer step from step 1 through step 150.

### Auxiliary losses

- For MongrelKV examples, keep all configured losses: attention distillation, attention gate and pairwise losses, clean-support answer KL, hidden-state KD, abstention Brier loss, and answer-format losses.
- For plain-text examples, reuse the existing text-RAG behavior. Train on the supervised answer loss and the shared answer-format losses. Skip attention distillation, clean-support and hidden-state KV distillation, quantization losses, and the abstention Brier loss, which the current text-only mode also skips.
- Route the auxiliary bare-citation and anti-refusal passes at lines 9159 and 9199 through the same route as the main example.
- Keep the empty-memory and plain-assistant anchors identical in both runs. They run with memory off by design and do not count toward the quota.
- Leave `--same-path-rag-kl-weight 0`. If that loss is enabled later, restore the correct route afterward: its cleanup at line 9135 restores KV only when `doc_kv` exists.
- Keep contrastive binding disabled, as in these commands. If enabled later, restrict it to MongrelKV examples because it reads `doc_kv`.

### Caching and gradients

- Do not extract or cache student document KV for plain-text examples. Do not count those examples in `quantize_kv_bit_counts`.
- Teacher outputs are reset for every example near line 8134. Keep that reset. After any frozen teacher pass, restore the default student adapter with `_restore_default_adapter_after_teacher()`, and restore KV only for a MongrelKV example.
- Keep global setup in KV mode for both runs, including loading W20 and enabling gradient checkpointing for `--w20-two-pass-doc-vjp`.
- At line 9043, each example already backpropagates immediately. Run `replay_doc_kv_vjp()` only for MongrelKV examples. Plain-text examples backpropagate directly through the full prompt.
- Clear attention-capture and live-document hooks after backward, as the current code does, and keep the final `controller.set_off()` at line 9609. Assert before each forward that the controller state matches the selected route.
- Keep the existing normalization by `valid_count`, which will be 16. Both routes update the same adapter and optimizer.

### Skipped examples and incomplete steps

- Assign the route only after document packing, tokenization, and answer-length checks. If an example is skipped before or during its forward pass, including a non-finite loss at line 8508, do not increment `valid_count`. The next sampled example takes the same route slot.
- Count a route only when `valid_count` increments at line 9065.
- If the window reaches its attempt limit before collecting 16 valid examples, discard that window's gradients and retry. The current code can otherwise take an optimizer step with fewer examples. This keeps every committed step exactly 16/0 or 12/4.
- If the accumulated gradient is non-finite, the current code discards the window. Discard its route counts as well and reuse the same schedule for the retried step.
- To keep the two runs as comparable as possible, consume the same `qat_rng` and `p10b_rng` draws on plain-text examples that a MongrelKV example would consume, without applying quantization or KV distillation. Currently, short-circuit conditions skip some of those draws. Document packing and padding happen before routing and should remain identical.

### Checkpoints and resume

- The current trainer has no exact resume option. `_save_adapter_checkpoint()` saves the adapter and metadata, and `--init-adapter` only warm-starts weights with a new optimizer and schedule.
- For these runs, if a worker is preempted, preserve the saved checkpoints for evaluation and restart the interrupted run in a new output directory if an exact comparison is needed.
- Save the mix ratio, the required-document setting, filtered data hashes, and committed route counts in `checkpoint_summary.json` and `train_summary.json`. Keep KV quantization metadata enabled for the mixed run.
- If exact resume is added later, also save optimizer and scheduler state, all RNG states, data order and index, and completed steps. Derive the route schedule from the completed step and reject a resume whose mix ratio or data hashes differ.

### Logging and tests

- Add `routes(kv=...,text=...)` and mean loss for each route to every step log. Log cumulative committed counts as well.
- Write cumulative counts and mean losses per route to both checkpoint and final summaries.
- Add tests to `train/test_train_suite.py`, alongside the existing `test_text_rag_only_cli_and_guards`:
  - Default `0.0` preserves current behavior, and invalid ratios or combining a positive ratio with `--text-rag-only` fail.
  - A 16-example step gives 16/0 at ratio 0 and 12/4 at ratio 0.25.
  - Skipping an example, including after a non-finite loss, preserves the route of that slot. An incomplete or non-finite window does not commit.
  - In alternating MongrelKV, text, and MongrelKV examples, text disables KV injection, KV restores quantized memory, and no controller state leaks between examples.
  - Text examples skip document extraction and two-pass replay; MongrelKV examples run replay. Both routes produce finite student gradients, and the teacher remains frozen.
  - Auxiliary citation and refusal passes follow the main example's route.
  - `--require-document-memory` rejects a no-document example.
  - Logs and saved summaries contain the expected route counts.

Run the tests after implementing the changes:

```bash
python -m pytest -q train/test_train_suite.py -k "text_rag or mixed_route"
```

Give the new tests names containing `mixed_route` so this command selects them.

## Learning rate

Use `--lr 5e-6` with `--global-attn-lr-mult 10` in both runs, giving 5e-5 for global attention. The trainer uses cosine decay over the full 150 steps, ending near 10% of the peak, with 8 warmup steps at `--warmup-ratio 0.05`.

This is b5's learning rate. A previous 100-step run from base on MongrelKV used 1.5e-5 and scored 184/500, with 14.89% false abstention. W20 used 5e-5, but only for plain text and without the global-attention multiplier. The lower rate may learn more slowly from base, but 150 steps already gives it substantially more updates than b5's 30. Save checkpoints every 25 steps to catch an earlier peak.

## Training commands

Run these only after the trainer changes are implemented. Run them on separate GPUs, or run one after the other. The only differences are the mix ratio and output directory.

```bash
(
set -e
ROOT=/path/to/mindfall_worker
T="$ROOT/adapters/w20_clean_rag_adapter_final"
echo "5263bf3d210adbe7a0104f957d31a4c3a3e6a9f5210816b0174c720140d5fa59  $T/adapter_model.safetensors" | sha256sum -c -
test -f "$ROOT/data/v43_fixed/p4_approach1_sft_v4_docs_train.jsonl.gz"
test -f "$ROOT/data/v5_data/v5_cf_docs_train.jsonl"

COMMON=(
  --model "$ROOT/models/bolt_e4b_bf16" \
  --teacher-adapter "$T" \
  --train-data "$ROOT/data/v43_fixed/p4_approach1_sft_v4_docs_train.jsonl.gz" \
  --cf-train-data "$ROOT/data/v5_data/v5_cf_docs_train.jsonl" \
  --cf-bank-data "$ROOT/data/v5_data/v5_cf_bank.jsonl.gz" \
  --cf-mix-ratio 0.05 \
  --extra-sft-jsonl "$ROOT/data/multidoc_conflict_sft.jsonl" --extra-sft-upsample 2 \
  --scope fa_5_11_17_23 --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --quantize-kv-prob 1.0 --quantize-kv-layer-bits 23:8,5:4,11:4,17:4 \
  --max-steps 150 --save-steps 25 --log-steps 1 --grad-accum-steps 16 --fill-grad-accum \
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
  --require-document-memory
)

# Run A: 150 steps, MongrelKV only.
# Set RUN=B to launch Run B instead.
RUN=${RUN:-A}
case "$RUN" in
  A) RATIO=0.0; OUT="$ROOT/runs/champion_base_r16_150_a_kv100" ;;
  B) RATIO=0.25; OUT="$ROOT/runs/champion_base_r16_150_b_kv75_text25" ;;
  *) echo "RUN must be A or B" >&2; exit 1 ;;
esac
test ! -e "$OUT"
python -u train/train_approach2_mongrel_kv_lora.py \
  "${COMMON[@]}" \
  --text-rag-mix-ratio "$RATIO" \
  --output-dir "$OUT"
)
```

The block above launches Run A by default. To launch Run B, change `RUN=${RUN:-A}` to `RUN=B`, or run the same block with `RUN=B` set in the calling shell. Neither command passes `--init-adapter` or `--text-rag-only`.

At startup, expect about 34.9 million trainable parameters and `Frozen teacher enabled` with the W20 adapter path. Check the first few steps: Run A should log 16 KV and 0 text examples, and Run B should log 12 KV and 4 text examples. Stop and investigate if more than 10% of sampled examples are skipped.

Save checkpoints at steps 25, 50, 75, 100, and 125, plus `adapter_final` at step 150. Back up every checkpoint immediately to persistent storage, because the training workers can be preempted. Each rank-16 adapter is about 140 MB.

## Evaluation

Evaluate both runs on the official Wu 2025 LongMemEval-S set of 500 questions, using MongrelKV.

```bash
(
set -e
ROOT=/path/to/mindfall_worker
RUN_DIR="$ROOT/runs/champion_base_r16_150_a_kv100"
CKPT="$RUN_DIR/adapter_final"
TAG=a_kv150
ARM=mongrel_kv_l23q8_restq4
OUT="$ROOT/runs/champion_base_r16_150_eval"
test ! -e "$OUT/lme500_$TAG"
test ! -e "$OUT/judge_$TAG"

python -u train/eval_longmemeval_s.py \
  --model "$ROOT/models/bolt_e4b_bf16" --adapter-path "$CKPT" --adapter-scale 1.0 \
  --dataset-path "$ROOT/manifests/longmemeval_s_cleaned.json" \
  --retriever-dir "$ROOT/ckpts/p2_retriever" \
  --arms "$ARM" --scope fa_5_11_17_23 --pack-order u_shape \
  --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 \
  --max-examples 0 --checkpoint-every 25 --n-boot 2000 --bf16 --seed 42 \
  --output-dir "$OUT/lme500_$TAG"

python -u train/eval_longmemeval_s.py \
  --judge-predictions "$OUT/lme500_$TAG/longmemeval_s_traces.jsonl" \
  --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct \
  --judge-arms "$ARM" --judge-baseline-arm "$ARM" \
  --bf16 --output-dir "$OUT/judge_$TAG"

python - "$OUT/judge_$TAG/longmemeval_judge_report.json" "$ARM" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
a = r["arms"][sys.argv[2]]
ok = (
    r.get("scoring_protocol") == "official_longmemeval_wu_et_al_iclr2025_llm_judge"
    and r.get("n_questions") == 500
    and a.get("n") == 500
    and a.get("n_valid_judgments") == 500
    and a.get("judge_invalid_count") == 0
)
if not ok:
    raise SystemExit("Invalid or incomplete judge report; no score recorded")
print(f"Official score: {round(a['judge_accuracy_overall'] * 500)}/500")
PY
)
```

- Evaluate `adapter_final` for both runs first, then `checkpoint-100`, `checkpoint-75`, `checkpoint-125`, `checkpoint-50`, and `checkpoint-25`. Change `RUN_DIR`, `CKPT`, and `TAG` for each evaluation.
- Optionally evaluate both final adapters with `ARM=prompt_text_rag` and different tags. This is diagnostic only.
- Use `--judge-backend hf` with Qwen2.5-14B-Instruct. Require 500 valid judgments. Treat a failed or partial judge result as a missing score.
- Compare the runs at matching steps, including false abstention. Run GenCap, locked_120, HotpotQA, and Suite 1 for checkpoints above b5's 211/500.
- Promote only at 217/500 or higher, beating W20 Text RAG's 216/500, with GenCap at least 36/40, locked_120 at least b5's 0.3293, and no increase in Suite 1 leaks over b5. Otherwise keep b5.

## Estimated time

Previous rank-16 MongrelKV training took about 43 to 48 seconds per step, so Run A should take roughly 1 hour 50 minutes to 2 hours. W20 plain-text training was faster, about 11 to 12 seconds per step, so Run B should be somewhat shorter. Each full evaluation plus judging has taken about 14 minutes.
