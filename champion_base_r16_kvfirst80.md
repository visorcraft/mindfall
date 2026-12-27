# Proposed Mindfall Bolt run: MongrelKV from the start

Train a fresh rank-16 adapter from the original Bolt base for 80 steps in a single stage. From step 1, every student training example that contains documents uses compressed MongrelKV. There is no text-only pretraining and no initial adapter. Frozen W20 provides training guidance only. Evaluation uses pure weights, with no inference abstention or OOD gate.

## Why this configuration

- **Rank 16, alpha 32:** b5, the best Bolt at 211/500, is a rank-16 adapter on all attention and MLP projections. This run trains the same projections. The earlier higher-rank runs mostly trained only global attention, and adding rank did not produce a better champion.
- **Quantization on every document example:** `--quantize-kv-prob 1.0` applies the deployed 8-bit and 4-bit profile from the first step. b5 used 0.90, with the remaining document examples using uncompressed KV memory.
- **Learning rate:** use b5's 5e-6, with 10x for global attention. The earlier 100-step `w20_omega_v6_b5fixed_1stage_from_base` also started from base on MongrelKV with W20 as teacher, but used 1.5e-5 and stronger distillation. It scored 184/500, with false abstention of 14.89%. A shorter 30-step from-base run, `b5_nosyntms_fulllora_5e5_oscar_privkl05_samekl05_30step`, used rank 16 at 5e-6 and scored 207/500 at step 20. Another short from-base run, rank 64 and global attention only, scored 210/500.
- **No text-RAG preservation loss:** `--same-path-rag-kl-weight 0` disables the loss that trains the student on plain-text documents. The empty-memory and plain-assistant anchors remain at reduced weights, 0.10 instead of 0.25, to help preserve general ability.

The frozen W20 teacher reads plain text for the clean-support answer and hidden-state losses. For attention distillation, it reads uncompressed KV memory with a training-only attention bias. Neither teacher path is used at inference.

## Setup

Run from the Mindfall repository root at commit `b7e97fb`, or with the same trainer. Set `ROOT` to the worker directory. Use the original, unrotated Bolt base.

Copy from nighthawk:

- `/work/mindfall_backups/adapters/w20_clean_rag_adapter_final` to `$ROOT/adapters/w20_clean_rag_adapter_final`
- `v43_fixed/p4_approach1_sft_v4_train.jsonl.gz`, `v5_data/v5_cf_train.jsonl`, `v5_data/v5_cf_bank.jsonl.gz`, and `multidoc_conflict_sft.jsonl` from `/work/mindfall_backups/data/` to the same relative paths under `$ROOT/data/`

Use only this training data, keeping its natural abstention examples. Do not add evaluation data.

## Training

```bash
(
set -e
ROOT=/path/to/mindfall_worker
T="$ROOT/adapters/w20_clean_rag_adapter_final"
echo "5263bf3d210adbe7a0104f957d31a4c3a3e6a9f5210816b0174c720140d5fa59  $T/adapter_model.safetensors" | sha256sum -c -
test ! -e "$ROOT/runs/champion_base_r16_kvfirst80"
python -u train/train_approach2_mongrel_kv_lora.py \
  --model "$ROOT/models/bolt_e4b_bf16" \
  --teacher-adapter "$T" \
  --train-data "$ROOT/data/v43_fixed/p4_approach1_sft_v4_train.jsonl.gz" \
  --cf-train-data "$ROOT/data/v5_data/v5_cf_train.jsonl" \
  --cf-bank-data "$ROOT/data/v5_data/v5_cf_bank.jsonl.gz" \
  --cf-mix-ratio 0.05 \
  --extra-sft-jsonl "$ROOT/data/multidoc_conflict_sft.jsonl" --extra-sft-upsample 2 \
  --scope fa_5_11_17_23 --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
  --quantize-kv-prob 1.0 --quantize-kv-layer-bits 23:8,5:4,11:4,17:4 \
  --max-steps 80 --save-steps 10 --log-steps 1 --grad-accum-steps 16 --fill-grad-accum \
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
  --output-dir "$ROOT/runs/champion_base_r16_kvfirst80"
)
```

At startup, the log should show about 34.9 million trainable parameters and `Frozen teacher enabled` with the W20 adapter path. After training, `train_summary.json` should show `text_rag_only: false`, `quantize_kv_prob: 1.0`, and no `bf16` entries in `quantize_kv_bit_counts`.

The original training data also contains general examples without documents: 3,156 of 15,446 rows in the main file are code or science examples with no memory block. Those examples, and the two reduced retention anchors, train without memory. They do not give the student document text.

## Evaluation

```bash
(
set -e
ROOT=/path/to/mindfall_worker
CKPT="$ROOT/runs/champion_base_r16_kvfirst80/checkpoint-40"
TAG=kv40
OUT="$ROOT/runs/champion_base_r16_kvfirst80_eval"
test ! -e "$OUT/lme500_$TAG"
test ! -e "$OUT/judge_$TAG"

python -u train/eval_longmemeval_s.py \
  --model "$ROOT/models/bolt_e4b_bf16" --adapter-path "$CKPT" --adapter-scale 1.0 \
  --dataset-path "$ROOT/manifests/longmemeval_s_cleaned.json" \
  --retriever-dir "$ROOT/ckpts/p2_retriever" \
  --arms mongrel_kv_l23q8_restq4 --scope fa_5_11_17_23 --pack-order u_shape \
  --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 \
  --max-examples 0 --checkpoint-every 25 --n-boot 2000 --bf16 --seed 42 \
  --output-dir "$OUT/lme500_$TAG"

python -u train/eval_longmemeval_s.py \
  --judge-predictions "$OUT/lme500_$TAG/longmemeval_s_traces.jsonl" \
  --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct \
  --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 \
  --bf16 --output-dir "$OUT/judge_$TAG"
)
```

- Repeat with `adapter_final`, `checkpoint-20`, `checkpoint-60`, and `checkpoint-30`, changing `CKPT` and `TAG` each time.
- Check the first few steps for skipped examples. Stop and investigate if more than 10% are skipped. If 1024 tokens runs out of memory or is unusually slow, stop and check the cause before changing the limit.
- Back up every checkpoint immediately. Each rank-16 adapter is about 140 MB.
- Use `--judge-backend hf` with Qwen2.5-14B-Instruct. Accept a score only if the report has 500 questions and 500 valid judgments. Treat a failed or partial judge result as a missing score.
- Run GenCap, locked_120, HotpotQA, and Suite 1 only for checkpoints above 211/500.
- Promote only at 217/500 or higher, beating W20 Text RAG's 216/500, with GenCap at least 36/40, locked_120 at least b5's 0.3293, and no increase in Suite 1 leaks over b5. Otherwise keep b5.

## Estimated time

Previous rank-16 MongrelKV runs took about 43 to 48 seconds per step: b5 took 21.7 minutes for 30 steps, and the current 1024-token rerun took 476 seconds for its first 10 steps. That gives roughly 60 to 65 minutes for 80 steps. The earlier 100-step from-base run took 75 minutes. Each 500-question evaluation plus judging has taken about 14 minutes.
