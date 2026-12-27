# Proposed Mindfall Bolt run: new rank-64 lineage from base

This is a high-risk experiment that builds an independent model from the original Bolt base. Stage 1 trains a rank-64 adapter on all attention and MLP projections using plain text for 240 steps. Stage 2 starts from that adapter and trains it for 60 steps on compressed MongrelKV memory, with the frozen stage 1 adapter as its teacher. The deployed model is a single adapter using pure weights, with no inference abstention or OOD gate.

W20, the current best Text RAG model at 216/500, was trained from base on plain text with rank 16 for 120 steps. b5, the best Bolt at 211/500, was then distilled from W20 into compressed memory. This run repeats that two-stage path with four times the adapter rank, twice the training length in each stage, and a new seed. Unlike the earlier rank-64 runs, it trains all attention and MLP projections from the start, rather than adding a global-attention-only adapter on top of b5.

## Setup

Use an 80 GB or larger GPU; W20 was trained on a 96 GB GPU. Run all commands from the Mindfall repository root at commit `b7e97fb` or with the same trainer, and set `ROOT` to the worker directory. Use the original, unrotated Bolt base at `$ROOT/models/bolt_e4b_bf16`.

Copy these files from nighthawk `/work/mindfall_backups/data/` to `$ROOT/data/`, preserving relative paths:

- `v43_fixed/p4_approach1_sft_v4_train.jsonl.gz`
- `v5_data/v5_cf_train.jsonl` and `v5_data/v5_cf_bank.jsonl.gz`
- `multidoc_conflict_sft.jsonl`

Both stages use this original training data and its natural abstention examples. Do not add evaluation data or OOD override rows. No starting adapter is needed.

## Stage 1: train a new text reader from base

```bash
(
set -e
ROOT=/path/to/mindfall_worker
test ! -e "$ROOT/runs/champion_base_r64_text240"
python -u train/train_approach2_mongrel_kv_lora.py \
  --model "$ROOT/models/bolt_e4b_bf16" \
  --train-data "$ROOT/data/v43_fixed/p4_approach1_sft_v4_train.jsonl.gz" \
  --cf-train-data "$ROOT/data/v5_data/v5_cf_train.jsonl" \
  --cf-bank-data "$ROOT/data/v5_data/v5_cf_bank.jsonl.gz" \
  --cf-mix-ratio 0.05 \
  --extra-sft-jsonl "$ROOT/data/multidoc_conflict_sft.jsonl" --extra-sft-upsample 2 \
  --scope fa_5_11_17_23 --lora-r 64 --lora-alpha 128 --lora-dropout 0.05 \
  --text-rag-only \
  --max-steps 240 --save-steps 60 --log-steps 1 --grad-accum-steps 16 --fill-grad-accum \
  --lr 5e-5 --warmup-ratio 0.05 --weight-decay 0.01 --grad-clip 1.0 \
  --global-attn-lr-mult 1 \
  --bf16 --seed 44 --max-doc-tokens 2048 --max-qa-tokens 1024 \
  --use-eval-packer --doc-pack-order u_shape --doc-pack-order-prob 0.9 \
  --u-shape-pad-distractors-to 8 --u-shape-pad-prob 0.85 --u-shape-pad-gold-rank0-prob 0.85 \
  --symbol-loss-weight 3.5 \
  --empty-anchor-weight 0.25 --empty-anchor-base-teacher --anchor-prob 0.35 \
  --plain-anchor-weight 0.25 --plain-anchor-prob 0.35 --plain-anchor-teacher base \
  --contrastive-shuffled-v-weight 0.05 \
  --anti-bare-cite-eos-weight 0.35 --anti-bare-cite-cf-prob 0.3 \
  --anti-refusal-weight 0.1 --anti-refusal-prob 0.5 \
  --long-ans-anti-eos-weight 0.2 \
  --teacher-kl-weight 0 --cf-unlikelihood-weight 0 \
  --output-dir "$ROOT/runs/champion_base_r64_text240"
)
```

This follows W20's recorded text-training losses, with the evaluation packer and a 1024-token question and answer limit. The anchors use the frozen base model. Expect about 139.5 million trainable parameters, four times W20's 34.9 million.

## Stage 2: transfer the new reader to compressed memory

```bash
(
set -e
ROOT=/path/to/mindfall_worker
T="$ROOT/runs/champion_base_r64_text240/adapter_final"
test -f "$T/adapter_model.safetensors"
test ! -e "$ROOT/runs/champion_base_r64_kv60"
python -u train/train_approach2_mongrel_kv_lora.py \
  --model "$ROOT/models/bolt_e4b_bf16" \
  --init-adapter "$T" \
  --teacher-adapter "$T" \
  --train-data "$ROOT/data/v43_fixed/p4_approach1_sft_v4_train.jsonl.gz" \
  --cf-train-data "$ROOT/data/v5_data/v5_cf_train.jsonl" \
  --cf-bank-data "$ROOT/data/v5_data/v5_cf_bank.jsonl.gz" \
  --cf-mix-ratio 0.05 \
  --extra-sft-jsonl "$ROOT/data/multidoc_conflict_sft.jsonl" --extra-sft-upsample 2 \
  --scope fa_5_11_17_23 --lora-r 64 --lora-alpha 128 --lora-dropout 0.05 \
  --quantize-kv-prob 0.90 --quantize-kv-layer-bits 23:8,5:4,11:4,17:4 \
  --max-steps 60 --save-steps 10 --log-steps 1 --grad-accum-steps 16 --fill-grad-accum \
  --lr 5e-6 --warmup-ratio 0.1 --weight-decay 0.01 --grad-clip 1.0 \
  --global-attn-lr-mult 10 --l23-kv-lr-scale 0.25 \
  --bf16 --seed 45 --max-doc-tokens 2048 --max-qa-tokens 1024 \
  --use-eval-packer --doc-pack-order u_shape --doc-pack-order-prob 0.9 \
  --u-shape-pad-distractors-to 8 --u-shape-pad-prob 0.85 --u-shape-pad-gold-rank0-prob 0.8 \
  --symbol-loss-weight 4.0 \
  --p10b-distill-attn-weight 8.0 --p10b-distill-temp 1.5 --p10b-distill-prob 1.0 \
  --p10b-distill-teacher adapter --p10b-decode-pos-shift 0 --w20-two-pass-doc-vjp \
  --w20-attn-gate-kl-weight 2.0 --w20-attn-pairwise-odds-weight 0.5 --w20-gate-kl-evidence-only \
  --w20-abstention-brier-weight 0.1 --w20-abstention-brier-all-positives --w20-brier-post-cite-weight 0.25 \
  --w20-v-hidden-kd-weight 0.25 \
  --privileged-clean-support-kl-weight 0.5 \
  --same-path-rag-kl-weight 0.5 --same-path-rag-kl-prob 0.5 \
  --empty-anchor-weight 0.25 --empty-anchor-base-teacher --anchor-prob 0.35 \
  --plain-anchor-weight 0.25 --plain-anchor-prob 0.35 --plain-anchor-teacher adapter \
  --contrastive-shuffled-v-weight 0.05 \
  --anti-bare-cite-eos-weight 0.35 --anti-bare-cite-cf-prob 0.3 \
  --anti-refusal-weight 0.1 --anti-refusal-prob 0.5 \
  --short-qa-eos-weight 0.35 --long-ans-anti-eos-weight 0.2 \
  --teacher-kl-weight 0 --cf-unlikelihood-weight 0 \
  --w20-multihop-interaction-weight 0 \
  --output-dir "$ROOT/runs/champion_base_r64_kv60"
)
```

Stage 2 uses b5's transfer losses with the new teacher. The p10b attention bias is used only by the frozen training teacher; evaluation uses pure weights.

## Evaluation

Evaluate the stage 1 text reader first to see whether the new lineage produced a better reader. This score is diagnostic: stage 2 can still run if the reader is slightly below W20, because an independent model may answer different questions correctly.

```bash
(
set -e
ROOT=/path/to/mindfall_worker
CKPT="$ROOT/runs/champion_base_r64_text240/adapter_final"
ARM=prompt_text_rag
TAG=stage1_text240
OUT="$ROOT/runs/champion_base_r64_eval"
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
)
```

For compressed-memory evaluation, repeat the evaluation block with `ARM=mongrel_kv_l23q8_restq4` and set `CKPT` to `$ROOT/runs/champion_base_r64_kv60/checkpoint-30`, then `adapter_final`, then `checkpoint-20`, then `checkpoint-10`. Change `TAG` each time, for example `kv30`, `kv60`, `kv20`, and `kv10`. Only compressed-memory scores count for promotion.

- Check the first few steps of each stage for skipped examples. Stop and investigate if more than 10% are skipped. If 1024 tokens runs out of memory or is unusually slow, stop and check the cause before changing the limit.
- Back up every checkpoint immediately. Each rank-64 checkpoint is about 560 MB, and the two stages save about 10 checkpoints.
- Use `--judge-backend hf` with Qwen2.5-14B-Instruct. Accept a score only if the report has 500 questions and 500 valid judgments. Treat a failed or partial judge result as a missing score.
- Run GenCap, locked_120, HotpotQA, and Suite 1 only for compressed-memory checkpoints above 211/500.
- Promote only at 217/500 or higher, beating W20 Text RAG's 216/500, with GenCap at least 36/40, locked_120 at least b5's 0.3293, and no increase in Suite 1 leaks over b5. Otherwise keep b5.

## Estimated time

W20 took 23.2 minutes for 120 text steps, and b5 took 21.7 minutes for 30 compressed-memory steps. Scaling linearly gives about 46 minutes for stage 1 and 43 minutes for stage 2, roughly 1.5 hours of training before the extra cost of rank 64 and longer inputs. Each 500-question evaluation plus judging has taken about 14 minutes.
