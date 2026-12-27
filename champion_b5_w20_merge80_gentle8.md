# Proposed Mindfall Bolt run: b5 and W20 merge, then gentle training

Create one adapter from 80% b5 ckpt30 (weights `67b87f4e`) and 20% W20 clean RAG final (weights `5263bf3d`). Evaluate that merged adapter, then train it for 8 gentle steps with frozen W20 as the teacher. This is a proposed, untested configuration. Use pure weights only, with no inference abstention or OOD gate.

The first proposed run, which restarted from W20 with 25% targeted data, scored 200/500 at step 30. b5 ckpt30 remains the best at 211/500. W20 itself, reading through MongrelKV, scored 203/500, but it answered 40 questions correctly that b5 missed. b5 answered 48 that W20 missed.

## Data

Copy these from nighthawk to the worker:

- `/work/mindfall_backups/adapters/b5_ckpt30_4220` to `$ROOT/adapters/b5_ckpt30_4220`
- `/work/mindfall_backups/adapters/w20_clean_rag_adapter_final` to `$ROOT/adapters/w20_clean_rag_adapter_final`
- These files under `/work/mindfall_backups/data/`: `v43_fixed/p4_approach1_sft_v4_train.jsonl.gz`, `v5_data/v5_cf_train.jsonl`, `v5_data/v5_cf_bank.jsonl.gz`, and `multidoc_conflict_sft.jsonl`. Preserve their relative paths under `$ROOT/data/`.

Use only b5's original data: `v43_fixed/p4_approach1_sft_v4_train.jsonl.gz`, the counterfactual files at `--cf-mix-ratio 0.05`, and `multidoc_conflict_sft.jsonl` upsampled 2x. Eight steps with 16 examples per step use 128 examples. Seed 43 draws a different sample from b5's seed 42.

Keep the natural abstention examples. Do not add the new targeted reading data or OOD override rows, and exclude all evaluation data.

## Command

Run all commands from the Mindfall repository root and set `ROOT` to the worker directory. Verify the starting adapters and create the merged adapter:

```bash
(
set -e
ROOT=/path/to/mindfall_worker
echo "67b87f4e747f980d6e58e34ce66c89ddb2e991f750e28733c3b64025f324e6af  $ROOT/adapters/b5_ckpt30_4220/adapter_model.safetensors" | sha256sum -c -
echo "5263bf3d210adbe7a0104f957d31a4c3a3e6a9f5210816b0174c720140d5fa59  $ROOT/adapters/w20_clean_rag_adapter_final/adapter_model.safetensors" | sha256sum -c -
test ! -e "$ROOT/adapters/b5_w20_merge_80_20"
python -u train/merge_lora_adapters.py \
  --adapter "$ROOT/adapters/b5_ckpt30_4220=0.80" \
  --adapter "$ROOT/adapters/w20_clean_rag_adapter_final=0.20" \
  --normalize-weights \
  --output-dir "$ROOT/adapters/b5_w20_merge_80_20"
for f in tokenizer.json tokenizer_config.json chat_template.jinja mindfall_base_fingerprint.json; do
  cp -n "$ROOT/adapters/b5_ckpt30_4220/$f" "$ROOT/adapters/b5_w20_merge_80_20/$f"
done
)
```

The merger combines the effective LoRA updates and keeps one rank-16 adapter. Check `merge_summary.json` for the approximation error, and back up the merged adapter.

Then train:

```bash
ROOT=/path/to/mindfall_worker
python -u train/train_approach2_mongrel_kv_lora.py \
  --model "$ROOT/models/bolt_e4b_bf16" \
  --init-adapter "$ROOT/adapters/b5_w20_merge_80_20" \
  --teacher-adapter "$ROOT/adapters/w20_clean_rag_adapter_final" \
  --train-data "$ROOT/data/v43_fixed/p4_approach1_sft_v4_train.jsonl.gz" \
  --cf-train-data "$ROOT/data/v5_data/v5_cf_train.jsonl" \
  --cf-bank-data "$ROOT/data/v5_data/v5_cf_bank.jsonl.gz" \
  --cf-mix-ratio 0.05 \
  --extra-sft-jsonl "$ROOT/data/multidoc_conflict_sft.jsonl" --extra-sft-upsample 2 \
  --scope fa_5_11_17_23 --lora-r 16 --lora-alpha 32 \
  --quantize-kv-prob 0.90 --quantize-kv-layer-bits 23:8,5:4,11:4,17:4 \
  --max-steps 8 --save-steps 2 --grad-accum-steps 16 --fill-grad-accum \
  --lr 1e-6 --warmup-ratio 0.125 --weight-decay 0.01 --grad-clip 1.0 \
  --global-attn-lr-mult 10 --l23-kv-lr-scale 0.25 \
  --bf16 --seed 43 --max-doc-tokens 2048 --max-qa-tokens 1024 \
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
  --output-dir "$ROOT/runs/champion_b5_w20_merge80_gentle8"
```

This keeps b5's active losses at one fifth of b5's learning rate: 1e-6 base and 1e-5 for global attention. `--max-qa-tokens 1024` retains longer examples that the current code drops at 512. If 1024 runs out of memory, stop and check the cause of the skipped examples before falling back to 512.

## Evaluation

```bash
ROOT=/path/to/mindfall_worker
CKPT="$ROOT/adapters/b5_w20_merge_80_20"
TAG=merged
OUT="$ROOT/runs/champion_b5_w20_merge80_gentle8_eval"

python -u train/eval_longmemeval_s.py \
  --model "$ROOT/models/bolt_e4b_bf16" --adapter-path "$CKPT" --adapter-scale 1.0 \
  --dataset-path "$ROOT/manifests/longmemeval_s_cleaned.json" \
  --retriever-dir "$ROOT/ckpts/p2_retriever" \
  --arms mongrel_kv_l23q8_restq4 --scope fa_5_11_17_23 --pack-order u_shape \
  --top-k 8 --max-doc-tokens 2048 --max-new-tokens 128 \
  --max-examples 0 --checkpoint-every 25 --n-boot 2000 --bf16 --seed 42 \
  --output-dir "$OUT/lme500_$TAG" && \
python -u train/eval_longmemeval_s.py \
  --judge-predictions "$OUT/lme500_$TAG/longmemeval_s_traces.jsonl" \
  --judge-backend hf --judge-model Qwen/Qwen2.5-14B-Instruct \
  --judge-arms mongrel_kv_l23q8_restq4 --judge-baseline-arm mongrel_kv_l23q8_restq4 \
  --bf16 --output-dir "$OUT/judge_$TAG"
```

- Evaluate the merged adapter first, as above. Then repeat with `CKPT` set to `checkpoint-4`, `checkpoint-8`, and `checkpoint-2`, changing `TAG` each time. Use a fresh output directory for each checkpoint.
- Check the first few training steps for skipped examples. The first proposed run dropped 253 of 733 sampled examples (34.5%), mostly as `answer_truncated`; original b5 dropped 3%. Stop and investigate if the skip rate is above 10%.
- Back up every checkpoint immediately.
- Use `--judge-backend hf` with Qwen2.5-14B-Instruct. Accept a score only if the report has 500 questions and 500 valid judgments. Treat a failed or partial judge result as a missing score.
- Run GenCap, locked_120, HotpotQA, and Suite 1 only for checkpoints above 211/500.
- Promote only at 217/500 or higher, beating W20 Text RAG's 216/500, with GenCap at least 36/40, locked_120 at least b5's 0.3293, and no increase in Suite 1 leaks over b5. Otherwise keep b5.
