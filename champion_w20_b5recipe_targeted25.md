# Proposed Mindfall Bolt run

Start from W20 clean RAG final adapter (weights 5263bf3d) and use the same frozen adapter as teacher. This is a proposed, untested configuration.

## Data

480 examples: 360 from b5's original pool and 120 unique targeted examples from `/work/mindfall_backups/data/s21/step2_1_balanced_v2_wu25.jsonl` on nighthawk.

Targeted examples: 40 single-session user, 20 single-session assistant, 20 preference, 20 temporal, and 20 multi-session. Prefer rows marked `w20_distilled_verified`, keep twin pairs together, and exclude all evaluation data. Save as `champion_targeted_120.jsonl`.

The original pool uses `v43_fixed/p4_approach1_sft_v4_train.jsonl.gz`, the counterfactual files below at `--cf-mix-ratio 0.05`, and `multidoc_conflict_sft.jsonl` upsampled 2x. The original b5 summary does not record its counterfactual file paths; these are available copies matching its recorded mix.

Keep b5's natural abstention examples. Do not add OOD override rows.

## Command

```bash
ROOT=/path/to/mindfall_worker
python -u train/train_approach2_mongrel_kv_lora.py \
  --model "$ROOT/models/bolt_e4b_bf16" \
  --init-adapter "$ROOT/adapters/w20_clean_rag_adapter_final" \
  --teacher-adapter "$ROOT/adapters/w20_clean_rag_adapter_final" \
  --train-data "$ROOT/data/v43_fixed/p4_approach1_sft_v4_train.jsonl.gz" \
  --cf-train-data "$ROOT/data/v5_data/v5_cf_train.jsonl" \
  --cf-bank-data "$ROOT/data/v5_data/v5_cf_bank.jsonl.gz" \
  --cf-mix-ratio 0.05 \
  --extra-sft-jsonl "$ROOT/data/multidoc_conflict_sft.jsonl" --extra-sft-upsample 2 \
  --nearmiss-prose-qa-jsonl "$ROOT/data/s21/champion_targeted_120.jsonl" \
  --nearmiss-prose-qa-batch-fraction 0.25 \
  --scope fa_5_11_17_23 --lora-r 16 --lora-alpha 32 \
  --quantize-kv-prob 0.90 --quantize-kv-layer-bits 23:8,5:4,11:4,17:4 \
  --max-steps 30 --save-steps 5 --grad-accum-steps 16 --fill-grad-accum \
  --lr 5e-6 --warmup-ratio 0.1 --weight-decay 0.01 --grad-clip 1.0 \
  --global-attn-lr-mult 10 --l23-kv-lr-scale 0.25 \
  --bf16 --seed 42 --max-doc-tokens 2048 --max-qa-tokens 512 \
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
  --output-dir "$ROOT/runs/champion_w20_b5recipe_targeted25"
```

This reproduces b5's active losses. b5 set the multihop interaction weight to 0.1, but that loss was never applied. Explicitly set `--p10b-decode-pos-shift 0`, as b5 did; the current default is 1024.

## Evaluation

- Check the first few steps for skipped examples. Current Nebius runs skipped about 30%, mostly as `answer_truncated`; b5 skipped 3%.
- Back up every checkpoint immediately.
- Fix the judge first: use `--judge-backend hf` with Qwen2.5-14B-Instruct. Treat a failed judge as a missing score, never as zero.
- Judge step 30 first, then earlier checkpoints. Run the remaining evaluations only for checkpoints above 211/500.
- Promote only at 217/500 or higher, with GenCap at least 36/40, locked_120 at least b5's 0.3293, and no increase in Suite 1 leaks over b5. Otherwise keep b5.
