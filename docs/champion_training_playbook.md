# Training and qualifying a memory checkpoint

Start with frozen controls, train a text adapter and measure the same adapter with compressed state. If the state arm needs additional training, compare a matched student with the teacher. The [benchmark tables](benchmarks.md) identify the evaluated arms. Training completion alone says nothing about missing evaluations.

## Reproduce the selected runs

| Model | Text adapter | Compressed path |
|---|---|---|
| Bolt E4B | `stage1_r32_text_teacher_v44bal7_v8`, rank 32, learning rate `5e-5`, select step 180 of 225 | `s2_v8_180_s2v6cf` from that checkpoint, rank/alpha 32/64, `4e-6` for 100 steps. Select 80 for deployment and retain 40 separately. |
| Cascade 3-30B-A3B | `stage1_text_teacher_v44bal7_v9`, attention `3e-5`, Mamba `1.2e-5`, step 225 (`adapter_final`) | Evaluate zero-shot `chsp_k8v4_l5k4v8` directly. No additional student training was needed for the reported 48.80%. |
| Qwen4-35B-A3B | `v8 / checkpoint-140`, QSA rank/alpha 64/128, `2e-5`, 160 training steps | `student_v3` and `student_v4` each start at `student_v2/40`. Compare steps 10, 20 and 30 under `mhsp_v2_k4v8_l35q8_rec8`. |

## Non-Negotiable Rules

1. **Recipe-first and CPU-verified before GPU spend:**
   - Every training run starts from a paired Markdown runbook and machine-readable JSON recipe in `mindfall-experiments/recipes/<model>/` with pinned SHA-256 digests for all datasets, code revisions, and parent checkpoints.
   - Before allocating GPU time, run the exact trainer argument parser (`allow_abbrev=False`) and a deterministic CPU dataset/abstain/code/OOD/padding replay using the target model tokenizer.
   - Run `trial-db check` against the per-model embedded MongrelDB partition (`db/{bolt,cascade3,qwen4}/`) so retired hypotheses (`HYP-*`) and duplicate micro-sweeps fail closed.
2. **Commercial-clean and zero-leakage data discipline:**
   - All training artifacts must pass automated duplicate, PII, prohibited-license (zero `CC-BY-SA-4.0` / `CC-BY-NC` / `mab/*`), and 8-gram overlap checks against every evaluation benchmark (`LongMemEval-S`, `Locked-120`, `HotpotQA-500`, `Suite 1` same-dist/OOD, `Unseen OOD`). See [v44_training_data.md](v44_training_data.md).
3. **Strict evaluation parity (zero proxy shortcuts):**
   - LongMemEval-S always runs all `500/500` unmodified questions with `inv=0` under the official Wu et al. (ICLR 2025) prompts using local HF `Qwen/Qwen2.5-14B-Instruct` (`--judge-backend hf`).
   - `Locked-120` always runs canonical `--suite2-chat-template` on contiguous `locked_120_rust_tiered_v1.jsonl` with `--repeat-penalty 1.0`.
   - Every promotion gate must pass on **the same single checkpoint** · never cherry-picked across checkpoints.
4. **Fix root causes in training recipes, never with decode-time hacks:**
   - Do not use decode-time n-gram bans, preamble bans, repeat penalties, or post-hoc routers to mask training failures. Diagnose the root cause from raw prediction traces and trainer source code, then ship a new versioned recipe.

## Stage 1. Establish the text comparison

1. Record both frozen controls before changing weights. Pin the initialization, LoRA targets, tokenizer, prompt template, negative fraction and retrieval manifest. Keep Bolt's audio and vision towers and multimodal projector frozen.
2. Replay packing with the actual tokenizer. Inspect any dropped rows, truncated citations, accidental empty evidence and refusal-prefix matches. Mask all engine-provided `<mem_result>` spans to `-100` in protocol SFT, including truncated tails.
3. Evaluate text and compressed arms independently. In the experiment registry, the Cascade step-225 CHSP champion is tracked as its own first-class row (`cascade3_stage1_text_teacher_v44bal7_v9_ckpt225_chsp`) alongside the text row (`cascade3_stage1_text_teacher_v44bal7_v9_ckpt225`). Audit non-abs, correct abstentions and false refusals separately.
4. For Qwen4, keep the `v9a` evidence-discrimination and `v9b` reasoning runs separate from `v9c`, a 40-step calibration run initialized from `v8/140`. The `v9c` step-15 observation is zero-shot MHSP.

## Stage 2. Evaluate compressed state

- **Bolt** uses `fa_5_11_17_23` with `l23q8_restq4`. Check the 0.015 abstention cap, conflict and counterfactual draws and frozen-base retention anchors against the [data audit](v44_training_data.md). Compare mixed Q4 with BF16 KV on the same examples.
- **Qwen4** compares a calibration run (`student_v3`, `3e-6`) with paired sufficiency and chronological updates (`student_v4`, `2e-6`). The latter disables anti-refusal and privileged KL on all 144 paired draws. `student_v4_from_base` starts directly from frozen weights with `1e-5` and 192 paired draws. Treat it as a separate control.

## Qualification

Run the full Wu25 evaluation, GenCap with the recorded generation cap, Locked-120, guarded Suite 1, unseen OOD, HotpotQA-500 and backend parity checks. Record missing results explicitly. Keep the four-condition Suite 1 score separate from any expanded diagnostic suite. Use the [gate guide](gate_optimization_guide.md) to interpret disagreements between metrics.

## Persistence & Release Hygiene

- **Dual-backup before teardown:** Copy every closed checkpoint, summary, log, and evaluation trace to at least two independent durable locations beyond the GPU worker and verify bit-exact SHA-256 manifests before stopping or deleting compute.
- **Experiment registry:** Record every completed run (both champions and rejected candidates) in `mindfall-experiments` (`db/<model>/` + `ledger/<model>/`) and encode verified dead ends as `HYP-*` guards so regressions are blocked automatically.
- **Deployment handoff.** After offline qualification, merge the selected adapter, export and verify the stamped GGUF, check frozen tensors and run the [target backend checks](deployment-tripi.md) before claiming hardware parity.
