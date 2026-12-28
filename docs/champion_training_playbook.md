# Champion Training Process Flow (Two-Stage Recipe → Audit → Iterate)

This playbook documents the repeatable engineering workflow used to produce commercial-clean, pure-weights **MongrelKV** champions (`MKKV` for Bolt E4B, `CHSP v2` for Cascade 3-30B-A3B, and `MHSP v2` for Qwen4-35B-A3B) with zero inference-time routers, zero abstention gates, and zero decode-time hacks.

## Core Loop

```mermaid
flowchart LR
  A["Audited Commercial-Clean Data (SHA-256 pinned, 0 leakage)"] --> B["Stage-1 Plain-Text RAG Teacher Recipe (fresh from base)"]
  B --> C["CPU Parser + Replay Check -> GPU Train -> Strict Eval"]
  C --> D{"Teacher clears gates?"}
  D -- "No" --> E["Forensic Trace + Trainer Code Audit -> New Recipe Version"]
  E --> B
  D -- "Yes" --> F["Stage-2 Compressed-State Student Recipe (matched data + teacher SHA)"]
  F --> G["CPU Parser + Replay Check -> GPU Train -> Full Certification"]
  G --> H{"Single ckpt clears ALL gates?"}
  H -- "No" --> I["Forensic Trace + Trainer Code Audit -> New Recipe Version"]
  I --> F
  H -- "Yes" --> J["Dual SHA-256 Backup + Registry Ingest + GGUF / Runtime Deployment"]
```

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
   - Every promotion gate must pass on **the same single checkpoint** — never cherry-picked across checkpoints.
4. **Fix root causes in training recipes, never with decode-time hacks:**
   - Do not use decode-time n-gram bans, preamble bans, repeat penalties, or post-hoc routers to mask training failures. Diagnose the root cause from raw prediction traces and trainer source code, then ship a new versioned recipe.

## Stage 1 — Plain-Text RAG Teacher (`v1 → v2 → v3…`)

1. **Start fresh from unrotated BF16 base weights** (never warm-start from an earlier adapter carrying a high false-abstention prior).
2. **Train 100% plain-text RAG** directly on saved ground-truth answers (no KV/state splitting or quantization during Stage 1) with:
   - 8-chunk distractor padding (`u_shape`, probability `0.85`, gold rank-0 probability `0.85`),
   - tight CPU-calibrated `--max-abstain-frac` (e.g., `0.015`) so abstentions stay in the calibrated sweet spot,
   - targeted refusal-prefix unlikelihood mined strictly from false-abstention traces (preserving neutral factual openings), and
   - frozen-base retention anchors (`--plain-anchor-teacher base`) so general capability (`GenCap >= 36/40`) stays locked.
3. **Post-train CPU-exact audit:** Verify every training summary field (`kept_abstain`, per-source counts, padding counts, `0` pack/length skips, `0` non-finite/incomplete windows) matches the pre-launch CPU replay before trusting GPU evals.
4. **Forensic audit & iterate:** Inspect every false abstention, missed `_abs`, non-FA answer error, `Locked-120` zero-symbol failure, and trainer/loader code path. Bump the recipe version (`v1 → v2 → v3`) and repeat until one checkpoint clears the teacher bar (`Wu 2025`, `_abs >= 9/30`, `FA <= 5.0%`, `GenCap >= 36/40`, strong `Locked-120`).
   - *Verified example (Bolt E4B):* Auditing Stage-1 `v1` (`238/500`) revealed omitted 8-chunk distractor padding and high abstention dosage; restoring both in `v2` jumped the teacher **`+22 Qs` to `260/500 (52.00%, inv=0)`**, `_abs 20/30 (66.7%)`, and **`GenCap 37/40 (92.5%)`** in one pass.

## Stage 2 — Matched Compressed-State Student (`v1 → v2…`)

1. **Match teacher and student data distribution:** Always train the Stage-2 student on the same audited dataset distribution used to train its frozen Stage-1 teacher (mismatched teacher/data caused a measured `-26 Q` drop on Bolt E4B).
2. **Start fresh from unrotated BF16 base weights** with the winning Stage-1 Teacher loaded frozen and pinned by exact SHA-256.
3. **Distill safely into compressed memory (`MKKV` / `CHSP v2` / `MHSP v2`):**
   - Use conservative refusal-filtered `--privileged-clean-support-kl` on eligible answerable compressed-memory rows (teacher sees required support blocks, student sees noisy packed memory; never full-document KL, never inference-time auxiliary modules).
   - Keep frozen-base retention anchors (`plain_anchor` + `empty_anchor`), 8-chunk distractor padding, architecture-matched KV/state quantization, and counterfactual/OOD unlikelihood where supported by the trainer.
4. **Full single-checkpoint certification:**
   - Official Wu 2025 (`500/500, inv=0`, `_abs >= 9/30`, `FA <= 5.0%`)
   - `GenCap >= 36/40`
   - Canonical `--suite2-chat-template` `Locked-120` (`ansF1`, `symF1`, `0%` invalid citations)
   - Full 12-condition `Suite 1` (`>= 0.85` strict paired swap on both `same_dist` and `ood_format`, `0` front-gated leaks, `arm4` check)
   - `HotpotQA-500`, `Unseen OOD` (`BF16` & shipped quantization), and bit-exact codec parity
5. **Forensic audit & iterate:** Any missed gate feeds back into a forensic trace-and-code audit and a new versioned Stage-2 recipe until one checkpoint passes every gate simultaneously.

## Persistence & Release Hygiene

- **Dual-backup before teardown:** Copy every closed checkpoint, summary, log, and evaluation trace to at least two independent durable locations beyond the GPU worker and verify bit-exact SHA-256 manifests before stopping or deleting compute.
- **Experiment registry:** Record every completed run (both champions and rejected candidates) in `mindfall-experiments` (`db/<model>/` + `ledger/<model>/`) and encode verified dead ends as `HYP-*` guards so regressions are blocked automatically.
- **Deployment handoff:** Only after a single checkpoint passes all gates and backup verification, merge LoRA into base weights, export `Q4_K_M.gguf` (running `train/squeeze_gguf_2d.py` before NPU packing), and verify live runtime/NPU gates.
