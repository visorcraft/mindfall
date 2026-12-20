# Mindfall Implementation Roadmap

This roadmap tracks Mindfall's evidence-driven milestones for recall, grounding, exact-symbol fidelity, and ARM64 edge latency. Every stage is gated by paired bootstrap CIs, strict Rust/Python verification, and dual-NAS archival.

---

## Milestone 1 — `v0.2.0` (Sprint 1 + Approach 1 v3 + Approach 2 v4 Finalized)
- **Fast Authorized Fresh Reads (`src/store.rs`):** Fail-closed `MemoryRecord::from_cells`, `build_search_request_with_content`, `search_with_records` (zero extra DB round-trips for primary hits on the same principal-scoped snapshot), and `get_memories_by_row_ids` (`O(log N)` point lookups via `get_for_current_principal`).
- **Stage-2 Opt-In & Prefetch Invariance (`src/protocol.rs`, `src/runtime.rs`):** Separated speculative prefetch from Stage-2 activation (`use_stage2 = reranker.is_some() || !symbols.is_empty()`), defaulted `speculative_prefetch = false` unless `--reranker-dir` is set, excluded prefetch from `mode="exact"`, and revalidated the combined pool freshly when prefetch merges.
- **Source-Attributed `--parent-window` & Opt-In `--compact-tokens` (`src/protocol.rs`, `train/memory_protocol.py`):** Adjacent `#chunk(K-1)`/`#chunk(K+1)` neighbors carry their own `[mem:<neighbor_id> kind="context" ... parent_of="<hit_id>"]` tags with prefix filtering and boundary-only overlap deduplication; opt-in `EvidenceFormat::MatchCentered` preserves `Full` as default control.
- **Replay Benchmark, Fresh-Read Micro-Bench & Failure Attribution (`src/bin/mindfall_bench_retrieval.rs`, `train/analyze_failure_breakdown.py`):** Per-stage timing replay (`--replay-protocol`), isolated cold-vs-warm fresh-read benchmark (`--bench-get-memories`), and Approach 1 v3 failure attribution (`92.39%` expected-symbol visibility in `<mem_result>`, `45.69%` copy rate given visible vs `0.00%` invisible, `memoryagentbench` accounting for `13/23` zero-hit misses and all `4/4` hallucinated citations).
- **Approach 1 v3 Live ARM64 Verification (`agent-orange`, `TNPU0004` + `DFlash k=3` + `mmproj` + `tripi-server 1.7.3` + `mongreldb-core 0.70.3`):** Packed in `68.14 s`, vision `16.81 tok/s` (`tau=1.89`), `--serve` HTTP 200 in `8.54 s`, pure-Rust Candle `ms-marco-MiniLM-L-6-v2` rank `#1` (`score=0.8587`), atomic `--consolidate`.
- **Approach 2 v4 Finalized & Codex-Audited:** First-ever monotonic Suite 2 F1 (`0.1045 < 0.1324 < 0.1423 < 0.1486`), `historical_a` `0.07 -> 0.25` (`0.00` leakage), `override_b`/`oracle` `0.0000`, `0.0295` exact-symbol vs Approach 1 v3's `0.3723` — kept strictly on the research track.

---

## Milestone 2 — `v0.3.0` (In Flight on Blackwell G4: Approach 1 v4 SFT + Online Live-Retriever RPO)
*Interim Stage 3 `adapter_sft` verified (`locked_120_chat`): `1.0000` syntax, `1.0000` citation grounding (`110/110`, `0` hallucinated), `1.0000` temporal `as_of` (`13/13`), `0.4280` exact-symbol fidelity, `0.3299` Answer Token F1, `0.5098` visible-symbol copy rate (Stage 4 Online RPO currently running on Blackwell G4).*

Driven directly by the Sprint 1.1.4 trace-level attribution (`92.39%` of expected symbols are already visible in `<mem_result>` and `90%–95%` any-gold hit on `swe`/`git`/`longmemeval`/`formal_papers`, while `memoryagentbench`'s `13/23` misses and all `4/4` hallucinated citations traced to memorized `repo`/`prefix` attributes and long-excerpt query truncation):
1. **Six Trace-Verified Fixes in Approach 1 v4 SFT (`train/build_v4_approach1_datasets.py`, `14,673` audited rows, `0` defects):**
   - **Strip unprompted `repo`/`prefix` memorization:** Zero memorized `repo="memoryagentbench_dev"`, `repo="personamem_dev"`, `prefix="mab/..."`, `prefix="persona/..."`, or file-path prefixes unless explicitly present in the user prompt.
   - **Concise `<mem_query>` distillation (`<= 28` words):** Distill verbose/SWE/narrative queries + `450` long-prompt → concise-query SFT rows so queries always close cleanly well under `max_new_tokens=256`.
   - **Close the `formal_papers` & `git` visible-symbol copy gap (`18.45%` / `40.82%` -> `> 0.50` target):** Rewrite all lazy `"as shown in the retrieved snippet"` answers into verbatim symbol-rich excerpts + `383` diverse `mode="exact"` lookup rows + `--symbol-loss-weight 2.5`.
   - **Fix locked temporal `as_of` (`0/13` -> `~1.0`):** Add `450` read-only `as_of` rows with diverse phrasings and non-borrow + borrow-crossing `T - 60_000_000_000` arithmetic ending in `<mem_noop/>`.
   - **Action discipline, error recovery, abstention & calibrated 2-hop:** Remove 3× `<mem_supersede>` upsampling, convert generic read-only `personamem_dev` writes to `<mem_noop/>`, add `350` error/empty abstention rows, `400` irrelevant-distractor abstention rows, and `250` calibrated 2-hop `low_confidence="true"` refinement rows.
   - Keep language-only LoRA, frozen `vision_tower` / `audio_tower` / `multi_modal_projector`, `enable_thinking=False`, and strict `-100` masking on paired, self-closing, and truncated `<mem_result>` spans (`26,353` spans / `8.75M` tokens masked).
2. **Strictly Gated Online Live-Retriever RPO (`train/run_online_rpo.py`):**
   - Offline flat-bank live rollouts (`9,234` train-only chunks encoded with `Mindfall-P2c-768d`, **zero Python on MongrelDB**, zero dev/locked leakage) using authoritative `injection_events`, deterministic frozen `ref_sft` (`eval()` mode), summed DPO margin + mean NLL anchor (`rpo_alpha=0.15`), and truncation-safety checks.
   - Promote RPO ONLY if it improves exact-symbol fidelity and citation grounding on `locked_120_chat` without regressing syntax, routing, temporal `as_of`, recall, abstention, or supersede FP; otherwise ship v4 SFT.
3. **Sprint 1.3 Compact-Evidence A/B + Edge Verification + Release `v0.3.0`:** Run `--compact-tokens 120` & `200` A/B on the winning v4 checkpoint, export 2D-squeezed GGUF, verify on Orange Pi 6 Plus (`TNPU0004` + `DFlash k=3` + `mmproj` + `tripi-server` + cold-prompt `--serve` with zero `protocol_error` and zero write loops), run Sprint 1.1/1.2 Rust latency benchmarks, dual-archive to Blue Ridge & Hua Hin NAS, and cut `v0.3.0`.

---

## Milestone 3 — `v0.4.0` (Approach 2 v5: Zero-Prompt-Token Dual-Channel Latent + Reversible Literal Memory)
Forensic verification of Approach 2 v4 confirmed that `historical_a = 25/100` came entirely from pretrained factual default ports (`5672`, `8086`, `1883`; `0/75` synthetic literals) and exposed five v3/v4 counterfactual dataset/training gaps (zero `current_a` training rows, train/eval eligibility mismatch, inclusion-only `K=4` oracle, zero within-chunk span supervision, and BOS unlikelihood alignment hazard). Additionally, Bolt E4B (`Gemma4ForConditionalGeneration`) uses **18 shared-KV upper layers (`24–41`)** fed by donor layers `22/23`, **`262,144` vocab** (`uint32` token IDs, not 2 bytes), and final logit softcap `30.0`.

To crack the zero-prompt-token exact-recall barrier without wasting GPU hours, Approach 2 v5 launches **three fast 20–30 min oracle-only micro-trials on Blackwell G4 immediately after Approach 1 v4 finishes** (zero GPU idle gap), using a clean anti-shortcut dataset (`train/build_v5_counterfactual_dataset.py` with balanced `current_a`/`override_b`/`historical_a`/`retire_b`/`unauthorized`/`disabled`, matching eligibility masks, same-dist disjoint + OOD stress splits, 5 anti-shortcut stress conditions, case-sensitive scoring, and exact source span offsets):

1. **Trial 1 — Frozen Representation Reconstruction Probes (`train/approach2_v5_probes.py`, ~20 min G4):**
   - Train identical lightweight 2-layer 256d query-conditioned byte/char probes on `P0` (unpooled layer-8), `P1` (`[16, 2560]` pooled), and `P2` (`[16, 384]` v4 compressed) + run strict `K=1` v4 oracle eval and teacher-forced literal log-probs to pinpoint exactly where literal identity vanishes (pooling vs. compressor vs. frozen decoder).
2. **Trial 2 — Supervised Query-Conditioned Span Reader & Zero-Prompt-Token Lossless Copy Channel (`train/approach2_v5_literal_channel.py`, ~25 min G4):**
   - Frozen Bolt E4B (`max_diff <= 1e-6` memory-off identity) + supervised source-token span reader predicting `(start, end, null, action)` over live authorized MongrelDB snapshot tokens (`uint32`, zero extra prompt tokens, zero dense `[L, 262144]` one-hot allocation).
   - Compare **Variant A (Post-Softcap Sparse Vocab-Space Pointer-Generator + `+1` Copy Cursor)** vs. **Variant B (Learned Field/Span Selector + Atomic Span Emission, DFlash-compatible draft blocks)**.
   - **Pass Gate:** `>= 0.90` strict oracle B, `>= 0.75` randomized-format / 2-record distractor / same-question A-B paired swap, `>= 0.70` every family, `>= 0.98` explicit abstention, `0/200` unauthorized/retired leakage, `max_diff <= 1e-6`.
3. **Trial 3 — Pure-Latent Paired Memory-Swap & Within-Record Span Training (`train/approach2_v5_latent_swap.py`, ~30 min G4):**
   - Strict `K=1` free-running pure-latent generation (no raw token access / no span replay) trained with `5.0×` literal CE, `1.0×` symmetric paired memory-swap loss `L_swap` (`M_A` vs `M_B` vs `M_C` on identical prompts), `1.0×` within-record span supervision, `0.1×` BOS-aligned `cf_unlikelihood`, and Trial-1-selected slot layout (`pooled16` vs. `8 semantic + 8 contiguous ordered literal-span`).
   - **Pass Gate:** `>= 0.60` strict oracle B (Wilson 95% lower bound `> 0.50`), `>= 0.50` randomized & paired A-B swap, `>= 0.40` API/policy individually, `+0.40` over shuffled, `0/200` leakage, `max_diff <= 1e-6`.
4. **Conditional / Deferred / Rejected Mechanisms:**
   - **Conditional (only if Trial 1 shows `P2 >= 0.80` yet frozen decoder `< 0.20`):** Gated Post-Tap Reader LoRA on 2 late layers, or Donor-Layer `22/23` Partition-Merged Ghost KV.
   - **Optional Follow-On (if pure-latent advances):** Distill Approach 1 v4's memory-induced hidden-state delta `Δh_teacher = h(Q, E) - h(Q, ∅)` into the Approach 2 student.
   - **Rejected for v5:** Per-query Hypernetwork FFN Weight Patching (incompatible with statically packed ARM64/NPU execution and request snapshot isolation).
5. **End-to-End `v0.4.0` Promotion:** Attach the winning zero-prompt-token architecture (Dual-Channel Semantic Cross-Attention + Lossless Literal Channel and/or Pure-Latent Swap) to the `0.95`-recall learned query head and verify transfer to the `56` unseen symbol-bearing examples in `locked_120_chat` (`63.5K` corpus) alongside full counterfactual suites.

---

## Milestone 4 — Deferred Retrieval & Indexing Ablations (Only If Residual Misses Remain After v4)
Because core retrieval already achieves `90%–95%` any-gold hit across real code/paper/chat domains and `92.39%` expected-symbol visibility, broad retriever retraining (P3) remains deferred until Approach 1 v4 resolves memorized `repo`/`prefix` filtering and query truncation:
1. **Controlled Sparse-Routing Ablation:** Compare plain vs. 2.5× boosted document and query encodings independently at fixed candidate budgets; route query weighting using exact-symbol boundary helpers with non-code false-positive guards; benchmark lexical & neural rerankers on identical pools at depths `12, 16, 30`.
2. **Contextual Headers & Child-Parent Chunking (`src/ingest.rs`):** Evaluate enclosing declaration/heading context prefixes and smaller child chunks with bounded parent retrieval on a separate versioned index.
3. **P3 Retriever & Compact Cross-Encoder (If Needed):** Mine commercial-clean P2c top-50 hard negatives and train P3 (`train/train_retriever_150m.py`) only if residual retrieval misses persist.
