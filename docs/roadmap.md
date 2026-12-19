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

## Milestone 2 — `v0.3.0` (Next Priority on GPU: Approach 1 v4 SFT + Online Rust-Retrieved RPO)
Driven directly by the Sprint 1.1.4 trace-level attribution (`92.39%` of expected symbols are already visible in `<mem_result>` and `90%–95%` any-gold hit on `swe`/`git`/`longmemeval`/`formal_papers`, while `memoryagentbench`'s `13/23` misses and all `4/4` hallucinated citations traced to memorized `repo`/`prefix` attributes and long-excerpt query truncation):
1. **Fix Root Causes in Approach 1 v4 SFT:**
   - **Strip unprompted `repo`/`prefix` memorization:** Never train the model to emit `repo="memoryagentbench_dev"` or `prefix="persona/101/"` unless explicitly supplied in the prompt/context; default to omitting `repo` or using the active repo ID.
   - **Concise `<mem_query>` distillation:** Cap/distill `<mem_query>` bodies to concise `10–30`-word search queries so long prompts never hit `max_new_tokens=256` before `</mem_query>`.
   - **Close the `formal_papers` & `git` visible-symbol copy gap (`18.45%` / `40.82%` -> `> 0.50` overall exact-symbol fidelity):** Up-weight exact symbol/theorem/identifier tokens (`--symbol-loss-weight 2.5`) with targeted `formal_papers` and `git` copy-from-`<mem_result>` trajectories.
   - **Fix Codex v3 blockers & calibrated 2-hop `low_confidence`:** Fix locked temporal `as_of` routing (`0/13` in v3), eliminate unprompted `<mem_write>` / `<mem_supersede>` loops after protocol errors (`19` FP in v3), train calibrated 1-hop refinement with `remaining_memory_ops = 1`, and enforce explicit abstention on empty/invalid retrievals (`0/2` recall in v3).
   - Keep language-only LoRA, frozen `vision_tower` / `audio_tower` / `multi_modal_projector`, `enable_thinking=False`, and strict `-100` masking on paired, self-closing, and truncated `<mem_result>` spans.
2. **Strictly Gated Online Live-Retriever RPO:**
   - Run ONLY after replay is verified: frozen post-SFT reference, `rpo_alpha=0.1`, fresh Rust-owned retrieval rollouts exported to flat JSONL files for offline Python updates (**zero Python on MongrelDB**, never reusing static citation IDs).
   - Score citations strictly against earlier `<mem_result>` blocks from the same rollout, reward relevant evidence + exact answer symbols, penalize unsupported citations, symbol stuffing, and needless hops.
   - Promote RPO ONLY if it pushes exact-symbol fidelity past `0.50+` and locks citation grounding above `0.98` without regressing syntax, routing, abstention, or temporal correctness; otherwise ship v4 SFT.
3. **Edge Verification & Dual-NAS Archival:** Export 2D-squeezed GGUF, verify on Orange Pi 6 Plus (`TNPU0004` + `DFlash k=3` + `mmproj` + `tripi-server` + `--serve`), dual-archive to Blue Ridge & Hua Hin NAS, and cut `v0.3.0`.

---

## Milestone 3 — Deferred Retrieval & Indexing Ablations (Only If Residual Misses Remain After v4)
Because core retrieval already achieves `90%–95%` any-gold hit across real code/paper/chat domains and `92.39%` expected-symbol visibility, broad retriever retraining (P3) is deferred until Approach 1 v4 resolves memorized `repo`/`prefix` filtering and query truncation:
1. **Controlled Sparse-Routing Ablation:** Compare plain vs. 2.5× boosted document and query encodings independently at fixed candidate budgets; route query weighting using exact-symbol boundary helpers with non-code false-positive guards; benchmark lexical & neural rerankers on identical pools at depths `12, 16, 30`.
2. **Contextual Headers & Child-Parent Chunking (`src/ingest.rs`):** Evaluate enclosing declaration/heading context prefixes and smaller child chunks with bounded parent retrieval on a separate versioned index.
3. **P3 Retriever & Compact Cross-Encoder (If Needed):** Mine commercial-clean P2c top-50 hard negatives and train P3 (`train/train_retriever_150m.py`) only if residual retrieval misses persist.

---

## Approach 2 Research Track (Strictly Gated)
Keep Approach 1 as the production exact-recall model. Only prototype ambient routing if a future Approach 2 architecture (e.g., unpooled token-level KV injection rather than pooled bottleneck slots) clears `override_b` / `oracle` compliance, beats `shuffled` and `disabled` on the target task, and adds measurable value over Approach 1 alone.
