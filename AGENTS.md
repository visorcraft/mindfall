# Mindfall Agent Guide

## Project

**Mindfall** (`mindfall`) is a native Rust persistent neural memory substrate,
controlled retrieval benchmark harness, and offline GPU training suite for
coupling LLMs directly with **MongrelDB** (`mongreldb-core 0.70.4`).

## Layout

- `src/schema.rs`: 3-table bi-temporal schema (`memories`, `memory_stats`,
  `recall_telemetry`) + gated `memory_edges` + transactional
  `turn_ledger_outbox` (`schema_id = 5`) + multi-repo `repos` registry
  (`schema_id = 6`) + transactional `kv_invalidation_outbox` (`schema_id = 7`,
  Bitmap indexes on `tenant_id` and `flushed`).
- `src/scip.rs`: bounds-checked pure-Rust SCIP protobuf decoder/encoder
  (`SingleLineRange`/`MultiLineRange` precedence + resource limits) and
  non-destructive atomic bi-temporal `memory_edges` importer (`--import-scip`).
- `src/explore.rs`: authorized snapshot-pinned bidirectional typed graph
  (`AuthorizedTypedGraph`, checking endpoint AND edge `repo_id` allowlists plus
  `valid_from_ts <= now_ns` on active results), one-shot compound exploration
  (`explore_codebase`: source + callers + callees + call paths + bounded
  reverse-BFS blast radius + compact `graph:` summary using `id=<N>`), and
  SCIP-guided compact evidence compiler (`compile_evidence_bundle`,
  `DEFAULT_EVIDENCE_TOKEN_BUDGET = 512`, deterministic ordering, sorted
  `callers`/`callees` `id=<N>(...)`, SHA-256 provenance).
- `src/mcp.rs`: thin stdio JSON-RPC 2.0 MCP server (`serve_mcp_stdio` /
  `--mcp`, 1 MiB line cap, pure JSON-RPC stdout, fail-closed write gating,
  repo-scoped `mindfall_write` supersession, strict arg type validation,
  snapshot-pinned `mindfall_query`).
- `src/memory_page.rs`: versioned page manifests, canonical **`MKKV` v1/v2** binary wire codec (`KvQuantKind` incl. `from_v2_u8`/`as_v2_u8`, `MongrelKvLayerBlob`, `MongrelKvPageBlob`, `encode_mongrel_kv_blob`, `encode_mongrel_kv_blob_v2`, auto-dispatching `decode_mongrel_kv_blob`, `256 MiB` limit, all 8 `MongrelKvScope` IDs; v2 Option A: 20 B header `version=2, quant_id=0xFF`, 24 B descriptor `<HHBBBBIIII`, `layer_quant_id` in `{1=bf16, 2=int8_g32, 3=int4_g32}` with `0` rejected, `reserved0=reserved1=0`, manifest `"mixed_v2"`, v1 backwards-compatible), pure-Rust IEEE-754 `f16`/`bf16` conversion + `quantize_tensor_to_mkkv`/`dequantize_mkkv_tensor_to_f32`/`dequantize_mkkv_layer_to_f32` (`max_abs_diff = 0.0` Python→Rust parity across 7 pages / 31 layers), `read_bounded_file` TOCTOU-free bounded reads, OS process-lifetime `File::try_lock()` (`PageStoreLockGuard`) across `stage_and_publish`, `recover_orphaned_blobs`, and `sweep_orphan_files_locked` (strict immutability, never deletes manifests), shared `verify_manifest_and_mkkv_blob` across `inspect_single_page` & `load_verified`, `PrefixKvCacheIndex` (fail-closed `validate_positive_tenant_id`, atomic lock-protected persistence, instant invalidation + eager atomic `WorkingSetController::remove` eviction), `MongrelKvPageSession` (at most one decoded position variant per `prefix_key`, `max_decoded_cache_bytes = 128 MiB`, cross-scope `ws_key`-aware pruning, staged pin/unpin admission), and `MongrelKvPrefixKeyInput` + `plan_authorized_kv_injection` (`--inspect-pages`, `--sweep-orphan-pages`, `--verify-mkkv-parity`, `--bench-mkkv-arm` incl. `l23q8_restq4`, `--bench-a2-e2e`).
- `src/store.rs`: `MindfallStore` batched ingest, atomic bi-temporal
  supersession, fail-closed single-table `SearchRequest` translation, P0.5
  `_mindfall_embedder_fp.json` enforcement (`stored_embedding_dim()`,
  `has_any_memory()`, legacy populated DB adoption guard, cross-dim refusal),
  `reconcile_edges_atomic_checked` in-lock destructive-clear guard, and
  serialized `memory_stats` updates.
- `src/embedder.rs`: pure-Rust `CandleBertEmbeddingProvider` (`candle-core` /
  `candle-nn` / `candle-transformers` / `tokenizers`) loading
  `Mindfall-P2c-768d` (`model.safetensors` + `tokenizer.json`, auto-detecting
  `backbone.` / `bert.` / `encoder.` prefixes, CLS pooling + L2 norm).
- `src/ingest.rs`: `ingest_repo` and `sync_repo` (git-tracked file enumeration,
  line-numbered chunking, content-hash skip, atomic valid-time supersession on
  edits, active-head retirement on deletes without inserting a tombstone row,
  preserving manually authored non-code memories).
- `src/tokenizer.rs`: code-aware tokenizer preserving scoped identifiers and
  `O(log N)` lazy-compiled `CutoffBm25Index`.
- `src/protocol.rs`: `<mem_query>`, `<mem_result>`, `<mem_write>`,
  `<mem_supersede>`, `<mem_retire>` (fail-closed behind `allow_retire: false`,
  cap `2`/turn), `<mem_noop/>` parser, opaque complete/unclosed `<mem_result>`
  skipping, `[mem:<id>]` formatter, `[turn_provenance` body escaping, and
  fail-closed `ProtocolExecutor` (enforcing `allow_mutations`/`allow_retire`).
- `src/retrieval.rs`: gated P2 retrieval modules (authorized 1-hop / bounded
  PPR graph expansion, RaBitQ quantizer prototype, chronological episodic
  utility EMA).
- `src/reranker.rs`: opt-in pure-Rust Stage-2 reranker
  (`CandleCrossEncoderReranker` for `ms-marco-MiniLM-L-6-v2` +
  `LexicalSymbolReranker` exact-symbol sidecar scorer).
- `src/runtime.rs`, `src/bin/mindfall_runtime.rs`: unified native Rust runtime
  supporting `TriPiBackend` (CLI + HTTP/1.1 `POST /v1/chat/completions` +
  official `assistant_prefill` continuation with `/v1/completions` fallback,
  `GET /v1/models` & `GET /health` capability discovery for
  `effective_context_window` / `has_fused_topk` / `supports_assistant_prefill`,
  warm multi-turn `set_chat_history` reset, code-aware `budget_query_hits`,
  stop-sequence tag recovery, KV prefix pinning, `enable_thinking: false`,
  `--repeat-penalty`, `--context-window`, `--drafter --drafter-k 3`, and
  `--mmproj`), feature-gated `llama-ffi` (`llama.h`), `--embedder-dir`,
  `--ingest-repo`, `--sync-repo` (with `--structural` for declaration-aware
  chunking + `memory_edges`), `--graph-expand` (up to 4 authorized
  snapshot-pinned 1-hop `memory_edges` neighbors on non-exact queries),
  `--guarded-supersede` (conflict-checked `commit_guarded_supersede` across
  both base and replacement symbols under `mutation_lock`), `--verify-answer`
  (P1.5 post-generation verifier), `--ordinal-aliases` (P1.6 turn-local `[1]`,
  `[2]` aliases), `--record-utility` (P1.10 EMA citation feedback only on
  non-`Unsupported` verdicts), `--archive-tool-json <PATH>` (P2.13 atomic
  secret-redacted `tool_output` archival across body + metadata, defaulting
  missing `trust_level` to `external_untrusted`), `--canary` / `--canary-file`,
  `--verify-ledger` (plus `--ledger-hmac-key-env <VAR>`),
  `--repl`, OpenAI-compatible `--serve` (exposing `mindfall_citation_trie_audit`
  from `RuntimeTurnOutput::citation_trie_audit`, `mindfall_pipeline_overlap`
  from `PipelineScheduler` `interval_overlap_us`, `mindfall_execution_route:
  ExplicitAuditPath`, and `mindfall_attribution_audit`), **17/17 live-wired
  Phase 4–6 CLI subcommands** (`--compile-evidence`, `--pack-cartridge` /
  `--verify-cartridge` [`integrity_and_expectations_matched`,
  `scope_authenticated: false`], `--sleep-maintenance`, `--qualify-a2`,
  `--bench-a2-e2e`, `--recall-bridge`, `--archive-media` / `--query-media`,
  `--route-shards` — all rejected in `--mcp` with exit 2), opt-in
  `--strict-write-intent` (rejected in `--mcp`, 3-refusal anti-loop breaker),
  opt-in `--reranker-dir`,
  source-attributed `--parent-window`, opt-in `--compact-tokens <N>`, and
  `--consolidate` (single-txn atomic idle episodic consolidation), read-only
  `--serve` default unless `--allow-writes`, fail-closed `--allow-retire`
  (requiring `--allow-writes` in `--serve`), Bearer `--api-key` on non-loopback
  binds, and multi-turn REPL `[turn_provenance ...]` trailers.
- `src/bin/p1_ladder.rs`: controlled `R0 -> R9` (+ `R7m` MinHash ablation)
  retrieval benchmark harness with paired bootstrap 95% CIs.
- `src/bin/mindfall_bench_retrieval.rs`: 63.5K locked-corpus pure-Rust
  retrieval, Stage-2 reranker, `--replay-protocol`, and isolated cold/warm
  `--bench-get-memories` benchmark harness.
- `tests/`: 10-test P0 correctness suite (`p0_correctness.rs`), plus protocol,
  retrieval, runtime, embedder/ingest, Codex regression, `reranker_tests.rs`,
  and Phase 0–7 contract/sprint suites (`phase0_contract_tests.rs` through
  `phase5_6_sprint2_tests.rs`, `phase7_codegraph_mcp_tests.rs` — **`171/171`
  Rust tests** across `23` test targets, `+` 0-test doctest target;
  `runtime_tests=34`, `phase4_sprint1_tests=10`, `phase5_6_sprint2_tests=7`,
  `embedder_ingest_tests=5`, `memory_page=6`).
- `train/`: strictly offline GPU training, dataset preparation, evaluation,
  failure attribution, and GGUF export scripts (`train_retriever_150m.py`,
  `train_approach1_lora.py`, `run_online_rpo.py`, `eval_approach1.py`,
  `eval_general_capability.py`, `analyze_failure_breakdown.py`,
  `compute_p57_bootstrap_ci.py`, `replay_approach2_ideas.py`,
  `eval_scip_evidence_compression.py`, `run_a2_qualification_pipeline.py`,
  `export_mongrel_kv_golden.py`, `approach2_cross_attn.py`, `approach2_v5_*.py`,
  `approach2_p58_mongrel_kv.py`, `approach2_p57_dual_channel.py`, `approach2_v6_literal_channel.py`, `approach2_v63_set_reader.py`,
  `approach2_p52_query_emitter.py`, `approach2_p53_pocket_emulator.py`,
  `approach2_p53b_combined_eval.py`, `train_approach2_mongrel_kv_lora.py`,
  `build_v2_grounded_datasets.py`,
  `build_v3_approach1_datasets.py`, `build_v3_counterfactual_dataset.py`,
  `build_v4_approach1_datasets.py`, `build_v5_counterfactual_dataset.py`,
  `squeeze_gguf_2d.py`, `memory_protocol.py`, `test_train_suite.py` —
  **`124` local Python tests OK (`skipped=55`, no local torch)**; A100 Wave 3 v2
  Torch+PEFT `121/121` passed, `0` skipped, `0` errors).
- `data_scripts/`: commercial-clean, anti-leakage dataset builders and auditor.
- `docs/`: architecture, protocol specification, verified benchmarks, and TriPi
  ARM64/NPU deployment guide.

## Invariants

- **Zero Python on MongrelDB:** All database schema, writes, supersessions,
  searches, and runtime execution stay 100% Rust (+ C/C++ via TriPi or
  `llama.cpp`). Python in `train/` and `data_scripts/` operates strictly offline
  on flat JSONL/JSONL.GZ/f32/safetensors/GGUF/ONNX files and must NEVER import
  or connect to MongrelDB.
- **Standalone `mongreldb-core` dependency:** `Cargo.toml` pins crates.io
  `mongreldb-core = "0.70.4"` (do not reintroduce local relative path overrides).
  Snapshot-pinned reads in `src/store.rs` use `0.70.4`'s native
  `query_for_current_principal_at_snapshot` and
  `search_for_current_principal_at_snapshot`, and `get_memories_by_row_ids_at`
  uses `O(|row_ids|)` point lookups (never a full-table scan).
- **Bi-temporal & fail-closed boundaries:** Active reads filter strictly to
  `tenant_id`, `repo_id`, and `state == "active"`; `as_of` reads filter to
  `valid_from_ts <= ts AND valid_to_ts >= ts` using non-null `i64::MAX` open
  ends. Timestamps are always `TimestampNanos` (`i64` nanoseconds). Never mix
  milliseconds and nanoseconds.
- **Zero-re-embed separation:** High-frequency access/utility updates go to
  `memory_stats` only (never rewriting `memories` or re-embedding unchanged
  chunks).
- **Approach 1 multimodal, weighting & masking contract:** Primary backbone is
  `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` (`enable_thinking=False`). LoRA
  must target language-model layers only, keeping `vision_tower`, `audio_tower`,
  and `multi_modal_projector` 100% frozen so merged GGUFs remain drop-in
  compatible with NVIDIA's official `mmproj` and `DFlash` drafter. Every
  `<mem_result>...</mem_result>` span (paired, self-closing, or truncated tail)
  must be masked to `-100` during SFT. Exact-copy weighting
  (`--symbol-loss-weight 2.5`) is the v3 winner (`+54.6%` exact-symbol fidelity);
  any future RPO pass must use a frozen post-SFT reference **and** online
  live-retrieved citation IDs (offline static-ID pairs drift live grounding).
- **Stage-2 reranker opt-in & fast fresh reads (`v0.2.0`):** Keep Stage-2
  reranking strictly opt-in (`self.reranker.is_some() || !q.symbols.is_empty()` —
  never triggered by speculative prefetch alone), default
  `speculative_prefetch = false` unless `--reranker-dir` is configured, and use
  `search_with_records` + `get_memories_by_row_ids` (with fail-closed
  `MemoryRecord::from_cells` on scope/temporal fields) for authorized fresh reads.
- **TriPi GGUF 2D tensor descriptor requirement:** `llama-quantize` pads tensor
  dims to 4D; always run `train/squeeze_gguf_2d.py` before `tripi-pack-npu`.
- **`Mindfall-P2c-768d` safetensors prefix:** Fine-tuned retriever weights store
  tensors under `backbone.*`; both Rust (`CandleBertEmbeddingProvider`) and
  Python loaders must detect/strip `backbone.` cleanly.
- **Approach 2 invariants (v3 / v4):** Base decoder stays 100% frozen,
  cross-attention gates (scalar in v1–v3, residual-RMS-matched per-channel
  `[d_model]` in v4 via `--per-channel-gate --rms-match-residual`) initialize to
  exact `0.0` (step-0 identity `max_diff <= 1e-6`), safetensors checkpoints
  persist `per_channel_gate` / `rms_match_residual` metadata, `MidLayerQueryHead`
  guards `attention_mask.shape[1] == h.shape[1]` for 1-token KV-cached decode,
  v3/v4 use multi-slot compressed KV (`S=16, d_kv=384`), and training combines
  differentiable top-k `log_softmax` attention bias, auxiliary InfoNCE +
  cross-attention supervision, and (v4) exact divergent-token counterfactual
  unlikelihood loss (`--cf-unlikelihood-weight`).
- **Approach 2 v5–`P5.8` & Bolt KV-sharing invariants:** `Nemotron-3.5-Bolt-E4B`
  (`gemma4_text`, 42L) has `attention_k_eq_v=False` (distinct K & V),
  `scaling=1.0`, owning layers `0..23`, shared consumers `24..41`, full layers
  `[5, 11, 17, 23, 29, 35, 41]` (`head_dim=512`, `partial_rotary_factor=0.25`,
  `rope_theta=1e6`), and donors `22` (sliding, window `512`) / `23` (full). In
  `P5.8`/`P5.7` **MongrelKV**, do **not** tune `donor_23_only` alone (`0.08`
  zero-shot). For long-context (`> 512`-tok) multi-doc inputs, **`fa_plus_22`**
  (`(5, 11, 17, 22, 23)`, `18,432` BF16 / `9,792` Q8 / `5,184` Q4 B/tok,
  mirrored in Rust `MongrelKvScope::FaPlus22`) **supersedes `top_17_23`**
  (`ansF1=0.1916` vs `0.1483` at identical theoretical bytes/tok on
  `p57_suite2_chat_v2_100q`, descriptively matching full text-RAG `0.1904`
  with `0.0%` invalid numeric citations and `0` doc tokens in the generation
  prompt; doc prefix is still prefilled per query for KV extraction). Always
  enforce: (a) absolute `q_start_pos`/`self_k_start_pos` `sliding_window=512`
  masking (bias strictly before mask; never prepend a duplicate `<bos>` to
  `q_ids`), (b) multi-EOS stopping `{1, 50, 106}` with stop-before-append,
  (c) safe XML evidence packing preserving `[/mem:id]` and `</mem_result>`
  (failing closed to empty evidence on impossible budgets), (d) startup
  `d_len > 512` `full_0_23` equivalence gate with finite-logit/cosine checks
  (`cos >= 0.995`), and (e) fail-closed `PocketEmulator384`
  `reader_doc_proj_sha256` compatibility checking (rejects BOTH missing and
  mismatched fingerprints unless `--allow-unmatched-pocket` is explicitly set).
  Raw MongrelKV leaks `31–44/50` DiD probes when forbidden docs are injected
  directly — DB pre-filter auth and the `CrossDocSpanReader` (`0/600`
  `forbidden_slot_copy`) remain mandatory front gates; long-context Suite 2
  reader-bypassing evaluation is explicitly labeled experimental. Phase 4
  Rust helpers (`MongrelKvScope`, `can_attend_with_window`,
  `validate_mongrel_kv_scope`) and **17/17 Phase 4–6 modules** are live-wired
  into `MindfallRuntime` / `mindfall_runtime` CLI (`v0.3.1` released at
  `c4ff9c7`; Phase 2+3 commits target `master`, reserving `v0.4.0` for the
  proven Approach 2 champion). Cartridge v1 SHA-256 covers entries only
  (`scope_authenticated: false`, `verification_mode:
  "integrity_and_expectations_matched"`). `MongrelKvPageSession` uses
  `read_bounded_file` (TOCTOU-free), retains at most one decoded variant per
  `prefix_key` under `max_decoded_cache_bytes = 128 MiB`, checks `ws_key` on
  eviction pruning, and temporarily pins staged admissions. `multimodal_evidence`
  runs `redact_secrets` fail-closed on `media_ref`/`source_revision`, keeps
  `as_of_ts` historical visibility, and defers `.to_string()` via
  `BorrowedCandidate` to the `<= 256` / `<= 16 MiB` winners (`MAX_MULTIMODAL_SCAN_ROWS
  = 1_024`). `PipelineScheduler` gates speculative prefetch on positive,
  authorized repos, computes true `interval_overlap_us`, and cancels/advances
  scope epoch on committed mutations/retires. All Phase 4–6 CLI subcommands
  reject `--mcp` with exit 2 (`--route-shards` also rejects `--repo-slug`
  unconditionally). Atomic DB-outbox receipt persistence lives in
  `turn_ledger_outbox` (committed inside the same MongrelDB transaction as
  memory mutations, verifies stored `payload_sha256`, rejects malformed pending
  rows, and heals append-before-head crash windows via writer-only
  `TurnLedger::open_and_recover` when trailing entries match pending outbox
  receipts; `--verify-ledger` remains strictly read-only). For Approach 1 `v4.2`/`v4.3`, use `--profile v4.2` (fail-closed
  `read_only_supersedes == 0`) or `--profile v4.3` (also rewrites recognized
  `mode="as_of"` queries on supersede turns to active-head `mode="hybrid"` and
  rejects non-active target headers in `audit_v4_artifacts`). Full-epoch
  warm-start at `lr > 2e-5` triggers an overfit-risk warning in
  `train_approach1_lora.py` (prefer fresh 1-epoch SFT or a short `--max-steps`
  run at `lr <= 1e-5`). On `agent-orange`, the current `tripi-server` binary is
  `/home/thomas/tripi/build/tripi-server` (`v1.12.2` live-verified in Gate 11 &
  Gate 12, `v1.12.1` in Gate 10, `v1.12.0` in Gate 9; not
  `/home/thomas/projects/tripi/build/tripi-server` `1.9.0`).
- **Commercial-clean & anti-leakage hygiene:** Never mix NC/ShareAlike sources
  into commercial training artifacts; never leak `has_answer` labels, locked
  test IDs, or future git/IDF state into training or chronological replay.
- **Naming & clean-room rule:** Use Mindfall / MongrelDB-native names and
  standard academic/mathematical terminology only — never third-party memory
  product or project names. Preserve upstream dataset/model license notices.

## Work Rules

1. Plan first. Code second.
2. Never commit, tag, push, or release without explicit approval.
3. Preserve unrelated changes and archived model directories (never overwrite
   `approach1/` when running `approach1_v2/` or `approach2/`).
4. Match existing Rust style and use typed `thiserror` errors (`MindfallError`).
5. Add focused tests beside affected code.
6. Verify all Rust and Python gates before claiming completion.
7. Keep `README.md` and `docs/` current.
8. Never add AI attribution, co-author trailers, or generated-by metadata.

## Verification

```bash
# Rust gates
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy --lib --features llama-ffi -- -D warnings
cargo test

# Offline Python training/eval gates
python3 -m py_compile train/*.py data_scripts/*.py
python3 -m unittest discover -s train -p 'test_*.py'
```
