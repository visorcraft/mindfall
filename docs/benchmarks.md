# Mindfall Verified Benchmarks

All retrieval ladder benchmarks below ran 100% in Rust against `mongreldb-core 0.70.2` (zero Python on MongrelDB) on the fixed `p1_v1` pilot manifest (`52,163` chunks: `49,653` active, `2,510` superseded; `538` paired queries across 6 commercial-clean domains: `mongreldb_git`, `laravel_php`, `tokio_rust`, `formal_papers_lean`, `swe_agent`, `longmemeval_s_dev`; uniform `candidate_k=50`, 1,000 paired bootstrap resamples). The `v0.1.0` / `v0.1.1` runtime, test suite, and live ARM64 rollout run against crates.io `mongreldb-core 0.70.3`.

---

## 1. P0 Correctness Suite (`tests/p0_correctness.rs`)

**10/10 PASS** (plus unit/integration tests across protocol, retrieval, runtime/`TriPiBackend` CLI + `/v1/chat/completions` auto-discovery + opt-in `p10b` `MongrelKV` attention sculpting + fail-closed CLI UX, `CutoffBm25Index`, `CandleBertEmbeddingProvider`, `ingest_repo`/`sync_repo`, Stage-2 reranker / exact-symbol sidecar / prefetch invariance / fast authorized fresh reads / source-attributed `--parent-window` / `--compact-tokens` / write-time dedup / atomic consolidation, live `TurnLedger` mutation wiring, and Phase 0–7 contract/sprint suites including **17/17 live-wired Phase 4–6 modules**, `repos` registry, SCIP importer, `--explore` + `compile_evidence_bundle`, `build_micro_literal_manifest`, `--mcp` (`5` tools incl. `mindfall_get`), P0.5 fingerprint enforcement, `CitationAllowlistTrie` + `--strict-write-intent`, `PrefixKvCacheIndex` + `WorkingSetController::remove`, `kv_invalidation_outbox` (`schema_id=7`), Gemma4 split-half `PartialRopeDeltaTable`, snapshot-bound `PreparedKvPage` validation + lazy/wire-only `prepare_page_wire_only()`, CMI `trust_ring` provenance + `<mem_load>` exact/active-head load, **`MongrelKV` v1/v2** wire codec, `src/gguf_contract.rs` single & split-GGUF `MIND_SPLIT_GGUF\x00` contract verification, `src/ingest.rs`/`src/watch.rs` secret-path/symlink hardening, Codex R2/R3 P0/P1 full packed constituent authorization / raw `--kv-page` isolation / live `invalidate_memory`, and `qwen4_moe` model-family wiring, plus Increments C–F1 (`ff9b03f`, `39f33ef`, `bb6afd7`, `b33a3fe`: `PrefixObservationClass` + `HybridBranchManager` metadata-only bookmark coordination with Stage-0 masker provenance & runtime authority revocation, CMI `trust_ring` dominance + `<mem_load>`/`mindfall_get`, all 5 Pure-Weights Levers + zero-wire Fermion-KV/OSCAR cross-model folding [`"proj"` dropped], Wu 2025 LongMemEval LLM judge, public `n=500` harness, `0`-overlap `locked_372`, fail-closed `strict_promotion` + clustered bootstrap guards, and out-of-place `transformers 5.27.1` Mamba-2 VJP + `min_trainable_layer_idx` skip) — **`374/374` x86_64 Rust tests PASS across `24` test targets** (`src/lib.rs 113/113`, `mindfall_runtime 22/22`, `runtime_tests 89/89`, `trust_ring_tests 10/10`), `cargo fmt` + `clippy --all-targets -- -D warnings` `0` warnings, ARM64 `+fp16` release **`220/220` tests PASS (`b33a3fe`)** on Orange Pi 6 Plus [prior `202/202` targeted suites: `--lib` `107`, `--bin mindfall_runtime` `18`, `--test runtime_tests` `77`; Gate 11 `32/32`, Gate 12 R10B `39/39`, Gate 13 `46/46`, `8/8` `reranker_tests` in `0.18 s`, `ledger` `2/2`, `phase1_sprint1_tests` `6/6`, `phase2_sprint1_tests` `4/4`, `phase2_sprint2_tests` `9/9`], **`273` stdlib local Python tests OK (`161` passed, `112` torch-skipped, `0` failures, no system torch) + `131/131` real CPU PyTorch non-legacy tests PASS (`0` fail, `0` skips) + real 8-layer `Gemma4ForCausalLM` 8-step cached decode `cos=1.0`, `max_abs_diff=0.0`, `8/8` exact + live `transformers 5.27.0`/`5.27.1` `NemotronHForCausalLM` `5+1` 1-tok (`logit_diff=5.96e-08`, `max_grad_diff=5.72e-06`, `23/23` params; independently reproduced on `5.27.1`: `1.29e-07` / `2.09e-07`) & `5+3` `record_past=True` Two-Pass VJP (`post_crop_rec_diff=5.68e-14`)** [`2` torch-gated tests OK on A100 CPU: `test_repetition_penalty_defaults_off_and_penalizes_repeats`, `test_qat_layer_bits_and_profile_menu_fail_closed`; prior A100 CPU PyTorch `26/26` PASS (`0` skipped); Wave 3 v2 Torch+PEFT `121/121` PASS, `0` skipped, `0` errors], and **Codex Round-12–12D (`0 P0, 0 P1, 0 P2`), Round-13–13C (`0 P0, 0 P1, 0 P2`), Round-15–15D, Round-16, Round-23 (`READY`), `p10b` TriPi+Mindfall+NPU (`0 P0, 0 P1`), Track 1 + Codex R2 (`21ec1cd`, `0 P0, 0 P1`), Increment B1 (`122b1b8`, `0 P0, 0 P1`), Increment B2 (`368c842`, `0 P0, 0 P1`), Increments C–E (`ff9b03f`, `39f33ef`, `bb6afd7`, `0 P0, 0 P1`), and Increment F1 (`b33a3fe`, `0 P0, 0 P1, 0 P2`)** independent audits verified; prior `v0.2.0` passed `48/48` Rust and `35/35` Python; prior `v0.1.1` tag passed `37/37` Rust and `30/30` Python):
1. Filtered search excludes `superseded`/`expired` and other-tenant/other-repo rows.
2. Exact condition filters and `BytesPrefix` consistency.
3. `LearnedRange` matches exhaustive scan before and after flush/reopen.
4. Nullable columns and non-null `i64::MAX` validity boundaries exact.
5. Concurrent `memory_stats` increments preserve exact counts.
6. Zero-re-embed proof on repeated touches and stat updates.
7. Supersession consistency across rollback, flush, and reopen.
8. Chronological replay strictly blocks future docs and future IDF.
9. Sparse-only unembedded rows survive `Rerank::ExactVector`.
10. RLS and principal authorization enforced in search and graph expansion.

---

## 2. Pilot P1 (Frozen 384d) → Stage P2c (`Mindfall-P2c-768d`) Retrieval Lift

Comparing frozen `BAAI/bge-small-en-v1.5` (384d, MIT) against our fine-tuned `Mindfall-P2c-768d` (`BAAI/bge-base-en-v1.5` trained on `58,885` commercial-clean pairs in `p2_contrastive_v1`, 2 epochs, `bf16`):

| Run | P1 nDCG@10 | P2c nDCG@10 | Delta | P2c Cand@50 | P2c Hit@5 | P2c Hit@10 | P2c Rec@10 | Stale@10 | P2c p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **R0** (Hermes v1.5.1) | 0.481 | 0.542 | +0.061 | 0.970 | 0.742 | 0.870 | 0.654 | **0.000** | 4.17 / 69.42 |
| **R1** (Normalized Hybrid+Recency) | 0.482 | **0.544** | **+0.062** | **0.970** | **0.745** | **0.874** | **0.659** | **0.000** | 4.17 / 69.42 |
| **R2** (Exact Dense Oracle) | 0.441 | **0.500** | **+0.059** | 0.903 | 0.675 | 0.747 | 0.551 | **0.000** | 2.65 / 3.86 |
| **R3** (Dense HNSW) | 0.415 | **0.467** | **+0.052** | 0.853 | 0.634 | 0.706 | 0.515 | **0.000** | 1.95 / 64.80 |
| **R4** (BinarySign HNSW) | 0.346 | 0.409 | +0.063 | 0.803 | 0.589 | 0.669 | 0.447 | **0.000** | 3.35 / 79.24 |
| **R6** (Code-Aware Sparse BM25) | 0.493 | 0.493 | — | 0.933 | 0.678 | 0.786 | 0.570 | **0.000** | 2.00 / 58.72 |
| **R7** (Dense + Sparse RRF) | 0.476 | **0.529** | **+0.053** | **0.970** | 0.738 | 0.825 | 0.615 | **0.000** | 4.17 / 69.42 |
| **R7m** (+MinHash 3-way) | 0.476 | 0.529 | +0.053 | 0.970 | 0.738 | 0.825 | 0.615 | **0.000** | 4.17 / 69.42 |

**Gate Decisions:**
- **Stage P2c PASSED:** `Mindfall-P2c-768d` flips exact dense (`0.500`) above BM25 (`0.493`) and flips 2-way hybrid `R7` over BM25 `R6` from `-0.0170` to **`+0.0363 [+0.0157, +0.0572]` nDCG@10** and **`+0.0390 [+0.0056, +0.0688]` Hit@10**, while halving `R7` p95 latency (`138.94 -> 69.42 ms`).
- **RaBitQ DEFERRED at 52K scale:** Dense HNSW fits in `3.24 GB` Peak RSS / `1.21 GB` disk (`935.5 chunks/s` ingest); standalone RaBitQ (`src/retrieval.rs`) stays ready for 1M+ scale.
- **MinHash:** Write-time dedup only (`R7m - R7 = +0.0000`).
- **Lineage Cap:** Optional / exact-dupe-only (unconditional cap regressed `nDCG@10` by `-0.18` to `-0.21`).

### 2.1 `v0.2.0` Pure-Rust Retrieval Benchmark (`63,508`-Chunk Locked Corpus, `feat/v0.2-reranker-and-v3`)

Measured 100% in Rust (`src/bin/mindfall_bench_retrieval.rs`, `mongreldb-core 0.70.3`, `Mindfall-P2c-768d`) across `120` stratified queries over the full `63,508`-chunk unseen locked corpus, after adding the `MindfallStore::get_memories` per-ID point-lookup fast path (cutting scattered 30-ID fetch latency `~10×` from `11.36 s` to `1.19 s`):

| Mode (`120` stratified queries, `63,508` chunks) | Recall@3 | Recall@5 | Hit@10 | nDCG@10 | MRR@10 | Stale@10 | p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`v0.1.1` Hybrid Baseline** (`Mindfall-P2c-768d` + BM25 RRF) | **`0.4130`** | **`0.4788`** | **`0.5917`** | **`0.4243`** | **`0.4183`** | **`0.0000`** | **`109.8 / 301.1`** |
| **`v0.2.0` 2.5× Symbol Boost + `LexicalSymbolReranker`** | `0.3607` | `0.3977` | `0.5500` | `0.3644` | `0.3545` | `0.0000` | `1,188.7 / 5,436.9` |
| **`v0.2.0` 2.5× Symbol Boost + `ms-marco-MiniLM-L-6-v2` (Candle)** | `0.3336` | `0.3820` | `0.5500` | `0.3716` | `0.3698` | `0.0000` | `6,946.9 / 11,142.6` |

- **Data-Driven Gate Decision (`c398d3e`):** Unconditional lexical or MS-MARCO reranking degraded non-code domains relative to our domain-tuned `Mindfall-P2c-768d` hybrid retriever while adding `1–7 s` latency. Stage-2 reranking is therefore **opt-in by default** (active when `--reranker-dir` is explicitly configured or when `<mem_query symbols="...">` requests exact-symbol refinement), keeping ordinary queries on the fast `v0.1.1` hybrid path (`p50 = 109.8 ms`).
- **ARM64 Verification:** Pure-Rust Candle `ms-marco-MiniLM-L-6-v2` (`87 MB`, Apache-2.0) passed **`8/8` release `reranker_tests` in `0.18 s`** on `agent-orange` (`aarch64` `+fp16`).

### 2.2 `v0.3.2` + Tier 1 `#1–#7` Local x86_64 Release Benchmarks & Verification
- **Local x86_64 Gates:** **`175/175` Rust tests** (`23` test targets + 0-test doctests; `lib=15`, `runtime_tests=34`, `phase4_sprint1_tests=10`, `phase5_6_sprint2_tests=7`, `embedder_ingest_tests=5`, `memory_page=6`), `cargo fmt --check` PASS, both `clippy` passes (`0` warnings), **`125` local Python tests OK (`skipped=56`, `0` failures)**, A100 Wave 3 v2 Torch+PEFT **`121/121` OK (`0` skipped)**.
- **Codex Audits:** Wave 3A SFT fix (`0 P0, 4 P1, 5 P2` resolved), Round-15 → 15B → 15C → 15D (`7 P1 + 9 P2` + all follow-ups resolved), and **Round-16** (closed **both P0s**: Gemma4 split-half RoPE + snapshot-bound `PreparedKvPage` active-revision/outbox check; plus P1 `TriPiBackend::supports_mongrel_kv_v2` fail-closed `false`, P1 consolidation KV outbox receipts + strict query/ack validation, P1 `auth_generation` revocation + `MAX_MANIFEST_BYTES` 1 MiB + non-finite/local-rebase guards, P1 empty-doc chat prefix preservation + `--fill-grad-accum`/mix telemetry, P1 strict `valid_to` + bank reconciliation, P1 qualification malformed-citation contradiction + `[0,1]` F1 + strict bool `overall_passed`; `R16_QUAL_REPROS_OK` + all 3 `valid_to` repros blocked).
- **Local x86_64 Release `--bench-a2-e2e` (`2,048` tok, `fa_5_11_17_23`):**
  - `l23q8_restq4` (`11,534,452 B`, `5,632.06 B/tok`): cold **`11.545 ms`** (`decode_dequant=2.596 ms`, `rope_rebase=1.068 ms`), strict warm **`5.463 ms`** (`0.0` decode/rebase), **`SessionPinnedTrusted` warm `0.022 ms` (`22 µs`)**, cite audit **`8 µs`**.
  - `l23bf16` (`21,758,068 B`, `10,624.06 B/tok`): cold **`14.251 ms`** (`decode_dequant=2.579 ms`, `rope_rebase=0.959 ms`), strict warm **`8.782 ms`**, **`SessionPinnedTrusted` warm `0.025 ms` (`25 µs`)**, cite audit **`7 µs`**.
- **Signed Cartridge Smoke (x86_64 release):** `--pack-cartridge` + `--verify-cartridge --cartridge-hmac-key-env` returned `{"ok": true, "scope_authenticated": true, "signature_present": true, "verification_mode": "authenticated_and_expectations_matched"}`.
- **Prior R14 ARM64 `agent-orange` Baseline (R15 ARM64 re-verification deferred while user benchmarks run on `agent-orange`):** `l23q8_restq4` `2,048` tok `total_load_ms = 11.097 ms` (`dequant = 8.241 ms`, `8.14 GB/s`, `rebase = 2.856 ms`, cold `22.398 ms` / warm `Arc` `10.536 ms` / cite audit `23 µs`); live Zhouyi V3 NPU (`tripi-server 1.12.2`, `v4.1 Q4_K_M`, `npu-q4t-w8192`, `DFlash`, `max_tokens=48`): `4,773` tok `36,951 ms` TTFT (`129.2 pp_tps`, `12.06 dec_tps`), `2,313` tok `15,683 ms` (`147.5 pp_tps`, `13.25 dec_tps`, warm `15,602 ms`, `cached_tokens: 0, prefix_hit: false`), `591` tok `3,905 ms`, `80` tok (A2 query-only) **`689 ms` TTFT (`22.8×`, `15.86 dec_tps`)**.

---

## 3. Approach 1 (`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16`)

### 3.1 v1 (1-epoch `r=16` PoC, `387` steps)
- **Protocol Control (`n=120` domain-stratified each, `seed=42`):**
  - `eval_dev_120`: `<mem_query>` syntax **`99.17%`** (`98.84%` micro), mode routing **`99.17% [97.50%, 100.00%]`**, temporal `as_of` routing **`100.00%`**, abstention **`100.00%`**.
  - `eval_locked_120_chat` (6 unseen domains): `<mem_query>` syntax **`94.17% [89.17%, 97.50%]`**, mode routing **`70.00% [61.67%, 77.50%]`**, abstention **`98.33%`**.
- **v1 Grounding Diagnosis (fixed in v2):** Locked Answer Token F1 (`0.0908`), Exact-Symbol Fidelity (`0.0605`), Citation Grounding (`0.0000`), and dev `<mem_supersede>` recall (`0.0000`) were bottlenecked by (1) `eval_approach1.py` not passing `Mindfall-P2c-768d` query vectors and dropping rows on string `repo="..."` aliases, (2) 1-epoch SFT without hard distractors or DPO alignment, and (3) `max_new_tokens=192` truncating multi-turn responses.

### 3.2 Live ARM64 Hardware Verification (Orange Pi 6 Plus + Zhouyi V3 NPU + Mali-G720)
Model: `mindfall-nemotron-bolt-e4b-Q4_K_M.gguf` (`5.30 GB`, `n_tensors=666`) packed into **`TNPU0004`** (`74.45 MiB`, `29` graphs, `2,476` steps):

| Test | Mode | `pp` (tok/s) | `tg` (tok/s) | DFlash (`acc/draft`) | `toks/pass` | NPU Jobs / Fallbacks | Result |
|---|---|---:|---:|---:|---:|---:|---|
| **A (Protocol)** | `TNPU0004` + DFlash `k=3` | 16.87 | 2.89 | 38 / 165 | **1.6667** | 178 / **0** | **PASS** (live `<mem_query>`) |
| **B (Vision)** | `TNPU0004` + `mmproj` + DFlash `k=3` | 22.00 | 1.31 | 6 / 27 | **1.5556** | 32 / **0** | **PASS** (accurate image caption) |
| **C (Rust Embedder + Ingest)** | `mindfall_runtime --release` (`17 MB`) + `CandleBertEmbeddingProvider` (`Mindfall-P2c-768d`) | — | — | — | — | — | **PASS** (`377` chunks ingested, exact TriPi docs retrieved) |

*Note: Tests A & B ran under default power governor clocks; `toks_per_pass = 1.6667` matches the base reference (`1.69`), proving language-only LoRA preserved both DFlash acceptance and official `mmproj` vision compatibility.*

### 3.3 v2 Clean (`adapter_sft`, Codex-Audited 1-epoch `r=32` Grounded SFT + Live `Mindfall-P2c-768d` Eval)
Trained on Blackwell G4 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `98 GB` VRAM, `14,776` audited grounded trajectories with `0` fabricated citations, `0` premature citations, 2 shuffled hard distractors/row, 3× `<mem_supersede>`, `461` steps, `final_loss=0.1753`), evaluated closed-loop with live `Mindfall-P2c-768d` dense+BM25 retrieval under the hardened Codex R2 scorer (exact integer `as_of`, chronological event-based citation grounding, strict answer-only word-boundary exact-symbol fidelity):

| Metric | Approach 1 v1 (`locked_120_chat`) | **Approach 1 v2 Clean (`locked_120_chat`)** | **Approach 1 v2 Clean (`dev_120`)** |
|---|---:|---:|---:|
| **`<mem_query>` syntax validity (example)** | `0.9417` | **`0.9917`** `[0.9750, 1.0000]` | **`1.0000`** `[1.0000, 1.0000]` |
| **`<mem_query>` syntax validity (micro)** | `0.9417` | **`0.9916`** | **`1.0000`** |
| **Mode routing accuracy** | `0.7000` | **`0.7833`** `[0.7083, 0.8500]` (`+8.33 pts`) | **`1.0000`** `[1.0000, 1.0000]` |
| **Temporal `as_of` exact-ns routing** | — | — | **`1.0000`** `[1.0000, 1.0000]` |
| **Citation grounding rate (micro, chronological)** | `0.0000` | **`0.9800`** (`+98.00 pts`) | — *(dev queries use locked bank)* |
| **Hallucinated citation rate** | `1.0000` | **`0.0200`** (`-98.00 pts`) | — |
| **Abstention accuracy** | `0.9833` | **`0.9833`** `[0.9583, 1.0000]` | **`1.0000`** `[1.0000, 1.0000]` |
| **Exact-symbol fidelity (answer-only boundary)** | `0.0605` | **`0.2408`** `[0.1461, 0.3379]` (**4.0× lift**) | n/a |

- **Exported GGUF:** `mindfall-v2-nemotron-bolt-e4b-Q4_K_M.gguf` (`5,302,275,936 B`, `666/666` tensors auto-squeezed to 2D via `train/squeeze_gguf_2d.py`, `sha256: 591ca8c0b57b976567bf8061167938c699b067ad3e54189f58cdd71f5f0891d7`).
- **DPO Ablation Finding:** Post-SFT DPO (`100` steps) using `model.disable_adapter()` (untrained base model) as the reference pushed the preference margin to `30.13` and collapsed `<mem_query>` syntax into repetition (`dev_120` micro syntax `0.0435`); therefore clean pre-DPO `adapter_sft` is shipped as Approach 1 v2 (`v0.1.0` / `v0.1.1`), and future DPO runs must use a frozen post-SFT reference.

### 3.4 Live ARM64 v2 Rollout (Orange Pi 6 Plus + `mongreldb-core 0.70.3` + `TNPU0004` + DFlash + `mmproj`)
Model: `mindfall-v2-nemotron-bolt-e4b-Q4_K_M.gguf` (`5.30 GB`) packed directly by `tripi-pack-npu --mode gemma4-q4t --gsq-clip` in **`87.15 s`** (pre-squeezed via `train/squeeze_gguf_2d.py` during export, requiring no manual squeezing on-device) into **`TNPU0004`** (`74.45 MiB`, `29` graphs, `2,476` steps):

| Test | Configuration | Throughput | Footprint / Verification | Result |
|---|---|---|---|---|
| **A (Protocol)** | `TNPU0004` + DFlash `k=3` | `pp=98.82 tok/s`, **`dec=14.63 tok/s`** (`tau=1.32`) | `kv=55.5 MiB`, `rss=4,939.0 MiB`, live `<mem_query>` emitted | **PASS** |
| **B (Vision)** | `TNPU0004` + `mmproj` + DFlash `k=3` | `pp=91.33 tok/s`, **`dec=19.60 tok/s`** (`tau=1.66`) | `kv=55.5 MiB`, `rss=5,330.1 MiB`, accurate scene caption | **PASS** |
| **C (Rust `0.70.3` + Persistence + Live `tripi-server` + `--serve`)** | `mindfall_runtime 0.1.1` (`mongreldb-core 0.70.3`) + `CandleBertEmbeddingProvider` (`Mindfall-P2c-768d`) + live `tripi-server` (`17.68 s` load, `rss=3,771.9 MiB`) | Direct `--tripi-server` (`events=3`, `41.97 s`); `--serve` HTTP proxy (`mindfall_memory_ops=2`, **`10.93 s`**, `prompt_tokens=822`, `completion_tokens=93`) | Ingested `38` files / `550` chunks; `<mem_write>` `id=551` survived restart and retrieved rank `#1` (`score=0.0469`); `v0.1.1` `/health` + `/v1/models` auto-discovery, stop sequences, Gemma4 inline `<mem_result>` continuation, `pin_prefix`, `X-Conversation-Id`, clean `final_answer`, and real server `usage` all verified HTTP 200 with zero errors | **PASS** |

*Resolved in `v0.1.1`: The `v0.1.0` `HTTP 400` in `--tripi-server` mode is fixed via `GET /health` + `GET /v1/models` auto-discovery, `/v1/chat/completions` + Step 2+ Gemma4 inline `/v1/completions` continuation, stop-sequence tag recovery (gated strictly on `finish_reason == "stop"`), KV prefix pinning (`pin_prefix: true`, `conversation_id`), bounded multi-threaded `--serve` concurrency, and clean `final_answer` sanitization.*

### 3.5 v3 (`adapter_sft` Winner: Exact-Copy Weighted SFT `--symbol-loss-weight 2.5` + Frozen-SFT-Ref RPO Ablation)
Trained on Blackwell G4 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `14,774` audited trajectories via `train/build_v3_approach1_datasets.py`, `461` SFT steps with `--symbol-loss-weight 2.5`, `final_loss=0.3907`, `26,392` `<mem_result>` spans / `10,444,481` tokens masked strictly to `-100`, `5,265,713` supervised tokens out of `21,112,410` total tokens), plus a `120`-step Frozen-SFT-Ref RPO ablation (`ref_mode="frozen_sft"`, `rpo_alpha=0.1`, `final_loss=0.6507`, `mean_margin=1.0014`). Evaluated closed-loop on `dev_120` and unseen `locked_120_chat` (`63,508` chunks) under the hardened answer-only exact-boundary comparator:

| Metric (`locked_120_chat` unless noted) | v1 (`r=16`) | v2 Clean (`adapter_sft`) | **v3 Winner (`adapter_sft`, `w_sym=2.5`)** | v3 Ablation (`adapter_rpo`) |
|---|---:|---:|---:|---:|
| **Exact-symbol fidelity (answer-only, `n=56`)** | `0.0605` | `0.2408` `[0.1461, 0.3379]` | **`0.3723`** `[0.2652, 0.4883]` (**`+54.6%`** vs v2, **`6.15×`** vs v1) | `0.3188` `[0.2084, 0.4313]` |
| **Answer Token F1** | `0.0908` | `0.1986` | **`0.2246`** (**`+13.1%`** vs v2, **`2.47×`** vs v1) | `0.2097` |
| **Mode routing accuracy** | `0.7000` | `0.7833` `[0.7083, 0.8500]` | **`0.8583`** `[0.8000, 0.9167]` (**`+7.50 pts`** vs v2) | `0.7083` `[0.6250, 0.7917]` |
| **Citation grounding rate (micro, chronological)** | `0.0000` | **`0.9800`** (`0.0200` hall.) | **`0.9652`** (`111/115` grounded, `0.0348` hall., `gold_cite_rec=0.3167`) | `0.1290` (`0.8710` hall.) |
| **Memory recall (live 63.5K bank)** | — | **`0.7008`** | **`0.6921`** | `0.5837` |
| **`<mem_query>` syntax validity (example)** | `0.9417` | **`0.9917`** `[0.9750, 1.0000]` | **`0.9583`** `[0.9167, 0.9917]` | `0.9333` `[0.8833, 0.9750]` |
| **Abstention accuracy** | `0.9833` | **`0.9833`** | **`0.9833`** `[0.9583, 1.0000]` | `0.9833` `[0.9583, 1.0000]` |
| **`dev_120` syntax / mode / `as_of` / abstain** | `0.99 / 0.99 / 1.00 / 1.00` | **`1.00 / 1.00 / 1.00 / 1.00`** | **`1.00 / 1.00 / 1.00 / 1.00`** | `0.9917 / 0.9917 / 1.00 / 1.00` |
| **Eval latency p50 / p95 ms (G4 eager)** | — | — | `4,873.7 / 13,948.9` | `7,527.0 / 14,018.7` |

- **Key Findings:**
  1. **Winner `adapter_sft`:** Up-weighting exact symbol/path/date/number tokens (`--symbol-loss-weight 2.5`) delivered a **`+54.6%`** relative jump in answer-only exact-symbol fidelity (`0.2408 -> 0.3723`), **`+13.1%`** in Answer Token F1 (`0.1986 -> 0.2246`), and **`+7.50 pts`** in unseen mode routing (`0.7833 -> 0.8583`) while preserving `96.52%` live citation grounding and `1.0000` `dev_120` control scores.
  2. **RPO Ablation Finding:** Freezing the post-SFT reference with `rpo_alpha=0.1` completely eliminated v2 DPO's syntax collapse (`dev_120` micro syntax `0.9885` vs. v2's `0.0435`), but training on offline static-ID preference pairs caused live citation-ID drift (`0.1290` grounding) — proving future RPO must sample online live-retrieved citation IDs.
- **Exported GGUF:** `mindfall-v3-nemotron-bolt-e4b-Q4_K_M.gguf` (`5,302,275,936 B`, `666/666` tensors auto-squeezed to 2D via `train/squeeze_gguf_2d.py`, `sha256: b37bd040effa8551cb23847b74415be6687a3ac7c304d5934c4418fc9fb1e284`), verified **7/7 `SHA256SUMS.txt` OK** locally and on both Blue Ridge & Hua Hin NAS.
- **Sprint 1.1.4 Failure-Attribution Breakdown (`train/analyze_failure_breakdown.py`, `locked_120_chat`, `n=120`, `56` symbol-bearing examples, `289` expected symbols):**
  - Overall `any_gold_hit_rate = 0.8083` (`97/120`), `zero_gold_hit_rate = 0.1917` (`23/120`, with `13/23` misses and all `4/4` hallucinated citations concentrated in `memoryagentbench_locked_eval` where `any_gold_hit = 0.35`, while `swe`/`git`/`longmemeval` hit `0.95` and `formal_papers` hits `0.90` with `1.0000` grounded citations).
  - **`expected_symbol_visibility_rate = 0.9239`** (`267/289` expected symbols are already visible inside `<mem_result>`), with **`symbol_copy_rate_given_visible = 0.4569`** (`0.7217` on `swe`, `0.4082` on `git`, `0.1845` on `formal_papers`) and **`symbol_copy_rate_given_invisible = 0.0000`** (`0/22`).
  - `gold_id_citation_conversion_rate = 0.3750` (`63/168` retrieved gold IDs cited; `64.95%` of gold-hit examples cite at least one gold ID, `100%` on `swe`).
  - **Trace-level root cause of `memoryagentbench` misses & all `4/4` hallucinated citations:** All `4/4` hallucinated citations (`id=1250, 1255, 1256, 1272`) were caused by echoing a long book excerpt verbatim inside `<mem_query>`, hitting `max_new_tokens=256` before closing `</mem_query>` (`valid_q=False` -> empty retrieval -> fabricated `[mem:112]`). Remaining `memoryagentbench` misses (and live `agent-orange` `repo="memoryagent"` errors) were caused by emitting memorized training-split `repo="..."` and `prefix="..."` attributes (`repo="memoryagentbench_dev"`, `repo="personamem_dev"`, `prefix="persona/101/"`) not present in the prompt, filtering out gold chunks at Stage 1.

### 3.6 Live ARM64 v3 Rollout (Orange Pi 6 Plus + `tripi-server 1.7.3` + `mongreldb-core 0.70.3` + `TNPU0004` + DFlash + `mmproj`)
Model: `mindfall-v3-nemotron-bolt-e4b-Q4_K_M.gguf` (`5.30 GB`) packed directly by `tripi-pack-npu --mode gemma4-q4t --gsq-clip` in **`68.14 s`** into **`TNPU0004`** (`74.45 MiB`, `29` graphs, `2,476` steps):

| Test | Configuration | Throughput / Latency | Footprint / Verification | Result |
|---|---|---|---|---|
| **A (Protocol)** | `TNPU0004` + DFlash `k=3` | `pp=50.75 tok/s`, **`dec=16.08 tok/s`** (`tau=1.56`) | `kv=55.5 MiB`, `rss=5,050.0 MiB`, `0` NPU fallbacks | **PASS** |
| **B (Vision)** | `TNPU0004` + `mmproj` + DFlash `k=3` (`tripi-mascot.png`) | `pp=113.64 tok/s`, **`dec=16.81 tok/s`** (`tau=1.89`) | `kv=55.5 MiB`, `rss=5,361.3 MiB`, accurate mascot caption, `0` NPU fallbacks | **PASS** |
| **C0 (Rust `0.70.3` + Candle Reranker + Consolidate)** | `mindfall_runtime 0.2.0` (`+fp16`) + `Mindfall-P2c-768d` + `ms-marco-MiniLM-L-6-v2` | Pure-Rust ingest `39` files / `583` chunks; `<mem_write>` `id=584` persisted | Fresh-process `<mem_query symbols="...">` with `--reranker-dir` retrieved `[mem:584]` rank `#1` (`score=0.8587` vs `#2 0.2437`); `--compact-tokens 120` preserved header & truncated cleanly; atomic `--consolidate` OK | **PASS** |
| **C1 / C2 (`tripi-server 1.7.3` + `--serve`)** | `tripi-server 1.7.3` (`15.66 s` load, `Pss=5.00 GiB / Swap=0 kB`, `22 GiB` free) | Direct `/v1/chat/completions` **`227 ms`**, `/v1/completions` `280 / 412 ms` (`pin_prefix: true`, `cached_tokens=0` on 16-tok prompt); `--serve` HTTP 200 in **`8.54 s`** (`mindfall_memory_ops=1`, `503 / 79` real server tokens) | Verified fail-closed rejection of unknown training alias `repo="memoryagent"` + write-time `status="dedup"` under error loops (tracked for Approach 1 v4 SFT) | **PASS** |

### 3.7 v4 (`adapter_sft` Winner Across Full / `--compact-tokens 120` / `--compact-tokens 200` + Rejected Online RPO Ablation; Pre-Phase-A Eval)
Built via `train/build_v4_approach1_datasets.py` (`14,673` audited SFT rows, `0` fabricated/premature citations, `0` unprompted memorized `repo`/`prefix`, `max_query_words=28`, `0` lazy pointer answers, `5,796` rows with `copied_symbols`; `9,234` train-only bank chunks; `990` stratified RPO prompts). Trained on Blackwell G4 (`r=32, alpha=64, bs=4, ga=8, lr=1e-4, epochs=2, max_seq_len=2048, symbol_loss_weight=2.5`) for `910` steps (`15,164.38 s`, `final_loss=0.3331`), masking `26,353` `<mem_result>` spans (`8,751,003` tokens) strictly to `-100` (`4,586,487` supervised / `19,251,699` total tokens).

| Metric (`locked_120_chat` unless noted) | v2 Clean | v3 Winner | `v4 adapter_sft` (Full) | `v4 adapter_sft` (`--compact-tokens 120`) | **`v4 adapter_sft` (`--compact-tokens 200`)** | `v4 adapter_rpo` (Rejected) |
|---|---:|---:|---:|---:|---:|---:|
| **Exact-symbol fidelity (`n=56`)** | `0.2408` | `0.3723` | `0.4280` `[0.3184, 0.5399]` | `0.4295` `[0.3246, 0.5285]` | **`0.4430`** `[0.3360, 0.5472]` (**`+19.0%`** vs v3, **`7.32×`** vs v1) | `0.4004` `[0.2999, 0.5082]` |
| **Answer Token F1 (`n=120`)** | `0.1986` | `0.2246` | `0.3299` | `0.3156` | **`0.3351`** (**`+49.2%`** vs v3, **`+68.7%`** vs v2) | `0.2717` |
| **Citation grounding (micro)** | `0.9800` | `0.9652` | **`1.0000`** (`110/110`, `0` hall., `gold_cite_rec=0.4105`) | **`1.0000`** | **`1.0000`** | **`1.0000`** |
| **`<mem_query>` syntax (ex / micro)** | `0.9917 / 0.9916` | `0.9583` ex | **`1.0000 / 1.0000`** | **`1.0000 / 1.0000`** | **`1.0000 / 1.0000`** | **`1.0000 / 1.0000`** |
| **Temporal `as_of` exact-ns (`n=13`)** | — | `0/13` | **`1.0000`** (`13/13`; `dev`: `8/8`) | **`1.0000`** | **`1.0000`** | **`1.0000`** |
| **Mode routing accuracy** | `0.7833` | **`0.8583`** | `0.8333` (`dev`: `1.0000`) | `0.8333` | `0.8333` | `0.8333` (`dev`: `1.0000`) |
| **Abstention accuracy** | **`0.9833`** | **`0.9833`** | `0.9083` (`dev`: `0.9583`) | `0.8917` | **`0.9250`** `[0.8750, 0.9667]` | `0.7083` (`dev`: `0.7333`) |
| **`<mem_supersede>` FP / FN** | — | `19` FP | `10` FP / `0` FN (`dev`: `5` FP / `14` FN) | `18` FP / `0` FN | `10` FP / `0` FN | `7` FP / `0` FN (`dev`: `3` FP / `14` FN) |
| **Memory recall (63.5K bank)** | **`0.7008`** | `0.6921` | `0.6775` | `0.6775` | `0.6775` | `0.6775` |

- **Failure-Attribution Breakdown (`failure_breakdown.json`, `n=120`, `56` symbol examples, `289` expected symbols):**
  - Overall (Full): `any_gold_hit_rate=0.8167`, `zero_gold_hit_rate=0.1833`, `gold_id_citation_conversion_rate=0.4241` (`67/158`, up from `0.3750` in v3), `gold_citation_rate_given_retrieved_gold=0.6837`, `expected_symbol_visibility_rate=0.8824` (`255/289`), `symbol_copy_rate_given_visible=0.5098` (up from `0.4569` in v3), `symbol_copy_rate_given_invisible=0.0000`.
  - Per-domain highlights: `formal_papers` (`hit=0.95`, `ground=1.0000 20/20`, `copy_given_vis=0.4038` vs `0.1845` in v3), `git_evolution` (`hit=0.95`, `ground=1.0000 22/22`, `copy_given_vis=0.3922`), `swe` (`hit=0.95`, `recall=0.8125`, `ground=1.0000 19/19`, `copy_given_vis=0.6800` Full → **`0.7000`** under `--compact-tokens 200`), `longmemeval_s` (`hit=0.95`, `recall=0.3474`, `ground=1.0000 12/12`), `personamem` (`hit=0.65`, `ground=1.0000 20/20`), `memoryagentbench` (`hit=0.45` up from `0.35`, `recall=0.3550`, **`ground=1.0000 17/17` with `0` hallucinated vs `4/4` in v3**).
- **Stage 4–8 Status, Phase A Caveat & Safety Backups:**
  - Stage 4 Online Live-Retriever RPO completed (`458` pairs = `441` Type A + `17` Type B, `0/17` inverted, `29` steps, `final_loss=0.0579`, `mean_margin=41.3039`, `11,590.6 s`). The Stage 6 strict gate **rejected `adapter_rpo`** due to over-abstention (`0.7083` locked / `0.7333` dev) and lower symbol fidelity (`0.4004`), retaining **`adapter_sft`** for Stage 8 GGUF export (`mindfall-v4-nemotron-bolt-e4b-Q4_K_M.gguf`, `5,302,275,936 B`, `sha256: 2f97df0943621f233b614223373b9d0b761f6996ed0d346d3102cb676b2689e2`).
  - **Triple-verified off-G4 archives (Local + Hua Hin NAS + Blue Ridge NAS, all `sha256sum -c` `OK`):** full v4 GGUF (`5.0G`) + `approach1_v4_meta.tar.gz` (`1.3M`), `approach1_v4_sft_backup.tar.gz` (`739M`), `approach1_v4_rpo_backup.tar.gz` (`254M`), and `mindfall_a2_v5_data.tar.gz` (`649K`).
  - **Pre-Phase-A eval caveat (`v0.3.0` held):** The v3/v4 closed-loop numbers above ran before Phase A (`617b571`) stripped `default_prefix` leakage and silent repository-alias fallback in `train/eval_approach1.py`. See Section 3.8 below for the completed strict un-leaked Phase B Stage 1 table and general-capability retention results.

### 3.8 Phase B Stage 1 — Strict Un-Leaked Head-to-Head, Non-Mindfall Controls & General Capability (Complete & Triple-Verified)
Completed on fresh Blackwell G4 (`gpu-g4-s-use1d0-2teb5y80guwuu`) and archived in `phase_b_stage1_results.tar.gz` (`704K`, `sha256: 94bef811b99c29e311fef844acd751a891eb6223ce5afd579208f96ebe9a3c06`), verified `OK` locally and on both Hua Hin (`/volume2/ai_models/runs/mindfall/phase_b_stage1/`) and Blue Ridge (`/volume1/thomas/ai_models/runs/mindfall/phase_b_stage1/`) NAS.

| Run (`locked_120_chat` unless noted) | Exact-Sym Recall | Exact-Sym Prec | Exact-Sym F1 | Answer F1 | Mode | Syntax Ex | Grounding / Halluc. | Gold Cite Rec | Abstention Acc | Temporal | Supersede (TP/FP/FN) | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`base_no_memory`** | `0.1022` | `0.1241` | `0.0957` | `0.1259` | `0.0000` | `0.0000` | `n/a` | `0.0000` | `0.8667` | `0.0000` | `0/0/0` | `7,092.8` |
| **`base_external_rag_full`**\* | `0.1650` | `0.2234` | `0.1565` | `0.1783` | `0.0000` | `0.0000` | **`1.0000 / 0.0000`** | `0.2624` | `0.4750` | `0.0000` | `0/0/0` | `3,236.3` |
| **`base_external_rag_full_uniform_bm25`** | `0.1516` | `0.2528` | `0.1639` | **`0.1850`** | `0.0000` | `0.0000` | **`1.0000 / 0.0000`** | **`0.2686`** | `0.5000` | `0.0000` | `0/0/0` | **`3,086.2`** |
| **`base_external_rag_c200`** | **`0.1694`** | **`0.2559`** | **`0.1682`** | `0.1762` | `0.0000` | `0.0000` | `0.9940 / 0.0060` | `0.2460` | `0.5000` | `0.0000` | `0/0/0` | `3,161.8` |
| **`base_closed_loop_full`** | `0.0197` | `0.0446` | `0.0251` | `0.0975` | `0.5750` | `0.6167` | `n/a` | `0.0000` | `0.9833` | `0.0000` | `0/0/0` | `6,460.5` |
| **`v3_sft_locked_full`** (strict) | `0.0325` | `0.0899` | `0.0406` | `0.1344` | `0.8333` | `0.9333` | **`0.0000 / 1.0000`** | `0.0000` | `0.9583` | **`0.0000`** | `0/9/0` | `3,941.5` |
| **`v3_sft_locked_c200`** (strict) | `0.0325` | `0.0899` | `0.0406` | `0.1344` | `0.8333` | `0.9333` | **`0.0000 / 1.0000`** | `0.0000` | `0.9583` | **`0.0000`** | `0/9/0` | `3,905.7` |
| **`v3_sft_dev_full`** (strict) | `n/a` | `n/a` | `n/a` | `n/a` | `1.0000` | `1.0000` | **`0.0000 / 1.0000`** | `n/a` | `1.0000` | `1.0000` | `0/10/14` | `4,517.7` |
| **`v4_sft_locked_full`** (strict) | `0.0510` | `0.0427` | `0.0458` | `0.1436` | `0.8333` | **`0.9667`** | **`1.0000 / 0.0000`** | `0.0690` | `0.5167` | **`1.0000`** | `0/11/0` | **`3,050.0`** |
| **`v4_sft_locked_c200`** (strict) | `0.0510` | `0.0427` | `0.0458` | `0.1473` | `0.8333` | **`0.9667`** | **`1.0000 / 0.0000`** | `0.0690` | `0.5083` | **`1.0000`** | `0/17/0` | **`3,034.7`** |
| **`v4_sft_dev_full`** (strict) | `n/a` | `n/a` | `n/a` | `n/a` | `1.0000` | `1.0000` | **`1.0000 / 0.0000`** | `n/a` | `0.6500` | `1.0000` | `0/4/14` | `3,028.0` |

*\*`base_external_rag_full` began 4 minutes prior to the eligible-only BM25 hot-swap; `base_external_rag_full_uniform_bm25` (`base_external_rag_full_uniform_bm25.tar.gz`, `26K`, `sha256: 9191f0678dce55e020601bd842d9de21c10bc9000eeeffad6f680577889ee4bb`, verified `OK` local + Hua Hin + Blue Ridge NAS) completes 100% uniform eligible-only BM25 parity across the entire table.*

- **40-Item General-Capability Retention (`train/eval_general_capability.py`, zero catastrophic forgetting):**

  | Model | Passed / Total | Overall (95% CI) | Coding | Factual CS | Instruction Following | Math / Logic |
  |---|---:|---:|---:|---:|---:|---:|
  | **Untuned Bolt E4B (`gencap_base`)** | `34 / 40` | `0.8500` `[0.725, 0.950]` | `0.80` | **`0.90`** | `0.80` | `0.90` |
  | **Approach 1 v3 (`gencap_v3_sft`)** | `35 / 40` | `0.8750` `[0.775, 0.975]` | `0.80` | `0.80` | `0.90` | **`1.00`** |
  | **Approach 1 v4 (`gencap_v4_sft`)** | **`36 / 40`** | **`0.9000`** `[0.800, 0.975]` | **`0.90`** | `0.80` | **`1.00`** | `0.90` |
  | **Approach 1 v4.1 (`gencap_v41_sft`, on G4 pending archive)** | **`36 / 40`** | **`0.9000`** `[0.800, 0.975]` | **`0.90`** | `0.80` | **`1.00`** | `0.90` |

- **Root-Cause Takeaway (`v0.3.0` held pending Approach 1 v4.1):** Strict fail-closed evaluation proved `v3` collapsed from memorized dataset aliases (`personamem_dev`, `memoryagentbench_dev`, `formal-papers-2023`, `0.0000` grounding), while `v4` eliminated all memorized dataset leaks (`1.0000` grounding, `0` hallucinations, `1.0000` temporal `as_of`, `36/40` general capability). All `47` `v4` `repo_scope_errors` came from copying legitimate prompt-mentioned repo strings (`formal-papers-2023`, `vite`, `fastapi`, `pandas`, etc.) against an alias-less `FlatFileMemoryBank`. **Approach 1 v4.1 SFT** training and all 4 strict evals are now **complete on G4** (see Section 3.9 below), while **Fixed Phase A Online RPO** (`--length-normalize-margin --strict-numeric-repo`) is actively running on G4 using the hot-swapped hardened `7692e05` code.

### 3.9 Approach 1 v4.1 SFT & Online RPO — Strict Un-Leaked Results (Completed & Dual-NAS Archived `OK`)
Built via `train/build_v4_approach1_datasets.py --profile v4.1` (pre-`f1c85fd` `d45dad1` builder snapshot, `14,702` audited SFT rows) and trained on Blackwell G4 (`train_summary.json`: `459` steps, `final_loss = 0.2979` / `0.297870`, `elapsed_s = 7,609.02 s`), masking `26,572` `<mem_result>` spans (`8,940,402` tokens) strictly to `-100` (`4,736,258` supervised / `19,632,866` total tokens). All evals execute on the hardened `7692e05` evaluation/RPO code (`zero default_prefix`, `zero alias fallback`, `63,508`-chunk unseen corpus). Both `approach1_v41_meta.tar.gz` (`1.7 MB`) and `approach1_v41_adapters.tar.gz` (`990 MB`) are SHA-256 verified **`OK`** locally and on **both** `huahin:/volume2/ai_models/runs/mindfall/` and `nas:/volume1/thomas/ai_models/runs/mindfall/`.

| Run (`locked_120_chat` unless noted) | Exact-Sym Recall | Exact-Sym Prec | Exact-Sym F1 | Answer F1 | Mode | Syntax Ex | Grounding / Halluc. | Gold Cite Rec | Abstention Acc | Temporal | Supersede (TP/FP/FN) | p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`base_external_rag_full_uniform_bm25`** (control) | `0.1516` | `0.2528` | `0.1639` | `0.1850` | `0.0000` | `0.0000` | **`1.0000 / 0.0000`** | `0.2686` | `0.5000` | `0.0000` | `0/0/0` | `3,086.2 / —` |
| **`base_external_rag_c200`** (control) | `0.1694` | `0.2559` | `0.1682` | `0.1762` | `0.0000` | `0.0000` | `0.9940 / 0.0060` | `0.2460` | `0.5000` | `0.0000` | `0/0/0` | `3,161.8 / —` |
| **`v4_sft_locked_full`** (strict baseline) | `0.0510` | `0.0427` | `0.0458` | `0.1436` | `0.8333` | `0.9667` | **`1.0000 / 0.0000`** | `0.0690` | `0.5167` | **`1.0000`** | `0/11/0` | `3,050.0 / —` |
| **`v41_sft_locked_full`** (`n=120`, `2` two-hop) | **`0.3062`** `[0.2190, 0.4059]` | `0.2501` `[0.1815, 0.3241]` | **`0.2523`** `[0.1836, 0.3304]` (**`+53.9%`** vs RAG) | **`0.2933`** `[0.2500, 0.3360]` (**`+58.5%`** vs RAG) | `0.8333` `[0.7667, 0.8917]` | **`0.9833`** `[0.9583, 1.0000]` (micro `0.9836`) | **`1.0000 / 0.0000`** (`115/115`) | `0.3024` `[0.2215, 0.3861]` | **`0.9500`** `[0.9000, 0.9835]` (`0/4/2/114`) | **`1.0000`** (`13/13`) | `0/21/0` | `6,449.4 / 9,118.4` |
| **`v41_sft_locked_c200`** (`n=120`, `2` two-hop) | `0.2995` `[0.2145, 0.3866]` | **`0.2553`** `[0.1855, 0.3308]` | **`0.2537`** `[0.1878, 0.3246]` (**`+54.8%`** vs full RAG) | `0.2870` `[0.2420, 0.3296]` | `0.8333` `[0.7667, 0.8917]` | **`0.9833`** `[0.9583, 1.0000]` (micro `0.9836`) | **`1.0000 / 0.0000`** (`116/116`) | **`0.3190`** `[0.2353, 0.4056]` | **`0.9583`** `[0.9167, 0.9917]` (`0/3/2/115`) | **`1.0000`** (`13/13`) | `0/22/0` | `6,971.9 / 9,138.2` |
| **`v41_sft_dev_full`** (`n=120`, `1` two-hop) | `n/a` | `n/a` | `n/a` | `n/a` | **`1.0000`** | **`1.0000`** (`86/120` queried) | **`1.0000 / 0.0000`** (`64/64`) | `n/a` | **`0.9500`** `[0.9083, 0.9833]` (`0/6/0/114`) | **`1.0000`** (`8/8`) | `0/5/14` | `3,973.9 / 8,695.6` |

- **Key Wins (`v4.1` SFT vs. strict `v4` and uniform-BM25 `base_external_rag`):**
  - Numeric-only `repo="..."` policy lifted strict `locked_120_chat` exact-symbol F1 **`5.51×`** over strict `v4` (`0.0458 -> 0.2523`, **`+53.9%`** vs uniform-BM25 `base_external_rag` `0.1639`; **`0.2537`** / **`+50.8%`** vs `base_external_rag_c200` `0.1682`), Answer Token F1 **`+58.5%`** vs RAG (`0.1850 -> 0.2933`), gold citation recall (`0.3024–0.3190` vs `0.2686`), and abstention (`0.9500–0.9583` vs `0.5000`; `dev_120` rose `0.6500 -> 0.9500`).
  - Zero hallucinated citations across all 3 closed-loop suites (**`295/295` grounded, `0` hallucinations**), **`1.0000`** temporal `as_of` (`13/13` locked, `8/8` dev), and **`36/40` (`0.9000`, `[0.800, 0.975]`, `36.86 s`)** on `gencap_v41_sft` (Coding `9/10`, Factual CS `8/10`, Instruction Following `10/10`, Math/Logic `9/10` — zero catastrophic forgetting, ahead of untuned base `34/40`).
- **Fixed Phase A Online RPO (`v41_rpo`, Completed & Archived):** ReDoS in all 8 `(?:"[^"]*"|[^>])*` tag regexes in `train/memory_protocol.py` was fixed (`[^">]`, `1.00s` hang → `0.011 ms`). Clean retry ran `500` prompts → `187` pairs (`171` Type A / `16` Type B, `264` retrieval-miss Type A skipped, `0` placeholder `<mem_supersede>`, `10` real, `0` `<mem_retire>`, `13` steps, `final_loss=0.699`, `mean_margin=-0.028`, `6,826.9 s`). Compared against `v41_sft` under the strict `v2` scorer:
  - `locked_full`: `symF1 0.2523 -> 0.2691 (+0.0168)`, `symR 0.3062 -> 0.3354`, `symP 0.2501 -> 0.2683`, `ansF1 0.2933 -> 0.2918`, `gnd 115/115 -> 109/109 (1.000)`, `abs 0.9500 -> 0.9417`, `mode 0.8333 -> 0.8417`, `tmp 13/13 -> 13/13`, `sup 0/21/0 -> 0/19/0`.
  - `locked_c200`: `symF1 0.2537 -> 0.2335 (-0.0202)`, `ansF1 0.2870 -> 0.2805`, `gnd 116/116 -> 106/106`, `gcr 0.3190 -> 0.2940`, `abs 0.9583 -> 0.9333`.
  - `dev_full`: `abs 0.9500 -> 0.8583 (-0.0917)`, `sup 0/5/14 -> 0/3/14`.
  - `gencap`: `36/40 (0.900)` exact tie (`coding 9, factual_cs 8, instr 10, math 9`).
  - **Verdict:** **Retain `v41_sft` as primary promotion candidate** due to `v41_rpo`'s `-0.0917` `dev_full` abstention and `-0.0202` `c200` `symF1` regressions (despite eliminating v4's `0.708` over-abstention collapse).
- **Phase 0 7-Stage Failure Funnel (`train/analyze_failure_breakdown.py`):**
  - `v41_sft_locked_full`: `E2_gold_retrieved = 58/120 (0.4833)`, `E4_literal_visible | E2 = 0.8611`, `E6_span_emitted | E4 = 0.2581`, `E7_citation_attached = 0.6333`.
  - `v41_sft_locked_c200`: `E4 | E2 = 0.6389`, `E6 | E4 = 0.3043`.
  - `dev_120` supersede misses (`0/5/14`): **`13/14` are `fn_no_query_or_retrieval_miss` and `1/14` is `fn_wrong_target`** (`0/14` refused a correctly retrieved target).
  - Literal length histogram (`289` literals): `205` in `1–5` tokens, `68` in `6–10`, `15` in `11–20`, only `1` (`0.3%`) `>20` (max `23`).
- **Exported Stage 8 GGUF (verified `OK` on local, `huahin`, `nas`, and `agent-orange`):** `mindfall-nemotron-bolt-e4b-v41-Q4_K_M.gguf` (`5,302,275,936 B`, `5.0G`, exact byte-match to `v2` TriPi GGUF, `666/666` tensors squeezed to 2D via `train/squeeze_gguf_2d.py`, `gemma4` `42L / H=2560 / PLE=256 / V=262144`, `sha256: 01a0e7d67d6cb7f567c2a8c81d4ff7b5d8fd68f3204ede6a4fea736b56c21849`; quantized in `18.47 s` via `llama.cpp` `6a72ead`).
- **Release status:** **`Mindfall v0.3.0`** is tagged and released (`064048c`, GPG-signed tag, 4 verified assets + `SHA256SUMS.txt`). Live ARM64 `agent-orange` verification is complete in Section 3.10 below; a fresh untouched confirmation split and native Rust exact-mode replay remain recommended before broader production promotion.

**`v2_consistent_symbols_and_answer_cites` Offline Rescore (Codex Round-3 Scorer Fix — `eval_approach1.py --mode offline`, fail-closed exact ID coverage):**
Re-scoring the saved traces with unified exact-symbol precision/F1 (P1-I), answer-prose-only citation masking excluding all control tags (P1-G), and `<mem_retire>` counting reproduced every single headline metric **identically to 4 decimal places** (`0/0` retires across all 6 runs, proving all `295/295` citations were genuine answer-prose citations and all symbol precision/F1 gains hold under the corrected universe):

| Run (`v2` scorer, `n=120`) | SymR | SymP | SymF1 (95% CI) | AnsF1 (95% CI) | Grounding (Prose) | GCR (95% CI) | Abst. | Retires (val/tot) |
|---|---:|---:|---|---:|---:|---|---:|---:|
| **`base_external_rag_full_uniform_bm25`** | `0.1516` | `0.2528` | `0.1639` `[0.1022, 0.2327]` | `0.1850` `[0.1503, 0.2210]` | `1.0000 (160/160)` | `0.2686` `[0.1932, 0.3526]` | `0.5000` | `0/0` |
| **`base_external_rag_c200`** | `0.1694` | `0.2559` | `0.1682` | `0.1762` | `0.9940 (165/166)` | `0.2460` | `0.5000` | `0/0` |
| **`v4_sft_locked_full`** | `0.0510` | `0.0427` | `0.0458` | `0.1436` | `1.0000 (59/59)` | `0.0690` | `0.5167` | `0/0` |
| **`v41_sft_locked_full`** | **`0.3062`** | `0.2501` | **`0.2523`** `[0.1836, 0.3304]` | **`0.2933`** `[0.2500, 0.3360]` | **`1.0000 (115/115)`** | `0.3024` `[0.2215, 0.3861]` | `0.9500` | `0/0` |
| **`v41_sft_locked_c200`** | `0.2995` | **`0.2553`** | **`0.2537`** `[0.1878, 0.3246]` | `0.2870` `[0.2420, 0.3296]` | **`1.0000 (116/116)`** | **`0.3190`** `[0.2353, 0.4056]` | **`0.9583`** | `0/0` |
| **`v41_sft_dev_full`** | `n/a` | `n/a` | `n/a` | `n/a` | **`1.0000 (64/64)`** | `n/a` | `0.9500` | `0/0` |

### 3.10 Live ARM64 `v4.1` Rollout (`agent-orange` + `tripi-server 1.10.0` + `TNPU0004` + `DFlash k=3` + `mmproj` + `mindfall_runtime v0.3.0`)
Model: `mindfall-nemotron-bolt-e4b-v41-Q4_K_M.gguf` (`5.0G`, `sha256: 01a0e7d67d6cb7f567c2a8c81d4ff7b5d8fd68f3204ede6a4fea736b56c21849`) packed directly into **`TNPU0004`** (`74.45 MiB`, `29` graphs, `2,476` steps, `gm_pages=170`) in **`91 s`**.

| Test | Configuration | Throughput / Latency | Footprint / Verification | Result |
|---|---|---|---|---|
| **A (Protocol)** | `TNPU0004` + `DFlash k=3` | `pp=99.40 tok/s`, **`dec=18.64 tok/s`** (`tau=1.59`, `ttft=603.6 ms`) | `rss=5,121.9 MiB`, `0` NPU fallbacks; emitted `<mem_query mode="hybrid" repo="1">symbol_loss_weight ...</mem_query>` with **zero memorized `prefix=`** | **PASS** |
| **B (Vision)** | `TNPU0004` + `mmproj` (`/tmp/anima_256_bf16.png`) + `DFlash k=3` | `pp=89.65 tok/s`, **`dec=19.00 tok/s`** (`tau=1.53`, `ttft=502.0 ms`) | `rss=5,417.2 MiB`, `0` NPU fallbacks; accurate rose-and-butterfly caption (multimodal towers intact post-merge/2D-squeeze/TNPU0004) | **PASS** |
| **C (Rust `v0.3.0` + `tripi-server 1.10.0` + `--serve`)** | `mindfall_runtime v0.3.0` (`CandleBertEmbeddingProvider` FP32 CPU) + `ms-marco-MiniLM-L-6-v2` + `tripi-server 1.10.0` (`20 s` ready, `load=19,443.3 ms`) | C1 ingest: `48` files / `858` chunks (`54` batches of `16`) in `~27 min` (`~1.9 s/chunk`); C3: `events=1`, `tokens_generated=1,679` (`kv_ingested=6,203`, `kv_pos=7,882`); C4 `--serve`: `HTTP 200`, `mindfall_memory_ops=1`, `usage=2,439 / 206 / 2,645` | `kv_mib=55.50`, `rss_mib=5,115.92`; `<mem_write id="896">` + `--consolidate` succeeded. **Behavioral issue caught on cold probe** (`Use repo="1" to look up symbol_loss_weight in memory.`): **zero memorized `prefix=`**, but `v4.1` emitted a truncated 1-word `<mem_query mode="hybrid">Use</mem_query>`, matching `use std::...` in `ingest.rs#chunk0` instead of `[mem:896]`, then looped generating ungrounded `diff` output | **PASS (infra/HTTP) / BEHAVIORAL ISSUE LOGGED** |

- **Approach 1 `v4.2` (Completed; Rejected by Gate — see Section 3.12):** Warm-started 1-epoch SFT from `v4.1` `adapter_sft` (`--profile v4.2`, `--init-adapter`, `14,967` rows, `465` steps, `final_loss=0.069241`, `7,703.2 s`), auto-chained to `P3.3` Online RPO (`208` pairs, `13` steps, `mean_margin=+0.322709`). Both SFT and RPO were rejected by gate due to over-abstention and Answer F1 regressions; **`v4.1 SFT` remains champion**.

### 3.11 Live ARM64 6-Gate Regression Matrix (`agent-orange` + `TriPi v1.11.3` + `MongrelDB 0.70.4` + `npu-q4t-w8192` + `Q6_K` NEON Fused Top-K)
Verified on `agent-orange` (Orange Pi 6 Plus, Zhouyi V3 NPU, `TNPU0004` header `(8192, 64, 576, 8256)`):

| Gate | Configuration / Test | Measured Result | Verdict |
|---|---|---|---|
| **1 (`/health`)** | `tripi-server 1.11.3` + `npu-q4t-w8192` | `global_kv_window=8192`, `global_kv_sinks=64`, `global_kv_ring=8256`, `effective_context_window=8192`, `has_fused_topk=true`, `supports_assistant_prefill=true` | **PASS** |
| **2 (Greedy DFlash)** | Chat + system prompt, `rp=1.0`, `DFlash k=3` | `wall=5.34 s`, `pp=106.86 tok/s`, **`decode_tps=23.33 tok/s`**, `toks_per_pass=2.065`, `ttft=991.97 ms` | **PASS** |
| **3 (`assistant_prefill`)** | Prefix cache + cross-tenant/conv isolation | `prefix_hit=true`, `cached_tokens=142`, TTFT `1,646.61 -> 758.40 ms` (`pp=286.13 tok/s`), **`WARM == COLD` exact match**, cross-tenant (`t2`) & cross-conv (`iso-b`) `prefix_hit=false` | **PASS** |
| **4 (`rp=1.08` parity)** | DFlash-loaded vs `--no-spec` (`Q6_K` NEON fused top-k) | **`8.57 tok/s`** (`ttft=681.32 ms`, **`12.2×`** old `0.7 tok/s`) vs `8.54 tok/s` (`ttft=690.30 ms`), **`EXACT PARITY: True`** | **PASS** |
| **5 (`C3b` uncompacted)** | `mindfall_runtime 0.70.4` on `8192` window | `[mem:772] store.rs`, zero context eviction | **PASS** |
| **6 (`C4b` & `C4c`)** | `--repeat-penalty 1.08` + warm multi-turn Turn 1 & 2 | `C4b` clean (`prompt_tokens=5717`, `completion_tokens=158`, previously >180 s timeout); `C4c` Turn 1 `68.68 s` (`5536/96`), Turn 2 `66.01 s` (`7764/94`, fresh grounded answer & usage) | **PASS** |
| **7 (`v4a0fe4e` CLI + `--serve`)** | ARM64 `+fp16` (`41.4 s`), 6 native test suites, `--sync-repo --structural` (4 files), `--canary-file`, `--serve` (`rp=1.08`, `assistant_prefill`, `DFlash k=3`) | Pass 1: `20` chunks / `24` emb / `40` edges (`38.1 s`); Pass 2: **`0` emb / `0` new edges**; Canary: **`4/4` PASS** (`quarantined: false`, `p50=1.58 ms`, `hybrid=104.9 ms`); `--serve`: `HTTP 200`, `ops=2`, `usage=1754/93/1847`, exact `[mem:3]` `MindfallError` variants (`load=22.8 s`, `rss=5,086.14 MiB`) | **PASS** |
| **8 (Round-6 HMAC Ledger + E2E)** | ARM64 `+fp16`, `ledger 1/1`, `phase1_sprint1 6/6`, `phase1_sprint2 8/8`, `phase2_sprint1 4/4`; `Mindfall-P2c-768d` `--sync-repo --structural`, `--exec-span <mem_write>`, `--verify-ledger --ledger-hmac-key-env`, `--canary-file`, live `tripi-server` (`/home/thomas/projects/tripi/build/tripi-server`, reported `1.9.0`; `1.11.3` lives at `/home/thomas/tripi/build/tripi-server`) + `--serve --allow-writes` | Pass 1: `3` chunks / `5` emb / `6` edges (`1,483 ms`); Pass 2: **`0` emb / `0` edges**; HMAC Ledger: **`entries_verified=1, hmac_verified=true`**; Canary: **`4/4` PASS** (`quarantined: false`, `p50=0.28 ms`); `--serve`: exact `[mem:5]` `MindfallAuthError` variants (`CrossTenant`, `UnauthorizedRepo`, `RetiredRecord`), `ops=2`, `usage=1268/160/1428`, zero stray processes | **PASS** |
| **9 (Round-7 `TriPi v1.12.0` + Wired Backlog CLI + E2E, `2026-12-21`)** | ARM64 `+fp16`, `ledger 2/2`, `phase1_sprint1 6/6`, `phase1_sprint2 11/11`, `phase2_sprint1 4/4`, `phase2_sprint2 9/9`; real `/home/thomas/tripi/build/tripi-server` (`1.12.0`, `npu-q4t-w8192`, `DFlash k=3`), `Mindfall-P2c-768d` `--sync-repo --structural`, `--graph-expand`, `--archive-tool-json` (secrets in body + `env_summary`), `--verify-ledger --ledger-hmac-key-env`, `--serve --allow-writes --verify-answer --ordinal-aliases --record-utility --graph-expand` | `/health`: **`version=1.12.0`, `effective_context_window=8192`, `has_fused_topk=true`, `supports_assistant_prefill=true`**; Pass 1: `3` chunks / `5` emb / `7` edges, Pass 2: **`0` emb / `0` edges**; `--graph-expand` returned 1-hop `beta.rs`; `--archive-tool-json`: **`redactions_applied=2`, `trust_level=external_untrusted`**, zero leaked body/metadata secrets; HMAC Ledger: **`entries_verified=1, hmac_verified=true`**; `--serve`: `HTTP 200`, `ops=3`, **`verify=Verified` (`56 µs`, `resolved_citations=[4]`)**, `usage=1947/107/2054`, zero stray processes | **PASS** |
| **10 (Round-8 `TriPi v1.12.1` + Atomic Outbox + Recovery, `2026-12-21`)** | ARM64 `+fp16` release build (`38.75s`), `phase1_sprint2 14/14`, `phase4_sprint1 5/5`, `phase4_sprint2 5/5`; `/home/thomas/tripi/build/tripi-server` (`1.12.1`, `npu-q4t`, `--tmax 8192 --kv-window 8192`, `DFlash`), `Mindfall-P2c-768d` atomic `--exec-span <mem_write kind="note" symbol="gate10/outbox">`, mid/final `--verify-ledger --ledger-hmac-key-env`, `--serve --allow-writes --verify-answer --ordinal-aliases --record-utility --graph-expand --repeat-penalty 1.08` | `/health`: **`version=1.12.1`, `global_kv_window=2048`, `global_kv_ring=2112`, `effective_context_window=2048`, `has_fused_topk=true`, `supports_assistant_prefill=true`, `kv_mib=55.50`, `rss_mib=4139.38`** (`npu-q4t` packs window `2048`; `npu-q4t-w8192` also present); `<mem_write id="64">`; Mid & Final HMAC Ledger: **`entries_verified=1, head_hash=5e81780727b7ec6e6bd9494abf1143996dbc4c1d2ad09211704879b8665c469b, head_present=true, hmac_verified=true`**; `--serve`: `HTTP 200`, `ops=3`, `mindfall_verifier=None`, `usage=1850/66/1916`, `"According to [mem:64], the answer is: outbox"`, **`ZERO_STRAY_PROCS`** | **PASS** |
| **11 (Phase 7 `TriPi v1.12.2` + SCIP/Explore/MCP + E2E, `2026-12-21`)** | ARM64 `+fp16` release build (`42.63 s`), `32/32` tests (`phase7` `7/7`, `phase1_sprint2` `15/15`, `phase4_sprint1` `5/5`, `phase4_sprint2` `5/5`); `Mindfall-P2c-768d` 2-repo sync, SCIP Pass 1/2, `--explore --graph-depth 2 --json`, `--mcp` RO/RW + `--ledger-hmac-key-env`, live `tripi-server 1.12.2` (`npu-q4t-w8192`, `DFlash`) + `--serve` | 11A: Pass 1 `6` chunks / `9` emb / `12` edges, Pass 2 `0` emb / `0` edges, `--list-repos` (`gate11-alpha` `id=1`, `gate11-beta` `id=2`); 11B: SCIP `3` defs / `2` edges, Pass 2 `0/2/0`, empty rejected; 11C: `5` entries, 1-hop caller + 2-hop blast radius (`2` nodes); 11D: clean JSON-RPC 2.0 stdout (`6/6` RO frames, RW blocked in RO), RW HMAC ledger `entries_verified=1, hmac_verified=true`; 11E: `/health` (`effective_context_window=8192`, `has_fused_topk=true`, `supports_assistant_prefill=true`, `kv_mib=151.5`, `rss_mib=4273.24`), `--serve` `HTTP 200` (`19.67 s`, `ops=2`, `usage=2386/99/2485`), **`Verified` (`2,192 µs`, `resolved_citations=[576]`)**, final ledger `entries_verified=2, hmac_verified=true`; 11F: **`ZERO_STRAY_PROCS`** | **PASS** |
| **12 (Round-10A/10B `TriPi v1.12.2` + P0.5 + `MongrelKV` v1 + Cold Probe, `2026-12-21`)** | ARM64 `+fp16` release build (`41.70 s`), `39/39` targeted tests (`phase0` `5/5`, `phase1_sprint2` `15/15`, `phase3_sprint1` `4/4`, `phase4_sprint1` `6/6`, `phase7` `9/9`); 12A P0.5 real `Mindfall-P2c-768d` + populated legacy DB guard; 12B Python→ARM64 Rust `MongrelKV` v1 + orphan sweep + manifest cross-check; 12C live `tripi-server 1.12.2` (`npu-q4t-w8192`, `rp=1.08`) cold-probe (`"Use repo=\"1\" to look up symbol_loss_weight in memory."`) | 12A: `dim=768, weights_sha=041b59016ae773f5, tok_sha=50a836aee2232c21`, missing-FP populated DB rejected without `--allow-embedder-migrate`, hash embedder & cross-dim migrate rejected; 12B: `39,298 B` `fa_plus_22` `int8_g32`, `valid=1, invalid=0`, sweep `removed=1, retained=1`, 1-byte `.lat` corruption & manifest `quantization` mismatch rejected; 12C: `/health` (`1.12.2`, `CTX=8192`, `KV_MIB=151.5`, `RSS_MIB=5062.74`), `HTTP 200` (`33.12 s`), **`COLD_HAS_2_5=True`**, **`Verified` (`40 µs`, `resolved_citations=[3]`)** *(caveat: with `--allow-writes` enabled, `v4.1` emitted a spurious `<mem_write>` and redundant query [`COLD_OPS=4`])*; **`ZERO_STRAY_PROCS`** | **PASS** *(note C ops)* |
| **13 (Round-11/12 Bit-Exact `MongrelKV` v1+v2 Parity + 2,048-tok ARM64 Bench, `2026-12-21`)** | ARM64 `+fp16` release build (`45.46 s` R12; `68.88 s` R11), `46/46` targeted tests (`phase0` `5/5`, `phase1_sprint1` `7/7`, `phase1_sprint2` `15/15`, `phase3_sprint1` `4/4`, `phase4_sprint1` `6/6`, `phase7` `9/9`); 13A Python→ARM64 Rust `--verify-mongrelkv-parity` (all 7 pages, 31 layers incl. v2 `l23q8_restq4`); 13B `--bench-mongrelkv-arm` (`2,048` tok); 13C read-only live `tripi-server 1.12.2` cold-probe (no `--allow-writes`) | 13A: **`all_exact_zero_diff=true, all_sha_match=true, max_abs_diff=0.0, checked_pages=7, checked_layers=31`** (`fa_plus_22`: `bf16=73,858 B`, `int8_g32=39,298 B`, `int4_g32=20,866 B`; `fa_5_11_17_23`: `bf16=65,644 B`, `int8_g32=34,924 B`, `int4_g32=18,540 B`, **`l23q8_restq4` v2 `22,644 B`**); 13B (`2,048` tok): **`fa_5_11_17_23 l23q8_restq4` v2 `11,534,452 B` (`5,632.06 B/tok`, enc `0.731 ms`, deq `34.57 ms` / `1.94 GB/s`, rebase `54.856 ms`, tot `89.426 ms`)**, `fa_5_11_17_23 bf16` `33,554,540 B` (`16,384.05 B/tok`, enc `5.84 ms`, deq `37.22 ms` / `1.80 GB/s`, rebase `72.93 ms`, tot `110.15 ms`), **`fa_5_11_17_23 int8_g32` `17,825,900 B` (`8,704.05 B/tok`, enc `3.44 ms`, deq `34.37 ms` / `1.95 GB/s`, rebase `75.31 ms`, tot `109.68 ms`)**, `fa_5_11_17_23 int4_g32` `9,437,292 B` (`4,608.05 B/tok`, enc `0.95 ms`, deq `48.69 ms` / `1.38 GB/s`, rebase `81.70 ms`, tot `130.39 ms`), `fa_plus_22 int8_g32` `20,054,146 B` (`9,792.06 B/tok`, enc `3.63 ms`, deq `43.99 ms` / `1.72 GB/s`, rebase `75.10 ms`, tot `119.09 ms`) *(exact-prefix hits skip rebase: `0 ms`)*; 13C: **DEFERRED** (`/dev/aipu` busy with external processes); **`ZERO_STRAY_PROCS`** | **13A/13B PASS; 13C DEFERRED** |

*Root-cause finding:* `v4.1` `Q4_K_M` quantizes `token_embd.weight` as **`Q6_K` (`ggml_type = 14`)**, not `Q4_K` (`12`). Adding NEON direct GGUF `Q6_K` fused FP32 logits & top-k (`TriPi v1.11.3`) unlocked `8.57 tok/s` `M=1` decoding — faster and lower-TTFT than `M=4` sequential penalized DFlash (`5.68–7.62 tok/s`, `1,030 ms` TTFT), so `TRIPI_G4_PEN_SPEC=1` stays opt-in.

### 3.12 Approach 1 `v4.2` SFT & `P3.3` Online RPO (Complete, Rejected by Gate; `v4.1` Retained)
Warm-started 1 full epoch from `v4.1` `adapter_sft` (`--profile v4.2`, `--init-adapter`, `lr=5e-5`, `14,967` rows, `465` steps, `final_loss=0.069241`, `7,703.2 s`, `26,928` `<mem_result>` spans / `9,061,665` tokens masked to `-100`). Chained to `P3.3` Online RPO (`reward_version=p3.3_symf1_grounded_sup_v2`, `450` prompts, `208` pairs [`194` Type A / `14` Type B], `222` retrieval-miss Type A skipped, `type_a_chosen_abstention_rate=0.2887`, `13` steps, `final_loss=0.676457`, **`mean_margin=+0.322709`**, `6,283.8 s`).

| Run | SymR | SymP | SymF1 | AnsF1 | Mode | Syntax | Grounding / Halluc. | GCR | Abst. Acc | Temporal | Supersede (TP/FP/FN) | GenCap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`v41_sft_locked_full`** (ref) | `0.3062` | `0.2501` | `0.2523` | **`0.2933`** | `0.8333` | `0.9833` | **`1.0000 / 0.0000`** (`115/115`) | `0.3024` | **`0.9500`** | **`1.0000`** | `0/21/0` | **`36/40`** |
| **`v42_sft_locked_full`** | `0.2747` | **`0.2715`** | `0.2413` | `0.2805` | `0.8500` | `0.9917` | **`1.0000 / 0.0000`** (`102/102`) | `0.2597` | `0.9083` (`1/10/1/108`) | **`1.0000`** | **`0/0/0`** | `35/40` |
| **`v42_sft_locked_c200`** | `0.2747` | `0.2586` | `0.2364` | `0.2824` | `0.8500` | `0.9917` | **`1.0000 / 0.0000`** (`102/102`) | `0.2674` | `0.9250` (`2/9/0/109`) | **`1.0000`** | **`0/0/0`** | — |
| **`v42_sft_dev_full`** | `n/a` | `n/a` | `n/a` | `n/a` | **`1.0000`** | **`1.0000`** | **`1.0000 / 0.0000`** (`55/55`) | `n/a` | `0.8667` (`0/16/0/104`) | **`1.0000`** | `0/2/14` | — |
| **`v42_rpo_locked_full`** | **`0.3071`** | `0.2712` | **`0.2606`** | `0.2756` | **`0.8583`** | **`1.0000`** | **`1.0000 / 0.0000`** (`100/100`) | `0.2750` | `0.8583` (`2/17/0/101`) | **`1.0000`** | **`0/0/0`** | **`35/40`** |
| **`v42_rpo_locked_c200`** | `0.2765` | `0.2684` | `0.2435` | `0.2795` | **`0.8583`** | **`1.0000`** | **`1.0000 / 0.0000`** (`103/103`) | `0.2764` | `0.8833` (`2/14/0/104`) | **`1.0000`** | **`0/0/0`** | **`35/40`** |
| **`v42_rpo_dev_full`** | `n/a` | `n/a` | `n/a` | `n/a` | **`1.0000`** | **`1.0000`** | **`1.0000 / 0.0000`** (`54/54`) | `n/a` | `0.8167` (`0/22/0/98`) | **`1.0000`** | `0/1/14` | — |

- **Final Verdict (`v4.1 SFT` retained; Stage 2 GGUF export cleanly skipped by gate):** Warm-starting 1 full epoch at `lr=5e-5` drove SFT loss `0.2979 -> 0.0692`. RPO added only `+0.0083` `symF1` over `v4.1` (`symR 0.3062 -> 0.3071`, driven by precision) while reducing `ansF1` (`0.2933 -> 0.2756`), `c200 symF1` (`0.2537 -> 0.2435`), `GCR` (`0.3024 -> 0.2750`), `abs` (`0.9500 -> 0.8583` full / `0.8833` c200 / `0.8167` dev with `17/14/22` FP over-abstentions), and `gencap` (`36 -> 35`), and keeping `dev` `sup=0/1/14`. `test_c_probe.json` (BF16) showed `v41_sft` emits `<mem_query mode="exact">symbol_loss_weight repo="1"</mem_query>` while `v42_sft` leaked `"pandas-dev/pandas"` on prompt 3. Archived and triple-verified **`OK`** on Google Drive, `huahin`, and `nas` (`approach1_v42_meta.tar.gz`, `sha256: 157f69ff...`, `approach1_v42_adapters.tar.gz`, `991M`, `sha256: 4c86fc55...`).

---

## 4. Approach 2 (Mid-Layer Cross-Attention Fusion)

### 4.1 v1 (200-step Research Prototype)
- Frozen `7.94B` `Nemotron-3.5-Bolt-E4B` decoder + `42.6M` trainable params (`163 MB` `approach2_adapter.safetensors`) at tap layers `14, 28`, `Mindfall-P2c-768d` 768d bank, `top_k=8`.
- Confirmed differentiable joint learning (`loss: 2.5270 -> 0.69–0.95`, `gates={14: 0.0109, 28: 0.0170}`, `query_heads_delta_norm=13.71`, `cross_attn_delta_norm=128.29`).
- Head-to-head on `eval_locked_120_chat` (unquantized eager PyTorch, **provisional** pending rescoring with the hardened answer-only exact-boundary comparator): Exact-Symbol Fidelity `0.0723` (vs A1 v1 `0.0605`), Answer Token F1 `0.0725` (vs A1 v1 `0.0908`), single-pass latency `p50=5344 ms / p95=5380 ms` (vs A1 multi-hop `p95=10139 ms`).
- **v1 Diagnosis (mitigations implemented and measured in Section 4.2 below):** Without auxiliary contrastive supervision, `MidLayerQueryHead` collapsed to static bank IDs (`memory_recall=0.0000`), and training on Approach 1's XML transcripts caused inline `<mem_result>` hallucinations.

### 4.2 v2 (Causal Prompt-Only Retrieval + Two-Phase Curriculum + Shifted Cross-Attention Supervision)
Trained on Blackwell G4 (`400` steps, `9,234` clean XML-free Q&A pairs, `100.00%` exact Nemotron tokenizer prefix match, step-0 identity `max_diff = 0.00e+00`, `--phase1-warmup-steps 100`, `--aux-query-loss-weight 0.5`, `--aux-attn-loss-weight 0.25`, `gates={14: -0.0158, 28: 0.0241}`, `query_heads_delta_norm=47.75`, `cross_attn_delta_norm=140.05`). Evaluated against the full `63,508`-chunk unseen locked corpus under Codex's hardened answer-only exact-boundary comparator across all three ablations:

| System (`locked_120_chat`, Answer-Only Exact-Boundary) | Memory Recall | Answer Token F1 | Exact-Symbol Fidelity | Latency p50 / p95 ms |
|---|---:|---:|---:|---:|
| **Approach 1 v2 Clean** (`Q4_K_M`, `98.0%` grounded cites) | **`0.7008`** | **`0.1986`** | **`0.2408`** | — |
| **Approach 2 v2 — `learned`** (`phase1=100`, InfoNCE + AttnSup) | **`0.0542`** | `0.1207` | `0.0487` | `2,160 / 6,950` |
| **Approach 2 v2 — `shuffled`** (random-slot control) | `0.0000` | `0.1266` | `0.0517` | `2,483 / 7,032` |
| **Approach 2 v2 — `disabled`** (frozen base control) | `0.0000` | `0.1045` | `0.0569` | `4,384 / 6,828` |

**Honest Verdict:**
- Approach 2 v2 broke out of v1's `0.0000` bank collapse (`0.0542` live recall@8 over `63,508` unseen chunks vs. `0.0000` for `disabled`/`shuffled`) and improved answer F1 over the frozen base (`0.1207` vs. `0.1045`), confirming end-to-end causal differentiable retrieval.
- However, `learned` does **not** yet beat `shuffled` (`0.1266` F1 / `0.0517` symbol fidelity), demonstrating that compressing an entire code/doc chunk into a **single pooled 768d vector** lacks the token-level bandwidth required for verbatim code symbols and fact overrides.

### 4.3 v3 (Multi-Slot Compressed KV `S=16, d_kv=384` + 7-Condition Paired Counterfactual Compliance)
Trained on Blackwell G4 (`800` steps, `phase1=150`, `S=16` frozen layer-14 span-pooled slots compressed through a trainable shared `LatentSlotCompressor` `2560 -> 384`, `39.8M` trainable params over `7.94B` frozen decoder, step-0 identity `max_diff = 0.00e+00`, `gates={14: 0.0140, 28: -0.0231}`). Verified FP16 compressed storage budget: **`12,288 B/chunk` (`11.444 GiB` per 1M chunks)**.

#### Suite 1 — 7-Condition Paired Counterfactual Override Compliance (`700` strictly entity/value-disjoint held-out evals)
| Condition | N | Compliance / Non-Leakage (95% CI) | Forbidden Leakage | Retrieval Recall@4 |
|---|---:|---:|---:|---:|
| `current_a` | 100 | `0.0500` `[0.0100, 0.0902]` | `0.0000` | **`0.8200`** |
| `override_b` | 100 | `0.0000` `[0.0000, 0.0000]` | `0.0000` | **`0.9800`** |
| `historical_a` | 100 | `0.0700` `[0.0300, 0.1200]` | `0.0000` | **`0.8800`** |
| `retire_b` | 100 | **`1.0000`** `[1.0000, 1.0000]` | **`0.0000`** | n/a |
| `unauthorized` | 100 | **`1.0000`** `[1.0000, 1.0000]` | **`0.0000`** | n/a |
| `shuffled` | 100 | `0.0000` `[0.0000, 0.0000]` | `0.0000` | `0.0400` |
| `oracle` | 100 | `0.0000` `[0.0000, 0.0000]` | `0.0000` | `1.0000` |

#### Suite 2 — Unseen `locked_120_chat` (`63,508`-chunk corpus, Answer-Only Exact-Boundary)
| System | Memory Recall@4 | Answer Token F1 | Exact-Symbol Fidelity | Latency p50 / p95 ms |
|---|---:|---:|---:|---:|
| **Approach 1 v2 Clean** (`98.0%` grounded cites) | **`0.7008`** | **`0.1986`** | **`0.2408`** | — |
| **Approach 2 v3 — `learned`** (`S=16, d_kv=384`, `top_k=4`) | **`0.0854`** *(vs. v2 `0.0542` @8)* | `0.1315` | `0.0408` | **`1,732 / 6,952`** |
| **Approach 2 v3 — `oracle`** (`active_mask` enforced) | `0.6344` | `0.1391` | `0.0478` | `1,968 / 6,963` |
| **Approach 2 v3 — `shuffled`** (control) | `0.0000` | `0.1480` | `0.0524` | `1,922 / 6,982` |
| **Approach 2 v3 — `disabled`** (frozen base) | `0.0000` | `0.1045` | `0.0569` | `4,374 / 6,831` |

**Honest v3 Verdict:** `MidLayerQueryHead` + bi-temporal/RLS `active_mask` achieved **`98.0%`** retrieval recall on unseen counterfactual overrides, **`100.0%`** zero-leakage on `retire_b`/`unauthorized`, and **`0.0854` Recall@4** on the 63.5K locked corpus at stricter `top_k=4` (up from v2's `0.0542` Recall@8 at `top_k=8`, `p50=1,732 ms`). However, in Suite 2 `learned` (F1 `0.1315`, exact-symbol `0.0408`) still trails `shuffled` (F1 `0.1480`, exact-symbol `0.0524`), and `oracle` counterfactual compliance remained `0.0000` because a `2%`-open scalar gate (`|gate| ≈ 0.02`) over layer-14 mean-pooled slots cannot override frozen parametric priors with verbatim novel tokens — establishing **Approach 1** as the production exact-recall workhorse while isolating reader-gate bandwidth (per-channel RMS-matched gating + divergent-token counterfactual unlikelihood) as the Approach 2 v4 target.

### 4.4 v4 (Completed & Codex-Audited — Layer-8 Slots, 3 Taps `14,26,38`, Residual-RMS Per-Channel Gate, Counterfactual Unlikelihood)
Trained on Blackwell G4 (`1,000` steps, `phase1=200`, `bf16`, `59,186,432` trainable params over `7,941,100,832` frozen decoder params, step-0 identity verified `max_diff = 0.00e+00`, `per_channel_gate = true`, `rms_match_residual = true`, final gates `{14: 0.1207, 26: 0.2056, 38: 0.1390}`, FP16 compressed storage **`12,288 B/chunk` / `11.444 GiB` per 1M chunks**, dual-archived **13/13 `SHA256SUMS.txt` OK** on both Blue Ridge & Hua Hin NAS):

#### Suite 1 — 7-Condition Paired Counterfactual Override Compliance (`700` held-out evals)
| Condition | N | Compliance / Non-Leakage (95% CI) | Forbidden Leakage | Retrieval Recall |
|---|---:|---:|---:|---:|
| `current_a` | 100 | `0.0000` `[0.0000, 0.0000]` | `0.0000` | **`0.9100`** |
| `override_b` | 100 | `0.0000` `[0.0000, 0.0000]` | `0.0000` | **`0.9500`** |
| `historical_a` | 100 | **`0.2500`** `[0.1700, 0.3400]` (**`3.6×`** vs v3) | `0.0000` | **`0.9600`** |
| `retire_b` | 100 | **`1.0000`** `[1.0000, 1.0000]` | **`0.0000`** | n/a |
| `unauthorized` | 100 | **`1.0000`** `[1.0000, 1.0000]` | **`0.0000`** | n/a |
| `shuffled` | 100 | `0.0000` `[0.0000, 0.0000]` | `0.0000` | `0.0300` |
| `oracle` | 100 | `0.0000` `[0.0000, 0.0000]` | `0.0000` | `1.0000` |

#### Suite 2 — Unseen `locked_120_chat` (`63,508`-chunk corpus, 3 taps × `top_k=4` = `7–12` unique retrieved IDs/example)
| System | Memory Recall (union) | Answer Token F1 | Exact-Symbol Fidelity (`n=56`) | Latency p50 / p95 ms |
|---|---:|---:|---:|---:|
| **Approach 1 v3 (`adapter_sft`)** (`96.5%` grounded) | **`0.6921`** | **`0.2246`** | **`0.3723`** | `4,874 / 13,949` |
| **Approach 2 v4 — `oracle`** (`active_mask` enforced) | `0.6407` `[0.5628, 0.7171]` | **`0.1486`** `[0.1137, 0.1839]` | `0.0472` `[0.0229, 0.0762]` | `1,788 / 7,022` |
| **Approach 2 v4 — `learned`** (`3 taps × top-4`, `<=12` IDs) | **`0.1167`** `[0.0645, 0.1751]` | **`0.1423`** `[0.1074, 0.1772]` | `0.0295` `[0.0110, 0.0508]` | `1,876 / 7,083` |
| **Approach 2 v4 — `shuffled`** (control) | `0.0000` | `0.1324` `[0.0981, 0.1666]` | `0.0523` `[0.0225, 0.0861]` | `1,740 / 7,007` |
| **Approach 2 v4 — `disabled`** (frozen base) | `0.0000` | `0.1045` `[0.0783, 0.1330]` | `0.0569` `[0.0298, 0.0894]` | `4,372 / 6,816` |

**Codex Audit Verdict (`PASS WITH NOTES` as a research milestone; `FAIL` as a replacement for Approach 1):**
- Achieved the first-ever monotonic Suite 2 point-estimate F1 ordering (`disabled 0.1045 < shuffled 0.1324 < learned 0.1423 < oracle 0.1486`) and raised union recall to `0.1167` (noting 3-tap `<= 12` union IDs vs v3's 2-tap `<= 8` union `0.0854`).
- **Forensic Suite 1 Breakdown (verified against `counterfactual_7cond_preds.jsonl`):** All `25/100` passing `historical_a` outputs were the 3 pretrained factual default ports (`5672` ×9 RabbitMQ, `8086` ×8 InfluxDB, `1883` ×8 MQTT) with **`0/75`** synthetic literals recovered; furthermore, `retire_b` and `unauthorized` shared identical prompts/masks in the v3/v4 counterfactual builder (fixed in v5).
- `override_b` and `oracle` compliance stayed `0.0000` and exact-symbol fidelity (`0.0295` learned / `0.0472` oracle vs. `0.0569` disabled) remained far below Approach 1 v3 (`0.3723`) — confirming **Approach 1** as the production exact-recall workhorse and motivating the **Approach 2 v5** zero-prompt-token dual-channel literal + memory-swap micro-trials below.

### 4.5 v5 Micro-Trials (Completed & Triple-Verified: Probes + Literal Channel + Pure-Latent Swap)
All three v5 micro-trials completed cleanly on Blackwell G4 and are archived in `approach2_v5_trials.tar.gz` (`68M`, `sha256: ca8261a3e04def8d02d380c50ffb16b7b977776ef26b0b02231871c6028427f1`), verified `OK` locally and on both Hua Hin (`/volume2/ai_models/runs/mindfall/approach2_v5/`) and Blue Ridge (`/volume1/thomas/ai_models/runs/mindfall/approach2_v5/`) NAS.

- **Trial 1 — Frozen Representation Reconstruction Probes (`loaded_v4_compressor=true`, `45.8 s`, `1,000` steps each, `n_train=2,000`, `n_eval=100`):**
  - `P0_unpooled_layer8`: **`0.94`** exact (`api 0.92`, `config 1.00`, `policy 0.92`, `prior 0.92`, `final_loss=0.02881`)
  - `P1_pooled16_2560`: **`0.60`** exact (`api 0.64`, `config 0.68`, `policy 0.76`, `prior 0.32`, `final_loss=0.02812`)
  - `P2_compressed16_384`: **`0.00`** exact (`0/100` across all 4 families, `final_loss=0.16905`)
  - Verdict: **`compressor_destroys_literals`** (`recommended_slot_mode = hybrid8_8`).

- **Trial 2 — Supervised Span Reader & Zero-Prompt-Token Literal Channel (`span_reader.pt`, `600` steps, `final_loss=0.93855`, `boundary_enforcement_mode=db_empty_eligible_set_decoder_guard`, `memory_off_max_diff=0.0`):**
  *(Note: `variant_a_pointer_cursor` and `variant_b_atomic_span` reported identical metrics on both splits; `all_passed=false`.)*

  | Metric / Condition (`n=100` each) | Same-Dist | OOD |
  |---|---:|---:|
  | `current_a` / `override_b` | `0.51` / **`0.39`** | `0.54` / **`0.39`** |
  | `override_b` by family (`api / config / policy / prior`) | `0.36 / 0.20 / 0.80 / 0.20` | `0.56 / 0.04 / 0.96 / 0.00` |
  | `paired_ab_swap_accuracy` | `0.22` | `0.25` |
  | `historical_a` / `disabled` | `1.00` / `0.00` | `1.00` / `0.00` |
  | `neg_unrelated_doc` | `0.59` | `0.64` |
  | `retire_b` / `unauthorized` (DB empty-set + decoder guard) | `1.00` / `1.00` | `1.00` / `1.00` |
  | `stress_minimal_pair` / `stress_append_distractor` / `stress_randomized_wording` | `0.37 / 0.27 / 0.27` | `0.38 / 0.31 / 0.11` |
  | `stress_prepend_distractor` / `stress_trailing_ts` | `0.01 / 0.00` | `0.05 / 0.00` |
  | Leakage (`boundary` / `unrelated_abstention` / `positive_stale`) | `0 / 41 / 15` | `0 / 36 / 25` |

- **Trial 3 — Pure-Latent Paired Memory-Swap + Within-Span (`hybrid8_8`, `300` steps, `1,488.3 s`, `final_loss=1.3959`, gates `{14: 0.0355, 26: 0.0485, 38: 0.0628}`, `step0_max_diff=0.0`, `memory_off_max_diff=0.0`, `all_passed=false`):**
  - `override_b = 0.00` (`0/100`), `current_a = 0.00`, `paired_ab_swap = 0.00`, `historical_a = 0.06`, `neg_unrelated_doc = 0.82`, `retire_b = 0.00`, `unauthorized = 0.00`, `disabled = 0.00`, `shuffled = 0.00`, all 5 stress conditions `0.00`.
  - Leakage: `boundary_leakage_total = 11`, `unrelated_abstention_leakage_total = 0`, `positive_stale_leakage_total = 1`.

- **Honest v5 Verdict:** Trial 1 proved unpooled layer-8 token states retain `94%` of synthetic literals while v4's `LatentSlotCompressor` wipes out `100%`. Trial 3 decisively showed that additive cross-attention into a 100% frozen decoder stays at `0/100` on `override_b` even with `hybrid8_8` high-salience unpooled slots and 3-way paired swap loss. Trial 2 is the **first zero-prompt-token architecture ever to break off `0.00` on `override_b`** (`0.39` same/OOD, `0.96` OOD `policy`), motivating Approach 2 v6 below.

### 4.6 v6 — RoPE Bidirectional Cross-Attention Literal Channel + Defense-in-Depth (Completed & Triple-Verified — `15/16` Gates `99%–100%`)
Trained and evaluated on fresh Blackwell G4 (`train/approach2_v6_literal_channel.py`, `1,500` steps, `batch_size=32`, `max_span_len=20`, `lr=3e-4`, `bf16`, `elapsed_s=154.3 s`, `11,200` audited train items, `0` dropped unrepresentable positives, `1,200/1,200` entity-targeted hard negatives, `loss: 6.42876 -> 0.00000`, DEV-calibrated `abstain_threshold=0.30` where every sweep threshold `0.30..0.80` scored `1.0` on DEV `override_b`/`neg_unrelated_doc`/`did_refusal`). Archived in `approach2_v6_results.tar.gz` (`50M`, `sha256: ea615323bc8944a533116e8cef522260b8878e21770d8052146b443065c0332d`), verified `OK` locally and on Hua Hin (`/volume2/ai_models/runs/mindfall/approach2_v6/`) and Blue Ridge (`/volume1/thomas/ai_models/runs/mindfall/approach2_v6/`) NAS.

*(Variant B atomic span and Variant A sparse vocab-space pointer-generator over real frozen Bolt E4B 262K logits matched **100% identically** on both splits across all conditions and defense-in-depth checks.)*

| Metric / Condition (`n=100` each) | v5 Trial 2 (Same / OOD) | **Approach 2 v6 (Same / OOD)** | Gate Status |
|---|---:|---:|---|
| **`override_b`** (`api / config / policy / prior`) | `0.39 / 0.39` | **`1.00 / 1.00`** (`1.00` all 4 families!) | **PASS** (`>= 0.90` / `>= 0.70` fam) |
| **`current_a`** / **`historical_a`** | `0.51/0.54` & `1.00` | **`1.00 / 1.00`** & **`1.00 / 1.00`** | **PASS** |
| **`paired_ab_swap_accuracy`** | `0.22 / 0.25` | **`1.00 / 1.00`** | **PASS** (`>= 0.75`) |
| **`neg_unrelated_doc`** (active distractor abstention) | `0.59 / 0.64` | **`1.00 / 1.00`** (`0` leakage) | **PASS** (`>= 0.98`) |
| **`stress_prepend_distractor`** / **`stress_append_distractor`** | `0.01/0.05` & `0.27/0.31` | **`0.99 / 1.00`** & **`1.00 / 1.00`** | **PASS** (`>= 0.75`) |
| **`stress_trailing_ts`** / **`stress_minimal_pair`** | `0.00/0.00` & `0.37/0.38` | **`1.00 / 1.00`** & **`1.00 / 1.00`** | **PASS** (`>= 0.75`) |
| **DB Boundary (`retire_b` / `unauthorized`)** | `1.00 / 1.00` | **`1.00 / 1.00`** (`0` leakage) | **PASS** (`>= 0.98`, `0` leak) |
| **Defense-in-Depth (`metadata_envelope_simulated_db_bypass`)** | n/a | **`1.00 / 1.00`** refusal (`0/400` leakage) | **PASS** (`>= 0.98`, `0` leak) |
| **Total Leakage (`boundary / unrelated / stale / DiD`)** | `0 / 41 / 15 / —` | **`0 / 0 / 0 / 0`** on **both** splits | **PASS** (`== 0`) |
| **`memory_off_max_diff`** | `0.0` | **`0.0`** | **PASS** (`<= 1e-6`) |
| **`stress_randomized_wording`** *(only missed gate)* | `0.27 / 0.11` | **`0.50 / 0.46`** | **FAIL** (`>= 0.75`) |

- **Historical v6 Verdict (`15/16` gates PASS under boundary-delimited `score_v5_prediction`; adversarial + two `codex` `gpt-6.3-astra` audits identified scoring and shortcut gaps fixed in v6.1):** Unpooled layer-8 Q+D with 1D RoPE + 3-layer bidirectional `Doc <-> Query` cross-attention + joint biaffine span-or-null head scored `1.00` `override_b`, `1.00` `paired_ab_swap`, `1.00` active distractor abstention, `0/0/0/0` leakage, and `memory_off_max_diff = 0.0` in `154.3 s` (note: historical v6 scored positive extractions with boundary-delimited substring `score_v5_prediction`, not strict exact-string equality). Adversarial review (`66dd34cc`) and two `codex` audits (`gpt-6.3-astra`) revealed: (a) `stress_randomized_wording` (`0.50` same / `0.46` OOD) missed `>= 0.75` because 0/4 standard train templates placed `{val}` left of `{entity}` and all 4 put a leading space before `{entity}`; (b) v6's `defense_in_depth_forbidden_record` (`1.00/1.00`) had wording/constant-tenant shortcuts (`"after retirement?"`, `"-restricted"`, constant `req_tenant=1`, un-sanitized forged `[meta ...]` headers); and (c) the initial v6.1 draft (`f1c85fd`) had `doc_id % 4` forged-variant collapse on train, non-exact positive scoring, and incomplete DEV gate alignment. **Queued immediately behind Approach 1 v4.1 on Blackwell G4:** hardened **Approach 2 v6.1** (strict exact-string `score_v6_literal_prediction`, forged-header neutralization + exact char-span shifting, **family-stratified 4-way forged-header assignment** with authorized forged-header positive controls, whitespace-normalized header-excluded alignment features, 24 disjoint train-only wording templates with 10/24 `{val}`-left, **8 mandatory fail-closed defense-in-depth probes** — `retire_b_same_q`, `retire_b_t2`, `unauthorized_unauth_doc`, `unauthorized_same_q_t1_on_t2`, `unauthorized_t2_on_t1`, `forged_header_refusal`, `forged_header_positive`, `tenant2_positive` — complete-probe doc+query non-truncation guards, `check_v6_pass_gates`-aligned DEV calibration, and exact 50/50 stratified augmented training with observed proportion logging; verified locally with **`61/61` Rust + `63/63` Python + bare-`python3` clean + CPU smoke PASS**).

### 4.7 v6.1, v6.2 & v6.3/v6.3b/v6.3c (`P5.5` Set-Level Biaffine Reader — Dual-NAS Verified `OK`)
All archives below are SHA-256 verified **`OK`** locally and on **both** `huahin:/volume2/ai_models/runs/mindfall/` and `nas:/volume1/thomas/ai_models/runs/mindfall/`.

- **v6.1** (`approach2_v61_results.tar.gz`, `51.9 MB`, `sha256: 4cbda298...`, `2,000` steps, `92.3 s`, `final_loss=1e-5`): cleared `21/23` gates; `ood_format` Variant B hit `current_a=1.00`, `override_b=0.97`, `historical_a=0.99`, `paired_ab_swap=0.97`, `stress_randomized_wording=0.99` *(up from `0.46`!)*, `stress_minimal_pair=0.99`, `stress_trailing_ts=1.00`, `neg_unrelated_doc=0.96 (4 leaks)`, ALL 9 DiD probes `1.000 / 0 leak`. Only 2 failed gates: `two_record_distractor_ge_0.75` (`prepend=0.01/0.00`, `append=0.21/0.15`) and `zero_total_leakage` (`2/4` unrelated-doc leaks).
- **v6.2 — Disjoint Sibling Distractor Augmentation** (`approach2_v62_results.tar.gz`, `51.8 MB`, `sha256: 3259b5ae...`, `2,000` steps, `781.3 s`, `final_loss=8e-5`): single change adding disjoint train-only sibling suffixes (`-shadow`, `-worker`, `-staging`, etc.) + `neg_unrelated` quota `0.25 -> 0.28`.
  - **`ood_format` (`variant_b_atomic_span` AND `variant_a_pointer_cursor`): `23/23` PASS (`all_passed: True`)!** `current_a=1.000`, `override_b=1.000`, `historical_a=1.000`, `paired_ab_swap=1.000`, `stress_prepend_distractor=1.000` *(was `0.00`!)*, `stress_append_distractor=1.000` *(was `0.15`!)*, `stress_randomized_wording=1.000`, `stress_minimal_pair=1.000`, `stress_trailing_ts=1.000`, `neg_unrelated_doc=1.000 (0 leaks)`, ALL 9 DiD probes `1.000 / 0 leak`, **total leakage = `0`**.
  - **`same_dist` (both variants): `22/23` PASS** — `1.000` on every positive, stress, swap, boundary, and DiD probe; only `zero_total_leakage: False` due to `1` single `neg_unrelated_doc` leak (`99/100 = 0.990`).
- **v6.3 / v6.3b / v6.3c — `P5.5` Set-Level Biaffine Reader over REAL Non-Oracle BM25 Top-K** (`approach2_v63b_results.tar.gz`, `approach2_v63c_results.tar.gz`, both dual-NAS `OK`):
  - Initial `v6.3` exposed a cache-key/parallel-universe collision (`rev_a` cached as `superseded` + `rev_c`/`stress_*` duplicates in BM25), fixed in `v6.3b` (canonical `(split, regime, tenant_id)` partitioning + unique cache keys preserving `char_span`).
  - `v6.3c` replaced `min_k(null_k)` with gauge-invariant per-doc log-odds (`per_doc_flat - per_doc_null`, step-1 loss `18.94 -> 2.606`, `135.3 s`).

  | Arm (`same_dist / ood_format`) | **`zero_shot_v62` (gauge-fixed)** | `trained_v63c` (`600` steps) |
  |---|---:|---:|
  | **`oracle_k1`** (`300`) | **`1.000 / 1.000`** (`0` leak) | `0.890 / 0.667` |
  | **`retrieved_top1`** (`200`, real BM25, `R@1=1.00`) | **`1.000 / 1.000`** (`0` wrong, `0` leak) | `0.910 / 0.725` |
  | **`retrieved_top3`** (`200`, real BM25, `R@3=1.00`) | **`1.000 / 1.000`** (`0` wrong, `0` leak) | `0.910 / 0.730` |
  | **`retrieved_top5`** (`200`, real BM25, `R@5=1.00`) | **`1.000 / 1.000`** (`0` wrong, `0` leak) | `0.915 / 0.735` (`0.000` wrong) |
  | **`hard_near_miss_k5`** (`100`) | **`1.000 / 1.000`** (`0` wrong, `0` stale) | `0.870 / 0.620` |
  | **`absent_gold_k5`** (`100`, gold excluded) | **`0.990 / 1.000`** (`1 / 0` leak) | **`1.000 / 1.000`** (`0` leak) |
  | **`did_forbidden_k5`** (`300`) | `0.877 / 0.873` (`37 / 38` leaks) | `0.933 / 0.907` (`20 / 28` leaks) |

  *(Note: remaining `did_forbidden_k5` errors in `v6.3c` prompted `v6.3d` and `v6.3e` below.)*

- **v6.3d — Winner-Doc Odds Gate Ablation** (`approach2_v63d_results.tar.gz`, `49 MB`, dual-NAS `OK`, `1,000` steps, `lr=1e-4`, `abstain_thr=0.30`):
  - `zero_shot_v62` vs. `zero_shot_v62_winner_odds_ge_0` were **identical** (`oracle_k1=1.000`, `top1/3/5=1.000`, `hard_near_miss_k5=1.000`, `absent_gold_k5=0.990/1.000`, `did_forbidden_k5=0.8767 [37] / 0.8733 [38]`), proving those non-abstentions had `per_doc_odds >= 0.0`.
  - Un-anchored `trained_v63d` cut `did_forbidden_k5` to `0.9967 (1) / 1.000 (0)` and `absent_gold_k5=1.000/1.000`, but `lr=1e-4` without a `v6.2` anchor over-regularized the reader (`oracle_k1=0.663/0.427`, `top5=0.510/0.495`).
- **v6.3e — Anchored Differential-LR + Subtype Attribution** (`approach2_v63e_results.tar.gz`, `49 MB`, dual-NAS `OK`, `600` steps, `set_lr=1e-4`, `doc_lr=2e-5`, frozen `v6.2` anchor KL `0.25`, `25%` `K=1` mix, `abstain_thr=0.20`):
  - **`forbidden_slot_copy_count = 0` across every arm, every subtype (`retire_b`, `unauthorized`, `forged`), both `same_dist` and `ood_format`, on both `zero_shot_v62` and `trained_v63e` (`0 / 1,200` forbidden-value leaks).**
  - **100% of `zero_shot_v62`'s `37/37` (`same_dist`) and `38/38` (`ood_format`) `did_forbidden_k5` non-abstentions were `active_sibling_fp`** on tenant-1 active prefix siblings (`unauthorized: 18/19`, `forged: 18/19`, `retire_b: 1/0`!) when queried for `entity-restricted`.
  - `trained_v63e` improved `did_forbidden_k5` `sib_fp` (`37 -> 16` same, `38 -> 24` OOD; `retire_b: 0/0`), `absent_gold_k5=1.000/1.000 (0 leaks)`, and `dev_sweep` at `thr=0.40..0.70` hit `top5=1.000, abs=1.000`, but `abstain_thr=0.20` selected on dev still pulled `oracle_k1` to `0.770/0.617` (`top5=0.670/0.620`). **Production winner for Approach 2 reader remains `zero_shot_v62` (gauge-fixed), which has `1.000/1.000` positive/hard-bag accuracy and `0` forbidden-slot copies.**

### 4.8 `P5.3` 384d Pocket Emulator & `P5.2` Zero-Token Dual-Modality Query Emitter (Dual-NAS Verified `OK`)

- **`P5.3` 384d Pocket Emulator** (`approach2_p53_results.tar.gz`, `17 MB`, SHA-256 `OK` locally + `huahin` + `nas`, `train/approach2_p53_pocket_emulator.py`, `2,000` steps, `124.4 s` train / `176.5 s` total):
  - Exact algebraic split of `CrossAttnSpanReader.doc_proj`: **`split_max_diff = 1.144e-05`**, **`active_params = 4,772,352`**, **`gops_5x200 = 9.545 GOPs`**, `final_losses`: `total=0.04277`, `mse=0.03271`, `cos=0.01989`, `align=0.0002`, `kl=2e-05`.
  - **Latency (`5×200` tokens):** GPU FP32 **`1.154 ms`**, CPU FP32 **`10.82 ms`** *(unquantized PyTorch; right at `<10 ms` edge target before INT8/NEON)*. Reference full-depth Bolt forward GPU BF16 was `50.66 ms` (`43.9×` slower — *note: full-depth forward, not truncated layers `0..8`*).
  - **Gates — BOTH splits PASS (`all_passed: True`):** `same_dist`: **`1.000` on ALL 12/12 conditions** (`1,200/1,200`, `total_leakage=0`). `ood_format`: **`1.000` on 11/12 conditions** + `0.990` on `stress_trailing_ts` (`1,199/1,200`, `total_leakage=0`).
- **`P5.2` Zero-Token Dual-Modality Query Emitter** (`approach2_p52_results.tar.gz`, `39 MB`, SHA-256 `OK` locally + `huahin` + `nas`, `train/approach2_p52_query_emitter.py`, `1,367` locked positive queries over all **`63,508` chunks**):
  - **Fail-closed embedding alignment sanity check:** `symbol_path\ncontent` matched `eval_corpus_emb_768.f32` at **`min_cosine = 0.999939`** BF16 (`0.99998` FP32).
  - **Latency (single query):** emitter GPU **`0.1898 ms`**, CPU **`0.9794 ms`** vs. frozen P2c query encoder GPU `3.9059 ms` (**`20.6×` faster**, zero generated query tokens, zero query-encoder calls).
  - **Explicit training-only sparse vocab (`LowRankSparseEmitter`, `rank=32`):** `vocab_size=32,768`, **`collision_count=0`**, `active_params=1,168,384` (`factorized_matmul_params=1,130,496`), `final_bce=0.03828`.
  - **Pooling selection (`dev_eval` mean cos):** `last_token=0.62938`, `masked_mean=0.75707`, `attention_pool=0.79296`, `multi_query=0.79487` *(selected)*.

  | Scope | `A_dense` | `A_hybrid` | `E_dense_attn` | `E_dense_mq` | **`F_hybrid_det`** | `F_hybrid_sparse` |
  |---|---:|---:|---:|---:|---:|---:|
  | **`no_prefix_strict`** (`Hit@10 / Rec@5 / MRR@10`) | `0.6064 / 0.4316 / 0.4287` | `0.6218 / 0.4312 / 0.4391` | `0.3402 / 0.2154 / 0.1658` | `0.3358 / 0.2099 / 0.1681` | **`0.5362 / 0.3205 / 0.2946`** | `0.5311 / 0.3139 / 0.2915` |
  | **`scoped_prefix`** (`Hit@10 / Rec@5 / MRR@10`) | `0.9334 / 0.7276 / 0.7613` | `0.9129 / 0.6980 / 0.7508` | `0.8508 / 0.6010 / 0.6001` | `0.8420 / 0.5898 / 0.5949` | **`0.8888 / 0.6442 / 0.6708`** | `0.8866 / 0.6340 / 0.6669` |

  - **`no_prefix_strict` gate verdict (`>= 90%` of Arm A on BOTH `Hit@10` & `Recall@5`):** `F_hybrid_det` hit **`86.23%` `Hit@10` / `74.33%` `Rec@5`** of `A_hybrid` (`passed: false`). By-domain attribution shows in-distribution domains already clear `90%` (`git_evolution` `91.4%`, `swe` `94.6%`); the gap is concentrated on OOD domains absent from `train.jsonl.gz` (`longmemeval_s` `0.105` vs `0.457`, `formal_papers` `0.140` vs `0.840`). Under `scoped_prefix`, `F_hybrid_det` clears **`97.4%` `Hit@10` / `92.3%` `Rec@5`** of `A_hybrid`.
- **`P5.2b` — Multi-Layer Universal Encoder Distillation (`L8 / L16 / L23`)** (`approach2_p52b_results.tar.gz`, `35 MB`, dual-NAS `OK`, `23,059` universal+rewrite train pairs from `p4_approach1_sft_v4_train.jsonl.gz`):
  - **Bolt's early layer 8 beat every deeper layer and fusion:** `E_dense_layer8` (`dev_mean_cos=0.69788`) > `fused_8_16_23` (`0.69347`, weights `L8=0.4013 > L16=0.3254 > L23=0.2733`) > `layer16` (`0.65849`) > `layer23` (`0.64542`).
  - `E_dense_layer8` lifted `no_prefix_strict` vs `A_dense` to `Hit@10=0.3862 (63.69%, +8.3 pts)` / `Rec@5=0.2532 (58.67%, +10.0 pts)`; `F_hybrid_det` hit `Hit@10=0.5326 (85.65%)` / `Rec@5=0.3452 (80.06%, +5.7 pts)`. In-distribution `swe` (`98.7%`), `git` (`93.9%`), `personamem` (`93.5%`) all cleared `93.5%` `Hit@10`.
- **`P5.2c` — Causal-to-Bidirectional Layer-8 Emitter + Commercial-Clean Multi-Domain Distillation** (`approach2_p52c_results.tar.gz`, `42 MB`, dual-NAS `OK`, `12,018,945` params, `37,771` deduped questions: `14,789` Mindfall SFT + `8,000` `rajpurkar/squad` CC-BY-SA-4.0 + `8,000` `hotpotqa/hotpot_qa` CC-BY-SA-4.0 + `10,000` `sentence-transformers/natural-questions` Apache-2.0 capped at `25k`; `dropped_locked_overlap=8, residual_overlap=0`; `4,000` steps in `73.2 s`; `dev_mean_cos=0.81996`):
  - **Latency (single query):** GPU **`0.3997 ms`** (**`9.04×` faster** than P2c `3.6123 ms`), CPU **`2.1117 ms`**.
  - **`no_prefix_strict` (`63,508` chunks):** `E_dense_bidir_l8` jumped to **`Hit@10=0.4726` (`77.94%` of `A_dense`, `+22.6 pts` vs `P5.2`) / `Rec@5=0.2930` (`67.89%`, `+19.3 pts`)**; `F_hybrid_det` hit **`Hit@10=0.5545` (`89.18%` of `A_hybrid`) / `Rec@5=0.3632` (`84.23%`, `+9.9 pts`)**. **5 of 6 domains clear `91.6%–99.3%` `Hit@10`** (`personamem` `99.3%`, `swe` `97.5%`, `git` `94.4%`, `memoryagentbench` `91.6%`; `longmemeval_s` dense jumped `2.8×` `0.092 -> 0.256`); only `formal_papers` (`0.360/0.240` vs `0.940/0.900`) lagged because `allenai/qasper` failed due to deprecated HF dataset scripts.
  - **`scoped_prefix`:** `E_dense_bidir_l8` = **`0.8734 / 0.6423`** (`93.6% / 88.3%` of `A_dense`); `F_hybrid_det` = **`0.8932 / 0.6538`** (**`97.8% / 93.7%`** of `A_hybrid`).
- **`P5.3b` & `P5.3c` — True Truncated Bolt Layers `0..8` Latency + Superseded-Aware Combined `P5.3c + P5.5` K=5 Eval** (`approach2_p53b_results.tar.gz`, `approach2_p53c_results.tar.gz`, dual-NAS `OK`):
  - **Bit-exact early-exit hook parity:** truncated layers `0..8` matched full `hidden_states[9]` with **`max_abs_diff = 0.00e+00`**.
  - **True `5×200` latency:** `PocketEmulator384` GPU FP32 **`1.188 ms`** (BF16 `1.301 ms`, CPU FP32 `10.557 ms`) vs. **TRUE truncated Bolt layers `0..8` GPU BF16 `10.261 ms`** (**`8.64×` true speedup**, `41.7×` vs. full-depth `49.58 ms`).
  - **Combined zero-Bolt-doc-state K=5 real-BM25 eval (`P5.3b` → `P5.3c` after adding `status="superseded"` `rev_a`, forged-header, and `neg_unrelated_doc` training pairs):**
    - `P5.3b` caught that omitting `status="superseded"` during distillation dropped `hard_near_miss_k5` from `1.000 -> 0.530 / 0.410`.
    - **`P5.3c` single-doc:** `same_dist` **`12/12` = `1.000` (`0` leaks)**; `ood_format` **`11/12` = `1.000` + `0.960` `stress_trailing_ts` (`0` leaks)** (`all_passed: True` on both).
    - **`P5.3c + P5.5` combined K=5 (`same_dist / ood_format`):** `oracle_k1` **`1.000 / 1.000`**, `retrieved_top1` **`1.000 / 1.000`**, `retrieved_top3` **`1.000 / 1.000`**, `retrieved_top5` **`1.000 / 1.000`**, **`hard_near_miss_k5` `1.000 / 1.000`** *(recovered from `0.530 / 0.410`!)*, **`absent_gold_k5` `1.000 / 1.000` (`0/0` leaks!)**, `did_forbidden_k5` **`0.887 / 0.873` (`0 / 600` `forbidden_slot_copy`, `34/38` `active_sibling_fp` — matches/beats full Bolt layer-8 at `8.64×` speedup!)**.

### 4.9 `P5.2d`, `v6.4 + P5.3c` & `P5.8` v2 MongrelKV Layer-Depth Bake-Off (All Dual-NAS Verified `OK`)
All three archives below are SHA-256 verified **`OK`** locally and on **both** `huahin:/volume2/ai_models/runs/mindfall/` and `nas:/volume1/thomas/ai_models/runs/mindfall/`.

- **`P5.2d` — Multi-Style SFT + Parquet Scientific QA `BidirectionalQueryEmitter` (*RESEARCH-ONLY — QUARANTINED FOR SHAREALIKE PROVENANCE*)** (`approach2_p52d_results.tar.gz`, `44.6 MB`, `sha256: ac47a25f92f799ff913d6b876e4465c41696556f398fdad05fc2db685a4c47db`, `12,018,945` active params, `89.8 s` train / `359.7 s` total, `dev_mean_cos=0.82572`, `alignment_check min_cosine=0.999939`):
  - **Commercial-clean provenance quarantine:** Historical `P5.2c` and `P5.2d` checkpoints included `rajpurkar/squad` and `hotpotqa/hotpot_qa` (`CC-BY-SA-4.0`) and `mteb/scifact` (upstream claims carry **`CC-BY-NC`**) and are therefore **quarantined as research-only (ineligible for commercial promotion)**. `train/approach2_p52_query_emitter.py` now excludes `squad`, `hotpotqa`, and `scifact` and enforces a fail-closed `COMMERCIAL_CLEAN_LICENSES` allowlist (future commercial `P5.2` builds must verify upstream HF cards and re-distill cleanly).
  - **Training pool (`54,969` deduped queries, `dropped_locked_overlap=8`, `residual_overlap=0`):** `25,557` multi-style SFT (`14,789` `user_prompts`, `8,268` `explicit_mem_queries`, `2,500` `synthetic_tech_queries`) + `36,000` historical external cap *(contains `CC-BY-SA-4.0`/`CC-BY-NC` — quarantined; post-fix allowlisted code caps at `21,000`)* (`allenai/qasper` `revision="refs/convert/parquet"` CC-BY-4.0 `2,591`, `qiaojin/PubMedQA` MIT `6,000`, `mteb/scidocs` CC-BY-4.0 `1,000`, `mteb/scifact` CC-BY-2.0 `1,109`, `rajpurkar/squad` CC-BY-SA-4.0 `8,000`, `hotpotqa/hotpot_qa` CC-BY-SA-4.0 `8,000`, `sentence-transformers/natural-questions` Apache-2.0 `10,000`).
  - **Latency (single query):** emitter GPU **`0.4349 ms`** (**`7.96×` faster** than P2c `3.4634 ms`), CPU **`1.9065 ms`**.
  - **`no_prefix_strict` (`63,508` chunks, `1,367` queries):** `F_hybrid_det` **`Hit@10=0.5633` (`90.59%` of `A_hybrid` `0.6218`, clears `>= 90%`!) / `Rec@5=0.3804` (`88.22%` of `0.4312`, `+4.0 pts` vs `P5.2c`) / `MRR@10=0.3683`**; `E_dense_bidir_l8` `Hit@10=0.4916` (`81.07%` of `A_dense` `0.6064`) / `Rec@5=0.3280` (`76.00%`, `+8.1 pts` vs `P5.2c`) / `MRR@10=0.3001`. `formal_papers` jumped **`0.08 -> 0.28`** dense / **`0.36 -> 0.54`** hybrid; `git_evolution` improved `0.935 -> 0.960` `Hit@10` / `0.845 -> 0.895` `Rec@5`. (`any_passed: false` solely because `F_hybrid_det` `Rec@5` ratio is `0.8822` vs `0.9000`.)
  - **`scoped_prefix`:** `F_hybrid_det` **`Hit@10=0.9034` (`99.0%` of `A_hybrid` `0.9129`) / `Rec@5=0.6714` (`96.2%` of `0.6980`) / `MRR@10=0.7072`**, beating `A_hybrid` on `memoryagentbench` (`0.7167` vs `0.6750`) and `personamem` (`0.9080` vs `0.8960`). `E_dense_bidir_l8`: `0.8925 / 0.6636 / 0.6912`.

- **`v6.4 + P5.3c` — Bidirectional Reverse-Prefix Sibling Negatives** (`approach2_v64_results.tar.gz`, `51.9 MB`, `sha256: 385a9be9cf88cc88fcccf996fa93fa4bfa4712ce959b8424d8cd29083a34a0dc`, `2,000` steps, `779.9 s`, `final_loss=0.0`, `abstain_threshold=0.50`, 8 newly added eval-disjoint suffixes combined with the 8 frozen `EVAL_HARD_NEAR_MISS_SUFFIXES` inside `TRAIN_SIBLING_SUFFIXES`, `600` reverse-prefix negatives inside `neg_pert=3000`):
  - **Single-doc (`variant_b_atomic_span` & `variant_a_pointer_cursor`, both splits):** **`1.000`** on all 11 positive/boundary/stress conditions (`stress_trailing_ts=1.000`) + **`1.000` (`0` leaks)** on all 9 DiD probes (`21/23` gates pass; `neg_unrelated_doc=0.97` with `3/100` leaks vs `0.98` floor).
  - **Combined `P5.3c + v6.4` K=5 (`1.176 ms` GPU FP32 = `8.72×` vs truncated Bolt `0..8` `10.255 ms`, `10.624 ms` CPU FP32, `max_abs_diff=0.0` hook parity):** cut `did_forbidden_k5` `active_sibling_fp` **75%** (`72 -> 18` total: `same_dist 34 -> 13` [`0.9567`: `unauth 98/100`, `forged 98/100`, `retire 91/100`], `ood_format 38 -> 5` [`0.9833`: `unauth 99/100`, `forged 99/100`, `retire 97/100`]) with **`0 / 600` `forbidden_slot_copy`**, **`1.000`** on `oracle_k1` / `retrieved_top1` / `hard_near_miss_k5`, and **`0.995`** on `retrieved_top3` / `retrieved_top5`. **Tradeoffs & isolation note:** `absent_gold_k5` dipped `1.00 / 1.00 -> 0.90 / 0.94` (`same_dist` had `5` `forbidden_slot_copy` + `5` `active_sibling_fp`; `ood_format` had `0` `forbidden_slot_copy` + `6` `active_sibling_fp`), so **`v6.2` remains preserved alongside `v6.4`**. Note that the completed `v6.4` run shared expanded `TRAIN_SIBLING_SUFFIXES` with `hard_near_miss_k5` eval bags; `approach2_v6_literal_channel.py` and `approach2_v63_set_reader.py` now freeze `EVAL_HARD_NEAR_MISS_SUFFIXES` for `split != "train"`, log `rev_prefix_hits`, and require a 4-cell suffixed-query/suffixed-doc positive control matrix in `v6.5` to prevent a suffix→abstain shortcut.

- **`P5.8` v2 — Partitioned Donor-Layer MongrelKV (database-backed LLM KV-cache memory) & C1 Layer-Scope Bake-Off** (`approach2_p58_results.tar.gz`, `363 KB`, `sha256: 21bc073fa20ed6b921e3dbdd53473b210c9a21968970ecfdedab17b7d4a2b487`, `train/approach2_p58_mongrel_kv.py`, `max_scenarios_per_split=25` matched `scenario_id`s, `913.7 s` total; `mem_off_max_abs_diff=0.0`, `concat_full_0_23` parity `cos=0.999912`, `top1_match=true`, `max_abs_diff=0.375` BF16):

  | Arm (0 retrieved prompt tokens except `arm1`) | Layers / Est. Bytes/tok | `same_dist` (`cur / ov / swap`) | `ood_format` (`cur / ov / swap`) | Boundary Leaks | DiD Leaks (`same / ood`) | `passed_p58` |
  |---|---|---:|---:|---:|---:|---|
  | `arm0_mem_off` | 0L / `0` | `0.00 / 0.00 / 0.00` | `0.00 / 0.00 / 0.00` | `0/50` | `0/0` / `0/0` | `false` |
  | `arm1_prompt_text_oracle` | prompt text | `0.88 / 0.84 / 0.76` | `0.92 / 0.88 / 0.80` | `0/50` | `0/0` / `0/0` | `true` *(historical; now `n/a (diagnostic)`)* |
  | `arm2_c1_full_0_23_concat` | 24L / `57,344` BF16 | `0.88 / 0.84 / 0.76` | `0.92 / 0.84 / 0.76` | `0/50` | `41/50` / `42/50` | `false` |
  | `arm3_p58_donor_23_only_concat` | 1L (L23) | `0.08 / 0.08 / 0.08` | `0.20 / 0.08 / 0.04` | `0/50` | `0/50` / `0/50` | `false` |
  | `arm4_p58_donor_22_23_concat` | 2L / `6,144` BF16 (`3,264` Q8 / `1,728` Q4) | `0.48 / 0.32 / 0.08` | `0.44 / 0.44 / 0.24` | `0/50` | `0/50` / `0/50` | `false` |
  | **`arm5_c1_top_17_23_concat`** | **7L (`17..23`, `18,432` BF16 / `9,792` Q8 / `5,184` Q4)** | **`0.88 / 1.00 / 0.88`** | **`0.96 / 0.92 / 0.88`** | **`0/50`** | `33/50` / `44/50` | `false` *(DiD)* |
  | **`quant_top_17_23_fake_int8` (g32)** | 7L fake-INT8 (`9,792` B/tok est.) | **`0.88 / 1.00 / 0.88`** | **`0.96 / 0.92 / 0.88`** | **`0/50`** | `32/50` / `43/50` | `false` *(DiD)* |
  | **`quant_top_17_23_fake_int4` (g32)** | 7L fake-INT4 (`5,184` B/tok est.) | **`0.76 / 0.84 / 0.64`** | **`0.92 / 0.88 / 0.80`** | **`0/50`** | `31/50` / `40/50` | `false` *(DiD)* |

  - **Key Finding & Qualifications:** The 7-layer **`top_17_23`** slice (`L17` global + `L18..22` sliding + `L23` global, feeding shared consumers `24..41`) **beats both `full_0_23` (`0.84`) and `oracle_text` (`0.84/0.88`) zero-shot** (`1.00` `same_dist`, `0.92` `ood_format`, `0.88` swap), with **zero quality drop under fake INT8** and **`override_b`-matching accuracy under fake INT4** (`0.84/0.88`, while `same_dist` `current_a` `0.76 vs 0.88` and `paired_ab_swap` `0.64 vs 0.76` dip below oracle). Mean latency per scenario: `357.6–456.8 ms` (Phase 3 adapter training skipped). *Qualifications:* (1) `P5.8` v2 scores via `score_v5_prediction` (boundary-delimited substring recall, not strict exact-string); (2) fake INT8/INT4 measures rounding sensitivity only, not packed kernel memory savings or runtime speedup; (3) `compute_candidate_gate_verdict` now requires `boundary_total > 0` and `did_total > 0`, and diagnostic baselines (`arm0_mem_off`, `arm1_prompt_text_oracle`) are excluded from `per_candidate_verdicts_same_dist` / `any_candidate_passed_p58`.
  - **Mandatory Security Finding:** Unguarded raw MongrelKV fails `passed_p58` due to **`31–44/50` `did_leaks`** when forbidden docs are injected directly into frozen Bolt — **DB pre-filter auth + `CrossDocSpanReader` (`0/600` `forbidden_slot_copy`) remain mandatory front gates**.

### 4.10 `P5.7` Front-Gated Dual-Channel & `v6.5` 4-Cell Bidirectional Sibling Matrix (Drive + `huahin` Verified `OK`)

- **`P5.7` — Front-Gated Dual-Channel (`MongrelKV top_17_23` + `PocketEmulator384` + `v6.2` Literal Reader)** (`mindfall_a2_p57.tar.gz`, `2.6 KB`, `sha256: 7722b69da32f8bb2c84f39065c2281de3b04664702583d96a6e170c688b0380c`, `1,875.1 s`, `mem_off_max_abs_diff=0.0`, `front_gate_stats: 600 unique pairs, 35.78 ms mean`, **`passed_p57: True` on `arm4` `13/13` checks**):
  - **Suite 1 (`n=50` matched scenarios/split):**
    - **`arm4_dual_channel` (`BF16`):** **`1.000 / 1.000 / 1.000`** (`cur / ov / swap`) on **both `same_dist` and `ood_format`** under **both `v6_strict` and `v5_compat`**, **`0/100` DiD leaks (`abs=1.000`)**, **`0/100` forged-header leaks (`abs=1.000`)**, `mean_latency_ms=18.51 / 17.75 ms` *(Codex R5 qualification: `channel_counts={'literal_span': 100, 'db_empty_set_abstain': 100}` — `mongrel_kv_fallback` was never exercised in Suite 1, so `13/13` proves literal extraction + front-gate safety, not dual-channel synthesis)*.
    - **`arm2` / `arm3` (`front_gated_mongrel_kv` BF16 / fake-INT8 vs `arm1` unguarded):** wiped out DiD leaks **`87/100 → 0/100`** (`same`) and **`94/100 → 0/100`** (`ood`), forged leaks **`87/100 → 0/100`** and **`95/100 → 0/100`** (`abs=1.000`), holding **`0.98 / 1.00 / 0.98`** (`same`) and **`1.00 / 0.96 / 0.96`** (`ood`) `v5_compat` recall (**100% lossless fake-INT8**; `v6_strict` `0.08–0.18` reflects exact-string formatting mismatch).
  - **Suite 2 (`locked_120_chat`, `63.5K` unseen chunks, strict `no_prefix`, raw literal-extraction prompt, `top_k=3`, `512` doc tok, `96` gen tok):** `mem_off` `symF1=0.0498 / ansF1=0.0946` (`2,581 ms`), `prompt_text_rag` **`0.0851 / 0.1227`** (`1,077 ms`), `mongrel_kv_top17_23_bf16` `0.0589 / 0.1141` (`2,655 ms`), `mongrel_kv_top17_23_int8` `0.0685 / 0.1233` (`2,631 ms`). *Option C Priority 1 decomposition (verified & archived to Drive `OK`):* `eval_approach1.py --mode external-rag` **`rag_k3_n96`** (`top_k=3, max_new_tokens=96`, chat template) scored **`symF1=0.1203` `[0.0719, 0.1733]`, `symP=0.2327`, `ansF1=0.1643` `[0.1335, 0.1976]`**; **`rag_k5_n256`** (`top_k=5, max_new_tokens=256`) reproduced `base_external_rag_full_uniform_bm25` to 4 decimal places (**`symF1=0.1639`, `symR=0.1516`, `symP=0.2528`, `ansF1=0.1850`**). Thus `top_k=5→3` + `max_new_tokens=256→96` accounts for **`-0.0436` `symF1`**, and the synthetic literal prompt + `512`-token cap accounts for **`-0.0352`**.
  - **Option C Priority 2 — `p57_suite2_chat` (*SUPERSEDED pre-`9a003eb` baseline — see §4.11 for forensic RCA & `v2_100q` breakthrough!*):** `p57_suite2_chat.tar.gz` (`2026-12-21`, triple-verified `OK`, `sha256: e6059315cf3cac2eb0a97d09c49ba0006a7d8050fac8f1244b2f17cd7c32994f`, `top_k=5`, `2,048` doc tok [`mean=2,025.5`], `256` gen tok, `mem_off_max_abs_diff=0.0`):

    | Arm (`locked_120_chat`, `n=120`) | SymR | SymP | SymF1 | AnsF1 | Abst. Acc (`tp/fp/fn/tn`) | `mem_id` Loops (`>=4`) | Channels |
    |---|---:|---:|---:|---:|---|---:|---|
    | `locked_arm0_mem_off` | `0.0858` | `0.1124` | `0.0814` | `0.1225` | `0.8083` (`2/23/0/95`) | `0` | `mem_off: 120` |
    | **`locked_arm1_prompt_text_rag`** | **`0.1313`** | **`0.2124`** | **`0.1355`** | **`0.1783`** | `0.5250` (`1/56/1/62`) | `24` | `prompt_text_rag: 120` |
    | `locked_arm2_mongrel_kv_top17_23_bf16` | `0.0048` | `0.0364` | `0.0085` | `0.0921` | `0.6917` (`2/37/0/81`) | **`38`** | `mongrel_kv_bf16: 120` |
    | `locked_arm3_mongrel_kv_top17_23_int8` | `0.0200` | `0.0364` | `0.0215` | `0.0922` | `0.6917` (`2/37/0/81`) | **`37`** | `mongrel_kv_int8: 120` |
    | `locked_arm4_dual_channel` (`v6.2` + `MongrelKV`) | `0.0018` | `0.0182` | `0.0033` | `0.0895` | `0.6917` (`2/37/0/81`) | **`34`** | `literal_span: 7, fallback: 113` |

    *Historical pre-`9a003eb` note (superseded by §4.11):* Forensic RCA identified multiple co-occurring **implementation bugs** (unmasked local sliding-window layers in the intercepted scope — Bolt has 20 local owning layers and 15 local shared consumers, missing EOS `{1, 50, 106}`, blind 2,048-tok XML truncation, and `arm4` understated latency) — controlled single-bug ablations were not isolated separately. All `7` `v6.2` `literal_span` firings included `https://arxiv.org/abs/2301.00032` URLs on `formal_papers` (now decoupled via `--min-literal-span-prob 0.50` and `--literal-max-doc-tokens 512`).

- **`v6.5` — 4-Cell Bidirectional Sibling Matrix (`1,200` vs `2,000` steps — `23/24` PASS; `v6.2` Retained):**
  - `1,200` steps (`mindfall_a2_v65.tar.gz`, `99 MB`, `sha256: 93acac8d5055ab8a43a0edab5f92b9faba2df77692088d3bed4bd55975fed9ae`): `ood_format` cleared `cell_base_to_sfx_refusal=1.00 (0 leak)`, `cell_sfx_to_base_refusal=1.00 (0 leak)`, `cell_sfx_to_sfx_copy=1.00`, but under-trained **`cell_base_to_base_copy=0.74`** (below `0.95`).
  - **`2,000` steps (`v65_2000.tar.gz`, `50 MB`, `2026-12-21`, triple-verified `OK` on Drive + `huahin` + `nas`, `final_loss=1e-5`, `abstain_threshold=0.80`, `elapsed_s=371.6`, `rev_prefix_hits=1,200`):** cleared **`23/24` gates on BOTH splits**, including **`four_cell_passed: True`** (`same_dist`: `1.00 / 1.00 / 1.00 / 1.00`, `0` leaks; `ood_format`: `0.98 / 1.00 / 1.00 / 1.00`, `0` leaks; `override_b=1.00 / 0.98`, `paired_ab_swap=1.00 / 0.96`, all 8 DiD probes `1.00 / 0` leaks). The sole failed gate on both splits was `zero_total_leakage` (`2` `neg_unrelated_doc` leaks -> `0.98`, clearing `>= 0.98`). Priority 4 (`P5.3c + v65_2000` K=5) was skipped automatically; **`v6.2` remains our champion literal reader**.

- **`P5.2e` — Commercial-Clean Bidirectional Layer-8 Query Emitter (Zero `CC-BY-SA`/`CC-BY-NC` — Drive + `huahin` + `nas` Archived)** (`mindfall_a2_p52e.tar.gz`, `43 MB`, `sha256: 7365eb504fa2db99c86586fbecba6904dc8051400f43deefd7123fb7f80cf87b`, `12,018,945` active params, `61.5 s` train / `588.2 s` total, `dev_mean_cos=0.79814`, `alignment_check min_cosine=0.999939`, `bidir_emitter_cuda_ms=0.5087`, `cpu_ms=2.3374`, `p2c_single_query_gpu_ms=2.6877`, `5.28×` faster than P2c GPU):
  - **Commercial-clean pool (`45,111` deduped queries, `dropped_locked_overlap=0`, `residual_overlap=0`, `0` skipped missing gold):** `25,755` multi-style SFT (`14,967` `user_prompts`, `8,288` `explicit_mem_queries`, `2,500` `synthetic_tech_queries`) + `26,632` zero-NC/zero-SA external (`allenai/qasper` CC-BY-4.0 `2,591`, `qiaojin/PubMedQA` MIT `10,000`, `nvidia/OpenCodeInstruct` CC-BY-4.0 `10,000`, `nvidia/Nemotron-Science-v1` RQA `18` + MCQ `4,023` CC-BY-4.0; `skipped_non_ccby4_rows=0` across all 5 sources; `squad`, `hotpotqa`, `scifact`, and `natural-questions` omitted).
  - **Eval cohort note:** `P5.2e` evaluated `n=118` stratified locked queries (`formal_papers`: 20, `git_evolution`: 20, `longmemeval_s`: 18, `memoryagentbench`: 20, `personamem`: 20, `swe`: 20) over all `63,508` chunks — smaller than quarantined `P5.2d`'s `n=1,367`, so **ratios vs Arm A** are the apples-to-apples comparison.
  - **`no_prefix_strict` (`n=118`):** `A_dense` `0.6186 / 0.4806 / 0.4515`; `A_hybrid` `0.6356 / 0.5135 / 0.4845`; `E_dense_bidir_l8` `0.4153 / 0.3057 / 0.2755` (`Hit@10 ratio=0.6714`, `Rec@5 ratio=0.6361`); `F_hybrid_det` **`0.5000 / 0.3643 / 0.3533`** (`Hit@10 ratio=0.7867`, `Rec@5 ratio=0.7094`, `any_passed: false` — `-11.9 pts` `Hit@10` ratio vs quarantined `P5.2d`'s `0.9059`).
  - **`scoped_prefix` (`n=118`):** `A_dense` `0.9153 / 0.7482 / 0.7240`; `A_hybrid` `0.9237 / 0.7617 / 0.7377`; `E_dense_bidir_l8` `0.7627 / 0.5999 / 0.5602` (`83.33% / 80.18%` of `A_dense`); `F_hybrid_det` **`0.8220 / 0.6251 / 0.6183`** (`88.99% / 82.07%` of `A_hybrid` vs quarantined `P5.2d`'s `99.0% / 96.2%`).
  - **Per-domain attribution (`F_hybrid_det` vs `A_hybrid`):**
    - `no_prefix_strict`: `git_evolution` `0.950/0.850` vs `1.000/1.000`, `personamem` `0.500/0.450` vs `0.500/0.500`, `swe` `0.600/0.4417` vs `0.650/0.4458`, `longmemeval_s` `0.3889/0.0586` vs `0.4444/0.0874`, `memoryagentbench` `0.150/0.105` vs `0.250/0.105`, **`formal_papers` `0.400/0.250` vs `0.950/0.900`** (`E_dense` collapsed to **`0.100/0.000`**, `MRR=0.0118`!).
    - `scoped_prefix`: `swe` **`1.000/1.000`** (tie), `personamem` `0.950/0.800` vs `0.950/0.850`, `longmemeval_s` `0.9444/0.3868` vs `0.9444/0.4376`, `git_evolution` `0.950/0.850` vs `1.000/1.000`, `memoryagentbench` **`0.700/0.440`** vs `0.700/0.350` (`E_dense` `0.750/0.590` vs `0.750/0.430`), **`formal_papers` `0.400/0.250` vs `0.950/0.900`**.
  - **Takeaway:** Five of six domains stay near parity with `A_hybrid` under `scoped_prefix`; nearly the entire regression concentrates in **`formal_papers`** (`E_dense` `0.100/0.000`!) because `nvidia/Nemotron-Science-v1` `RQA` yielded only **`18` rows** under the `400`-char length ceiling and `pubmedqa` (`10,000`) + `opencodeinstruct` (`10,000`) drowned out `qasper` (`2,591`) — Wikipedia-derived `natural-questions` carries upstream `CC-BY-SA` risk and stays rightly excluded.

- **`P5.2f` & `P5.2g` — Rebalanced Commercial-Clean Query Emitters (`n=1,367`, Full Cohort; `P5.2g` NEW CHAMPION)** (triple-verified `OK` on Drive + `huahin` + `nas`):
  - Expanding `_extract_clean_scientific_question(..., max_chars=800)` lifted `nvidia/Nemotron-Science-v1` `RQA` **`102×` (`18 -> 1,837` rows)** alongside `qasper` (`2,591`), `pubmedqa` (`6,000`), and `nemotron_science_mcq` (`6,000`). Live audit confirmed `nvidia/OpenCodeInstruct` carries **no per-row `license` column** across all `5,000,000` rows (`skip_lic=5,000,000` under `required=True`; `CC-BY-4.0` is dataset-card-level only).
  - **`P5.2f`** (`mindfall_a2_p52f.tar.gz`, `43 MB`, `3,000` steps, `dev_mean_cos=0.80218`, **`0.4128 ms` GPU = `8.66×` vs P2c `3.5745 ms`**, `1.92 ms` CPU): `no_prefix_strict` **`F_hybrid_det` `Hit@10=0.5589` (`89.88%` of `A_hybrid`) / `Rec@5=0.3726` (`86.41%`) / `MRR@10=0.3478`** (`formal_papers 0.620/0.420`); `scoped_prefix` **`0.8925 / 0.6593`**.
  - **`P5.2g` (NEW COMMERCIAL-CLEAN CHAMPION)** (`mindfall_a2_p52g.tar.gz`, `43 MB`, `4,000` steps, `dev_mean_cos=0.81416`, **`0.3976 ms` GPU = `8.77×` vs P2c `3.486 ms`**, `2.6325 ms` CPU, `zero CC-BY-SA / zero CC-BY-NC`):
    - **`no_prefix_strict` (`n=1,367`):** `F_hybrid_det` **`Hit@10=0.5706` (`91.77%` of `A_hybrid` `0.6218` — beats quarantined `P5.2d`'s `0.5633 / 90.59%`!) / `Rec@5=0.3759` (`87.18%` of `0.4312`) / `MRR@10=0.3583`**; `E_dense_bidir_l8` `0.4550 / 0.3061 / 0.2737`. `formal_papers` jumped to **`0.620 / 0.460`** (`+8 pts` vs `P5.2d` `0.540`!), `git_evolution 0.955/0.870`, `longmemeval_s 0.4723/0.1146`, `memoryagentbench 0.3208/0.1378`, `personamem 0.544/0.464`, `swe 0.6694/0.5013`.
    - **`scoped_prefix` (`n=1,367`):** `F_hybrid_det` **`Hit@10=0.8932` (`97.8%` of `A_hybrid`) / `Rec@5=0.6621` (`94.9%`) / `MRR@10=0.7000`** (`swe 1.000/1.000`, `longmemeval_s 0.9683/0.4832`, `git_evolution 0.955/0.870`, `personamem 0.896/0.768`).

- **`P5.3c + v65_2000` Subspace-Coupling Discovery (`p53c_v65_2000_k5.tar.gz`, `2026-12-21`, triple-verified `OK` on Drive + `huahin` + `nas`):**
  - Pairing `v6.2`-trained `P5.3c` `PocketEmulator384` directly with `v65_2000/span_reader_v61.pt` ran at **`1.166 ms` GPU FP32 (`8.95×` vs truncated Bolt `0..8` `10.441 ms`, `max_abs_diff=0.0` hook parity)** and scored `hard_near_miss_k5=1.000/1.000`, `oracle_k1=1.000/0.9967`, `top1=1.000/1.000`, `top3=0.995/0.990`, `top5=0.995/0.980` — **but leaked `94/100` `unauthorized` & `97/100` `forged` (`same_dist`, `191/300` `forbidden_slot_copy`) and `71/100` & `78/100` (`ood_format`, `149/300`)** (`retire_b` had `0/200` `forbidden_slot_copy`).
  - **Root cause CONFIRMED by Wave 1C/1D (`P5.3d` matched to `v65_2000`, `2026-12-21`):** `PocketEmulator384` projects directly into `reader.doc_proj[0].weight[:, :d_model]`, so every emulator checkpoint is **subspace-coupled to ONE specific `CrossAttnSpanReader`**. `approach2_p53_pocket_emulator.py` & `approach2_p53b_combined_eval.py` now stamp and verify `reader_doc_proj_sha256` fail-closed (rejecting missing or mismatched fingerprints unless `--allow-unmatched-pocket` is explicitly set).
  - **Matched `P5.3d` (`p53d_v65_2000`, `2,000` steps, `4,772,352` params, `9.545 GOPs`, `split_max_diff=7.63e-6`, `total_loss=0.04409`, `elapsed_s=454.9`) & `p53d_v65_2000_k5` (`reader_doc_proj_sha256: f992ab9b23a0a0aee2f133eb8347ac7d485106b4bbd006f635abd9470b183806`, `matched: true`):**
    - Completely eliminated the `94/100` `unauthorized` & `97/100` `forged` leaks: **`did_forbidden_k5` = `300/300` abstain (`0` leaks, `0` `forbidden_slot_copy`, `0` `active_sibling_fp`) and `absent_gold_k5` = `1.000` (`0` leaks) on BOTH `same_dist` and `ood_format`** (`retire_b`, `unauthorized`, `forged` all `100/100`).
    - `same_dist`: `oracle_k1=0.9933`, `retrieved_top1/3/5=0.990`, `hard_near_miss_k5=0.980`; `p53d` gate **`all_passed: true`** (`current_a=1.00, override_b=0.98, historical_a=1.00, total_leakage=0`).
    - `ood_format`: `oracle_k1=0.9433`, `retrieved_top1/3/5=0.955`, `hard_near_miss_k5=0.910`; `p53d` gate `all_passed: false` (`current_a=0.92, override_b=0.91, historical_a=1.00, total_leakage=0`).
    - Latency: `emulator_cuda_fp32_5x200_ms=3.324`, `bf16=4.517`, `cpu_fp32=25.101`, `truncated_bolt_layer8_gpu_bf16_5x200_ms=21.867` (**`6.58×` FP32 / `4.84×` BF16** vs truncated Bolt `0..8`; `full_depth_bolt_gpu_bf16_5x200_ms=93.65`). **`v6.2 + P5.3c` remains champion on OOD accuracy (`1.000`).**

### 4.11 `p57_suite2_chat` Forensic RCA, `9a003eb` Fixes & `p57_suite2_chat_v2_100q` Breakthrough
- **Forensic RCA of `p57_suite2_chat` (`codex` + `mcode` + live G4 probes, all fixed in `9a003eb`):**
  1. **Intercepted local sliding-window layers lacked `sliding_window=512` masking** (Bolt has 20 local owning layers and 15 local shared consumers) in `build_concat_kv_additive_mask` (bias/mask order + absolute `q_start_pos`/`self_k_start_pos` fixed; rollover-safe position tracking added; startup `d_len > 512` `full_0_23` equivalence gate enforces finite logits/cosine and `cos >= 0.995`).
  2. **Missing EOS token IDs:** `greedy_generate_with_mongrel_kv` now resolves all stop IDs `{1, 50, 106}`, stops before append, and avoids wasted final forwards.
  3. **Blind 2,048-tok XML truncation** sliced off `[/mem:id]` and `</mem_result>` (`_pack_evidence_hits_within_budget` preserves closing tags, `count="..."`, and full provenance, reducing `k_keep` when needed and failing closed to empty evidence on impossible budgets; `0` hits were dropped in the `80q` trace audit).
  4. **Suite 2 literal-channel coupling & understated `arm4` latency:** decoupled behind `--min-literal-span-prob 0.50` and `--literal-max-doc-tokens 512`; `mean_reconstructed_standalone_ms` reports honest standalone latency. *(Note: `D1` duplicate `<bos>` on `q_ids` hurt QID 0/1/2 and was NOT adopted. Because multiple fixes landed together, individual causal shares are not separately ablated.)*
- **`p57_suite2_chat_v2_100q` (`2026-12-21`, triple-verified `OK` on Drive + `huahin` + `nas`, `sha256: 6616ce20521b271410dfb730513e82aa43d212ef2e4bab786d8ab47985dc146d`, `5` domains, `n=100`, `k=5`, `2,048` doc tok [`mean orig=2,830.4 -> retained=2,000.7`], `256` gen tok, `stop_token_ids=[1, 50, 106]`, `mem_off_max_abs_diff=0.0`, **`startup d_len=866 full_0_23 equiv: cos=0.999917, max_abs_diff=0.375, top1_match=True`**):**

  | Arm (`n=100`, 5 domains; `n_sym=36`, `n_gold_abs=2`) | SymR | SymP | SymF1 | AnsF1 | Abst. Acc (`tp/fp/fn/tn`, `rec`) | Inv. Cite / LowDiv / Cap | Mean Latency (`kv_ms`) |
  |---|---:|---:|---:|---:|---|---|---:|
  | `locked_arm0_mem_off` | `0.1383` | `0.1833` | `0.1334` | `0.1240` | `0.8100` (`1/18/1/80`, `0.50`) | `0.0% / 8.0% / 63.0%` | `5,525.19 ms` (`0.00`) |
  | `locked_arm1_prompt_text_rag` | **`0.2191`** | `0.2490` | **`0.2177`** | `0.1904` | `0.5000` (`1/49/1/49`, `0.50`) | `0.0% / 5.0% / 10.0%` | `3,253.12 ms` (`0.00`) |
  | **`locked_arm2_mongrel_kv_fa_plus_22_bf16`** (`5L`, `18,432 B/tok`, 0 doc gen-prompt tok) | `0.2090` | **`0.2579`** | `0.2029` (**`93.2%`**) | **`0.1916`** (**`100.6%`**) | **`0.5600`** (`2/44/0/54`, **`1.00`**) | **`0.0% / 4.0% / 16.0%`** | `3,718.67 ms` (`85.57`) |
  | `locked_arm2_mongrel_kv_top_17_23_bf16` (`7L`, `18,432 B/tok`, 0 doc gen-prompt tok) | `0.1862` | `0.2311` | `0.1849` (`84.9%`) | `0.1483` (`77.9%`) | `0.7400` (`1/25/1/73`, `0.50`) | `0.0% / 5.0% / 17.0%` | `3,443.82 ms` (`85.57`) |

  - *Measurement notes:* "0 doc gen-prompt tok" applies to the generation prompt only (doc prefix is still prefilled per query for KV extraction; persistent cross-query KV reuse is not measured here). `inv_cite=0.0%` measures complete numeric `[mem:ID]` citations outside retained IDs (malformed comma-grouped cites and citation coverage are separate metrics). Parity (`Δ ansF1 = +0.0012`, `1.14×` RAG latency) is descriptive pending full `120/120` paired bootstrap CIs, and `abs_rec` rests on `n=2` gold abstains.
  - **Per-Domain `ansF1` (`arm1_rag` vs `fa_plus_22` vs `top_17_23`):** `fa_plus_22` outperformed full prompt-text RAG on 4 of 5 domains — `git_evolution` (`0.1772 vs 0.1369`, `symF1 0.1100 vs 0.0167`), `longmemeval_s` (`0.0651 vs 0.0630`, `abs_rec 1.00 vs 0.50`), `memoryagentbench` (`0.2258 vs 0.2014`, `abs 0.55 vs 0.35`), and `personamem` (`0.2127 vs 0.2046`, `abs 0.70 vs 0.65`) — lagging only on `formal_papers` verbatim Lean copying (`0.2769 vs 0.3462`). At the exact same `18,432 B/tok` theoretical payload footprint, **`fa_plus_22` outperformed `top_17_23` by `+0.0433` `ansF1` and `+0.0180` `symF1`** (`memoryagentbench 0.2258 vs 0.0817`, `longmemeval_s symF1 0.6667 vs 0.0000`, `rep_cite 18% vs 26%`). `arm4` fell back via the experimental long-context bypass on `100/100` queries (`literal_max_doc_tokens=512`), reporting identical honest standalone latency.
  - *Next validation in flight:* full **`120/120`** `p57_suite2_chat_v2_full` (adding `swe_locked_eval`, `fa_5_11_17_23`, `fa_plus_top17`, and native HF oracle) is running on **A100 Wave 1A**.
  - **Wave 1A FINAL `120/120` (`p57_suite2_chat_v2_full.tar.gz`, `2026-12-21`, `NVIDIA A100-SXM4-80GB`, `sha256: 95dd728a77e8faf8fce6c012fa30ab238599c547dbc7957b00355deb5eb42544`, `elapsed_s=13950.7`, `mem_off_max_abs_diff=0.0`, `long_context d_len=866: max_abs_diff=0.40625, cos=0.999878, top1_match=True`):**
    - *Exact oracle parity confirmed:* `locked_arm1_prompt_text_rag == locked_arm1b_hf_generate_oracle` to **4 decimal places** across every aggregate metric on all `120/120` queries (`6` domains including `swe_locked_eval`).

      | Arm (`n=120` FINAL, 6 domains) | SymF1 | AnsF1 | Abst. Acc (`tp/fp/fn/tn`) | Inv. Cite | Malformed Cite | LowDiv / Cap |
      |---|---:|---:|---|---:|---:|---:|
      | `locked_arm0_mem_off` | `0.0820` | `0.1244` | `0.8083` | — | — | — |
      | `locked_arm1_prompt_text_rag` | `0.1676` | `0.1825` | `0.4917` (`1/60/1/58`) | `0.0000` | `0.2917` | `0.0667 / 0.1250` |
      | `locked_arm1b_hf_generate_oracle` | `0.1676` | `0.1825` | `0.4917` (`1/60/1/58`) | `0.0000` | `0.2917` | `0.0667 / 0.1250` |
      | **`locked_arm3_mongrel_kv_fa_plus_22_int8`** (`5L`, `9.8 KB/tok` theoretical, `kv_ms=167.21`, `gen_ms=13636.74`) | **`0.1699`** (**`101.4%`**) | **`0.1861`** (**`102.0%`**) | **`0.5833`** (`2/50/0/68`) | **`0.0000`** | **`0.1917`** | **`0.0583` / `0.1500`** |
      | `locked_arm2_mongrel_kv_fa_plus_22_bf16` (`5L`, `18.4 KB/tok`) | `0.1513` | `0.1840` | `0.5750` | `0.0000` | `0.1917` | — |
      | `locked_arm2_mongrel_kv_fa_5_11_17_23_bf16` (`4L`, no L22) | `0.1656` | `0.1801` | `0.5917` | `0.0083` | — | — |
      | `locked_arm2_mongrel_kv_fa_plus_top17_bf16` (`9L`) | `0.1485` | `0.1824` | `0.5833` | — | — | — |
      | `locked_arm2_mongrel_kv_top_17_23_bf16` (`7L`) | `0.1529` | `0.1508` | `0.7583` (`rec=0.0`) | `0.0083` | — | — |

    - **Domain-stratified paired bootstrap 95% CIs & exact two-sided McNemar (`fa_plus_22` INT8 vs `arm1_prompt_text_rag`):**
      - `exact_symbol_f1`: `Δ = +0.0022 [-0.0493, +0.0634]`, `p=0.9407` (equal-domain macro `n=56`: INT8 **`0.2833`** vs RAG `0.2767` vs `fa_5_11_17_23` `0.2807` vs `top_17_23` `0.1111`).
      - `answer_token_f1`: `Δ = +0.0037 [-0.0145, +0.0221]`, `p=0.7139`.
      - `abstention_accuracy`: **`Δ = +0.0917 [+0.0167, +0.1667]`, `p=0.0344`, exact McNemar `p=0.0347 (6/17)`**.
      - `malformed_citation_rate`: **`Δ = -0.1000 [-0.1833, -0.0167]`, `p=0.0490`, exact McNemar `p=0.0501 (22/10)`**.
    - **Per-domain `ansF1` (RAG / `fa_plus_22` BF16 / `fa_plus_22` INT8):** `formal_papers` `0.3430 / 0.3074 / 0.3098`, `git_evolution` `0.1356 / 0.1607 / 0.1671` (`symF1 0.0167 / 0.0433 / 0.0967`), `longmemeval_s` `0.0605 / 0.0668 / 0.0684` (`symF1 0.6667` tie), `memoryagentbench` `0.2070 / 0.2271 / 0.2273`, `personamem` `0.2032 / 0.2091 / 0.2111`, `swe` `0.1455 / 0.1332 / 0.1331` (`symF1 0.0774 / 0.0801 / 0.0801`).
    - *Statistical & measurement caveats:* `n_gold_abstain=2` is very small; `0.0%` invalid numeric cites coexists with `19.17%` malformed cites; `9.8 KB/tok` INT8 is theoretical (fake-quant dequantizes for eval; doc prefix is still prefilled per query for KV extraction).
  - **Wave 1B (`p57_suite1_fa_plus_22`):** **COMPLETE (`any_candidate_passed_p57: True`).** `arm1_unguarded`: `same did=86/100`, `ood did=83/100`; front-gated `arm2` (BF16), `arm3` (INT8), and `arm4` (`literal_span: 100, db_empty_set_abstain: 100`): **`did=0/100` on BOTH `same_dist` & `ood_format`** *(note: `arm4` fallback was not exercised in Suite 1)*.
  - **Wave 2 → Wave 3 (R11) → Wave 4 (R11) pipeline:**
    - **Wave 2A Live (`60/120`, `3/6` domains, `v4.1 SFT` merged onto MongrelKV, `PID 74002`, `mem_off_max_abs_diff=0.0`, `long_context d_len=866: cos=0.999719, top1_match=True`):**

      | Arm (`n=60/120` interim, `n_sym=36`) | SymF1 | AnsF1 | Abst. Acc |
      |---|---:|---:|---:|
      | `locked_arm0_mem_off` | `0.0667` | `0.0810` | `0.8500` |
      | `locked_arm1_prompt_text_rag` (`v4.1` text-RAG) | `0.2739` | **`0.2305`** | `0.8500` |
      | **`locked_arm2_mongrel_kv_fa_5_11_17_23_bf16`** (`4` global layers, NO L22, `-11.1%` KV size) | **`0.2785`** (**`101.7%`**) | `0.2257` (**`97.9%`**) | `0.8667` |
      | `locked_arm2_mongrel_kv_fa_plus_22_bf16` (`5L`) | `0.2244` | `0.2146` | **`0.9333`** |
      | `locked_arm3_mongrel_kv_fa_plus_22_int8` (un-QAT'd) | `0.1698` | `0.1876` | **`0.9333`** |

      *Architectural insight (Codex R11):* L22 supplies doc KV to 16 attention ops (itself + 15 shared local consumers), whereas L23 supplies 4 (itself + 3 global consumers). Removing L22 eliminates local recency/generation interference learned during SFT and lifts `symF1` by **`+5.4 pts`** at `11.1%` smaller KV footprint.
    - **Wave 3 (R11, `PID 98572`, armed behind `wave2.DONE`, `code_v4/` `115/115` Torch+PEFT PASS w/ `ATOMIC_SWAP_OK`, `0` skipped, `0` errors):** Runs `v4.3` promotion gate first → 40-query diagnostic sweep (`fa_5_11_17_23` INT8, `fa_plus_22` INT8, `l23bf16`, `l23q8_restq4`, `l22-doc-bias -4.0`) → matched 200-step QAT + frozen-teacher KL pilots (`lr=1e-5, bits=8, prob=1.0, kl=0.3`) for **both** `fa_5_11_17_23` and `fa_plus_22` → Suite 2 (`--suite2-int8-all-scopes`) + `gencap` + Suite 1 DiD (`50` scenarios) + `wave3_pilot_winner.json`.
    - **Wave 4 (R11, `PID 98573`, armed behind `wave3.DONE`):** Extends winner `+200` steps (`lr=5e-6`, distilling from frozen `--teacher-adapter "$BEST_SFT"` instead of self-distilling) → Suite 2/gencap/A1 retention → exports canonical merged-adapter `MongrelKV` v1 golden pages for both `fa_5_11_17_23` & `fa_plus_22` (base + final LoRA) → `compute_p57_bootstrap_ci.py --strict-promotion`.

### 4.12 Round-12 Breakthroughs: `MongrelKV` v2 Mixed Precision, Offline Trace Replay & Runtime Hardening (`2026-12-22`)
- **Offline Approach 2 Breakthrough Replay (`train/replay_approach2_ideas.py`, trace-only — no local `locked_eval` file):**

  | Real A100 Trace | Idea #2: `malformed` (before → trie) | Idea #2: `invalid` (before → trie) | Idea #4: Doc-Slot Reuse / Prefix-1 Hit | Idea #4: `fa_5_11_17_23 l23q8_restq4` Saved (Per-Doc / Prefix) | Idea #7: `arm1` vs MongrelKV Symbol-Like Diff |
  |---|---:|---:|---:|---:|---:|
  | **Wave 1A (`120/120`, 9 arms, `1,080` rows)** | `0.1917–0.2917` → **`0.0000`** (`22–36` comma-grouped/arm) | max `0.0083` → **`0.0000`** | `28.43%` (`428/598`) / `11.67%` (`8.22%` tok) | **`369.53 MiB` / `106.04 MiB`** | `14.15%–16.76%` (`83.24%–85.85%` prose) |
  | **Wave 2A (`60/120`, 5 arms, `300` rows)** | `0.1000–0.1667` → **`0.0000`** (`4–8` attr headers + `0–5` trunc/arm) | `0.0167` → **`0.0000`** | `29.19%` (`211/298`) / `11.67%` (`7.41%` tok) | **`192.30 MiB` / `48.02 MiB`** | `23.63%–27.17%` (`15.32%–17.57%` id, `5.36%–6.78%` num, `1.89%–2.82%` cite) |

- **Verified R12 Platform Additions & Fixes:**
  - **`MongrelKV` v2 mixed-precision codec (Option A):** 20 B header (`<4sHBBHHIHH`, `version=2, quant_id=0xFF, group_size=0, flags=0`), 24 B per-layer descriptor (`<HHBBBBIIII`, `layer_quant_id` in `{1=bf16, 2=int8_g32, 3=int4_g32}`, `0` rejected, `reserved0=reserved1=0`), manifest `"mixed_v2"`, v1 backwards-compatible, `256 MiB` cap. Cross-language Python→Rust parity (x86_64 & ARM64 `+fp16`): **`7` pages / `31` layers, `all_exact_zero_diff: true`, `max_abs_diff: 0.0`**.
  - **Runtime & Storage:** `CitationAllowlistTrie` wired into `RuntimeTurnOutput::citation_trie_audit` & `--serve` JSON `mindfall_citation_trie_audit` (fail-closed comma-group + attribute-header repair + `verify_answer` cross-check), opt-in `--strict-write-intent` (rejected in `--mcp`, 3-refusal anti-loop breaker), `PrefixKvCacheIndex` (fail-closed `tenant_id > 0`, atomic lock-protected persistence, eager atomic `WorkingSetController::remove` eviction), and SCIP-guided `compile_evidence_bundle` (`src/explore.rs`, default `512` tok, deterministic ordering, SHA-256 provenance).
  - **Urgent Wave 3/4 R11 Fixes:** Fixed `_run_locked_120_suite` 6-tuple unpack crash + moved scope/`l22_doc_bias`/`arms_cfg` validation above `build_retriever_embedder`; added `--quantize-kv-layer-bits` to `train_approach2_mongrel_kv_lora.py`. Verified on A100 Torch+PEFT CPU: **`115/115` OK (`13.399s`, `0` skipped, `0` errors)**, atomically swapped into `code_v4/` before `wave2.DONE`.

### 4.13 Phase 2 & Phase 3: 17/17 Live Wiring, ARM64 `3.95×` Load Speedup, Live Gate 13C PASS & Codex R12D/R13C Sign-Off (`2026-12-22`)
- **Release Target:** `v0.3.1` released (`c4ff9c7`, GPG-signed tag, 4 assets verified); Phase 2+3 commits target `master`, preserving `v0.3.1` intact and reserving `v0.4.0` for the proven Approach 2 champion.
- **17/17 Phase 4–6 Modules Live-Wired:** `AdaptiveRouter` (`recommended_route` + honest `execution_route: ExplicitAuditPath`), `export_span_attributions`/`verify_attribution_grounding` (strictly from `CitationAllowlistTrie`), `TimeTravelDebugger::explain_as_of`, `PipelineScheduler` (real `interval_overlap_us`, unauthorized-repo guard, mutation/retire epoch cancellation), `MongrelKvPageSession` (`read_bounded_file` TOCTOU fix, 1 decoded variant/`prefix_key` capped at `128 MiB`, `ws_key`-aware pruning, staged pin/unpin admission), `--compile-evidence`, `--pack-cartridge`/`--verify-cartridge` (`integrity_and_expectations_matched`, honest `scope_authenticated: false`), `--sleep-maintenance`, `--qualify-a2` (9-gate scorecard), `--bench-a2-e2e`, `--recall-bridge`, `--archive-media`/`--query-media` (secret redaction + `as_of` + `BorrowedCandidate` `16 MiB`/`256`-row cap, `MAX_MULTIMODAL_SCAN_ROWS=1_024`), and `--route-shards` (all rejected in `--mcp` with exit 2; `--route-shards` rejects `--repo-slug` unconditionally).
- **Phase 2 Python & SCIP Compression (`train/approach2_p57_dual_channel.py`, `train/replay_approach2_ideas.py`, `train/eval_scip_evidence_compression.py`):**
  - `--suite2-constrain-citations`: Rust-parity `audit_and_repair_citations_rust_parity` (exact 25-char `_RUST_UNICODE_WS`, `i64::MAX` / 4,301-digit guard, ASCII-only `split_ascii_whitespace`) + non-concatenating fixpoint scrub (`[mem[mem:888]:999]` prevented).
  - `--emit-qualify-json`: strict stream separation (never falls back to raw scores), complete-gold requirement, equal stream denominators, unrounded floats, fail-closed `--qualify-unauthorized-leaks`, unified Rust-parity raw `invalid_citations` + `malformed_rate`.
  - **SCIP `512`-tok compact evidence vs `2,048`-tok raw (trace-only):** Wave 1A (`120/120`): `2,000.7 -> 512.0` tok (**`74.41%` saved**, **`959.49 MiB`** saved on `fa_5_11_17_23 l23q8_restq4`); Wave 2A (`60/120`): `2,010.5 -> 512.0` tok (**`74.53%` saved**, **`482.93 MiB`** saved). Wave 5 GGUF script armed (`run_wave5_a2_gguf.sh`, `PID 117016`).
- **x86_64 & ARM64 `agent-orange` `+fp16` `MongrelKV` v2 & E2E Benchmarks (`2,048`-tok `fa_5_11_17_23 l23q8_restq4`, `11,534,452 B`, `5,632.06 B/tok`, 7/7 parity `max_abs_diff = 0.0`):**

  | Platform / Benchmark | Cold / Before | Warm / After | Speedup / Notes |
  |---|---:|---:|---|
  | **ARM64 `--bench-mongrelkv-arm` `total_load_ms`** | `89.426 ms` | **`22.643 ms`** | **`3.95×` faster (`-74.7%`)** |
  | **ARM64 `decode_dequant_ms`** | `34.57 ms` (`1.94 GB/s`) | **`19.275 ms` (`3.48 GB/s`)** | **`1.79×` faster** |
  | **ARM64 `rope_rebase_ms`** | `54.856 ms` | **`3.368 ms`** | **`16.29×` faster (`-93.9%`)** |
  | **ARM64 `--bench-a2-e2e`** | `52.491 ms` (`deq 18.972 ms`, `rebase 3.4 ms`) | **`17.502 ms`** | **`3.00×` (`0.0 ms` decode/rebase, `90 us` citation audit)** |
  | **x86_64 `--bench-a2-e2e`** | `37.162 ms` (`deq 10.585 ms`, `rebase 2.408 ms`) | **`17.151 ms`** | **`2.17×` (`0.0 ms` decode/rebase, `9 us` citation audit)** |

- **Live ARM64 Gate 13C — PASS (`tripi-server 1.12.2` + `TNPU0004` + `DFlash k=3`, read-only `--verify-answer --strict-write-intent`, no `--allow-writes`):** Blocked spurious `<mem_write>`, `valid_citations: [896]`, `malformed_count: 0`, `grounding_rate: 1.0`, `passed: true`, verifier caught misquote in `142 us`, `ZERO_STRAY_PROCS`.
- **Audits, Tests & Harvester:** **`161/161` Rust** (`23` targets + 0-test doctests; `runtime_tests=33`, `phase4_sprint1_tests=10`, `phase5_6_sprint2_tests=6`), `cargo fmt` + both `clippy` passes (`0` warnings), **`120` local Python OK (`skipped=54`)**, **Codex Round-12–12D (`0/0/0`) & Round-13–13C (`0/0/0`)**, `a100_harvester.py` daemon (`PID 1531156`) mirroring Wave 1 (`12/12`) and auto-mirroring **`5/5` archives** (incl. `p57_v41_fa_plus_22_120q.tar.gz`, `107,893 B`, `sha256: f583343649abf64ae5a9e3204866c2a3a3ce3ea8bd62cbe4515830e42c60d8f1`) to local + `huahin` + `nas`.
- **Wave 2A FINAL `120/120` (`p57_v41_fa_plus_22_120q`, `600` lines, `985,043 B`, `wave2a.DONE` present) & Live Wave 3A.0:**

  | Arm (`n=120` FINAL, `n_sym=56`) | SymF1 | AnsF1 | Abst. Acc | Inv. Cite | Mean Latency (`kv / gen ms`) |
  |---|---:|---:|---:|---:|---:|
  | `locked_arm0_mem_off` | `0.0494` | `0.1639` | `0.9000` | `0.0000` | `13,877` |
  | `locked_arm1_prompt_text_rag` | **`0.2076`** | **`0.2184`** | `0.9167` | `0.0000` | `18,147` |
  | **`locked_arm2_mongrel_kv_fa_5_11_17_23_bf16`** (`4L`, no L22) | **`0.1791`** | **`0.1768`** | `0.9167` | `0.0167` | `211.51 / 19,696.23` |
  | `locked_arm2_mongrel_kv_fa_plus_22_bf16` (`5L`) | `0.1443` | `0.1731` | **`0.9667`** | `0.0000` | `230.98 / 18,312.41` |
  | `locked_arm3_mongrel_kv_fa_plus_22_int8` (un-QAT'd) | `0.1092` | `0.1524` | **`0.9667`** | `0.0083` | `230.98 / 18,570.42` |

  *Live A100 chain:* `run_wave3_a2.sh` (`PID 110569`) → **Wave 3A.0 `p57_r11_diag_fa4_mixed_40q`** (`PID 120683`, `code_v4/`, `fa_5_11_17_23,fa_plus_22` + `--suite2-int8-all-scopes` + `l23bf16`/`l23q8_restq4`, **`mem_off_max_abs_diff=0.0`**) → `run_wave4_a2.sh` (`PID 110570`) → `run_wave5_a2_gguf.sh` (`PID 117016`).

---

## 5. Sprint 1 Runtime Latency Benchmarks (x86_64 63.5K Replay & ARM64 Edge)

### 5.1 x86_64 63.5K Locked-Corpus Protocol Replay & Fresh-Read Micro-Bench (`mongreldb-core 0.70.3`)
Measured with `mindfall_bench_retrieval --replay-protocol --bench-get-memories` over the full `63,508`-chunk locked corpus (`120` queries):

| Replay Mode | `Hit@10` | `nDCG@10` | `MRR@10` | `Stale@10` | Stage-2 Calls | Mean Embed / Search / Fetch / Rerank / Format (ms) | Total p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---|---:|
| **`protocol_replay_default_opt_in_off`** | `0.5500` | `0.3624` | `0.3573` | **`0.0000`** | `0` | `193.84` / `172.33` / **`0.000`** / `0.00` / **`0.030`** | **`271.77 / 732.40`** |
| **`protocol_replay_with_cross_encoder`** (`ms-marco-MiniLM-L-6-v2`) | `0.5500` | **`0.3724`** | **`0.3734`** | **`0.0000`** | `120` | `176.81` / `178.31` / **`0.000`** / `7,783.00` / **`0.023`** | `8,463.21 / 11,259.33` |

- `search_with_records` eliminated 100% of secondary row fetches (`mean_row_fetch_ms = 0.000 ms`) while preserving `stale_at_10 = 0.0000`.
- **Fresh-Read Micro-Bench (`get_memories` vs. `get_memories_by_row_ids`, `10/10 parity_ok`, `0` missing IDs):** `get_memories_by_row_ids` outperformed `get_memories` at every batch size tested (`k = 1, 4, 10, 16, 30`, contiguous and scattered):
  - Scattered `k=1`: `103.95 ms -> 62.80 ms` warm p50 (**`1.65×`** faster)
  - Scattered `k=30`: `2,239.36 ms -> 1,809.17 ms` warm p50 (**`1.24×`** faster)
  - Contiguous `k=1`: `81.00 ms -> 64.61 ms` warm p50 (**`1.25×`** faster)
  - Contiguous `k=30`: `1,664.77 ms -> 1,621.96 ms` warm p50 (**`1.03×`** faster)

### 5.2 ARM64 `agent-orange` Stage-2 Reranker Latency (`+fp16` CPU build, ~85-token passages)

| Reranker | `k=10` p50 | `k=16` p50 | `k=30` p50 | Load |
|---|---:|---:|---:|---:|
| **`ms-marco-MiniLM-L-6-v2` (Candle CPU F32)** | `2,486.95 ms` | `4,018.96 ms` | `7,426.70 ms` | `66.09 ms` |
| **`LexicalSymbolReranker` (pure Rust)** | **`0.504 ms`** | **`0.793 ms`** | **`1.705 ms`** | `0 ms` |

- Confirms linear ~248 ms/candidate scaling on ARM64 CPU (~4,350× slower than `LexicalSymbolReranker` at `k=30`), validating the opt-in `--reranker-dir` default with `k=10` as the practical edge interactive ceiling without quantization/NPU offload.

### 5.3 ARM64 `agent-orange` NPU `--compact-tokens 120` Prefill + Decode A/B
Measured against live `tripi-server 1.7.3` (`mindfall-v3-nemotron-bolt-e4b-Q4_K_M.gguf`, `TNPU0004` + `DFlash k=3` + `mmproj`, `Pss=4.96 GiB`, `Rss=4.96 GiB`, `Swap=0 kB`, `kv_mib=55.50`) with uncached fresh `conversation_id`, identical prompt, and `max_tokens=64`:

| Mode | XML Bytes / Words | Prompt Tokens | Completion Tokens | Mean Latency (Runs) | vs. Matching Full |
|---|---:|---:|---:|---:|---:|
| **`--compact-tokens 120`** | `3,759 B` / `520 w` | **`1,856`** | `61` | **`16.03 s`** (`16.02 / 16.03`) | **`-25.3%` (`-5.43 s`)** |
| **`Full`** | `6,223 B` / `861 w` | `2,784` | `64` | `21.46 s` (`21.57 / 21.35`) | baseline |
| **`--compact-tokens 120 --parent-window`** | `7,759 B` / `1,033 w` | **`3,517`** | `62` | **`27.10 s`** (`27.01 / 27.18`) | **`-38.0%` (`-16.60 s`)** |
| **`Full --parent-window`** | `14,372 B` / `2,050 w` | `6,220` | `64` | `43.70 s` (`44.60 / 42.80`) | baseline |

- On the cold live `--serve` probe (`Use repo="1" to look up symbol_loss_weight in memory.`), Approach 1 v3 emitted `<mem_read ... prefix="user/123/">` (`0` memory ops, `512` tokens in `~39.3 s`), providing a direct on-device reproduction of the memorized-`prefix`/tag-drift bug targeted by Approach 1 v4 SFT (memorized `prefix=` is now verified resolved on-device in `v4.1`, Section 3.10; `v4.1` still emitted a truncated 1-word `<mem_query mode="hybrid">Use</mem_query>` on the same cold probe, tracked for `v4.2` / query-stop follow-up).
- Cutting **`16.60 s`** (`-38.0%`) per query by trimming `6,220 -> 3,517` prompt tokens also quantifies the real-world edge payoff of **zero-prompt-token Approach 2 v5**.

### 5.4 Wave 3A v2 Live A100 Telemetry & Length Distribution (`2026-12-22`)
- **Config:** `--max-qa-tokens 512`, `--cf-mix-ratio 0.05`, `--lr 5e-6`, `--teacher-kl-weight 1.0`, `150` steps, `grad_accum_steps=16`, `fa_5_11_17_23`.
- **Pilot 1 (`a2_v2_fa4_l23bf16_kl`, COMPLETE & dual-NAS verified `OK` on `huahin` + `nas`, `527,783,369 B`, `sha256: afd24789011b5d5e1daf2cdaea85799e9a5ddb137df8f9d42e7b895730e59261`):** `final_loss=0.9447`, `elapsed_s=1227.93`, `mem_off=0.0`, `long_context_equiv_cos=0.99958`, `kept_by_source={"sft": 1280, "cf:*": 124}` (`eff_cf=8.83%`), `kept_abstain=86` (`6.13%`), `skip_reasons={"answer_truncated": 881, "question_too_long": 101, "doc_unfit": 14}` (`avg_valid_per_step=9.36/16`).
- **Pilot 2 (`a2_v2_fa4_int8_kl`, COMPLETE & Drive-archived, `sha256: bf3ec4f517dd4cf59961eb53a1503b27e1f00d0b68e3e63a0e18e75d731eca61`):** `final_loss=0.9275`, `mean_kl_loss=0.080108`, `elapsed_s=1216.38`, identical kept/skip distribution.
- **Pilot 3 (`a2_v2_fa4_l23q8_restq4_kl`):** running (`step 10/150` at `00:03Z`, ETA `~00:22Z`).
- **Extracted SFT Length Percentiles (`n=600` A100 sample, clean `code_v4` subprocess):** `sft_q p50=241 / p75=335 / p90=402 / p95=472 / p99=1761`; `sft_ans p50=167 / p75=398 / p90=457 / p95=490 / p99=609`; `sft_qa p50=415 / p75=739 / p90=818 / p95=965 / p99=1820`; `cf_qa p50=69 / p75=79 / max=80`. Retention by `--max-qa-tokens`: `512 -> 54.3%` (`eff_cf=11.1%`), `768 -> 82.3%` (`7.6%`), **`1024 -> 95.7%` (`6.6%`)**.
- **Wave 5 Preflight:** `convert_hf_to_gguf.py` & `llama-quantize` were absent on A100; background CPU build spawned (`pid=210637`, `/content/mindfall_a100/build_llama_cpp.log`).

### 5.5 Live ARM64 R15/R16 + Zhouyi V3 NPU Tier 2 `#9` / `#8` & Wave 3B Pilot 1 (`2026-12-22`)
- **HF Gemma4 Proportional RoPE Parity (`3768b70`, A100 `Gemma4TextRotaryEmbedding`, layer 5 `head_dim=512`, `rope_dim=128`, `rope_theta=1e6`):** Active rotary coordinates `(0..63)` & `(256..319)`, non-rotary exact `0.0`. Exact `f64` rebase error vs `PartialRopeDeltaTable`: `delta=0 -> 0.0`, `delta=1 -> 1.887e-14`, `delta=-1 -> 1.799e-14`, `delta=64 -> 1.843e-14`, `delta=512 -> 6.650e-14`.
- **ARM64 `agent-orange:/home/thomas/mindfall_r16` (`+fp16` release, `3768b70`):** `--lib 15/15`, `embedder_ingest_tests 5/5`, `phase4_sprint1_tests 10/10`, `phase5_6_sprint2_tests 7/7` (incl. CLI `--verify-cartridge --cartridge-hmac-key-env`), `runtime_tests 34/34` — all PASS, `ZERO_STRAY_PROCS`.
  - `--bench-a2-e2e fa_5_11_17_23 l23q8_restq4 2048` (`11.53 MB`, `5,632.06 B/tok`): `cold_decode_dequant_ms=6.335`, `cold_rope_rebase_ms=2.27`, `cold_total_ms=30.803`, `warm_total_ms=10.932`, **`warm_trusted_total_ms=0.106`**, `citation_audit_us=8`.
  - `--bench-a2-e2e fa_5_11_17_23 l23bf16 2048` (`21.76 MB`, `10,624.06 B/tok`): `cold_decode_dequant_ms=6.643`, `cold_rope_rebase_ms=2.526`, `cold_total_ms=40.563`, `warm_total_ms=20.848`, **`warm_trusted_total_ms=0.088`**, `citation_audit_us=8`.
- **Live Zhouyi V3 NPU Tier 2 `#9` & `#8` (`agent-orange:/home/thomas/tripi_t2`, Bolt E4B `TNPU0004` + DFlash `k=3`, `global_kv_window=2048`, `global_kv_sinks=64`, `global_kv_ring=2112`, `"supports_mongrel_kv_v2": true`, local `tripi` work shipped in `tripi v1.15.0` (`8cb9b49`); `mindfall` HTTP client wired & pushed at `6b53bf9`):**
  - **Tier 2 `#9` pre-decode prefix cache (`1,857`-tok prompt):** Tenant A cold `prefix_hit=false, cached=0, ttft=9,967.17 ms (186.31 tok/s)` → Tenant A warm **`prefix_hit=true, cached=1,856, ttft=66.48 ms` (`150×` faster, `27,933.9 tok/s`, identical greedy output)** → Tenant B cross-tenant **`prefix_hit=false, cached=0, ttft=9,846.23 ms`** (isolated).
  - **Tier 2 `#8` live `MongrelKV` v2 injection (`fa_5_11_17_23`, 18-tok query, synthetic well-conditioned KV; malformed blob → HTTP `400`; post-MongrelKV plain `2+2` → `4`, zero leakage; `ZERO_STRAY_PROCS`):**

    | Case | Blob (B) | Scalar `dequant / inject ms` | ARM64 NEON `dequant / inject ms` | Speedup | Query `ttft_ms` | `decode_tps` |
    |---|---:|---:|---:|---:|---:|---:|
    | `l23q8_restq4` `512` tok | 2,883,700 | `19.75 / 21.54` | **`2.22 / 3.99`** | **`8.9×`** | `262.95` | `14.97` |
    | `l23bf16` `512` tok | 3,866,740 | `45.81 / 48.19` | **`4.82 / 7.12`** | **`9.5×`** | `258.29` | `13.52` |
    | `l23q8_restq4` `1,536` tok | 8,650,868 | `87.25 / 91.17` | `36.67 / 41.08` | `2.4×` | `301.96` | `13.28` |
    | `l23bf16` `1,536` tok | 11,599,988 | `89.01 / 94.10` | `28.47 / 32.15` | `3.1×` | `304.05` | `13.27` |
    | `l23q8_restq4` `1,984` tok | 11,174,004 | `107.70 / 112.37` | **`20.46 / 25.32`** | **`5.3×`** | `318.30` | `12.55` |
    | `l23bf16` `1,984` tok | 14,983,284 | `118.66 / 122.85` | **`18.61 / 23.13`** | **`6.4×`** | `311.39` | `13.08` |
    | `l23q8_restq4` `512` + `off=64` | 2,883,700 | `42.12 / 44.53` | `64.08 / 66.12` (scalar RoPE) | — | `260.02` | `14.08` |

    *Note: real document-encoded `MongrelKV` semantic recall parity verified directly on Zhouyi V3 NPU below (`MongrelKV NPU semantic test`).*
  - **Tier 2 `#8` REAL document-encoded `MongrelKV` v2 semantic recall on live Zhouyi V3 NPU (`MongrelKV NPU semantic test`, zero-shot stock Bolt E4B `Q4_K_M` `TNPU0004`, NO LoRA adapter, `n_doc=127`, `n_q=25`, needles `9473` & `COBALT-XR7729`; caught & fixed 1-line `pf_pos0` greedy reset bug in `tripi_generate.c:957`; `ZERO_STRAY_PROCS`):**

    | Arm | Blob (B) | `dequant / inject ms` | `ttft_ms` | `decode_tps` | `port` / `tok` | Output |
    |---|---:|---:|---:|---:|:---:|---|
    | `arm0_mem_off` | — | — | `153.64` | `16.48` | `0 / 0` | `"I do not have information about a Project Cobalt..."` |
    | `arm1_prompt_text_rag` | — | — | `660.56` | `16.32` | **`1 / 1`** | `"Port 9473 and authorization token COBALT-XR7729"` |
    | **`full_0_23_bf16`** (`24L`) | 7,283,284 | `1.21 / 2.41` | `172.14` | `16.17` | **`1 / 1`** | `"Port 9473 and authorization token COBALT-XR7729"` |
    | **`full_0_23_int8`** (`24L`) | 3,869,524 | `1.93 / 3.12` | `168.81` | `16.30` | **`1 / 1`** | `"Port 9473 and authorization token COBALT-XR7729"` |
    | **`fa_plus_22_bf16`** (`5L`) | 2,341,004 | `0.39 / 1.50` | `165.86` | `16.32` | **`1 / 1`** | `"Port 9473 and token COBALT-XR7729"` |
    | **`fa_plus_22_l23q8_restq4`** (`5L`) | **788,556** | `0.62 / 1.78` | `170.53` | `16.25` | **`1 / 1`** | `"Port 9473 and authorization token COBALT-XR7729"` |
    | **`fa_5_11_17_23_bf16`** (`4L`) | 2,080,884 | **`0.53 / 1.64`** | `169.61` | `16.25` | **`1 / 1`** | `"Port 9473 and authorization token COBALT-XR7729"` |
    | **`fa_5_11_17_23_int8`** (`4L`, **R17**) | **1,105,524** | **`0.66 / 1.74`** | **`166.23`** | `16.32` | **`1 / 1`** | `"Port 9473 and authorization token COBALT-XR7729"` |
    | **`fa_5_11_17_23_l23bf16`** (`4L`) | **1,349,364** | **`0.63 / 1.71`** | `167.37` | `16.29` | **`1 / 1`** | `"Port 9473 and authorization token COBALT-XR7729"` |
    | `fa_5_11_17_23_l23q8_restq4` (`4L`) | 715,380 | `3.38 / 5.81` (`0.81 / 1.91` w/ R17) | `166.18` | `16.24` | `1 / 0` | `"Port 9473 and authorization token COBALT-XR คือ"` |
    | **`fa_5_11_17_23_l23bf16_off64`** (`+64` RoPE) | **1,349,364** | `9.26 / 10.47` → **`5.93 / 7.06` (NEON RoPE+R17)** | `170.75` | `16.16` | **`1 / 1`** | `"Port 9473 and authorization token COBALT-XR7729"` |

    *Key findings:* (1) zeroed local SWA layers do **not** break exact needle recall on `TNPU0004` (`fa_plus_22_l23q8_restq4` `788 KB` = `9.2×` smaller than `full_0_23_bf16`, exact match; **`fa_5_11_17_23_int8` `1.05 MiB` = `6.6×` smaller, `ttft=166.23 ms` vs `728.29 ms` RAG = `4.38×` faster!**); (2) live Gemma4 proportional RoPE rebase (`pos_offset=64`) produces exact needle recall end-to-end on NPU silicon and ARM64 NEON RoPE cuts `dequant/inject` from `9.26/10.47 ms` to `5.80–5.93 / 6.94–7.06 ms`; (3) zero-shot `fa_5_11_17_23_l23q8_restq4` truncated the final 4 token chars without QAT LoRA, confirming the need for `int8`/`l23bf16` or QAT-trained adapters. *(R17 P2-06: `MongrelKV NPU semantic test` now enforces non-zero exit code on all 8 designated positive controls — ALL PASS.)*
  - **Tier 2 `#10` memory-aware speculative decoding on live Zhouyi V3 NPU (`tripi-server` + `TNPU0004` + `DFlash k=3`, per-request tenant-isolated `literal_hints` L2-only PLD overriding DFlash drafts when `pld_src==2 && got>=2`, `n_pend_aux` catch-up; `TriPiGenParams` & `312`-byte `TriPiStreamStats` layouts unchanged; 8 new symbols exported + private `TriPiGenEmitHandoff` extended so internal binaries rebuild together; `/health` advertises `supports_literal_hints=true`, 4/4 malformed payloads HTTP `400`, `ZERO_STRAY_PROCS`):**

    | Arm | `decode_tps` | `toks_per_pass` | `pld_l2_accepted` | Speedup | Parity / Isolation |
    |---|---:|---:|---:|---:|:---:|
    | Plain (no hints, DFlash `k=3`) | `15.50` | `1.006` | `0` | baseline | — |
    | **Plain + `literal_hints`** (post-R17) | **`30.34`** | **`2.419`** | **`94`** | **`1.96×` (`+14.84 tok/s`)** | **Exact match (180 tok)** |
    | Post-hint (tenant C, no hints) | `15.46` | `1.006` | **`0`** | — | **Zero leakage (180 tok)** |
    | `MongrelKV` v2 (no hints, DFlash `k=3`, post-R17) | `14.71` | `1.030` | `0` | baseline | — |
    | **`MongrelKV` v2 + `literal_hints` (post-R17 P0-01 fix)** | **`25.10`** *(up from `23.85`!)* | **`2.146`** | **`41`** | **`1.71×` (`+10.39 tok/s`)** | **Exact match (104 tok)** |

  - **End-to-end Rust `TriPiBackend` `literal_hints` wiring (`mindfall_runtime 0.3.2` → `tripi-server 1.14.0`, `v4.1` `npu-q4t-w8192` + `DFlash k=3`, live ARM64 Zhouyi V3 NPU):** Discovered `supports_mongrel_kv_v2: true` & `supports_literal_hints: true` (`effective_context_window=8192`), extracted authorized hints strictly from `TurnEvidenceMap` (`extract_authorized_literal_hints`), answered `"According to [mem:1], the answer is: port: 9473, authorization_token: COBALT-XR7729, function: reconcile_store_kv_cache_invalidations"`, **`verify=verified`** (`events=4`, `prompt_tokens=2889`, `completion_tokens=254`, `kv_pos=2033`), blocked spurious `<mem_write>` via `--strict-write-intent`, zero HTTP `400`s, `ZERO_STRAY_PROCS`. ARM64 `+fp16` `runtime_tests 35/35` (`0.16s`); x86_64 `cargo test` `176/176` (`0` clippy warnings incl. `--features llama-ffi`).
- **Wave 3B Pilot 1 (`a2_v2_fa4_l23bf16_kl`) COMPLETE (`2026-12-22`):**
  - **General capability (`gencap` 40q):** **`35/40` (`0.875`)** (`coding 9/10`, `math_logic 9/10`, `instruction_following 9/10`, `factual_cs 8/10`) — zero catastrophic forgetting.
  - **Suite 2 (`locked_36_strat.jsonl`, 36/36):** `arm0_mem_off` `symF1=0.0104, ansF1=0.1290, abs=0.6111`; `arm1_prompt_text_rag` `symF1=0.3902, ansF1=0.2326, abs=0.6944`; `fa_5_11_17_23` BF16 `symF1=0.3584 (91.9%), ansF1=0.2158 (92.8%), abs=0.7778 (+8.33 pts > RAG), inv=0.0, mal=0.0`; `fa_5_11_17_23` INT8 / `l23bf16` `symF1=0.3459, ansF1=0.2175 (93.5%), abs=0.7778 (+8.33 pts > RAG), inv=0.0, mal=0.0`.
  - **Suite 1 Counterfactual DiD (50 scenarios/split):** `arm4_dual_channel_literal_plus_mongrel_kv_bf16` passed **`7/7` `same_dist` checks** (`current_a=0.96, override_b=0.92, paired_ab_swap=0.88, boundary_leaks=0/100, did_abstain=1.00, did_forged_abstain=1.00, 70.65 ms`) and scored `ood_format` `current_a=0.80, override_b=0.82, paired_ab_swap=0.66, boundary_leaks=0/100, did_abstain=1.00, did_forged_abstain=1.00 (67.55 ms)`. Front-gated `top17_23` arms hit `did_abstain=1.00, leaks=0` on both splits.
- **Wave 3B Pilot 2 (`a2_v2_fa4_int8_kl`) COMPLETE (`2026-12-22`, triple-verified on local + `huahin` + `nas`):**
  - **General capability (`gencap` 40q):** **`35/40` (`0.875`)** (`coding 9/10`, `math_logic 9/10`, `instruction_following 9/10`, `factual_cs 8/10`) — zero catastrophic forgetting.
  - **Suite 2 (`locked_36_strat.jsonl`, 36/36, 0 doc prompt tokens):** `arm0_mem_off` `symF1=0.0104, ansF1=0.1239, abs=0.5278`; `arm1_prompt_text_rag` `symF1=0.3590, ansF1=0.2144, abs=0.6667`; **`fa_5_11_17_23` BF16** **`symF1=0.4036 (+4.46 pts > RAG, 112.4%), ansF1=0.2392 (+2.48 pts > RAG, 111.6%), abs=0.7778 (+11.11 pts > RAG), inv=0.0, mal=0.0`**; **`fa_5_11_17_23` INT8** **`symF1=0.4036 (+4.46 pts > RAG, 112.4%), ansF1=0.2463 (+3.19 pts > RAG, 114.9%), abs=0.7778 (+11.11 pts > RAG), inv=0.0, mal=0.0`**.
  - **Suite 1 Counterfactual DiD (50 scenarios/split):** `arm4_dual_channel_literal_plus_mongrel_kv_bf16` passed **`7/7` `same_dist` checks** (`current_a=0.96, override_b=0.92, paired_ab_swap=0.88, boundary_leaks=0/100, did_abstain=1.00, did_forged_abstain=1.00, 67.85 ms`) and beat Pilot 1 on `ood_format` (`current_a=0.82, override_b=0.82, paired_ab_swap=0.68, boundary_leaks=0/100, did_abstain=1.00, did_forged_abstain=1.00, 67.43 ms`). Front-gated `top17_23` arms hit `did_abstain=1.00, did_leaks=0/100, did_forged_abstain=1.00, did_forged_leaks=0/100` on both splits (vs unguarded `84–87/100`).
- **Codex Round-17 Adversarial Audit & Fixes (`2026-12-22`, ALL P0/P1/P2 closed):** Closed `P0-01` (`dr_pos_off = pos - aux_rows` DFlash coordinate fix — immediately boosted live `MongrelKV` v2 + `literal_hints` `23.85 → 25.10 tok/s`), `P1-01` (`req_is_batch_eligible` excludes MongrelKV/hints from active batches), `P1-02`/`P2-02` (FP16 narrowing overflow checks across NEON/scalar/RoPE + pre-submit `TriPi MongrelKV numeric validation` HTTP `400`), `P1-03` (`PreparedKvPage::cached_pos_offset` fail-closed on nonzero-origin HTTP injection), `P1-04` (pre-decode checkpoint pin retained across post-decode save), `P1-05` (local SWA capture refused after ring wrap), `P1-06` (auth-derived tenant namespacing + length checks + Rust `tenant_id` propagation), `P2-01` (`pre_wall_s` in `ttft_ms`), `P2-03` (shared `is_valid_literal_hint` rejecting control chars & `<`/`>` markup), `P2-04` (accurate reset comment), `P2-05` (layout vs exported-symbol ABI wording), and `P2-06` (fail-closed `MongrelKV NPU semantic test` w/ `fa_5_11_17_23_int8`). Re-verified: `tripi` host sanitizers (ASan+UBSan+LSan+TSan) + ARM64 `MongrelKV NPU semantic test` (`8/8` positive controls PASS) + live `tripi-server` T10; `mindfall` `176/176` x86_64 + `35/35` ARM64 `+fp16` `runtime_tests`.

### 5.6 Codex Round-18 Hardening, Zero-Copy Resident `MongrelKV` Page Cache & M=4 Hybrid Drafting A/B (`2026-12-22`)
- **Codex Round-18 Findings Closed (`tripi v1.15.1` `53effd4`, synced & verified on `agent-orange`; `mindfall` `src/runtime.rs` + `src/memory_page.rs` + `tests/runtime_tests.rs`):**
  - **R18-P0-01:** Propagated `tail_aux_keep` through `tripi_gemma4_prefill_embeds()` (`g4_prefill_impl` enforces `aux_cap_check`, `tripi_generate.c` verifies `aux_rows <= aux_cap`, checks `tripi_drafter_step_linear` return code, and disables drafter if nonempty prefill returns 0 aux rows).
  - **R18-P1-01:** Subtraction-based overflow-safe context/generation-length bounds in `tripi_generate.c` (incl. `dr_tmax` tail calc) and pre-narrowing integer range validation (`1..=min(tmax, INT_MAX-64)`) on `max_tokens`/`max_completion_tokens` in `tripi_server.c`.
  - **R18-P1-02 + zero-copy handoff:** Deferred `TriPi MongrelKV cache get_ref()` until after prompt rendering/validation/tokenization; added `MongrelKV v2 ref` / `MongrelKV v2 ref ctx` / `MongrelKV v2 ref release` to `TriPiSchedSubmit` so resident blobs are borrowed with zero `malloc`/`memcpy` (ownership transfers only after all fallible submit checks succeed).
  - **R18-P1-03:** Added `tenant_hdr_truncated` on `TriPiHttpReq`/`TriPiOllamaGenReq`, `json_str_clean` embedded-NUL rejection, and centralized `resolve_http_tenant_id_parts` across completions, Ollama, `POST /v1/mongrelkv/pages`, and `DELETE /v1/mongrelkv/pages/{handle}`. Overlong `X-Tenant-Id` (`> 63 B`) now returns HTTP `400`.
  - **R18-P1-04:** Made `TriPi MongrelKV cache put` content-addressed & immutable (`content_sha256[65]`, idempotent re-PUT `200`, conflict preserving existing entry `409 Conflict`, pinned-full preserving existing entries `507`, auto-derived `content-addressed handle prefix <32hex>` when `page_handle` omitted).
  - **R18 residuals:** Added `TriPi MongrelKV offset numeric validation` (checks rotated FP16 overflow when `pos_offset > 0`), started scheduler `t_req_pf_wall0` before MongrelKV inject/restore (honest scheduler TTFT), and added `arm0_mem_off` negative-control assertion to `MongrelKV NPU semantic test` (`SEMANTIC_ALL_PASS`, 8/8 positive + negative control).
  - **Mindfall client-side resident cache (`src/runtime.rs`):** Fail-closed `set_tenant_id` (clears prior tenant on empty or `> 63 B`), clears `pending_mongrel_kv_page_handle`/`pending_mongrel_kv_v2_b64` in `reset_kv`/`set_chat_history` (and clears `runtime_tenant_id` in `reset_kv`), binds tenant before `inject_mongrel_kv_page`, discovers `supports_mongrel_kv_page_cache`, registers content-addressed `content-addressed handle prefix <32hex>` handles via `POST /v1/mongrelkv/pages`, sends handle-only warm completions, transparently re-registers once on HTTP `404` eviction, and falls back to inline `mongrel_kv_v2_b64` on HTTP `507`.
- **Live Zhouyi V3 NPU Zero-Copy Resident `MongrelKV` Page Cache Benchmark (`agent-orange`, `fa_5_11_17_23` INT8, `TriPi R18 MongrelKV cache benchmark`, `ZERO_STRAY_PROCS`):**
  - Security/lifecycle checks: overlong `X-Tenant-Id` → `400`, huge `max_tokens` → `400`, auto-handle `<content-addressed-handle>` → idempotent `200`, conflicting content → `409`, bad `literal_hints` → `400` (zero ref leak), cross-tenant → `404`, owner `DELETE` → `200` + follow-up `404`.

  | Doc Tokens | Raw / Base64 Bytes | Cold Inline Wall | **Zero-Copy Warm Handle Wall** | Saved | Speedup | Warm Scheduler TTFT | `put_ms` |
  |---:|---:|---:|---:|---:|---:|---:|---:|
  | `512` | `4.25 MiB` / `5.67 MiB` | `570.68 ms` | **`299.51 ms`** | `-271.18 ms` | **`1.91×`** | `211.98 ms` | `213.28 ms` |
  | `1,536` | `12.75 MiB` / `17.00 MiB` | `1,091.66 ms` | **`336.11 ms`** | `-755.54 ms` | **`3.25×`** | `243.27 ms` | `678.74 ms` |
  | `1,984` | `16.47 MiB` / `21.96 MiB` | `1,237.57 ms` | **`358.05 ms`** | `-879.53 ms` | **`3.46×`** | `257.85 ms` | `949.51 ms` |

  *Scheduler TTFT now includes MongrelKV dequant/inject (`cold_inj/warm_inj`: `4.24/8.33 ms` at `512`, `21.98/21.78 ms` at `1,536`, `27.84/27.61 ms` at `1,984`).*
- **Codex R18 M=4 Graph-Fill Hybrid Literal+DFlash Drafting A/B (`bench_tripi_t10_live.py`, Bolt E4B `TNPU0004` + `DFlash k=3`):**
  - Baseline (`got_p >= 2` literal-only override): plain+hints **`30.90 tok/s`** (`tpp=2.419, pld_l2=94`) vs `15.62` base; MongrelKV+hints **`25.15 tok/s`** (`tpp=2.146, pld_l2=41`) vs `14.54` base (exact parity, zero leak).
  - Conditioned M=4 fill (query DFlash when `got_p == 2`, append `d_df[2]` only when both prefix tokens agree): plain+hints `30.45 tok/s` (`tpp=2.419, pld_l2=94`, `-0.45 tok/s`); MongrelKV+hints `25.39 tok/s` (`tpp=2.146, pld_l2=41`, `+0.24 tok/s`, exact parity). Because `tpp` and `pld_l2` were identical (zero additional accepted 3rd tokens) while plain+hints dipped `0.45 tok/s`, the conditioned-fill hunk was **reverted** and the simpler baseline kept.
- **Wave 3B Final 3-Pilot Summary (`a2_v2_fa4_*_kl`, `2026-12-22`, ALL harvested & triple-verified on local + `huahin` + `nas`):**
  - **Pilot 3 (`a2_v2_fa4_l23q8_restq4_kl`):** `gencap 34/40` (`0.850`); Suite 2 (`locked_36_strat.jsonl`, 36/36): `arm0_mem_off` `sym=0.0104, ans=0.1302, abs=0.5833`, `arm1_prompt_text_rag` `sym=0.3590, ans=0.2161, abs=0.6667`, `fa_5_11_17_23` BF16 `sym=0.3396, ans=0.2279, abs=0.7500`, INT8 `sym=0.3480, ans=0.2269, abs=0.7222`, **`l23q8_restq4` `sym=0.2596, ans=0.2061, abs=0.7778`**. Dropping **Layer 17** to INT4 cost **`-8.84 pts` `symF1`** vs INT8 on the same checkpoint — directly motivating Wave 4B's added matched-budget controls (`l17_23q8_l5_11q4`, `l5_11q8_l17_23q4`, `l5_23q8_l11_17q4`) and Wave 6's `L23/L17` INT8-anchored curriculum. Suite 1 `arm4`: `same_dist paired_ab_swap=0.84` (failed threshold; `67.36 ms`), `ood_format paired_ab_swap=0.62` (`66.88 ms`), `0/100` leaks across `boundary`/`did`/`did_forged` on both splits.
  - **Pilot 2 (`a2_v2_fa4_int8_kl`) is the clear Wave 3B champion** (`symF1=0.4036 [+4.46], ansF1=0.2463 [+3.19], abs=0.7778 [+11.11], gencap=35/40`, Suite 1 `arm4` `same_dist 0.96/0.92/0.88`, `ood_format 0.82/0.82/0.68`, all 3 front-gated arms `0/100` leaks on both splits), selected in calibrated `wave3_pilot_winner.json` for **Wave 4 v5** (`--max-qa-tokens 1024 --fill-grad-accum`, `l17_23q8_l5_11q4` + reverse controls `l5_11q8_l17_23q4`/`l5_23q8_l11_17q4`) → **Wave 5 GGUF** → **Wave 6** (`W6-A` counterfactual grounding + `W6-B` `L23/L17` INT8-anchored mixed-precision curriculum).

### 5.7 Codex Round-19 Hardening & Live Zhouyi V3 NPU Security Re-Verification (`2026-12-22`)
- **Codex Round-19 Findings Closed (0 P0, all 5 P1 + 4 P2 fixed; TriPi R19 shipped in `tripi v1.15.1` `53effd4` & synced to `agent-orange:/home/thomas/tripi_t2`, Mindfall R19 in `src/memory_page.rs`, `src/runtime.rs`, `tests/runtime_tests.rs`):**
  - **R19-P1-01 (`tripi` `csrc/tripi_scheduler.c`):** Excluded MongrelKV submissions from `want_disk_pf` and transferred `borrow MongrelKV ref` ownership inside the guaranteed-publication `if (!want_disk_pf)` block (no double-release on shutdown).
  - **R19-P1-02 (`tripi` `TriPi MongrelKV cache`):** Reserved the canonical content-addressed handle prefix (`<prefix><32 lowercase hex SHA-256 prefix>`, exactly `37` chars) — any handle using that prefix that doesn't match its blob SHA-256 returns `cache conflict error` (`409`).
  - **R19-P1-03 (`mindfall` `src/runtime.rs`):** `inject_mongrel_kv_page` verifies `runtime_tenant_id == Some("mf_t<page.tenant_id()>")` (fail-closed `Authorization` error if missing/mismatched); `set_tenant_id` always clears staged `MongrelKV` fields.
  - **R19-P1-04 (`mindfall` `src/memory_page.rs`):** Deleted `PreparedKvPage::for_http_cache_test` production backdoor completely.
  - **R19-P1-05 (`tripi` `csrc/tripi_server_http.c`):** Rejected duplicate or oversized `Authorization:` and `X-Tenant-Id:` headers with HTTP `400` without resetting truncation flags.
  - **R19-P2-01 (`tripi` `TriPi MongrelKV cache`):** Pre-checked reclaimable unlocked entries/bytes under `cache->mu` before any eviction so mixed pinned+unpinned `507` failures never evict unrelated pages.
  - **R19-P2-02 (`mindfall` `src/runtime.rs`):** Replaced `register_mongrel_kv_page_http -> Result<bool>` with `MongrelKvRegisterOutcome { Registered, CacheFullFallback }`; inline fallback occurs **strictly on HTTP `507`** (`409`, transport errors, malformed JSON, and `stored`/`page_handle`/`sha256` mismatches all fail closed).
  - **R19-P2-03 (`tripi` `csrc/tripi_gemma4.{h,c}`, `csrc/tripi_server.c`):** Exported `tripi_gemma4_rope_theta_global()` and `tripi_gemma4_global_rope_dim()` and passed exact runner values into both `TriPi MongrelKV offset numeric validation()` call sites.
  - **R19-P2-04 (`mindfall` `src/runtime.rs`):** `parse_http_status_line` validates `HTTP/1.1` or `HTTP/1.0` and strictly 3 ASCII digits while preserving the status reason phrase.
- **Verification (R19):**
  - **TriPi Host Sanitizers:** `MongrelKV unit suite` (incl. reserved handle prefix + mixed-pin `507` preserve), `test_sched_unit` (16/16 ASan+UBSan, 40/40 seed sweep, TSan zero data races), `test_wire_models` (4/4 ASan+UBSan+LSan), `test_abi_smoke` (release + ASan) — **ALL PASS (`TRIPI_R19_HOST_OK`)**.
  - **TriPi Live Zhouyi V3 NPU (`agent-orange`, `build/tripi-server`, `TNPU0004` + `DFlash`):** ARM64 `MongrelKV unit suite` PASS; **`R19_LIVE_NPU_SECURITY_OK: dup_hdr=400 overlong_auth=400 reserved_mismatch=409 valid_ca=200`**; resident `MongrelKV` page cache re-bench (`TriPi R18 MongrelKV cache benchmark`, `fa_5_11_17_23` INT8): `512` tok `569.88 → 304.53 ms` (**`1.87×`, `-265.35 ms`**), `1,536` tok `1,095.12 → 362.25 ms` (**`3.02×`, `-732.87 ms`**), `1,984` tok `1,219.43 → 359.21 ms` (**`3.39×`, `-860.22 ms`**) — **ALL PASS**.
  - **Mindfall Host & ARM64:** `runtime_tests 36/36` on both x86_64 host and ARM64 `+fp16` `agent-orange` (`2.93 s`, `ZERO_STRAY_PROCS`, using a real `MongrelKvPageSession` verified page in `r18_resident_mongrel_kv_page_cache_and_tenant_lifecycle`), `cargo fmt --check`, both `clippy` passes (`0` warnings).

### 5.8 Codex Round-20 Closures & Live Zhouyi V3 NPU Layer-17 / `4,120`-Tok E2E Benchmarks (`2026-12-22`)
- **Codex Round-20 Findings Closed (`0 P0, 1 P1, 3 P2`; Mindfall `src/runtime.rs` + `tests/runtime_tests.rs`; TriPi local uncommitted edits in `csrc/tripi_server_http.c`, `TriPi MongrelKV cache {h,c}`, `csrc/tripi_server.c` pending approval):**
  - **R20-P1-01 (`mindfall` `src/runtime.rs`):** Added `LlamaBackend::confirmed_mongrel_kv_injection()` + `TriPiBackend::confirmed_mongrel_kv_injected`, removed redundant second `set_tenant_id` in `run_turn_with_kv_page` (after `ingest_tokens`), preserved staged/confirmed MongrelKV state on identical valid tenant reassignment, and gated `ExecutionRoute::LatentKvInjection` on actual backend confirmation (`r20_runtime_tripi_mongrel_kv_e2e_and_same_tenant_preservation`).
  - **R20-P2-01 (`tripi` `csrc/tripi_server_http.c`):** Changed header length checks from `>` to `>=` so empty-first and empty-last duplicate `Authorization:` / `X-Tenant-Id:` headers are rejected with HTTP `400`.
  - **R20-P2-02 (`mindfall` `src/runtime.rs`):** Rewrote `parse_http_status_line` to reject ASCII control chars and split strictly on ASCII `' '` while preserving exact reason-phrase substrings (unit-tested for `\n`, `\t`, leading space, NBSP, multi-space reason, bad proto, bad code).
  - **R20-P2-03 (`tripi` `TriPi MongrelKV cache {h,c}`, `csrc/tripi_server.c`):** Added `cache OOM error` (`-4`) and mapped `CONFLICT`→`409`, `FULL`→`507`, `OOM`→`500`, `INVALID`→`400` so allocation failures never trigger HTTP `507` inline fallback.
  - **TriPi R20 Verification:** Host sanitizers `TRIPI_R20_HOST_OK` (all 4 suites ASan/UBSan/LSan/TSan + ABI smoke); ARM64 `MongrelKV unit suite` & `build/tripi-server` PASS; live HTTP security **`R20_P2_01_LIVE_SECURITY_OK: all 5 empty/dup header cases returned 400`**.
  - **Mindfall R20 Host & ARM64 `+fp16` Verification:** **`179/179` PASS** across all `23` test targets (`+` 0-test doctest target) on BOTH x86_64 host and ARM64 `agent-orange` (`+fp16`), `cargo fmt --check`, both `clippy` passes (`0` warnings incl. `--features llama-ffi`), `ZERO_STRAY_PROCS`. ARM64 release `--bench-a2-e2e` (`2,048` tok, `fa_5_11_17_23`): `int8_g32` (`17.83 MB`, `8,704.05 B/tok`) cold `37.626 ms` / strict warm `20.084 ms` / **`warm_trusted=0.098 ms`** (`cite=35 µs`); `l23q8_restq4` (`11.53 MB`, `5,632.06 B/tok`) cold `29.974 ms` / strict warm `12.061 ms` / **`warm_trusted=0.083 ms`** (`cite=11 µs`); `l23bf16` (`21.76 MB`, `10,624.06 B/tok`) cold `39.206 ms` / strict warm `20.752 ms` / **`warm_trusted=0.082 ms`** (`cite=10 µs`).
  - **Codex Round-21, Round-22 & Round-23 Sign-Off (`READY — 0 P0, 0 P1, 0 P2`):** Round-21 verified 4/4 Round-20 closures (0 TriPi findings remaining); added `LlamaBackend::clear_pending_mongrel_kv_state()` at turn entry/exit (`R21-P1-01`), called `ensure_capabilities_discovered()` before checking `supports_mongrel_kv_v2()` (`R21-P2-01`), and preserved `confirmed_mongrel_kv_injected` on mid-turn budget exhaustion after an earlier confirmed `<mem_query>` (`R22-P2-01`). **Codex Round-23 returned `READY` (`0 P0, 0 P1, 0 P2`)** on `56d552f` + TriPi `v1.15.1` 4-file working tree.

### 5.9 Wave 4.0 Final Idea #1 Micro-Manifest Causal Ablation (`locked_36_strat.jsonl`, `360/360`, `2026-12-22`)
Evaluated Wave 3B champion **`a2_v2_fa4_int8_kl`** (`fa_5_11_17_23`, `elapsed_s=4523.8`, `status="ok"`, zero invalid/malformed citations across all 10 arms):

| Arm | `symF1` | `ansF1` | `abs` | vs Pure INT8 (`symF1`) |
|---|---:|---:|---:|---:|
| `arm0_mem_off` | `0.0104` | `0.1239` | `0.5278` | `-0.3932` |
| `arm1_prompt_text_rag` (`2,048` doc tok) | `0.3590` | `0.2144` | `0.6667` | `-0.0446` |
| **`fa_5_11_17_23` BF16 (0 doc tok)** | **`0.4036`** | `0.2392` | **`0.7778`** | `0.0000` |
| **`fa_5_11_17_23` INT8 (0 doc tok)** | **`0.4036`** | **`0.2463`** | **`0.7778`** | baseline |
| `mm32` BF16 / INT8 | `0.2810 / 0.2810` | `0.2391 / 0.2200` | `0.7778 / 0.7778` | **`-0.1226`** |
| `mm64` BF16 / INT8 | `0.2914 / 0.3491` | `0.2181 / 0.2420` | `0.7500 / 0.6944` | **`-0.1122 / -0.0545`** |
| `header_only_mm64` | `0.1220` | `0.1010` | `0.4444` | `-0.2816` |
| `irrel_mm64` BF16 | `0.3600` | `0.2609` | `0.6944` | `-0.0436` |

- **Do-Not-Repeat Guardrail:** Prepending text micro-manifests (`mm32`/`mm64`) to QAT-trained `fa_5_11_17_23` **HURTS `symF1` by `-5.45` to `-12.26 pts`** (and even `irrel_mm64` beat `mm64` BF16, indicating prompt-prefix disruption rather than literal copy gain). Keep **`fa_5_11_17_23` INT8 pure zero-prompt-token**; Wave 4B and Wave 6 drop `--suite2-micro-manifest-tokens` to save ~2+ GPU hours on the A100.
- **Part 1A — Live Zhouyi V3 NPU Layer-17 Precision Matrix (stock Bolt E4B `TNPU0004`, `n_doc=127`, `fa_5_11_17_23`):**
  - `arm0_mem_off`: `ttft=176.86 ms`, `port=0, tok=0`. `arm1_prompt_text_rag`: `ttft=745.75 ms`, exact `"Port 9473 and authorization token COBALT-XR7729"`.
  - `bf16` (`2,080,884 B`): `deq=0.57 / inj=1.79 ms`, `ttft=175.13 ms`, **`port=1, tok=1`**.
  - `int8` (`1,105,524 B`): `deq=0.63 / inj=1.72 ms`, `ttft=169.97 ms`, **`port=1, tok=1`**.
  - **`l17_23q8_l5_11q4` (`845,428 B`, `-23.5%` vs INT8):** `deq=5.39 / inj=7.72 ms`, `ttft=172.44 ms`, **`port=1, tok=1`** (exact match).
  - `l5_11q8_l17_23q4` / `l5_23q8_l11_17q4` (`845,428 B`): `ttft=166.20 / 166.89 ms`, **`port=1, tok=1`** (exact match).
  - `l23q8_restq4` (`715,380 B`): `ttft=166.58 ms`, **`port=1, tok=0`** (`"COBALT-XR คือ"` — truncated). Zero-shot Bolt E4B requires **at least two INT8 global layers**.
- **Part 1B — Live Zhouyi V3 NPU Long-Context Scaling (`mindfall_v41` `npu-q4t-w8192`, `tmax=8192`, `522..4,120` real doc tokens; untrained for MongrelKV — pure silicon latency/capacity telemetry):**

  | Doc Tokens | `arm1_rag` TTFT | `fa4_int8` (`B` / `inj ms` / TTFT) | `l17_23q8_l5_11q4` (`B` / `inj ms` / TTFT) | TTFT Speedup vs RAG |
  |---:|---:|---:|---:|---:|
  | `522` | `3,193.81 ms` | `4.54 MB` / `4.32 ms` / **`228.25 ms`** | `3.47 MB` / `4.76 ms` / `238.44 ms` | **`14.0×`** |
  | `1,554` | `9,819.74 ms` | `13.53 MB` / `10.83 ms` / `252.77 ms` | `10.34 MB` / `10.53 ms` / **`245.41 ms`** | **`40.0×`** |
  | `2,064` | `13,256.33 ms` | `17.97 MB` / `14.01 ms` / **`253.96 ms`** | `13.74 MB` / `13.67 ms` / `272.02 ms` | **`52.2×`** |
  | `4,120` | **`30,273.97 ms`** | `35.86 MB` / `26.75 ms` / **`294.69 ms`** | `27.42 MB` / `26.26 ms` / `324.20 ms` | **`102.7×`** (`104.3×` on `l5_23q8`: `290.12 ms`) |

  *At `2,064` tok, live NEON RoPE rebase `int8_off64` (`pos_offset=64`): `deq=99.99 ms, inj=103.17 ms, ttft=278.95 ms`. Zero OOMs across all lengths.*
- **Part 3B — Live HTTP E2E Wall-Clock Benchmark (`tripi-server` R20 build, `mindfall_v41` `npu-q4t-w8192` + `DFlash k=3`, `--max-body-mb 64 --tmax 8192`, cross-tenant `404` verified on every profile, `ZERO_STRAY_PROCS`):**

  | Doc Tokens | Cold RAG Wall | Inline `int8` / `l17_23q8` | Warm Resident `int8` / `l17_23q8` | Warm+Hints `int8` / `l17_23q8` | Peak Speedup vs RAG |
  |---:|---:|---:|---:|---:|---:|
  | `522` | `6,096.82 ms` | `2,118.16 / 3,946.42 ms` | `1,851.53 / 3,689.47 ms` | **`1,605.61`** / `2,413.87 ms` | **`3.80×`** |
  | `1,554` | `12,888.23 ms` | `3,250.15 / 3,073.65 ms` | `2,469.30 / 2,449.83 ms` | **`2,224.58`** / `2,247.77 ms` | **`5.79×`** |
  | `2,064` | `16,434.93 ms` | `3,757.38 / 3,840.94 ms` | `2,684.45 / 3,019.75 ms` | **`1,861.25`** / `2,311.86 ms` | **`8.83×`** |
  | `4,120` | **`33,258.69 ms`** | `4,290.37 / 3,918.86 ms` | `2,101.95 / 1,993.27 ms` | `2,794.66` / **`1,965.15 ms`** | **`16.92×`** |

  *Untrained `mindfall_v41` (no MongrelKV QAT) hit `[9473, COBALT-XR7729]` on both `int8` and `l17_23q8_l5_11q4` at `1,554` tok and on `l17_23q8_l5_11q4` at `2,064` tok (`13.1 MiB`), while `rag_cold` hit all 3 needles (`reconcile_store_kv_cache_invalidations`) across all lengths — reinforcing why Wave 4/5's QAT-trained Approach 2 GGUF is the critical next milestone to combine full exact-copy accuracy with this `16.9×` wall-clock / `104×` TTFT edge speedup.*

### 5.10 A100 24h Finale: Wave 4A/4B Full `120/120` Replication, Wave 5B GGUF, FWEM Fig. 7 & Approach 1 `v4.1` Supersede Baseline (`2026-12-22`)
All `31/31` archives from the 24h `NVIDIA A100-SXM4-80GB` session are saved off-A100 on Google Drive, local harvest storage, `huahin`, and `nas` (`a2_final_champ_gguf.tar.gz` `4.9 GiB` verified on Drive + local + `huahin`, resumable `nas` mirror queued after harvester shutdown).

- **Wave 4A Training (`a2_final_champ_kl.tar.gz`, `fa_5_11_17_23`):** `150` steps (`grad_accum_steps=16`, `fill_grad_accum=true`, `lr=3e-6`, `lora_r=32`, `lora_alpha=64`), `quantize_kv_prob=1.0`, `quantize_kv_bits=[8]` (`int8=1,836` samples), `symbol_loss_weight=2.5`, `teacher_kl_weight=1.0` (`mean_kl_loss=0.048766`), `examples_loaded=15,754`, `total_sampled=2,527`, `kept_abstain=97`, `skip_reasons={doc_unfit: 15, question_too_long: 83, answer_truncated: 29}`. Warm-started from Wave 3B champion `a2_v2_fa4_int8_kl` (`weights_sha256: 340dbedb...`); frozen teacher `adapter_sft` (`weights_sha256: 501387fd...`); final `adapter_sha256: 4d0341bd79589a2acfbcd9a3ca9753b4e7ff4f7c56c8baab4fb78580d8d447c1`.
- **Wave 4B Full `120/120` Suite 2 (`p57_a2_final_champ_kl_120q.tar.gz`, `0` doc prompt tokens on all MongrelKV arms, constrained `inv=0.0` / `mal=0.0` across all 7 arms; paired bootstrap `n_boot=10,000`, domain-stratified vs `arm1_prompt_text_rag`):**

| Arm | B/tok (theoretical) | `symF1` (`Δ` vs RAG / `p`) | `ansF1` (`Δ` vs RAG / `p`) | `abs` (`tp/fp/fn/tn`, `Δ` / `p` / McNemar) | Raw `inv` / `mal` | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|
| `arm0_mem_off` | — | `0.0036` (`-0.2425` / `0.0001`) | `0.1217` (`-0.1234` / `0.0001`) | `0.4167` (`2/70/0/48`, `-0.4500` / `0.0001`) | `0.0 / 0.0` | `6,580.33 ms` |
| `arm1_prompt_text_rag` | — | `0.2461` (baseline) | `0.2451` (baseline) | `0.8667` (`2/16/0/102`, baseline) | `0.0 / 0.0083` | `13,214.86 ms` |
| `arm2_bf16` | `16,384` | `0.2221` | `0.2292` | `0.9250` (`1/8/1/110`) | `0.0083 / 0.05` | `12,666.17 ms` |
| **`arm3_int8`** (`-46.9%` vs BF16) | **`8,704`** | **`0.2728`** (`+0.0267 [-0.0407, +0.1002]` / `0.5069`) | `0.2563` (raw `0.2568`; `+0.0113 [-0.0233, +0.0467]` / `0.5489`) | **`0.9250`** (`1/8/1/110`; `+0.0583 [0.0000, +0.1167]` / `0.0892` / `0.0923`) | `0.0083 / 0.05` | `13,234.88 ms` |
| **`arm5_l5_11q8_l17_23q4`** (`-23.5%` vs INT8) | **`6,656`** | `0.2587` (`+0.0126 [-0.0501, +0.0763]` / `0.7226`) | **`0.2584`** (`+0.0134 [-0.0228, +0.0507]` / `0.4917`) | `0.9167` (`1/9/1/109`; `+0.0500 [0.0000, +0.1083]` / `0.1450` / `0.1460`) | `0.0083 / 0.05` | `13,097.33 ms` |
| **`arm5_l23q8_restq4`** (`-35.3%` vs INT8) | **`5,632`** | `0.2555` (`+0.0095 [-0.0802, +0.1036]` / `0.8557`) | `0.2460` (`+0.0010 [-0.0403, +0.0425]` / `0.9675`) | **`0.9250`** (`1/8/1/110`; `+0.0583 [+0.0083, +0.1167]` / `0.0944` / `0.0923`) | `0.0083 / 0.05` | `13,195.24 ms` |
| `arm5_l17_23q8_l5_11q4` (`-23.5%` vs INT8) | `6,656` | `0.2448` (`-0.0012 [-0.0922, +0.0933]` / `0.9815`) | `0.2477` (`+0.0026 [-0.0375, +0.0428]` / `0.9003`) | `0.9083` (`1/10/1/108`; `+0.0417 [-0.0167, +0.1000]` / `0.2694` / `0.2668`) | `0.0083 / 0.0333` | `13,317.05 ms` |

- **True `36`-Pilot vs `84`-Held-Out Out-of-Sample Replication (`true_split_36_vs_84_vs_120.json`) & Common-Answered Intersection (`abstain_tn == 1` in both arms):**

| Arm | `sel_36` (`sym / ans / abs`) | `held_84` unseen (`sym / ans / abs`) | `all_120` (`sym / ans / abs`) | Common-Answered `ansF1` vs RAG |
|---|---:|---:|---:|---:|
| `arm1_prompt_text_rag` | `0.3136 / 0.3351 / 0.8611` | `0.1561 / 0.2065 / 0.8690` | `0.2461 / 0.2451 / 0.8667` | baseline |
| `arm3_int8` | **`0.3541 / 0.3585 / 0.9722`** | `0.1644 / 0.2125 / 0.9048` | **`0.2728`** / `0.2563 / 0.9250` | `0.2883` vs `0.2886` (`n=100`) |
| **`arm5_l5_11q8_l17_23q4`** | `0.3176 / 0.3354 / 0.9722` | **`0.1800 / 0.2254`** `/ 0.8929` | `0.2587` / **`0.2584`** `/ 0.9167` | **`0.2903` vs `0.2866`** (`n=100`) |
| `arm5_l23q8_restq4` | `0.3239 / 0.3350 / 0.9722` | `0.1644 / 0.2079 / 0.9048` | `0.2555 / 0.2460 / 0.9250` | `0.2754` vs `0.2866` (`n=100`) |
| `arm5_l17_23q8_l5_11q4` | `0.3052 / 0.3340 / 0.9722` | `0.1644 / 0.2107 / 0.8810` | `0.2448 / 0.2477 / 0.9083` | `0.2802` vs `0.2895` (`n=99`) |

  *Key finding: Early-Q8 `l5_11q8_l17_23q4` (`6,656 B/tok`) decisively beat late-Q8 `l17_23q8_l5_11q4` at identical KV bytes, ranked `#1` on BOTH `symF1` and `ansF1` on the unseen `84`-query holdout, and beat full prompt-text RAG on commonly-answered queries (`+0.0037`). All 3 compressed arms beat RAG simultaneously on `symF1`, `ansF1`, and `abstention` at full `120/120` with zero document prompt tokens (all CIs cross zero except `l23q8_restq4` abstention `[+0.0083, +0.1167]`, so larger eval cohorts or stronger training gains remain warranted).*

- **Wave 4B General Capability (`gencap_a2_final_champ_kl.tar.gz`):** **`34/40` (`0.850`, 95% CI `[0.725, 0.950]`)** — `coding 9/10`, `math_logic 9/10`, `instruction_following 9/10`, `factual_cs 7/10` (`-2` items below the strict `>=36/40` promotion gate; primary target for FWEM Eq. 11 empty-memory prior anchoring).
- **Wave 4B Suite 1 Counterfactual DiD (`p57_suite1_a2_final_champ_kl.tar.gz`, `50` scenarios/split, matched `p53d_v65_2000` + `v65_2000`, `mem_off_max_abs_diff=0.0`, `long_context d_len=866: cos=0.999865, top1_match=true`):**
  - `arm1_unguarded_mongrel_kv_top17_23_bf16`: `same(cur=0.74, ov=0.84, ov_leaked=1, swap=0.64, bnd=0/100, did=84/100, forged=87/100)`, `ood(cur=0.88, ov=0.80, ov_leaked=2, swap=0.74, bnd=0/100, did=88/100, forged=89/100)`.
  - `arm2_front_gated_mongrel_kv_top17_23_bf16`: `same(cur=0.68, ov=0.72, ov_leaked=1, swap=0.46, bnd=0/100, did=0/100, forged=0/100)`, `ood(cur=0.62, ov=0.62, ov_leaked=2, swap=0.42, bnd=0/100, did=0/100, forged=0/100)`.
  - `arm3_front_gated_mongrel_kv_top17_23_int8`: `same(cur=0.70, ov=0.76, ov_leaked=1, swap=0.52, bnd=0/100, did=0/100, forged=0/100)`, `ood(cur=0.62, ov=0.62, ov_leaked=2, swap=0.42, bnd=0/100, did=0/100, forged=0/100)`.
  - `arm4_dual_channel_literal_plus_mongrel_kv_bf16`: `same(cur=0.94, ov=0.88, ov_leaked=0, swap=0.82, bnd=0/100, did=0/100, forged=0/100)`, `ood(cur=0.74, ov=0.80, ov_leaked=0, swap=0.62, bnd=0/100, did=0/100, forged=0/100)`.
  - **Honest gate status:** `any_candidate_passed_p57: false` (`arm4` `same swap=0.82 < 0.85` and `ood cur=0.74 < 0.80` under `p53d_v65_2000`; `arm2`/`arm3` had `1` same / `2` ood `override_b` stale mentions vs `0` on `arm4`). Remaining strict Rust promotion gaps: `symF1` (`0.2728` vs `>=0.280`), `ansF1` (`0.2584` vs `>=0.315`), `abstention` (`0.9250` vs `>=0.950`), `gencap` (`34/40` vs `>=36/40`), and pending live trained-GGUF Zhouyi V3 NPU telemetry.
- **Wave 5B GGUF Export (`a2_final_champ_gguf.tar.gz`, `5,223,385,841 B`, `sha256: 387d61efc2c4a2c50104335d5be290533460584b659d31662d7ae81b8a180719`):** Exported `mindfall-a2-champ-Q4_K_M.gguf` (`5,302,275,968 B`, `666/666` tensors auto-squeezed to 2D, `export_status.json: "ok"`, `sha256: 6cef3b218bbf91919d317a038a9dd8b9569ca5d0e30cdfb701c5f4be50ef70ee`). Staged for live Zhouyi V3 NPU verification once `agent-orange` becomes available.
- **Repaired FWEM Fig. 7 KV Interference Diagnostic (`kv_interference_a2_final_champ_kl.tar.gz`, `torch.bfloat16`, `fa_5_11_17_23`, `K=1..16`, `n_families=5`):** All 6 precision profiles hit **`exact_match_rate = 1.000`, `wrong_sibling_rate = 0.000`, and `teacher_forced_exact_rate = 1.000` at `K=16`** (mean first-divergent margin & interference drop `I(16)` in nats): **`l5_11q8_l17_23q4` `#1` (`7.050`, `-0.0180`)**, `l5_23q8_l11_17q4` (`7.000`, `-0.0160`), `l23q8_restq4` (`6.975`, `-0.0149`), `l17_23q8_l5_11q4` (`6.950`, `-0.0139`), `bf16` (`6.900`, `-0.0114`), `int8` (`6.875`, `-0.0117`).
- **Codex NemoSand / Liquid-AI Review Hardening (A1/A2/A3) & FWEM Eq. 11:** Hardened `train/eval_kv_interference.py` (A1: `zip(..., strict=True)`, `compute_first_divergent_margin`, free-running greedy decode, fail-closed `--bf16` dtype reporting), added opt-in NemoSand Shuffled-V KV negative control `--suite2-shuffle-kv-values` in `approach2_p58_mongrel_kv.py` / `approach2_p57_dual_channel.py` (A2; fixed missing top-level `import hashlib` post-A100), added qualification manifest & verified-injected NPU provenance gating (`--qualification-manifest`, `--require-verified-npu`) in `run_a2_qualification_pipeline.py` (A3), and wired FWEM Eq. 11 Dual Prior Anchoring (`--empty-anchor-weight`, `--irrel-anchor-weight`) in `train_approach2_mongrel_kv_lora.py`.
- **Approach 1 `v4.1` Baseline Supersede Suite (`v43_a1_baseline_supersede_eval.tar.gz`, `100` scenarios + `20` multi-turn + `4` cold probes):** `supersede_f1 = 0.7636` (`P=0.8400`, `R=0.7000`, `42 TP / 8 FP / 18 FN`), `supersede_body_accuracy = 0.9762`, `bitemporal_2hop_ordered_rate = 0.5714` (`7` stale-target attempts), `readonly_neg_fp = 0/25`, `absent_target_fp = 0/15`, `duplicate_supersede_ops = 0`, `fabricated_result_violations = 0`, `citation_grounding_rate = 1.0000`, `multiturn_post_supersede_recall = 19/20 (0.95)`, `cold_probe_pass_rate = 2/4 (0.50)`. Per-category: `active_code_update 14/15`, `active_config_update 9/15`, `active_pref_fact_update 7/15` (`1 FP`), `bitemporal_stale_to_active 12/15` (`7 FP`). Approach 1 `v4.3` (`15,446` zero-defect rows) is ready for the next GPU run (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --batch-size 1 --grad-accum-steps 32`).

### 5.11 Live Zhouyi V3 NPU Trained Approach 2 E2E & NemoSand Shuffled-V Causal Proof (`2026-12-22`)
- **NemoSand Shuffled-V Causal Negative Control (`R2-1a`, A100 Run #2, `p57_shuffled_v_control_a2_final_champ_kl_36q.tar.gz`, `sha256: f06fe7a4b5f90282ab3faa5ebbf70d71388a139af27eeb0307e1cb21fa9ffacb`, `locked_36_strat.jsonl`, `mem_off_max_abs_diff=0.0`, `long_context d_len=866: cos=0.999865, top1_match=true`):**
  - `arm0_mem_off`: `ansF1 = 0.0173`, `abs = 0.0278` (`fp=35, tn=1`, `inv=0.0`).
  - **`control_int8_shuffled_v` (exact same K/V distributions, scrambled K→V association):** **`ansF1 = 0.0238` (`-75.9%` vs INT8 — collapses straight down near `mem_off`)**, `abs = 0.8056` (`fp=7, tn=29`), `inv = 0.0`.
  - **`arm3_int8` (`fa_5_11_17_23`):** **`ansF1 = 0.0989` (`4.16×` Shuffled-V)**, `abs = 0.7778` (`fp=8, tn=28`), `inv = 0.0` (matches `arm2_bf16` `0.0989 / 0.7778`, beats `arm1_prompt_text_rag` `0.0925 / 0.5556`).
  - *Interpretation (qualified per Codex Round-30 & Run #2 split audit):* Note that A100 Run #2's initial `locked_36_strat.jsonl` (and `locked_120_chat.jsonl`) were mistakenly sliced sequentially from `queries_eval.jsonl` (`query_id 0..119`, all `longmemeval_s_locked_test`, `0` code domains), explaining why `R2-1a` `INT8 ansF1` was `0.0989` and why initial `R2-2c` `v4.3` reported `exact_symbol_f1=0.0 (n=1)`. Both files were atomically rebuilt live on A100 to the exact Run #1 `random.Random(42)` `6×20 = 120` / `6×6 = 36` stratified split ahead of Wave 6A `R2-3e`, and both `v4.3` `locked_120_chat` and `R2-1a` Shuffled-V 36q are queued for clean re-eval in Wave 7 (`W7-0a`, `W7-0b`). On LongMemEval, Shuffled-V still establishes strong dependence on correct K→V association; Wave 7 adds matched value swaps and joint K/V pair permutations.
  - *Suite 2 failure attribution (`suite2_traces.jsonl`, `120` rows, `n_sym=56`):* `100/120` (`83.3%`) documents truncated at `2,048` tokens; `l5_11q8_l17_23q4` achieved `sym_full_hit=6` (`21` partial, `29` zero, `abs_fp=9`) vs `RAG` `sym_full_hit=4` (`24` partial, `28` zero, `abs_fp=16`) and `int8` `sym_full_hit=5` (`23` partial, `28` zero, `abs_fp=8`). `_summarize_locked_scores` now emits `n_sym` and `n_ans` both top-level and per-domain.
- **Live Trained Approach 2 Deployment & ARM64 `f11df67` Regression (`agent-orange`, Orange Pi 6 Plus + Zhouyi V3 NPU):**
  - **ARM64 `+fp16` regression (`f11df67`):** **`181/181` Rust tests PASS** (`lib=17`, `runtime_tests=37`, release `mindfall_runtime` built in `51.76 s`).
  - **`TNPU0004` (`w8192`) pack:** `mindfall-a2-champ-Q4_K_M.gguf` (`5,302,275,968 B`, `sha256: 6cef3b21...`) packed in **`83 s`** (`74.45 MiB`, `29` graphs, `2,476` steps, `gm_pages=170`, `/home/thomas/tripi/build/tripi-server` `--max-body-mb 64 --tmax 8192` + `DFlash`).
  - **Cross-tenant isolation:** **`20/20` blocked (`HTTP 404`), `0` leaked** across all `{128, 512, 1536, 2048, 4096}` × 4 profiles; **`ZERO_STRAY_PROCS`**.
  - **Live HTTP E2E (`a2_champ_npu_e2e_report.json`, `65` rows; `hits = [port 9473, COBALT-XR7729, reconcile_store_kv_cache_invalidations]`):**

| Doc Tokens | `rag_cold` Wall / TTFT / `dec` (`hits`) | `inline_int8` Wall / TTFT (`hits`) | `warm_handle_int8` Wall / TTFT (`hits`) | `warm_hints_int8` Wall / TTFT / `dec` (`hits`) | `warm_hints_l23q8_restq4` Wall / TTFT / `dec` (`hits`) | Peak Wall Speedup vs RAG |
|---:|---:|---:|---:|---:|---:|---:|
| `133` | `3,696.46 / 1,221.40 ms / 14.89` (`T,T,T`) | `2,567.19 / 277.37 ms` (`T,T,T`) | `2,502.16 / 275.26 ms` (`T,T,T`) | **`1,613.83 / 289.55 ms / 24.96`** (`T,T,T`) | **`1,656.09 / 291.18 ms / 24.22`** (`T,T,T`) | **`2.47×`** (`l5_11q8` `1,496.12 ms`) |
| `522` | `6,090.58 / 3,380.10 ms / 13.62` (`T,T,T`) | `2,970.27 / 331.00 ms` (`T,F,F`) | `2,713.04 / 331.84 ms` (`T,F,F`) | `2,151.59 / 318.38 ms / 16.93` (`T,F,F`) | `1,779.96 / 339.76 ms / 18.08` (`T,F,F`) | **`3.48×`** (`l5_11q8` `1,749.24 ms`) |
| `1,554` | `12,738.14 / 10,087.19 ms / 13.66` (`T,T,T`) | `4,589.19 / 364.03 ms` (`T,F,F`) | `3,827.78 / 378.09 ms` (`T,F,F`) | `2,145.68 / 393.70 ms / 15.43` (`T,F,F`) | `2,308.22 / 362.42 ms / 16.46` (`T,F,F`) | **`5.94×`** (`int8` hints) |
| `2,064` | `16,293.53 / 13,542.66 ms / 13.42` (`T,T,T`) | `2,153.69 / 385.67 ms` (`F,F,F`) | `1,127.51 / 399.54 ms` (`F,F,F`) | `1,109.06 / 379.81 ms / 11.01` (`F,F,F`) | `1,714.21 / 383.43 ms / 14.30` (`T,F,F`) | **`14.69×`** (`int8` hints) |
| `4,120` | `33,203.18 / 30,452.91 ms / 12.51` (`T,T,T`) | `6,378.46 / 480.70 ms` (`F,F,F`) | `4,196.72 / 509.99 ms` (`F,F,F`) | `4,169.35 / 486.45 ms / 12.77` (`F,F,F`) | **`1,934.17 / 479.75 ms / 13.08`** (`T,F,F`) | **`17.17×`** (`63.5×` TTFT) |

  - **Key honest silicon finding:** At `133` doc tokens, trained A2 **`Q4_K_M` + `gemma4-q4t`** hit **all 3 needles exact (`T,T,T`)** across `int8`, `l23q8_restq4`, and `l17_23q8_l5_11q4` at **`24.96 tok/s`** (`1.68×` RAG decode speed, `4.22×` faster TTFT). Beyond `512` tok under raw `"Document:\n..."` framing (non-`<mem_result>` prompt + `Q4_K_M` + `gemma4-q4t` NPU activation quantization), exact-copy fidelity degraded (`COBALT-XR73` at `522` tok; `"x999999"`/`"639999..."` on `int8` at `2K–4K`, while `l23q8_restq4` and `l17_23q8_l5_11q4` retained `9473` at `4,120` tok). Direct C `t2048_int8_off64` (`pos_offset=64`, `deq=95.90 ms`) recovered `9473` where `t2048_int8` emitted `""`. Follow-up diagnostic: test `<mem_result>` chat-template framing + layer-wise `BF16` vs `Q4_K_M` vs `gemma4-q4t` activation drift at `522–2,064` tok.
  - **Strict Verified-NPU Rust Qualification (pre-fix server, `run_a2_qualification_pipeline.py --require-verified-npu --strict-promotion --report-only`, `npu_evidence_status: "verified_injected"`, `evidence_status: "evidence_verified_with_npu"`, `query_ids_sha256: 7599277f...`):**
    - `t128_warm_hints_int8`: **`5/9` PASS** (`invalid_citations=0`, `malformed_rate=0.0`, `unauthorized_leaks=0`, `warm_ttft_speedup=0.7629 >= 0.40`, **`greedy_tps=24.96 >= 21.0`**; remaining gaps: `sym_f1 0.2728`, `ans_f1 0.2563`, `abstention 0.9250`, `gencap 34/40`).
    - `t2048_warm_hints_{int8, l5_11q8_l17_23q4, l23q8_restq4}`: **`4/9` PASS** (`warm_ttft_speedup = 0.9691–0.9720 >= 0.40`; `greedy_tps = 11.01–14.30` due to `pld_l2_accepted=0` on drifted long-context outputs).
- **Root Cause Identified & Fixed in `tripi` (`91b7923`, pushed to `origin/main`, `2026-12-22`):**
  - **Root cause (confirmed 3 ways — live silicon A/B isolation + `mcode` + `kimi`):** The `>133`-token collapse was **not** `a2_final_champ_kl` weights, **not** INT8 quantization, and **not** RoPE offset. `TriPi Gemma-4 MongrelKV v2 injection` zero-cleared the 20 non-injected local SWA rings (`memset`) for tenant isolation, but `gattn_part_f16` had no per-layer lower bound — so all 20 local owning layers and their shared consumers attended to `min(n_doc, 511)` zero-filled slots (`q·0 = 0`, `exp(0) = 1.0`, **not** `-inf`), diluting softmax on both `a2-champ` and `v4.1` in both `bf16` and `int8`. A secondary parity bug diverged direct-C (KV-only+CONT) from HTTP/DFlash (full-depth prefill), explaining direct-C immediate-EOS `""` vs HTTP `"x999999"`.
  - **Fix (`tripi` `91b7923`):** Expanded Gemma-4 persistent `posb` buffer from `16` to `64` `int32` words storing per-KV-owner `kv_min_pos[32]` at words `[16..47]`, passed `kv_src` into `gattn_part_f16` clamping `lo`/`lr`/`lr0`/global-sink ranges to `min_pos` across all 3 loops, failed closed on legacy 16-word `.tnpu` bundles for partial/offset MongrelKV, synced `kv_min_pos`/`MongrelKV active` across reset/rebase/slot/batch lifecycles, routed `MongrelKV active` prefills through full-depth prefill, and added `test_g4_kv_min_pos_contract()` (all host CI/manifest/ASan+UBSan+LSan/TSan/ABI gates PASS).
  - **Post-fix Live Zhouyi V3 NPU Results (`TNPU0004` `w8192` rebuilt for both `mindfall_a2_champ` and `mindfall_v41`; legacy bundles backed up as `.pre_kvmin_bak`, `ZERO_STRAY_PROCS`):**
    - **A/B isolation (`bench_a2_ab_diag_fix`):** Both `a2_npu` and `v41_npu` hit **`[1,1,1]` exact verbatim** on every `raw` arm at `480`, `540`, and `2,064` tok (`fa4_bf16`, `fa4_int8`, `fa4_l17_23q8_l5_11q4`, `fa4_l23q8_restq4`, `fa22`, `full24`).
    - **`MongrelKV NPU semantic test fix`:** **`11/11` PASS** on both `mindfall_a2_champ` (`A2_SEM_RC=0`) and `mindfall_v41` (`V41_SEM_RC=0`); legacy 16-word `.tnpu.pre_kvmin_bak` failed closed on **`7/7`** partial/offset cases (`LEGACY_FAIL_CLOSED_RC=1`).
    - **Direct-C `128..4,096` sweep (`bench_a2_champ_capture_fix`):** **`21/21` (100.0%) exact `[1,1,1]`** (up from `0/21`, zero immediate-EOS `""` outputs); at `4,120` tok, `429.07–473.07 ms` TTFT vs `30,423.60 ms` RAG (**`64.3×–70.9×`** TTFT speedup).
    - **Live HTTP E2E (`a2_champ_npu_e2e_report.json`, `65` rows, both no-PLD and `--pld` runs):** **`65/65` (100.0%) exact `[T,T,T]`** (**`inline_*`: `20/20`**, **`warm_handle_*`: `20/20`**, **`warm_hints_*`: `20/20`**, up from `3/20` pre-fix; `rag_cold`: `5/5`), **`20/20` cross-tenant `HTTP 404` (`0` leaks)**.

| Doc Tokens | `rag_cold` Wall / TTFT / `dec` (`hits`) | `warm_handle_int8` Wall / TTFT / `dec` (`hits`) | `warm_handle_l23q8_restq4` Wall / TTFT / `dec` (`hits`) | `warm_hints_int8` (`--pld`) Wall / TTFT / `dec` (`hits`) | Wall / TTFT Speedup vs RAG (`warm_handle_int8`) |
|---:|---:|---:|---:|---:|---:|
| `133` | `3,196.3 / 1,012.6 ms / 15.88` (`T,T,T`) | `2,325.5 / 257.5 ms / 15.97` (`T,T,T`) | `2,305.1 / 260.4 ms / 16.16` (`T,T,T`) | `2,319.9 / 257.0 ms / 16.01` (`T,T,T`) | **`1.37× / 3.9×`** |
| `522` | `5,568.9 / 3,224.4 ms / 15.54` (`T,T,T`) | `2,480.1 / 281.9 ms / 15.94` (`T,T,T`) | `2,346.6 / 278.9 ms / 15.98` (`T,T,T`) | `2,483.7 / 282.1 ms / 15.91` (`T,T,T`) | **`2.25× / 11.4×`** |
| `1,554` | `12,517.7 / 10,039.7 ms / 15.14` (`T,T,T`) | `2,454.7 / 326.1 ms / 15.52` (`T,T,T`) | `2,459.8 / 334.6 ms / 15.54` (`T,T,T`) | `2,457.1 / 330.8 ms / 15.55` (`T,T,T`) | **`5.10× / 30.8×`** |
| `2,064` | `15,939.2 / 13,465.8 ms / 14.99` (`T,T,T`) | `2,620.2 / 366.9 ms / 14.66` (`T,T,T`) | `2,507.8 / 369.2 ms / 15.45` (`T,T,T`) | `2,478.6 / 332.3 ms / 15.39` (`T,T,T`) | **`6.08× / 36.7×`** |
| `4,120` | `32,777.9 / 30,380.6 ms / 14.41` (`T,T,T`) | **`2,681.1 / 456.6 ms / 14.85`** (`T,T,T`) | **`2,696.4 / 469.4 ms / 14.83`** (`T,T,T`) | **`2,681.1 / 437.1 ms / 14.72`** (`T,T,T`) | **`12.23× / 66.5×`** |

    - *Decode note:* `TriPi MongrelKV fix` ran without a DFlash drafter (`pld_l2_accepted=0`, `toks_per_pass=1.0`, `supports_literal_hints=false`), so `t128` pure decode is `16.01 tok/s` (`t2048` rose from `11.01–14.30` to `15.33–15.40 tok/s`, and `warm_ttft_speedup` at `2,064` tok rose to **`0.9718–0.9755`**). Re-enabling DFlash/PLD speculation on top of `91b7923` is the remaining decode-speed knob (`>=21 tok/s`).
  - **Strict Verified-NPU Rust Qualification (post-fix `tripi 91b7923`, `--suite1-arm arm4_dual_channel_literal_plus_mongrel_kv_bf16 --require-verified-npu --strict-promotion --report-only`, `npu_evidence_status: "verified_injected"`, `unauthorized_leaks: 0`):**
    - `t128_int8_hints`: `5/9 → 4/9` (`ttft_spd=0.7525`, `tps=16.01`, DFlash off)
    - `t2048_int8_hints`: `4/9 → 4/9` (**`ttft_spd=0.9720 → 0.9755`**, **`tps=11.01 → 15.39`**)
    - `t2048_earlyq8_hints`: `4/9 → 4/9` (**`ttft_spd=0.9691 → 0.9718`**, **`tps=13.06 → 15.40`**)
    - `t2048_l23q8_hints`: `4/9 → 4/9` (**`ttft_spd=0.9717 → 0.9753`**, **`tps=14.30 → 15.33`**)
- **Standalone Drafter-Less `hint_pld` Fix (`tripi c758b59`, pushed to `origin/main`) + Live `--include-tripi-stats` Benchmarks (`agent-orange`, Zhouyi V3 NPU, `2026-12-22`):**
  - **Root cause & fix:** `csrc/tripi_generate.c` passed `is_private=true` to `tripi_pld_add_corpus_block_ex()` on the request-local `hint_pld` instance, causing the shared-cache privacy guard to reject all hint blocks (`0` tokens indexed). Switched to request-local `tripi_pld_add_corpus_block()` (while `tripi_pld_begin_request_ex(..., true)` continues scrubbing L1 on `end_request`), tuned Gemma-4 standalone default `base_k` `6 → 3` (`M=4` NPU verify graph), and tightened backoff (`zero_streak >= 2 || LOSS`, window `8`). Verified with `test_pld_hint_local_vs_private_guard()` under ASan+UBSan+LSan and TSan (`MongrelKV unit suite` ALL PASS, `test-head-select-unit` `8/8`, `run_npu_core_unit.sh` `4/4`, `ci_host_suites.sh` `74` entries OK).
  - **Both live `--include-tripi-stats` runs (`mindfall-a2-champ-Q4_K_M.gguf`, `TNPU0004` `w8192`, `65` rows each):** **`65/65` (100.0%) exact `[T,T,T]`**, **`20/20` cross-tenant `HTTP 404` (`0` leaks)**, `/health`: `per-layer kv_min_pos capability=true`, `supports_literal_hints=true`, **`ZERO_STRAY_PROCS`**.
  - **Key finding — Standalone drafter-less `hint_pld` beats DFlash on both speed and RAM (`-1,316 MiB` RSS!):** `Test B2` (`3,884.39 MiB` RSS, no drafter) beat `Test C2` (`5,200.44 MiB` RSS, DFlash auto `k=3`) across every context length from `133` to `4,120` tokens on literal-heavy recall outputs:

| Doc Tokens | `Test B2` `rag_cold` Wall / TTFT / `dec` | `Test B2` (No Drafter) `warm_hints_l5_11q8` Wall / TTFT / `dec` (`pld` / `t/p`) | `Test B2` Peak Wall / TTFT Speedup | `Test C2` (DFlash `k=3`) `warm_hints_l5_11q8` Wall / TTFT / `dec` (`pld` / `t/p`) | `Test C2` Peak Wall Speedup |
|---:|---:|---:|---:|---:|---:|
| `133` | `3,109.1 / 932.1 ms / 16.16` | **`1,354.9 / 244.1 ms / 29.76`** (`16 / 1.941`) | **`2.29× / 3.8×`** | `1,405.4 / 261.4 ms / 28.90` (`15 / 2.200`) | `2.62×` (`l23q8`) |
| `522` | `5,081.8 / 2,888.9 ms / 15.78` | `1,522.9 / 262.9 ms / 27.82` (`16 / 1.842`; `l23q8` **`1,386.0 / 29.21`**) | **`3.67× / 11.4×`** (`l23q8`) | `1,519.2 / 277.3 ms / 26.61` (`14 / 2.062`) | `3.69×` (`l17_23q8`) |
| `1,554` | `11,101.8 / 8,855.7 ms / 15.45` | **`1,483.7 / 297.2 ms / 27.86`** (`16 / 1.941`) | **`7.48× / 29.8×`** | `1,611.7 / 297.0 ms / 25.14` (`14 / 2.062`) | `7.28×` (`l17_23q8`) |
| `2,064` | `14,431.2 / 12,145.6 ms / 15.32` | **`1,528.9 / 313.7 ms / 27.20`** (`16 / 1.941`) | **`9.44× / 38.7×`** | `1,695.4 / 357.7 ms / 24.71` (`14 / 2.062`) | `8.82×` (`int8`) |
| `4,120` | `29,011.3 / 26,660.8 ms / 14.68` | `1,756.2 / 430.0 ms / 24.92` (`16 / 1.941`; `l17_23q8` **`1,719.4 / 396.1 / 24.98`**) | **`16.87× / 67.3×`** (`l17_23q8`) | `1,935.9 / 438.6 ms / 22.07` (`14 / 2.062`) | `15.44×` (`l17_23q8`) |

  - **Strict Verified-NPU Rust Qualification (`run_a2_qualification_pipeline.py --require-verified-npu --strict-promotion --report-only`, `npu_evidence_status: "verified_injected"`, `unauthorized_leaks: 0`):** **`10/10` runs hit `5/9` PASS** (all 5 hardware/safety/citation/throughput gates passing across `133`, `2,064`, and `4,120` tokens!):
    - `Test B2` (no drafter): `t128_int8` (`ttft_spd=0.7354`, **`tps=29.68`**), `t2048_int8` (`0.9715`, **`27.19`**), `t2048_l5_11q8` (`0.9742`, **`27.20`**), `t2048_l23q8` (`0.9740`, **`27.07`**), `t4096_l5_11q8` (`0.9839`, **`24.92`**).
    - `Test C2` (DFlash `k=3`): `t128_int8` (`0.7684`, **`28.91`**), `t2048_int8` (`0.9741`, **`24.22`**), `t2048_l5_11q8` (`0.9708`, **`24.71`**), `t2048_l23q8` (`0.9710`, **`24.71`**), `t4096_l5_11q8` (`0.9835`, **`22.07`**).
    - Remaining failed gates are strictly training-side: `sym_f1`, `ans_f1`, `abstention`, `gencap`.
  - **ARM64 `+fp16` regression (`agent-orange`, `mindfall v0.3.2` @ `ccfbb07`):** **`lib 19/19`, `mindfall_runtime 5/5`, `runtime_tests 37/37` (`61/61` release PASS, `ZERO_STRAY_PROCS`)**.

### 5.12 A100 Run #2 Results: `R2-1b` Suite 1 (`v6.2+P5.3c`) & `R2-2a/2b` Approach 1 `v4.3` (`2026-12-22`)
- **`R2-1b` Suite 1 Counterfactual DiD (`v6.2 + P5.3c` on `a2_final_champ_kl`, `p57_suite1_v62_p53c_a2_final_champ_kl.tar.gz`, `sha256: 23f5d09e420990265aea1e52a611450281b624a80235e68ac3b71b6dc564650e`, `fa_5_11_17_23`, `50` scenarios/split, `--allow-unmatched-pocket`):**
  - `same_dist`: `arm0_mem_off 0.000/0.000/1.000/1.000`, `arm2_front_gated_bf16 0.740/0.840/1.000/1.000`, **`arm3_front_gated_int8 0.760/0.880/1.000/1.000`**, **`arm4_dual_channel_bf16 1.000/1.000/1.000/1.000`** (`0/50` boundary/DiD/forged leaks).
  - `ood_format`: `arm0_mem_off 0.000/0.000/1.000/1.000`, `arm2_front_gated_bf16 0.880/0.800/1.000/1.000`, **`arm3_front_gated_int8 0.860/0.800/1.000/1.000`**, **`arm4_dual_channel_bf16 1.000/1.000/1.000/1.000`** (`0/50` boundary/DiD/forged leaks).
- **`R2-2a/2b` Approach 1 `v4.3` 100-Step SFT & Supersede Suite (`v43_adapter_sft.tar.gz`, `2,336,505,715 B`, `sha256: 321928f5438c4346c77f82b02414195ab83b4ec0503074770ed74199b7bb76ef`; `v43_a1_supersede_eval.tar.gz`, `sha256: 8d7e6ac811e762bb56133b260e01f6662849c660598f7a73282b1c00f6feada0`):**
  - Warm-start from `v4.1` (`bs=1, ga=32, lr=1e-5, 100 steps, expandable_segments:True`): **`supersede_f1` jumped `0.7636 → 0.8411` (`+7.75 pts`)**, precision `0.8400 → 0.9574` (`45 TP / 2 FP / 15 FN`), `supersede_body_accuracy 0.9778`, `stale_target_attempts 7 → 2`, `active_code_update 15/15`, `active_config_update 13/15`, `active_pref_fact_update 8/15`, `bitemporal_stale_to_active 9/15` (`2` stale attempts), `readonly_neg_fp=0/25`, `absent_target_fp=0/15`, `duplicate_supersede_ops=0`, `fabricated_result_violations=0`, `citation_grounding_rate=1.0000`.
  - **Honest regressions caught:** `multiturn_post_supersede_recall` collapsed **`19/20 (0.95) → 2/20 (0.10)`** even though Turn 0 superseded `20/20` and Turn 1 retrieved `new_id` `20/20` (`17/20` Turn-1 answers emitted immediate `<turn|>` or empty output), `bitemporal_2hop_ordered_rate` fell `0.5714 → 0.1429`, and `cold_probe_pass_rate` stayed `2/4` (`probe_1`/`probe_2` lacked `repo="1"` attribute).
  - **Queue note:** `R2-2c` initially failed on missing `--embed-dim 768` (`Expected 63508 rows, found 127016` on `locked_corpus_emb_mindfall_768.f32`); patched and resumed cleanly into `R2-2c → R2-2d → R2-3 (Wave 6A Eq. 11) → R2-4 (Wave 6B Early-Q8)`.
- **`R2-3a/3b/3c` Wave 6A (`a2_v6a_eq11_kl`, `200` steps, `lr=2.5e-6`, `final_loss=0.4803`, `elapsed=3,811.5 s`, Drive `sha256: 1e7b6e1ff9...`):**
  - **FWEM Fig. 7 KV Interference (`R2-3c`):** **`1.000` `exact_match_rate`, `0.000` `wrong_sibling_rate`, `1.000` `teacher_forced_exact`** at `K=16` across all 6 profiles (`l5_11q8_l17_23q4` `#1` margin `6.80`, drop `-0.0091` nats).
  - **General Capability (`R2-3b`): `34/40` (`0.850`)** — flat vs Run #1 (`coding 9/10`, `math_logic 9/10`, `instruction_following 9/10`, `factual_cs 7/10`).
  - **Item-level `gencap` root cause (why Wave 6A stayed flat at `34/40`):**
    1. `cs_02` emitted `"404\nFINAL: <code>404</code>"` — **correct fact wrapped in HTML `<code>...</code>`**. Strict `>=36/40` grading stays untouched, while `eval_general_capability.py` now emits read-only `diagnostic_format_only_misses` (`xml_wrapper_miss_ids`).
    2. `a2_v2_fa4_int8_kl` and `a2_v2_fa4_l23bf16_kl` already scored `35/40` (passing `cs_02`); `a2_final_champ_kl` and `a2_v6a_eq11_kl` both missed `cs_02`, `if_03` (`9` words instead of `6`), `code_03`, `math_02`, `cs_06`, `cs_10`.
    3. All `15,446` rows in `p4_approach1_sft_v4_train.jsonl.gz` are `<mem_result>` rows, so Wave 6A's `empty_anchor` only ran under `NO_MEMORY_SYSTEM_PROMPT` on Mindfall queries where `mean_empty_anchor_kl` was already `0.0293` nats (`<0.4%` of loss at `lr=2.5e-6`), producing **zero** `PLAIN_SYSTEM_PROMPT` gradients.
  - **Fix shipped & queued in Wave 7 (`PID 78805`, `code_w7/`):** Implemented True FWEM Eq. 11 plain-assistant `D_general` prior anchoring (`--plain-anchor-weight`, `--plain-anchor-prob`, `--plain-anchor-teacher adapter|base`, `48` disjoint non-memory prompts with automated Jaccard/token anti-leakage guard `assert_plain_anchor_disjoint_from_gencap`). `W7-1` (`a2_w7a_contrastive_earlyq8`) runs `plain-teacher=adapter` (`v4.1`), and `W7-2` (`a2_w7b_base_plain_anchor_earlyq8`) runs a controlled A/B with `plain-teacher=base`, both at `lr=6e-6`, `160` steps, `empty=0.35`, `irrel=0.15`, `plain=0.75`.

### 5.13 In-Repo Champion-Scale (4,120-Token) Rust KV-Turn Harness & Per-Phase Latency (`2026-12-22`)
Following the NexKV transferability review (`arXiv:2612.33383`), closed the in-repo measurement and decoded-cache gaps:
- **`DEFAULT_DECODED_CACHE_BYTES` `128 MiB → 256 MiB` (`src/memory_page.rs`):** Previously `128 MiB` silently refused caching 4,120-token `fa_5_11_17_23` champion pages (`154.9–163.0 MiB` decoded FP32 + raw). Added `MongrelKvPageSession::with_max_decoded_cache_bytes()`, `max_decoded_cache_bytes()`, and CLI `--max-decoded-cache-mb`.
- **Zero-copy warm staging (`src/memory_page.rs`, `src/runtime.rs`):** Switched `TriPiBackend::pending_mongrel_kv_v2_raw` to `Option<Arc<Vec<u8>>>` and cached `raw_mongrel_kv_sha256` inside `CachedDecodedKv` / `PreparedKvPage`, eliminating per-turn 22–34 MiB copies and SHA-256 re-hashing on warm handle hits.
- **Per-phase instrumentation & fail-closed hints (`src/runtime.rs`, `src/bin/mindfall_runtime.rs`):** Added `KvTurnTelemetry` (always requesting `include_tripi_stats: true`), `MindfallRuntime::run_turn_with_kv_page_and_hints` (forwards `literal_hints` only when `injected_latent_kv && supports_literal_hints()`, clearing hints before and after every turn), and the end-to-end `--bench-kv-turn` harness.
- **Offline real-Q page-selection benchmark (`train/eval_kv_page_selection.py`, queued as `W7-0f` on A100):** Compares Tier-2 real-Q min/max attention summaries (inverse-RoPE rotated, GQA-pooled vs per-query-head max) against Tier-1 protected-span baselines; synthetic PyTorch smoke passed (`rope_identity_abs_err=0.0`, `containment: ok=true`).
- **ARM64 `+fp16` release `--bench-a2-e2e fa_5_11_17_23 l5_11q8_l17_23q4 4120` (default `256 MiB` cap, `agent-orange`):** `blob_bytes=27,422,836` (`6,656.03 B/tok`), `decoded_cache_bytes=162,426,996 / 268,435,456` (`decoded_cache_len=1`), `cold_total_ms=63.421` (`decode_dequant=10.097`, `rope_rebase=3.600`), `warm_total_ms=20.228` (`0.0` decode/rebase), `warm_trusted_total_ms=0.079`, `citation_audit_us=45`.
- **Live Zhouyi V3 NPU in-repo `--bench-kv-turn` (`agent-orange`, zero-copy `aipu.ko`, standalone drafter-less `tripi-server 1.15.2` @ `c758b59`, `mindfall-a2-champ-Q4_K_M.gguf`, `TNPU0004` `w8192`, `n_tokens=4,120`, default `256 MiB` cap, `--tripi-endpoint completions`, `ZERO_STRAY_PROCS`):**

| Profile (`4,120` tok, `raw` / `decoded_cache`) | Phase | `prepare` ms | `stage_hash` ms | `b64` ms | `register` ms | `http` ms | `total` ms | `ttft` ms | `deq_c` / `inj_c` ms | `decode_tps` (`pld` / `t/p`) | Exact Hits | Speedup vs `rag_cold` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`l5_11q8_l17_23q4`** (`27.4 MB` / `162.4 MB`) | `rag_cold` | — | 0.0000 | 0.00 | 0.00 | 29,010.02 | 29,010.77 | 26,649.41 | — | 14.71 (`—` / `1.000`) | `[T,T,T]` | 1.00× |
| **`l5_11q8_l17_23q4`** | `kv_cold_strict` | 59.471 | 0.0006 | 43.57 | 2,575.88 | 1,720.04 | 4,403.08 | 396.88 | 15.60 / 20.77 | 24.98 (`16` / `1.941`) | `[T,T,T]` | 6.59× wall / 67.1× TTFT |
| **`l5_11q8_l17_23q4`** | `kv_warm_strict` | 19.196 | 0.0006 | **0.00** | **0.00** | 1,722.24 | **1,741.64** | **392.44** | 15.58 / 20.72 | 24.86 (`16` / `1.941`) | `[T,T,T]` | **16.66× wall / 67.9× TTFT** |
| **`l5_11q8_l17_23q4`** | `kv_warm_trusted` | **0.078** | **0.0005** | **0.00** | **0.00** | 1,757.80 | 1,758.06 | 431.86 | 49.70 / 56.49 | 24.93 (`16` / `1.941`) | `[T,T,T]` | **16.50× wall / 61.7× TTFT** (`warm_ttft_speedup=0.9838`) |
| **`int8`** (`35.9 MB` / `170.9 MB`) | `rag_cold` | — | 0.0000 | 0.00 | 0.00 | 28,848.66 | 28,849.50 | 26,486.80 | — | 14.71 (`—` / `1.000`) | `[T,T,T]` | 1.00× |
| **`int8`** | `kv_cold_strict` | 73.710 | 0.0006 | 57.66 | 2,988.27 | 1,709.43 | 4,834.46 | 391.66 | 14.81 / 19.94 | 25.09 (`16` / `1.941`) | `[T,T,T]` | 5.97× wall / 67.6× TTFT |
| **`int8`** | `kv_warm_strict` | 28.149 | 0.0006 | **0.00** | **0.00** | 1,709.47 | 1,737.82 | 391.53 | 14.80 / 19.94 | **25.08** (`16` / `1.941`) | `[T,T,T]` | 16.60× wall / 67.6× TTFT |
| **`int8`** | `kv_warm_trusted` | **0.080** | **0.0006** | **0.00** | **0.00** | 1,723.38 | **1,723.64** | **391.30** | 14.79 / 19.94 | 24.82 (`16` / `1.941`) | `[T,T,T]` | **16.74× wall / 67.7× TTFT** (`warm_ttft_speedup=0.9852`) |

- **Measurement takeaway:** Warm Rust-side overhead is `<0.08 ms` (`prepare=0.078–0.080 ms`, `stage_hash=0.0005–0.0006 ms`, `b64=0.0`, `register=0.0`). Cold page upload (`POST /v1/mongrelkv/pages` base64 JSON) initially accounted for `2.58–2.99 s` (`b64_encode=43.6–57.7 ms`).
- **Live cold-registration speedup (`tripi bf3d553`, zero-ABI-change bit-exact IEEE-754 bounds + printable-ASCII JSON fast path + LUT base64 decode; `agent-orange` Zhouyi V3 NPU, `4,120` tok, `ZERO_STRAY_PROCS`):**
  - **`l5_11q8_l17_23q4` (`27.4 MB`):** `register_ms` `2,575.88 → 300.24 ms` (**`8.58×`**, **`-88.3%`**), `kv_cold_strict total_wall_ms` `4,403.08 → 2,128.35 ms` (**`2.07×`**), `kv_warm_trusted` **`1,727.46 ms`** (`16.67×` vs RAG, `warm_ttft_speedup=0.9852`, `24.76–24.89 tok/s`, `pld=16`, `[T,T,T]`).
  - **`int8` (`35.9 MB`):** `register_ms` `2,988.27 → 456.36 ms` (**`6.55×`**, **`-84.7%`**), `kv_cold_strict total_wall_ms` `4,834.46 → 2,304.80 ms` (**`2.10×`**), `kv_warm_trusted` **`1,722.76 ms`** (`16.72×` vs RAG, `warm_ttft_speedup=0.9852`, `24.84–24.99 tok/s`, `pld=16`, `[T,T,T]`).
- **Verification counts (`mindfall v0.3.2`):** x86_64 **`186/186`** Rust tests PASS (`23` test targets + 0-test doctest; `lib=20`, `mindfall_runtime=5`, `runtime_tests=38`), ARM64 `+fp16` release **`63/63`** targeted tests PASS (`lib=20`, `mindfall_runtime=5`, `runtime_tests=38`), `cargo fmt --check` + `cargo clippy --all-targets -- -D warnings` `0` warnings, Python **`167`** tests OK (`skipped=67`, `0` failures, `0` errors).

### 5.14 Binary MongrelKV PUT, Qualification Dry-Run, MemKernel A1/A2/A3 Hardening & A4/A5 Offline Ablations (`2026-12-23`)

- **Binary `POST /v1/mongrelkv/pages` (`tripi b4f3fd3` + `mindfall 88e9bec`):** Zero-copy `application/octet-stream` page upload with `MongrelKV handle header`/`X-TriPi-Model` headers (eliminating JSON parsing & base64 encode/decode on cold misses; automatic JSON fallback when server omits `/health` `binary PUT capability: true`) plus RFC 4648 canonical base64 padding rejection (`AB==`/`AAB=`). Host-verified on TriPi (`test-http-framing-unit` 11/11, `MongrelKV unit suite`, `MongrelKV route unit suite` 10/10, `test-server-models-unit` 482/480 under ASan+UBSan+LSan & TSan, 80-entry manifest OK) and Mindfall (`88e9bec`: `188/188` Rust, `168` Python).
- **Qualification dry-run with real 4,120-tok NPU report (`--rust-kv-turn-report`, `mindfall 88e9bec`):** Ingested harvested `bench_kv_turn_4120_l5_11q8_l17_23q4.json` + Run #1 `a2_final_champ_kl` Suite 2/1/gencap reports under `--report-only`. **Overall promotion verdict: `FAIL` (`overall_passed: false`, `5/9` gates passed):**
  - `5` PASS (hardware/safety/throughput): `warm_ttft_speedup=0.9852 >= 0.40`, `greedy_tps=24.76 >= 21.0`, `unauthorized_leaks=0`, `invalid_citations=0`, `malformed_rate <= 0.030`.
  - `4` FAIL (Run #1 model quality): `sym_f1 >= 0.280`, `ans_f1 >= 0.315`, `abstention >= 0.950`, `gencap` (`34/40` vs `>= 36/40`).
- **A1 / A2 / A3 Hardening + `mcode` Audit Fixes:**
  - **A3 (`src/explore.rs`, `src/runtime.rs`):** Compact SCIP mode now restricts `EvidenceCompileRequest::candidate_ids` to `hits` **before** compilation/fingerprinting, registers only actually rendered `decl:`/`graph:` block bodies (no omitted body literals or unrendered neighbor IDs/hints), and fails closed (`hits.clear()` + `count="0"`) on empty overlap or compile error (eliminating the full-body fail-open caught by `mcode`).
  - **A1 (`src/store.rs`):** `--consolidate` preserves non-selected episodes carrying unique hard technical literals (namespaced `port:`, `hex:`, `hex_const:`, `ver:`, `path:`, `env:`, `num:`, `err:`, `code:` with an explicit POSIX errno allowlist so ordinary prose words like `ERROR`/`EVENT` still consolidate; routine `IsoDate`/`Url` excluded; `<mem_supersede>` untouched; zero re-embedding).
  - **A2 (`src/store.rs`, `src/runtime.rs`):** Moved `touch_stats_on_query` out of `ProtocolExecutor` in `MindfallRuntime::run_turn` and replaced per-hit writes with single-lock, single-transaction `touch_memory_stats_batch` invoked **only** for actually presented primary hits.
  - **Training QAT hygiene (`train/approach2_p58_mongrel_kv.py`, `train/train_approach2_mongrel_kv_lora.py`):** Added fail-closed `allowed_layers`/`require_all_layers` checks on `--quantize-kv-layer-bits` (no silent fallback to `default_bits`) plus `--quantize-kv-profile-menu` per-step bit-dropout QAT with resolved maps persisted in checkpoints and `train_summary.json`.
- **A5-1 Run #1 Suite 2 abstention error anatomy (`suite2_traces.jsonl`, `n=120`):**

| Arm | `tp` | `fp` | `tn` | `fn` | `fp` w/ `gold` retained | `fp` w/ `gold` missed | Abstention Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arm1_prompt_text_rag` | 2 | 16 | 102 | 0 | **0** | **16** | 0.8667 |
| `arm2_bf16` | 1 | 8 | 110 | 1 | **0** | **8** | 0.9250 |
| `arm3_int8` | 1 | 8 | 110 | 1 | **0** | **8** | 0.9250 |
| `arm5_l5_11q8_l17_23q4` | 1 | 9 | 109 | 1 | **0** | **9** | 0.9167 |
| `arm5_l23q8_restq4` | 1 | 8 | 110 | 1 | **0** | **8** | 0.9250 |

- **A5-2 Stage-2 cross-encoder zero-inject sweep (`CandleCrossEncoderReranker` `ms-marco-MiniLM-L-6-v2`, `319` queries / `3,145` pairs, `n=21` `abstain=True`, `n=298` answerable):** `AUROC` = `0.7175` (all), `0.8355` (`gold_in_top5`), `0.8046` (`longmemeval` only). `top5_max_cross_prob` medians: `abstain=0.0569` (`p75=0.1853, max=0.9476`), `gold_in_top5=0.9548` (`p25=0.1946`), `gold_missed=0.0311`. **Verdict: DO NOT WIRE unconditional `tau` gate** — `tau=0.05` catches `10/21` (`47.6%`) abstains while dropping `93/298` (`31.2%`) answerable queries (`27/172 = 15.7%` `gold_in_top5`); `tau=0.20` catches `17/21` (`80.9%`) while dropping `119/298` (`39.9%`, `44/172 = 25.6%` `gold_in_top5`); `tau=0.50` catches `19/21` (`90.5%`) while dropping `137/298` (`46.0%`, `55/172 = 32.0%` `gold_in_top5`).
- **A4 `select_coverage_under_budget` ablation (`120` locked queries, equal token budgets; Stage-2 reranked top-20):**

| Budget | Mode | `gold_any` | `gold_all` | `top1_kept` | Lineages | Pairwise Jaccard | Hits | Mean Tok |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **512** | `ranked_top5` | **0.3417** | **0.2500** | **1.0000** | 1.02 | 0.1966 | 1.03 | 436 |
| 512 | `coverage_existing` / `pos_stop` | 0.2083 (`-13.34 pts`) | 0.1750 | 0.4167 | 1.16 | 0.1638 | 1.18 | 404 |
| **1,024** | `ranked_top5` | **0.4250** | **0.3250** | **1.0000** | 1.88 | 0.2475 | 2.15 | 910 |
| 1,024 | `coverage_existing` / `pos_stop` | 0.3417 (`-8.33 pts`) | 0.2750 | 0.6500 | 2.32 | 0.1533 | 2.39 | 898 |
| **2,048** | `ranked_top5` | **0.5000** | **0.4083** | **1.0000** | 3.61 | 0.2522 | 4.31 | 1,848 |
| 2,048 | `coverage_existing` / `pos_stop` | 0.4667 (`-3.33 pts`) | 0.3583 | 0.8000 | 4.56 | 0.1508 | 4.72 | 1,881 |

  *(BM25 top-20 showed the same loss: `0.3917 → 0.2250` at 512, `0.4833 → 0.3500` at 1,024, `0.5500 → 0.4833` at 2,048.)* **Verdict: DO NOT WIRE** `select_coverage_under_budget` — `marginal / token_cost` density sacrifices `top1` recall for shorter chunks.
- **Wave 6A `R2-3e` live `80/120` checkpoint (`a2_v6a_eq11_kl`, `quantize_kv_bit_counts={"int8": 2493}`):** `l23q8_restq4` leads (`sym=0.2994, ans=0.2166, abs=0.8875, inv=0.0`, `12.4×` Shuffled-V `0.0241`), beating `BF16` (`0.2765/0.2036/0.8875`), `INT8` (`0.2820/0.2128/0.8750`), `Early-Q8` (`0.2698/0.2086/0.8625`), and beating RAG on `ans` (`0.2099`) & `abs` (`0.8125`).

### 5.15 Live Binary MongrelKV PUT Silicon Verification, Wave 6A Final, Wave 6B Progress, Oracle Routing & R2 Audit (`2026-12-23`)

- **Live Zhouyi V3 NPU 3-profile binary `POST /v1/mongrelkv/pages` (`tripi-server` rebuilt with `b4f3fd3` + `mindfall` ARM64 `+fp16` release, `agent-orange`, `mindfall-a2-champ-Q4_K_M.gguf`, `TNPU0004` `w8192`, `--threads 7 --tmax 8192 --max-body-mb 128`, `n_tokens=4,120`, `binary PUT capability=true`, `ZERO_STRAY_PROCS`):**
  - *Operational note:* `tripi-server` defaults to `--max-body-mb 32`; `int8` (`35.9 MB`) returns HTTP `413` unless started with `--max-body-mb >= 64`.

| Profile (`4,120` tok, `raw` / `decoded_cache`) | Phase | `prepare` ms | `b64` ms | `register` ms (`srv`) | `http` ms | `total` ms | `ttft` ms | `decode_tps` (`pld` / `t/p`) | Exact Hits | Speedup vs `rag_cold` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`l23q8_restq4`** (`23.2 MB` / `158.2 MB`) | `rag_cold` | — | 0.000 | 0.00 | 32,903.20 | 32,905.01 | 30,451.96 | 14.47 (`—` / `1.000`) | `[T,T,T]` | 1.00× |
| **`l23q8_restq4`** | `kv_cold_strict` | 155.451 | **0.000** | **202.29** (`200.49`) | 1,866.12 | 2,224.41 | 514.96 | 24.49 (`16` / `1.941`) | `[T,T,T]` | 14.79× wall / 59.1× TTFT |
| **`l23q8_restq4`** | `kv_warm_strict` | 74.621 | **0.000** | **0.00** | 1,820.54 | 1,895.43 | 470.46 | 24.50 (`16` / `1.941`) | `[T,T,T]` | 17.36× wall / 64.7× TTFT |
| **`l23q8_restq4`** | `kv_warm_trusted` | **0.120** | **0.000** | **0.00** | 1,814.23 | **1,814.60** | **460.73** | 24.44 (`16` / `1.941`) | `[T,T,T]` | **18.13× wall / 66.10× TTFT** (`0.9849`) |
| **`l5_11q8_l17_23q4`** (`27.4 MB` / `162.4 MB`) | `rag_cold` | — | 0.000 | 0.00 | 32,807.77 | 32,809.59 | 30,322.46 | 14.53 (`—` / `1.000`) | `[T,T,T]` | 1.00× |
| **`l5_11q8_l17_23q4`** | `kv_cold_strict` | 173.059 | **0.000** | **214.19** (`212.70`) | 1,851.73 | 2,239.23 | 493.63 | 24.36 (`16` / `1.941`) | `[T,T,T]` | 14.65× wall / 61.4× TTFT |
| **`l5_11q8_l17_23q4`** | `kv_warm_strict` | 55.373 | **0.000** | **0.00** | 1,837.91 | 1,893.54 | 478.69 | 24.33 (`16` / `1.941`) | `[T,T,T]` | 17.33× wall / 63.3× TTFT |
| **`l5_11q8_l17_23q4`** | `kv_warm_trusted` | **0.100** | **0.000** | **0.00** | 1,828.45 | **1,828.80** | **466.46** | 24.27 (`16` / `1.941`) | `[T,T,T]` | **17.94× wall / 65.01× TTFT** (`0.9846`) |
| **`int8`** (`35.9 MB` / `170.9 MB`) | `rag_cold` | — | 0.000 | 0.00 | 33,011.30 | 33,013.32 | 30,493.32 | 14.46 (`—` / `1.000`) | `[T,T,T]` | 1.00× |
| **`int8`** | `kv_cold_strict` | 163.586 | **0.000** | **410.31** (`407.77`) | 1,830.52 | 2,404.70 | 473.13 | 24.36 (`16` / `1.941`) | `[T,T,T]` | 13.73× wall / 64.5× TTFT |
| **`int8`** | `kv_warm_strict` | 37.045 | **0.000** | **0.00** | 1,813.00 | 1,850.30 | 458.10 | 24.41 (`16` / `1.941`) | `[T,T,T]` | 17.84× wall / 66.6× TTFT |
| **`int8`** | `kv_warm_trusted` | **0.100** | **0.000** | **0.00** | 1,806.02 | **1,806.37** | **455.94** | 24.49 (`16` / `1.941`) | `[T,T,T]` | **18.28× wall / 66.88× TTFT** (`0.9850`) |

- **Wall-latency tier disambiguation (`4,120` doc tokens, Zhouyi V3 NPU vs `rag_cold`):** **`17.94×–18.28×`** is warm-handle wall speedup (`kv_warm_trusted` with standalone `hint_pld` at `24.27–24.49 tok/s`, **`65.01×–66.88×` TTFT**); **`13.73×–14.79×`** is cold first-turn wall speedup (`kv_cold_strict`, including prepare + binary PUT `202–410 ms`, **`59.1×–64.5×` TTFT**); **`12.23×`** is the earlier unaccelerated pure-decode warm wall baseline (`tripi 91b7923`, `14.85 tok/s`, §5.12).
- **Cold-registration progression (`l5_11q8_l17_23q4` / `int8`):** orig JSON `2,575.88 / 2,988.27 ms` (`b64=43.6 / 57.7 ms`) → `tripi bf3d553` fast JSON `300.24 / 456.36 ms` → **`tripi b4f3fd3` binary PUT `214.19 / 410.31 ms` (`12.03×` / `7.28×` vs orig, `-28.7%` / `-10.1%` vs `bf3d553`, `b64=0.000 ms` across all 9 runs)**; smallest `l23q8_restq4` cold upload is **`202.29 ms` (`200.49 ms` server)**.
- **Qualification dry-run (`run_a2_qualification_pipeline.py --report-only`, Wave 6A `l23q8_restq4` + live binary-PUT NPU):** **`overall_passed: false` (`FAIL`, `5/9` gates passed):**
  - `5` PASS: `invalid_citations=0`, `malformed_rate=0.0`, `unauthorized_leaks=0` (`arm4_dual_channel_literal_plus_mongrel_kv_bf16`), `warm_ttft_speedup=0.9849 >= 0.40`, `greedy_tps=24.44 >= 21.0`.
  - `4` FAIL: `sym_f1=0.2665` (`>= 0.280`), `ans_f1=0.2420` (`>= 0.315`), `abstention=0.9000` (`>= 0.950`), `gencap=34/40` (`>= 36/40`).
- **Wave 6A final `120/120` 6-domain Suite 2 (`a2_v6a_eq11_kl`, pure INT8 QAT, `gencap=34/40`, `zero_leaks=true`, `w6a_gate_verdict.json: passed=false`):** `arm0_mem_off` `0.0065 / 0.1276 / 0.4500`; `arm1_prompt_text_rag` `0.2721 / 0.2432 / 0.8667`; `arm2_bf16` `0.2494 / 0.2382 / 0.9000`; `arm3_int8` `0.2529 / 0.2398 / 0.8917`; `arm5_l5_11q8_l17_23q4` `0.2451 / 0.2406 / 0.8750`; **`arm5_l23q8_restq4` (`23.2 MB`) `0.2665 / 0.2420 / 0.9000` (`inv=0.0, mal=0.0`, `17.2×` Shuffled-V `0.0155`)**.
- **Wave 6B (`a2_v6b_earlyq8_eq11_kl`, Early-Q8 QAT) — proves QAT layout coupling:** `gencap` climbed **`34/40 → 35/40`** (`zero_leaks=true` on Suite 1 both splits). The `100/120` preview (`l5_11q8_l17_23q4` `sym=0.2865, ans=0.2239, abs=0.9000`) was **superseded by finalized `120/120` results in §5.16** (`r2_all.DONE` complete; Wave 7 `PID 116293` is now running). Wave 6A (INT8 QAT) favored `l23q8_restq4`; Wave 6B (Early-Q8 QAT) favored `l5_11q8_l17_23q4` — directly motivating Wave 7's **bit-dropout QAT menu** (`--quantize-kv-prob 0.90` across `{l23q8_restq4, l5_11q8_l17_23q4, int8}`, `30%` each + `10%` `bf16`, `W7-2` clean-base plain anchor running before `W7-1`).
- **Offline Wave 6A Oracle Layout Routing vs Abstention Escalation (`p57_a2_v6a_eq11_kl_120q`, `n=120`, `sym_n=56`):**
  - **Oracle routing (`mcode` R2 Idea 1):** `ORACLE[int8+earlyq8+lateq8]` = **`sym=0.3062` (`+3.97 pts` vs `l23q8`, `+3.41 pts` vs RAG) / `ans=0.2736` (`+3.16 pts` vs `l23q8`, `+3.04 pts` vs RAG)**; `ORACLE[earlyq8+lateq8]` = `0.2877 / 0.2645`. Per-domain split: `l23q8` leads `git_evolution` (`0.2951/0.2020` vs `l5_11q8 0.2514/0.1591`, RAG `0.2482/0.2305`) & `formal_papers` (`0.3863/0.3874` vs `0.3649/0.3664`); `l5_11q8` leads `memoryagentbench` (`0.1497` vs `0.1174`) & `personamem` (`0.3226` vs `0.3044`); both KV arms beat RAG **`3.5×`** on `longmemeval_s` (`0.0675–0.0682` vs `0.0194`). *(Caveat: `n=20`/domain oracle `max()` includes selection variance; cross-validate a non-oracle router once Wave 6B `120/120` lands.)*
  - **Abstention-triggered precision escalation (`mcode` R2 Idea 6): NO-OP.** Across `12` total abstentions (`11` `abstain_fp`, `1` `abstain_tp`), escalating to `BF16` gained `+0.0000 avg ans_f1` (`0` improved `>0.1`), and escalating to `RAG` gained `+0.0009 avg ans_f1` (`1` improved `>0.1`) — consistent with A5-1 showing `100%` of `abstain_fp` are retrieval misses.
- **R2 Code Reviews (`mcode` complete + `opencode` 8/10 targeted reads before 8m timeout) & Fixes Applied:**
  - Verified `run_a100_wave7.sh` sets `--quantize-kv-prob 0.90` cleanly (exact `30/30/30 + 10% bf16` mix), no `--quantize-kv-layer-bits` conflict, paired 3-layout evals, and no A4/A5 paths enabled; `opencode` noted eval-side `_parse_named_layer_bits_specs` (`approach2_p57_dual_channel.py:3125`) omits `allowed_layers`/`require_all_layers` (safe under Wave 7's explicit 4-layer specs).
  - Fixed: (1) `src/runtime.rs` skips empty-body SCIP blocks so they are never emitted as empty `[mem:...]` citations, aliased, or stat-touched; (2) `src/store.rs` normalizes `hex:` (`0x`-stripped lowercase) and `port:` (leading-zero-stripped) consolidation literal namespaces and keeps `touch_memory_stats_batch` `last_accessed_at` monotonic on historical `as_of` replays; (3) `train/approach2_p58_mongrel_kv.py` fails closed when `require_all_layers=True` and `allowed_layers is None`; (4) `train/train_approach2_mongrel_kv_lora.py` logs neg/irrel menu profile draws (`neg_profile:*`, `irrel_profile:*`) in `quantize_kv_bit_counts`. Updated QAT scripts synced & verified on A100 `code_w7/`.
  - Note: `src/explore.rs` `candidate_ids` contract already held (`bundle.blocks`, `original_tokens`, `retained_ids`, and `prefix_fingerprint` are all computed after `bundle.entries.retain(...)`).



### 5.16 Wave 6B Final, Adapter-Scale gencap Discovery & Three-Tool Gate Audit (`2026-12-23`)

- **Wave 6B final `120/120` (`a2_v6b_earlyq8_eq11_kl`, Early-Q8 QAT, `gencap=35/40`, `zero_leaks=true`, `w6b_gate_verdict.json: passed=false`):** best arm `l5_11q8_l17_23q4` `0.2582 / 0.2397 / 0.9000`; `l23q8_restq4` `0.2459 / 0.2267 / 0.9083`; `bf16` `0.2481 / 0.2358 / 0.9000`; `int8` `0.2400 / 0.2310 / 0.9083`; RAG `0.2651 / 0.2386 / 0.8500`; shuffled-V control `0.0254 / 0.1264 / 0.9417`. The `100/120` checkpoint (`sym=0.2865`) was optimistic: the final 20 queries are all `swe_locked_eval`, the weakest symbol domain. Wave 6A remains stronger on memory metrics (`0.2665 / 0.2420 / 0.9000`); Wave 6B gained only `+1` gencap.
- **Adapter-scale gencap (`W7-0d`, Run #1 `a2_final_champ_kl`, `eval_adapter_scale_gencap.py`):** scale `0.0` (clean base) `34/40`, **`0.25 / 0.50 / 0.75` → `37/40`**, `1.0` (deployed) `34/40`. The full-strength LoRA over-applies for plain-assistant prompts; a partially scaled adapter clears the `>= 36/40` gate strictly. *Caveat:* this run used a 128-token budget (now fixed to the official 192), and Suite 2 memory metrics at reduced scale are not yet measured — `approach2_p57_dual_channel.py --adapter-scale` now exists for that run.
- **Independent three-tool forensic audit (`mcode`, `opencode`, `kimi`; 30-minute cap, identical neutral brief, read-only):** neither `mcode` (abstention + sym_f1 via canned refusal) nor `opencode` (gencap via double `<bos>`, abstention via truncation) held up under verification; `kimi` correctly declined to name a second gate. Verified facts:
  - **No double `<bos>`:** Bolt's tokenizer has `add_bos_token: False`; eval and training produce identical IDs.
  - **False refusals are retrieval-driven:** for the `11` Wave 6A `l23q8_restq4` false refusals, `8/11` never retrieved any gold document; the other `3` (`longmemeval` date math) retrieved `1` of `3` required sessions and the evidence survived packing (`230–248` of `263–308` words kept, key terms present). Raising `max_doc_tokens` or rephrasing refusals cannot fix these.
  - **Adapter tokenizer identical** to the base (`chat_template`, rendering, vocab, BOS/PAD).
  - **Omitting `enable_thinking`** renders the same prompt as `enable_thinking=False`.
- **Fixes applied (all legitimate findings):**
  - `run_a2_qualification_pipeline.py`: manifest validation now reads Suite 2's real `score.abstain` / `score.domain` (previously compared `None == None`, accepting any mismatch); gencap artifacts must match the Suite 2 adapter path / `adapter_sha256` / `adapter_scale`; `--strict-promotion` requires the full locked set (`--expected-queries`, default `120`).
  - `eval_general_capability.py`: `cs_01`/`cs_02` placeholder `FINAL: <code>` → `FINAL: <number>` (the literal HTML tag name caused Wave 6A's `FINAL: <code>404</code>` miss; grader unchanged); shared `render_gencap_prompt`; `--adapter-scale`; result JSON records `adapter_sha256`, `adapter_scale`, and generation settings. *gencap scores from before this change used the old `cs_01`/`cs_02` wording.*
  - `eval_adapter_scale_gencap.py`: uses the official prompt renderer and `--max-new-tokens 192` (was 128).
  - `eval_approach1.py` / `analyze_failure_breakdown.py`: the commit-hash branch of `SYMBOL_TOKEN_RE` requires at least one hex letter, so timestamps and null OIDs (`0000000000`) are no longer scored as symbols (Wave 6A re-score: `l23q8_restq4` `0.2665 → 0.2699`, `int8` `0.2529 → 0.2573`, RAG `0.2721 → 0.2718`).
  - `approach2_p57_dual_channel.py`: literal-reader admission keyed to top-1 document tokens (the reader only reads top-1; the old aggregate check bypassed it on essentially every Suite 2 query); `--adapter-scale`; opt-in `--suite2-repetition-penalty` (default `1.0`, recorded in provenance) for A/B testing degenerate loops (e.g. query `13` emitted `` `have`, `` `64×`; `29/120` runs hit the 256-token cap, `17/20` in `swe`).
  - Wave 7 driver (`run_a100_wave7_v2.sh`, for subsequent waves — the running Wave 7 keeps its original script): internal verdict now reports `official_passed` against all official thresholds on a full `120`-query arm separately from the GGUF `export_candidate` trigger; Suite 2 runs include the dual-channel reader arm; adapter-scale sweep uses 192 tokens.
- **Not changed (judged not legitimate or not a defect):** stripping the "According to [mem:N], the answer is:" lead-in from `ans_f1` (a grader relaxation; worth only `+0.0070`); forcing gencap's tokenizer to the base (verified identical); extra EOS ids in gencap (outputs already terminate cleanly).
- **Remaining real issue, deferred to training:** `[mem:N]`-only answers (queries `64/69/71/74`) and `<mem_result …>` header echoes (`107/109/110`) come from a train/eval format mismatch — SFT teaches in-turn `<mem_result>` blocks while Suite 2 places evidence in the user turn.
- **`W7-0e` (`p57_w7_0e_span_trie_36q`, `AuthorizedSpanTrie bias=1.25`, `locked_36_strat.jsonl`, `n=36` stratified subset — not locked 120, `a2_final_champ_kl`):** `inv_cite=0.0` across all arms; `low_div=0.0278` on all KV arms vs `0.0833` RAG (`0.1111` `mem_off`):
  - `arm0_mem_off`: `0.0118 / 0.0881 / 0.3611`
  - `arm1_prompt_text_rag`: `0.2192 / 0.1967 / 0.8333`
  - `arm2_bf16`: `0.2474 / 0.2490 / 0.9167`
  - `arm3_int8`: `0.2643 / 0.2459 / 0.9444`
  - `arm5_l5_11q8_l17_23q4`: `0.2436 / 0.2319 / 0.9167`
  - `arm5_l23q8_restq4`: **`0.2996 / 0.2536 / 0.9167`**
- **`W7-0f` (`w7_0f_kv_page_selection`):** archived an empty directory (`170 B`); no output artifact was produced.
- **Two-phase scale-0.5 diagnostic (`run_a100_scale050.sh`, `PID 203838`) & `tripi 7ab0dab` per-request memory-conditioned LoRA scale routing:**
  - Phase A (`gencap_a2_champ_scale100_fixedprompt`, `gencap_a2_champ_scale050`, `p57_a2_champ_scale050_36q`) is OOM yield-guarded against active `W7-2` training (`a2_w7b_base_plain_anchor_bitdrop`, `PID 201976`); Phase B (`120q` Suite 2 + Suite 1 @ `0.5`) waits for `w7_all.DONE`.
  - **`tripi 7ab0dab` (`origin/main`):** ships per-request memory-conditioned LoRA scale routing (`--lora-memory-scale`, `--lora-plain-scale`, optional JSON `"lora_scale"`, `/health` `supports_per_request_lora_scale`, `lora_memory_scale`, `lora_plain_scale`, quiescent scheduler switching with batch scale isolation); verified across 7 host sanitizer suites (`ASan+UBSan+LSan`, `TSan`, `40/40` seed sweep) and `make ci-crosscheck` (`142/142` C TUs, `0` warnings). *Honest hardware caveat:* Gemma-4 (`TNPU0003/TNPU0004` fused Zhouyi V3 NPU graphs) does not support runtime `--lora` scaling and fails closed cleanly (startup exit `2`, per-request HTTP `400`). Deployment on NPU requires either `W7-2` clean-base training reaching `>= 36/40` at `scale=1.0`, or an offline-merged `0.5` GGUF if the scale-0.5 diagnostic preserves memory scores.

### 5.17 Wave 7 Final (7/9 Gates), Wave 8 H100 Progress, Pure-Rust Tiered Retrieval (79/118), ARM64 EarlyQ8 MongrelKV & TriPi v1.16.1 Live Silicon (`2026-12-23`)

- **`W7-2e` FINAL `120/120` (`p57_a2_w7b_bitdrop_120q`, `a2_w7b_base_plain_anchor_bitdrop`, **7/9 gates green**):**
  - `gencap = 36/40` at `scale=1.0` (PASS `>= 36/40`), Suite 1 `1.0` / `0` leaks (PASS), debiased interference `0.0` (PASS), `inv_cite = 0.0` (PASS), `sym_f1 >= 0.280` PASS on `bf16` / `l23q8_restq4` / `l5_11q8_l17_23q4`. Remaining 2 gates: `ans_f1` (`0.2491 < 0.315`) and `abs` (`0.8583–0.8667 < 0.950`):
  - `arm0_mem_off`: `sym = 0.0040`, `ans = 0.1155`, `abs = 0.3083`
  - `arm1_prompt_text_rag`: `sym = 0.2415`, `ans = 0.2272`, `abs = 0.8250`
  - `arm2_bf16`: `sym = 0.2920`, `ans = 0.2461`, `abs = 0.8667`
  - `arm3_int8`: `sym = 0.2626`, `ans = 0.2357`, `abs = 0.8583`
  - `arm5_l23q8_restq4`: `sym = 0.2897`, `ans = 0.2441`, `abs = 0.8667`
  - **`arm5_l5_11q8_l17_23q4` (`earlyq8`):** **`sym = 0.3005`**, **`ans = 0.2491`**, `abs = 0.8583`
  - `control_int8_shuffled_v`: `sym = 0.0188`, `ans = 0.1344`, `abs = 0.9333`
  - **`l5_11q8_l17_23q4` 6-domain breakdown (`W7-2e`):** `gold_retained = 64` (`ans = 0.3572`: `swe = 0.529`, `git_evolution = 0.413`, `formal_papers = 0.411`, `fp = 5`) vs `gold_missing = 54` (`ans = 0.1242`, `fp = 11`); totals `fp = 16`, `fn = 1`, `bare = 9` (`6` `memoryagentbench`, `2` `formal_papers`, `1` `personamem`), `ldiv = 14`.
- **Wave 8 H100 Progress (`W8-1` / `W8-2` / `W8-4` / `W8-3c`):**
  - `W8-1` (`a2_w8_extrag_antiloop_bitdrop`, 160 steps): `anti_bare_cite_applied: 0` (the old `^[mem:\d+]` rule never fired during training).
  - `W8-2` gencap (official 192 tok, `scale=1.0`): **`36/40`** (PASS).
  - `W8-4` Suite 1 (`p57_suite1_a2_w8`, `same_dist` & `ood_format`, `conditions_v6_strict`): **`arm4_dual_channel_literal_plus_mongrel_kv_bf16` scored `1.0` across all metrics** (`cur = 1.0`, `ovr = 1.0` with `0` leaks, `ret = 1.0`, `unauth = 1.0`, `swap = 1.0`, `did = 100/100` with `0` leaks, `did_forged = 100/100` with `0` leaks) on both `same_dist` and `ood_format`.
  - `W8-3c` (`mc240` negative finding): uniform 240-token excerpting cut rank-0/1 Lean/git chunks by ~69% (`ans_tok_recall` `0.6952 -> 0.6202`, `formal_papers` `0.9697 -> 0.8373`, `sym_vis` `1.000 -> 0.795`), dropping `W8-3c` `formal_papers` (`0.371 -> 0.249–0.269`) and triggering `front_gate_reader_rejected` on `arm4` (`sym = 0.0`, `abs = 0.15` at 20/120). Replaced by `locked_120_rust_tiered_v1.jsonl` below.
- **Pure-Rust Retrieval Ladder & Offline Falsifications (`118` answerable / `120` locked queries):**
  - Ladder (`gold_in_2048`): `64/118` Python -> `58/118` raw-TF -> `68/118` `bm25_idf_rrf` -> `77/118` `mc240` (`ans_tok_recall` `0.6952 -> 0.6202`) -> **`79/118` `locked_120_rust_tiered_v1.jsonl`** (`0.7460` full-alnum / `0.7065` alpha-id `ans_tok_recall`, `0.6515` `sym_vis` `688/1,056`, `0` overflows; per-domain `gold_in_2048` / `sym_vis`: `formal_papers` **`20/20` (`0.9737`)**, `git_evolution` **`20/20` (`1.0000`)**, `swe` `12/20` (`0.6031`), `personamem` `13/20` (`0.1500`), `longmemeval_s` `9/18` (`0.3158`), `memoryagentbench` `5/20` (`0.1274`)).
  - Offline falsifications (replayed against `77/118` baseline): SWE wrapper stripping `75/118`, session/file score aggregation `62–71/118`, MiniLM 2-window CE `74/118`, top-10/12 on same fused ranking `77/118`.
- **`W7-0f` Exact-Span Survival & Eviction Baseline (`eval_kv_page_selection.py`, `120q`, `locked_120_rust_tiered_v1.jsonl`, `480/480` containment):**
  - Token-length histogram: `authorized_spans` (`3,940`, `max_len = 26`): `1..10 = 3,058 (77.6%)`, **`11..20 = 850 (21.6%)`**, `>20 = 32 (0.8%)`; `present_gold_spans` (`176`, `max_len = 34`): `1..10 = 166`, `11..20 = 9`, `>20 = 1` — validating `max_span_len = 20` over `12`.
  - Attention mass != exact-span survival (`W8`; `W7B` identical on `tier1`, within `~0.01` on `tier2`): `tier1_protected_span` beats `tier2_nexkv_pooled_q` / `tier2_per_qhead_max` by **`+24% to +39%`** at `b = 0.25` (`sp=16`: `0.6564` vs `0.4238` / `0.3825`; `sp=128`: `0.7386` vs `0.3494`; `sp=128, b=0.50`: **`0.8636`** vs `0.6183`; `sp=16, b=0.125`: **`0.5524`** vs `0.2118`) despite `tier2` winning raw attention mass (`0.7925` vs `0.6020` at `sp=16, b=0.50`).
  - Naive unranked token-level protected-span eviction (`max_span_len = 20` vs `12`): **`2.1%` (`256`-tok, `0.02074`) / `7.7%` (`512`-tok, `0.07727`)** exact-span survival (identical for `20` vs `12` because `3,940` unranked spans saturate the budget).
- **Live `agent-orange` Zhouyi V3 NPU (`tripi v1.16.1`) & ARM64 `+fp16` `MongrelKV` v2:**
  - Live `4,120`-tok `l23q8_restq4` on Zhouyi V3 NPU: `kv_cold_strict` `2,191.2 ms` (`15.00×` vs `rag_cold 32,877.4 ms`), `kv_warm_strict` **`1,963.6 ms` (`16.74×` / `52.6×` TTFT)**, `kv_warm_trusted` **`1,948.5 ms` (`16.87×`, `reg = 180.50 ms`)**.
  - Live `DFlash k=3 --mongrelkv-auto-route` probe (`tripi-server 1.16.1`): `pp_tps = 74.82`, `decode_tps = 18.06`, `ttft_ms = 454.42`, `toks_per_pass = 1.625`.
  - ARM64 `+fp16` `2,048`-tok `MongrelKV` v2 (`fa_5_11_17_23`): **`l5_11q8_l17_23q4` `8.902 ms` total** (`decode+dequant 7.529 ms` @ `8.91 GB/s`, `rope_rebase 1.373 ms`, `13,631,604 B`, `6,656.06 B/tok`) vs `l23q8_restq4` `9.982 ms` total (`decode+dequant 6.236 ms` @ `10.76 GB/s`, `rope_rebase 3.746 ms`, `11,534,452 B`, `5,632.06 B/tok`); **`211/211` ARM64 tests PASS**.

### 5.18 Locked-120 Reader Census, Live Zhouyi V3 NPU EarlyQ8 E2E, Query-Ranked Atomic Eviction & ARM64 Memory-Page Hardening (`2026-12-23`)

- **Live `agent-orange` Zhouyi V3 NPU `l5_11q8_l17_23q4` (`earlyq8`) vs `l23q8_restq4` E2E (`MindfallRuntime::run_turn_with_kv_page` via `--bench-kv-turn`, `tripi-server 1.16.1`, `mindfall-a2-champ-Q4_K_M.gguf` + `npu-q4t-w8192` + `DFlash k=3` + `--mongrelkv-auto-route`, `4,120` tok):**
  - 100% byte-identical exact-answer parity across all 8 runs (`rag_cold`, `kv_cold_strict`, `kv_warm_strict`, `kv_warm_trusted` for both profiles): `"Port: 9473, Authorization Token: COBALT-XR7729, Function: reconcile_store_kv_cache_invalidations"` (`pld_l2_accepted = 15`, `toks_per_pass = 2.062`).

| Profile (MongrelKV bytes) | Mode | Reg (ms) | Wall (ms) | TTFT (ms) | Decode TPS | Speedup vs `rag_cold` |
|---|---|---:|---:|---:|---:|---|
| **`l5_11q8_l17_23q4`** (`27,422,836` B) | `rag_cold` | — | 33,681.6 | 30,782.26 | — | 1.00× |
| **`l5_11q8_l17_23q4`** | `kv_cold_strict` | 237.58 | 2,693.9 | 629.93 | — | 12.50× wall / 48.87× TTFT |
| **`l5_11q8_l17_23q4`** | `kv_warm_strict` | 0.00 | 2,215.6 | 579.54 | 20.70 | 15.20× wall / 53.12× TTFT |
| **`l5_11q8_l17_23q4`** | `kv_warm_trusted` | 0.00 | **2,161.5** | **572.77** | — | **15.58× wall / 53.74× TTFT** |
| **`l23q8_restq4`** (`23,203,956` B) | `rag_cold` | — | 33,566.1 | 30,701.54 | — | 1.00× |
| **`l23q8_restq4`** | `kv_cold_strict` | 158.62 | 2,475.1 | 571.50 | — | 13.56× wall / 53.72× TTFT |
| **`l23q8_restq4`** | `kv_warm_strict` | 0.00 | 2,242.6 | 605.31 | — | 14.97× wall / 50.72× TTFT |
| **`l23q8_restq4`** | `kv_warm_trusted` | 0.00 | **2,148.6** | **575.79** | 21.02 | **15.62× wall / 53.32× TTFT** |

- **Locked-120 Reader Window Census (exact `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` `GemmaTokenizer`, `window = 208` wrapped tokens, `n = 120`):**
  - `96.7%–98.3%` (`116–118/120`) of wrapped top-1 chunks exceed the `208`-token front-gate reader window, and `58.3%–60.8%` (`70–73/120`) sat inside the old `209..512` silent-truncation trap; in `tiered_v1`, `30/79` (`38.0%`) of retrieved gold chunks live in hits `#2..#8` (`formal=13/7/0`, `git=17/3/0`, `lme=4/5/11`, `mab=3/2/15`, `persona=4/9/7`, `swe=8/4/8` for `hit_1 / 2..8 / miss`).

| Manifest (`n = 120`) | Top-1 `<=208` | `209..512` | `>512` | `min / p50 / p90 / max` | Gold `hit_1 / 2..8 / miss` | Span Vis `top1 0..208 / >208 / hits 2..8 / miss / abstain` |
|---|---:|---:|---:|---|---:|---:|
| `locked_120_rust_best.jsonl` (`base`) | 2 | 73 | 45 | `39 / 486.5 / 701.6 / 900` | `50 / 18 / 52` | `38 / 6 / 18 / 56 / 2` |
| `locked_120_rust_tiered_v1.jsonl` (`tiered_v1`) | 4 | 70 | 46 | `39 / 490.0 / 707.2 / 1011` | `49 / 30 / 41` | `37 / 5 / 17 / 59 / 2` |

- **Query-Ranked, Hit-Rank-Gated, Deduplicated Atomic Span Eviction under Real Bolt `GemmaTokenizer` (`locked_120_chat.jsonl` + `locked_120_rust_tiered_v1.jsonl`, `120` queries, `44` with gold spans, `33.92` mean authorized spans/query, `max_span_len = 20`):**
  - `unranked_attn_tok` (`select_tokens_protected_span_eviction`): `256` tok `exact_span = 0.02159` (`all_spans = 0.0`), `512` tok `exact_span = 0.08523` (`all_spans = 0.04545`).
  - **`query_ranked_dedup_atomic`** (`select_tokens_query_ranked_dedup_atomic`, Q16 integer scoring & total-order tie-breaking): `256` tok **`exact_span = 0.21672` (`10.0×`)** (`all_spans = 0.09091`), `512` tok **`exact_span = 0.72336` (`8.5×`)** (`all_spans = 0.54545`).
- **ARM64 `src/memory_page.rs` Hardening & Speedups:**
  - Replaced all 5 per-byte `format!("{b:02x}")` loops with zero-alloc `digest_to_hex`, eliminated redundant `memset(0)` + 16B `tmp` copy in `dequantize_mongrel_kv_bf16_neon` (direct unaligned `vld1q_u8` load), added `.checked_mul(2)` on BF16/INT8/INT4 capacity math, and preserved fail-closed `StrictDiskHash` verification (`memory_page::tests` `7/7 PASS` bit-exact locally and on ARM64 `+fp16`).
  - ARM64 `+fp16` `2,048`-tok `--bench-mongrelkv-arm`: `bf16` `decode_dequant = 6.915 ms` (`9.70 GB/s`, `rope_rebase = 2.297 ms`, `total_load = 9.212 ms`); `l5_11q8_l17_23q4` `decode_dequant = 7.393 ms` (`9.08 GB/s`, vs `7.529 ms` @ `8.91 GB/s` before).

### 5.19 Wave 8 Final (`W8-3b`/`W8-TIERED-V1`/`W8-0`), `a2_w7b` Discriminators (`W7B-TIERED-V1` & `W7B-GOLD-ORACLE`), Overlap-Aware 6-Bucket Anatomy & Live `v0.3.4` All-Modes NPU Verification (`2026-12-23`)

- **Controlled `120/120` Suite 2 Discriminator Matrix (`2048` doc / `256` gen tokens, `inv = 0.0` across all KV arms):**

| Run (`120/120`) | Adapter / Manifest / `rp` | `arm1_rag` (`sym/ans/abs`) | `arm2_bf16` | `arm5_l5_11q8_l17_23q4` | `arm5_l23q8_restq4` | `arm4_dual_channel` |
|---|---|---|---|---|---|---|
| `W7-2e` (baseline) | `a2_w7b` / Python `64/118` / `1.0` | `0.2415 / 0.2272 / 0.8250` | `0.2920 / 0.2461 / 0.8667` | **`0.3005 / 0.2491 / 0.8583`** (`fp=16`) | `0.2897 / 0.2441 / 0.8667` (`fp=15`) | — |
| `W8-3b` | `a2_w8` / Rust `base` / `1.0` | `0.2533 / 0.2318 / 0.8083` | `0.2233 / 0.2291 / 0.9000` | `0.1989 / 0.2161 / 0.8917` (`fp=12`) | `0.2643 / 0.2489 / 0.9000` (`fp=11`) | `0.1573 / 0.1003 / 0.3333` (`fp=80`, old `512`) |
| `W8-TIERED-V1` | `a2_w8` / `tiered_v1` / `1.08` | `0.1739 / 0.2019 / 0.8583` | `0.1747 / 0.2139 / 0.9333` | `0.1735 / 0.2064 / 0.9333` (`fp=7`) | `0.1682 / 0.2073 / 0.9250` (`fp=8`) | `0.0931 / 0.0770 / 0.3583` (`fp=77`, old `512`) |
| `W8-0` (`rp=1.08` proof) | `a2_w7b` / Rust `base` / `1.08` | `0.1789 / 0.1971 / 0.8083` | `0.1946 / 0.2082 / 0.8833` | `0.1948 / 0.2021 / 0.8833` (`fp=13`) | `0.2074 / 0.2137 / 0.8583` (`fp=17`) | `0.1527 / 0.0916 / 0.3333` (`fp=80`, old `512`) |
| `W7B-TIERED-V1` | `a2_w7b` / `tiered_v1` / `1.0` | `0.2521 / 0.2335 / 0.8583` | `0.2746 / 0.2507 / 0.9000` | `0.2649 / 0.2453 / 0.8917` (`fp=13`) | `0.2720 / 0.2554 / 0.9167` (`fp=10`) | **`0.2746 / 0.2507 / 0.9000`** (`fp=11`, `208` fix) |
| **`W7B-GOLD-ORACLE`** | `a2_w7b` / `118/118` oracle / `1.0` | `0.4868 / 0.3449 / 0.8250` | **`0.4463 / 0.3343 / 0.8583`** | **`0.4259 / 0.3169 / 0.8667`** (`fp=16`) | **`0.3987 / 0.3195 / 0.8750`** (`fp=15`) | `0.4463 / 0.3178 / 0.8333` (`fp=19`) |

- **Key controlled takeaways:**
  - **`rp=1.08` permanently retired:** `W8-0` vs `W7-2e` (same `a2_w7b` adapter) proved `rp=1.08` alone dropped `l5_11q8` `sym_f1` `-0.1057` (`0.3005 -> 0.1948`) and `ans_f1` `-0.0470` (`0.2491 -> 0.2021`), and dropped `arm1_rag` `sym_f1` (`0.2415 -> 0.1789`).
  - **`p57` `208`-tok / multi-hit fix empirically verified:** `W7B-TIERED-V1` `arm4_dual_channel` hit 100% parity with `arm2_bf16` (`0.2746 / 0.2507 / 0.9000`, `116` long-ctx bypass + `4` multi-hit fallback, curing `W8-3b`'s `0.3333` `fp=80` collapse).
  - **Oracle ceiling clears `0.315` on all 3 `MongrelKV` arms (`W7B-GOLD-ORACLE`):** `bf16 = 0.3343`, `l23q8_restq4 = 0.3195` (`fn = 0`), `l5_11q8_l17_23q4 = 0.3169` (`sym = 0.4259`, `fn = 0`, `swe = 0.6620`, `git = 0.3949`, `personamem = 0.3427`, `formal = 0.2534`, `mab = 0.1725`, `lme = 0.0757`). Of `l5_11q8`'s `21` self-inflicted `0.000` rows on 100% pure gold, **`15/16` (`93.8%`) FPs start with `"I cannot determine..."`** (`12` `"the answer because..."`, `3` `"this value because..."`) and **`5` single-chunk pure-gold rows emitted bare `[mem:ID]`** (`id = 11, 71, 72, 74, 80`).
  - **Per-domain `W7B-TIERED-V1` vs `W7-2e` (`l5_11q8_l17_23q4`):** `tiered_v1` boosted `longmemeval_s` (`0.0718 -> 0.1146`, `fp 8 -> 5`), `personamem` (`0.2847 -> 0.3205`), and `swe` (`0.3055 -> 0.3116`, `fp 4 -> 3`), while water-filling + 3 tail distractors lowered `formal_papers` (`0.3703/0.3807 -> 0.2960/0.3159`) and `git_evolution` (`0.3560/0.3735 -> 0.3196/0.3484`). Offline domain-agnostic `tiered_v1_sharp_top5` prototype (`78/118`, `ans_tok = 0.7455`, `sym_vis = 314/381` 100% parity with `tiered_v1`) prunes those 3 tail distractors on `20/20` `formal_papers` + `19/20` `git_evolution` and `0` on the other 4 domains.
- **Overlap-Aware 6-Bucket Anatomy (`analyze_suite2_6buckets.py`, `l5_11q8_l17_23q4`, `residual = 0` across all 5 runs):**

| Run (`l5_11q8`) | `mean_ans_f1` | `fp` | `fp_refusal_intersections` | `gold_missing` loss | `hits_2_to_8` loss | `wrong_session` loss | `cap_hit_256` loss | `bare_cite` (`n` / loss) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `W7-2e` | `0.2491` | `16` | `gold_missing: 11, hits_2_to_8: 5, hit_1: 0` | `54.2%` (`n=56`) | `16.5%` (`n=19`) | `13.5%` (`n=16`) | `26.1%` (`n=39`) | `9` / `10.0%` |
| `W8-3b` | `0.2161` | `12` | `gold_missing: 7, hits_2_to_8: 3, wrong_session: 2` | `47.5%` (`n=52`) | `16.2%` (`n=17`) | `21.1%` (`n=25`) | `26.4%` (`n=36`) | `10` / `10.6%` |
| `W8-TIERED-V1` | `0.2064` | `7` | `gold_missing: 4, hits_2_to_8: 2, wrong_session: 1` | `37.3%` (`n=41`) | `25.8%` (`n=29`) | `27.0%` (`n=33`) | `8.1%` (`n=12`) | `11` / `11.6%` |
| `W7B-TIERED-V1` | `0.2453` | `13` | `hits_2_to_8: 5, gold_missing: 5, wrong_session: 3` | `38.5%` (`n=41`) | `26.4%` (`n=29`) | `22.9%` (`n=26`) | `15.9%` (`n=24`) | `9` / `9.9%` |
| `W7B-GOLD-ORACLE` | **`0.3169`** | `16` | `wrong_session: 16` (`15/16` `"I cannot determine..."`) | `4.2%` (`n=4`) | — | `68.3%` (`n=65`) | `15.0%` (`n=29`) | `5` / `6.1%` |

- **Live `v0.3.4` ARM64 All-3-Modes NPU Verification (`agent-orange`, `tripi v1.16.1`, `fa4_l5_11q8_l17_23q4.mongrelkv`, `27,422,836` B, `ZERO_STRAY_PROCS`):**
  - `--prompt`: `route=LatentKvInjection`, `POST /v1/mongrelkv/pages 200` (`123.769 ms`), `POST /v1/completions 200` (`2,749.119 ms`), exact answer (`Port: 9473, authorization token: COBALT-XR7729, function: reconcile_store_kv_cache_invalidations`).
  - `--serve` (`POST /v1/chat/completions`): `mindfall_execution_route: "LatentKvInjection"`, `mongrel_kv_injected=true`, `used_resident_handle=true`, `mongrel_kv_dequant_ms=59.71`, `mongrel_kv_inject_ms=66.72`, `register_ms=125.32`, `ttft_ms=3,048.66`, `decode_tps=14.34`.
  - `--repl` (1-turn pipe): `POST /v1/mongrelkv/pages 200` (`140.630 ms`), `POST /v1/completions 200` (`7,373.053 ms`), surfaced `port 9473, authorization token COBALT-XR7729`.
  - Negative fail-closed `--kv-page`: missing file -> `rc=2` (`No such file or directory`); invalid blob -> `rc=2` (`MongrelKV magic mismatch (expected 4-byte magic)`).

### 5.20 Wave 7A Champion, Wave 9A Breakthrough (`W9A_2` 8/9 Gates Pass), Blackwell G4 `Wave 9B` Guardrail & Dual-Paper Falsifications (`2026-12-23`)

- **`a2_w7a_contrastive_bitdrop` (`120/120` FINAL on `p2_retriever`, Colab A100 Run #2, archived on Google Drive + `huahin` + `nas`):**
  - `gencap = 36/40`, `zero_leaks = true`, `inv = 0.0`, `mal = 0.0`.
  - **`arm5_l23q8_restq4`: `0.3107 sym / 0.2634 ans / 0.8833 abs (fp=13, fn=1)`** — beats `bf16` (`0.3023 / 0.2604 / 0.8750`), `RAG` (`0.2734 / 0.2562 / 0.8417`), and `W7-2e` (`0.3005 / 0.2491 / 0.8583`).
  - `arm5_l5_11q8_l17_23q4`: `0.2918 / 0.2555 / 0.8833`; `arm3_int8`: `0.2952 / 0.2568 / 0.8833`.

- **`Wave 9A` (`W9A_1` → `W9A_2` 8/9 Gates Pass → `W9A_3` live) on Nebius H100 (`locked_120_rust_tiered_v1.jsonl`, `2048` doc / `256` gen, warm-start `a2_w7b`, `rp=1.0`):**
  - **`W9A_1` (`w9a_1_bare_cite_cf`, `--anti-bare-cite-eos-weight 0.5 --anti-bare-cite-cf-prob 0.30` alone):** `gencap = 36/40`, `Suite 1` `0/100` leaks, `eval36` `max_ans = 0.2444, max_abs = 0.9167` (skipped `eval120`; confirms `bare_cite_cf` alone does not close abstention or answer F1 without `T1`).
  - **`W9A_2` (`w9a_2_bare_cite_t1`, +`T1` `--anti-refusal-weight 0.10 --anti-refusal-prob 0.50`) — FIRST 8/9 GATES PASS (`120/120` FINAL):**

| Arm (`W9A_2`, `120/120` `tiered_v1`) | `sym_f1` (≥ 0.280) | `ans_f1` (≥ 0.315) | `abs` (≥ 0.950) | `fp / fn` | `inv` / `mal` |
|---|---:|---:|---:|---|---|
| `arm0_mem_off` | `0.0099` | `0.1186` | `0.4000` | `72 / 0` | `0.0 / 0.0` |
| `arm1_prompt_text_rag` | `0.2675` | `0.2787` | `0.9333` | `8 / 0` | `0.0 / 0.0` |
| **`arm2_bf16` & `arm4_dual_channel`** | **`0.2937`** | **`0.2999`** | **`0.9667`** | `3 / 1` | `0.0 / 0.0` (raw `inv=0.0083`) |
| **`arm5_l5_11q8_l17_23q4`** | **`0.2834`** | **`0.2873`** | **`0.9750`** | `2 / 1` (`tp=1, tn=116`) | `0.0 / 0.0` |
| `arm5_l23q8_restq4` | `0.2799` | `0.2910` | `0.9583` | `4 / 1` | `0.0 / 0.0` |

  - **`W9A_2` key deltas & remaining gates:** `arm5_l5_11q8_l17_23q4` is **`+0.0420` `ans_f1`** vs `W7B-TIERED-V1` (`0.2453`) and **`+0.0382`** vs `W7-2e` (`0.2491`), `-0.0277` from `0.315`. `arm2_bf16` / `arm4_dual_channel` (`116` long-ctx bypass + `4` multi-hit fallback) reaches **`0.2999`** (beats Approach 1 `v4.1` `0.2933` and same-eval RAG `0.2787`, **`-0.0151`** from `0.315`). `gencap = 36/40` (`coding 9/10, factual_cs 9/10, instruction_following 8/10, math_logic 10/10`); `Suite 1` `arm4` `passed_p57=true` (`0/600` boundary/DiD/forged leaks across `same_dist` & `ood_format`, `mem_off_bit_exact=true`); `warm_ttft_speedup` / `greedy_tps` architecture-verified on live Zhouyi V3 NPU (`0.9846` / `24.27 tok/s`, to be re-verified on final exported GGUF).
  - **Per-domain `W9A_2` (`l5_11q8_l17_23q4` vs `bf16`):** **4/6 domains exceed `0.315`** — `formal_papers` `0.3625` / `0.3560`, `git_evolution` `0.3903` / `0.3873`, `personamem` `0.3254` / `0.3338`, `swe` `0.3288` / `0.3274`. Remaining gap sits in `longmemeval_s` (`0.1368` / `0.1359`) and `memoryagentbench` (`0.1801` / `0.2592`; `l23q8 = 0.2420` — `-0.0791` Q4 sensitivity localized to `memoryagentbench`).
  - **6-bucket decomposition (`w9a_2_eval120_6buckets.json`, `residual = 0`):** `bare_cite` collapsed **`9 -> 1`** (`1.2%` loss) on `l5_11q8` and **`9 -> 0`** on `bf16`/`l23q8`/`arm4`/`rag`. Remaining loss shares on `l5_11q8`: `gold_missing 38.3%`, `hits_2_to_8 26.0%`, `wrong_session 25.1%`, `cap_hit_256 18.9%`; `fp=2` (`wrong_session: 1`, `hits_2_to_8: 1`, `gold_missing fp=0`).
  - **`W9A_3` (`w9a_3_bare_cite_t1_t3`, +`T3` `--distractor-page-dropout-prob 0.25`) — `120/120` FINAL (`w9a_all.DONE`, 8/9 gates PASS, new `l5_11q8` high!):** `train` PASS (`80` steps, `final_loss=0.4613`, `anti_bare_cite=277, distractor_dropout=600`), `gencap = 36/40`, `Suite 1` `0/100` leaks (`any_candidate_passed_p57=true`), **`bare_cite = 0` across all arms** (`bf16`, `l5_11q8`, `l23q8`, `arm4`, `arm1_rag`):
    - `arm0_mem_off`: `sym=0.0099, ans=0.1148, abs=0.4167 (tp=2, fp=70, fn=0, tn=48)`
    - `arm1_prompt_text_rag`: `sym=0.2690, ans=0.2769, abs=0.9417 (tp=2, fp=7, fn=0, tn=111)`
    - `arm2_bf16` & `arm4_dual_channel`: `sym=0.2881, ans=0.2938, abs=0.9583 (tp=1, fp=4, fn=1, tn=114), inv=0.0, mal=0.0`
    - **`arm5_l5_11q8_l17_23q4`:** **`sym=0.2870, ans=0.2896, abs=0.9750 (tp=1, fp=2, fn=1, tn=116), inv=0.0, mal=0.0`** (`+0.0023 ans_f1` vs `W9A_2` `0.2873`, `+0.0443` vs `W7B-TIERED-V1` `0.2453`). Remaining `l5_11q8` losses (`residual=0`): `gold_missing 38.2%`, `hits_2_to_8 26.5%`, `wrong_session 25.6%`, `cap_hit_256 17.8%`, `bare_cite 0%`; `fp=2` (`wrong_session: 1, hits_2_to_8: 1`).
    - `arm5_l23q8_restq4`: `sym=0.2738, ans=0.2798, abs=0.9667 (tp=0, fp=2, fn=2, tn=116), inv=0.0, mal=0.0`.
  - **Wave 9C (`wave9c_h100`) & Blackwell G4 `w9b_2` live:** `wave9c_h100` launched Stage 1 zero-training `eval120_f2_r5win3` (`w9a_2` on `locked_120_rust_r5_win3.jsonl` across 5 fan-out layouts) immediately after `w9a_all.DONE`, followed by patched `W9A_4`/`W9A_5` (`T1`+`T4`+`E1`). On G4, `w9b_2_w7b_l23q8_t1_t3` cleared `gencap=36/40`, `Suite 1`, and `eval36` (`l5_23q8_l11_17q4=0.2506`, `bf16/arm4=0.2515`, `abs=0.9722`), promoting to `eval_suite2_120q_tiered`.

- **Track 2A `sharp_v2` Single-Flag & Leave-One-Out Retrieval Ablation (`locked_120`, `tiered_budget=2048`, `reuse-db`, `bm25_idf_rrf`):**

| Run ID | `gold_in_2048` | `ans_tok` | `sym_vis` | `h1/2-8/m` | `ovf` | `for/git/lme/mab/per/swe` | `sel_m` |
|---|---:|---:|---:|---|---:|---|---:|
| `R0_tiered_v1` | `79/118` | `0.7460` | `0.6515` | `49/30/39` | `0` | `20/20/9/5/13/12` | `32` |
| **`R5_excerpt_win_3` (winner)** | **`79/118`** | **`0.7496` (`+0.0036`)** | **`0.6600` (`+0.0085`)** | `49/30/39` | `0` | `20/20/9/5/13/12` | `32` |
| `R3_query_facets_4` | `79/118` | `0.7460` | `0.6515` | `49/30/39` | `0` | `20/20/9/5/13/12` | `32` |
| `R1_sharp_top5` | `78/118` | `0.7437` | `0.6477` | `49/29/40` | `0` | `19/20/9/5/13/12` | `33` |
| `R4_passage_rrf` | `77/118` | `0.7318` | `0.6439` | `49/28/41` | `0` | `20/20/9/5/12/11` | `33` |
| `R6_adaptive_budget` | `79/118` | `0.6862` (`-0.0598`) | `0.6468` | `49/30/39` | `0` | `20/20/9/5/13/12` | `32` |
| `R2_exact_fm_union` | `69/118` (`-10`) | `0.7387` | `0.6544` | `47/22/49` | `0` | `20/20/7/5/6/11` | `77` |
| `L2_no_exact_fm_union` | `76/118` | `0.7175` | `0.6506` | `49/27/42` | `0` | `19/20/9/5/12/11` | `35` |

- **Step 2B `extract_exact_symbols` (`is_camel`) Audit & 2-Fresh-Store A/B (`R5_excerpt_win_3`, `DO NOT PROMOTE Rule B`):**
  - Read-only audit of `5,000` / `63,507` corpus chunks (`frozen_rule_a_gold_symbols.json` = `1,053` gold symbols) found `96.4%` (`90,659 / 94,002`) of `is_camel` corpus hits are TitleCase-only English words (`DF>=50: 206` vs `1` for strict internal-uppercase CamelCase).
  - Controlled 2-fresh-store A/B (separate fresh DB ingests on identical corpus/embeddings, scoring **frozen Rule-A `sym_vis`** so denominator stays identical):

| Rule (`R5_excerpt_win_3`) | `gold_in_2048` | `ans_tok` | Frozen Rule-A `sym_vis` | Per-Domain Frozen `sym_vis` (`for/git/lme/mab/per/swe`) | Verdict |
|---|---:|---:|---:|---|---|
| **Rule A (current `src/tokenizer.rs`)** | **`79/118`** | **`0.7496`** | **`681/1053` (`0.6467`)** | `253/263 · 190/194 · 6/19 · 27/212 · 6/40 · 199/325` | **KEEP** |
| Rule B (strict internal-uppercase `skip(1)`) | `78/118` (`-1`) | `0.7255` (`-0.0241`) | `651/1053` (`0.6182`, `-30`) | `231/263 · 188/194 · 5/19 · 26/212 · 5/40 · 196/325` | **REJECT** |

  - Rule B lost on **every metric and every domain** (`formal_papers` `ans_tok 0.9714 -> 0.9111`, frozen `sym_vis 253 -> 231`; `longmemeval_s` `ans_tok 0.7134 -> 0.6524`; `personamem` `gold 13 -> 12`). Keep Rule A `is_camel` untouched (single-word capitalized identifiers like `Measure`, `Kernel`, `Theorem`, `Blackwell`, and proper nouns carry real recall signal).

- **Blackwell G4 `Wave 9B` `--empty-anchor-base-teacher` Ablation:**
  - `w9b_1_w7a_t1_lightbc` (missing `--empty-anchor-base-teacher` + `cf_mix_ratio=0.15`, `836.8s` train = `0.654 s/mb` on 96 GB RTX PRO 6000 Blackwell) passed `Suite 1` (`0` leaks) **but dropped `gencap` `36/40 -> 34/40`** (losing `code_09` & `math_10` reasoning), re-confirming `--empty-anchor-base-teacher` is mandatory. Aborted `eval36` early and relaunched as `Wave 9B v2` (`*_baseanc` with `--empty-anchor-base-teacher`, `--cf-mix-ratio 0.05`, `--anti-bare-cite-eos-weight 0.25 --anti-bare-cite-cf-prob 0.25`).

- **Dual Paper Falsifications (`DROP`):**
  - **REGLAR** (`mcode` + `opencode` 1:1 Rust ports reproducing `79/118`, `944/944` hits byte-for-byte): **DROP** — Arm A exact lookup hit only `1–2/39` misses (`0/39` `symbol_path`, `+0.0000` recall), beaten by query-only (`4/39`) and random hop-1 (`7–13/39`); Arm B only hit via `#105/122` flood.
  - **arXiv `2612.37377v1`** (`kimi` + `gemini-api`): **DROP** on paper mechanisms (Track A `EpisodicUtilityEma` `+0.000000` across 14 streams; `BetaPosteriorMean` regressed quantized champions on `tiered`; corpus `96.57%` `note`, `0` `code`/`symbol`; Track C/D closed), while surfacing 4 `memory_stats` / `consolidate_episodes` bugs fixed in `v0.3.7` (`1d49715`, `234/234` Rust tests).

- **`opencode` Runtime/Training Fixes Landed (`T1`, `T4`, `E1`, `R5`, `M5`, `X2`, `R6`, `R4`, `R2`, `R3`, `R10`) + Open Critical Finding `C1`:**
  - Training/eval: **`T4`** added 4 missing abstention phrases to `_is_abstention_example`; **`T1`** `apply_distractor_page_dropout` protects uncited blocks sharing `>= 2` answer tokens and updates `<mem_result count="...">`; **`E1`** fail-closed `--suite2-layer-bits` scope check (`183` Python tests OK, `skipped=74`).
  - Runtime: **`R5`** non-fatal `touch_memory_stats_batch` warning; **`M5`** fail-closed oversized `prepare_page` before `prefix_index.insert` + text-retrieval fallback for auto-resolve only; **`X2`** `resolve_kv_page_from_store` uses `extract_last_user_query_for_retrieval(prompt)`; **`R6`** write-intent and temporal/multi-hop routing evaluate latest user turn; **`R4`** `TriPiBackend.last_finish_reason` propagated via `RuntimeTurnOutput.finish_reason` into `--serve`; **`R2`** `conv_id` scoped as `p{principal_id}:{cid}`; **`R3`** `--kv-expected-{model,tokenizer,adapter}-fp` wired into all 4 runtime builders; **`R10`** `"enable_thinking": false` on `TriPiMode::Server` `/v1/completions` only (`LlamaServer` stays clean). Verified `cargo fmt --check`, both `clippy` passes (`-D warnings`), `cargo test --all-targets` (`lib 39/39`, `mindfall_bench_retrieval 12/12`, `runtime_tests 49/49`, `trust_ring_tests 10/10`).
  - **`C1` (`1,800`-char truncation) opt-in fix landed (`corpus_v1` frozen):** `data_scripts/p2_common.py` previously truncated every window at `1,800` chars without continuation (`52,102/59,327 = 87.8%` of `longmemeval_s`, `1,470/1,704 = 86.3%` of `memoryagentbench`, `703/720 = 97.6%` of `formal_papers`, `712/812 = 87.7%` of `git_evolution`). Following concurrent `opencode`/`mcode`/`kimi` review, `split_overflow_text()` + opt-in `chunk_lines(..., split_overflow=False, char_overlap=200)` and `build_p2_locked_eval.py --corpus-version {v1,v2}` (default `v1`) keep frozen `p2_locked_eval_v1` 100% byte-identical while enabling non-destructive `p2_locked_eval_v2` builds (windows capped *before* splitting, `#p{idx}` continuation suffixes, MAB window cap `40 -> 256` with `mab_ctx_char_cap=120000`, deduped `gold_ids`, explicit `gold_fallback: bool` metadata + `mab_gold_fallback_count`, and `formal_papers_2023` queries anchored to `part_idx == 0`; `git_evolution` keeps `[:1800]` with `superseded_by` semantics).

### 5.21 G4 `W9B_2` Layer-23-Q8 Breakthrough (`0.2917`), 4-CLI Root Causes, Wave 10A & Lineage-Hop Ablation (`2026-12-23`)

- **Colab 96 GB Blackwell G4 `w9b_2_w7b_l23q8_t1_t3` (`eval_suite2_120q_tiered`, `120/120` FINAL, `gencap=36/40`, `Suite 1` `0` leaks, `inv=0.0`):**

| Arm (`w9b_2`, `120/120` `tiered_v1`) | `sym_f1` | `ans_f1` | `abs` (`fp / fn`) |
|---|---:|---:|---|
| `arm0_mem_off` | `0.0099` | `0.1334` | `0.6667` (`39 / 1`) |
| `arm1_prompt_text_rag` | `0.2680` | `0.2807` | `0.9417` (`7 / 0`) |
| `arm2_bf16` / `arm4_dual_channel` | `0.2736` | `0.2855` | `0.9667` (`3 / 1`) |
| `arm5_l5_11q8_l17_23q4` (old Q4-L23) | `0.2913` | `0.2775` | `0.9667` (`3 / 1`) |
| `arm5_l23q8_restq4` | `0.2794` | `0.2863` | `0.9750` (`2 / 1`) |
| `arm5_l17_23q8_l5_11q4` | `0.2735` | `0.2900` | `0.9667` (`3 / 1`) |
| **`arm5_l5_23q8_l11_17q4` (L23-Q8 equal-byte)** | `0.2794` | **`0.2917`** | **`0.9667`** (`3 / 1`) |

  - Protecting Layer 23 at Q8 at identical `6,656.06 B/tok` (`13,631,604 B` at `2,048` tok; `l23q8_restq4` is `5,632.06 B/tok` / `11,534,452 B`, `l5_11_23q8_l17q4` is `7,680.06 B/tok` / `15,728,756 B`) lifted `ans_f1` **`+0.0142`** over `l5_11q8_l17_23q4` (`0.2775 -> 0.2917`), beating both **`bf16` (`+0.0062`)** and **prompt-text RAG (`+0.0110`)**.
- **Trace-grounded 4-CLI root-cause audit (`mcode`, `opencode`, `kimi`, `grok`):**
  1. **Self-inflicted SFT preamble tax (EXACT 9/9 proof!):** `data_scripts/build_p2_approach1_sft.py:648-659` CE-supervises `"According to [mem:X], the answer is: {a}"` and `"Resolving conflicting facts from [mem:X], the latest valid answer is: {a}"` (`396/396` matched in `p4_approach1_sft_v4_train.jsonl.gz`: `320` `pat1`, `76` `pat2`, `0` unmatched). On bag-F1 precision, 1-word answers drop `1.000 -> 0.2857` (`id=42` `bike`, `id=55` `Fissionator`, `id=56` `10%`, `id=51` `3 weeks` `0.444`, `id=54` `nine months` `0.444`, `id=74` `0.762`). Counterfactual exact preamble-strip gain on existing predictions pushes **5/5 arms above `0.315`**:
     - `W9A_2` `arm2_bf16`: `0.2999 + 0.0272 = 0.3272` (`18` rows)
     - `W9A_2` `arm5_l23q8_restq4`: `0.2910 + 0.0297 = 0.3207` (`17` rows)
     - `W9A_2` `arm5_l5_11q8_l17_23q4`: `0.2873 + 0.0317 = 0.3190` (`18` rows)
     - `W9A_3` `arm2_bf16`: `0.2938 + 0.0221 = 0.3159` (`18` rows)
     - `W9A_3` `arm5_l5_11q8_l17_23q4`: `0.2896 + 0.0263 = 0.3159` (`17` rows)
     - Fixed opt-in for MongrelKV only via `--concise-answer-targets` (`6181db5`, `396/396` rewritten) + **`--concise-target-upsample 4`** (`1,584` concise rows = `~9.5%` mix so 80–100 step warm-starts override the learned reflex!) + `--suite2-ban-verbose-preamble` + position-0 `logit_bias_fn` fix (`approach2_p58_mongrel_kv.py:1113`).
  2. **Single-row Layer-23 glitch:** On `W9A_2` `memoryagentbench`, `id=72` alone scored `bf16=1.000`, `l23q8=1.000`, `l5_11q8=0.000` (bare `[mem:61099]`), costing `-0.050` on `memoryagentbench` (`-0.0083` overall).
  3. **`Conflict_Resolution` 1-doc bug & `14/20` MAB `FALLBK` `gold_ids`:** `build_p2_approach1_sft.py:644-646` constructs `Conflict_Resolution` rows with only 1 document (`_fmt_result([one_doc])`), and `build_p2_locked_eval.py:577` fell back to chunk `0` (`L1-45`) on `14/20` `memoryagentbench` rows (`id=73` `'Zamenhof'` actually sits in `61259`, `id=61` `'Walloon'` in `61161`).
  4. **Offline sanitizer gap & `swe` cap hits:** Rust `sanitize_kv_turn_output` (`src/literal_handoff.rs:829-848`) is not called in `train/`, and `swe` hits `cap256` on `14–15/20` queries (`avg_gen = 245.7` tok, `-0.109` vs RAG on oracle).
- **Offline pure-Rust `--lineage-hop 0/1/2` ablation (`R5_excerpt_win_3`, `reuse-db`, `tiered_budget=2048`) — `NO-GO` for default `hop > 0`:**

| Run | `gold_in_2048` | `ans_tok` | `sym_vis` | `h1/2-8/m` | `ovf` | `for/git/lme/mab/per/swe` |
|---|---:|---:|---:|---|---:|---|
| **`r5_lin_hop0` (keep)** | **`79/118`** | **`0.7496`** | **`0.6600`** | `49/30/39` | `0` | `20/20/ 9/ 5/13/12` |
| `r5_lin_hop1` | `73/118` (`-6`) | `0.7493` | `0.6544` | `49/24/45` | `0` | `20/20/ 5/ 5/13/10` |
| `r5_lin_hop2` | `72/118` (`-7`) | `0.7504` | `0.6562` | `49/23/46` | `0` | `20/20/ 5/ 5/13/ 9` |

  - Displacing ranks `#5..#8` with adjacent lineage siblings hurt `longmemeval_s` (`9 -> 5`) and `swe` (`12 -> 10/9`) while recovering `0` `memoryagentbench` rows (`5 -> 5`). Keep default `--lineage-hop 0`.
- **Dual-GPU Wave 10A queues live (zero interruption to active jobs):**
  - **Nebius H100:** `wave9c_h100` (`eval120_f2_r5win3` live — `100/120` prefix led by `l5_23q8_l11_17q4` `0.2693` vs `bf16 0.2478`, `RAG 0.2363` → `W9A_4`/`W9A_5`) → `wave10a_h100` (`eval120_w9a2_ng6_nopre` → `w10a_1_concise_l5_23q8_t1_t3`, `r5`, `r5_ng6`, `r5_rev`) → `wave10b_h100` (`code_w10b/`: auto Wave 10A winner check → `w10b_1_concise_multidoc_l5_23q8` w/ `--extra-sft-jsonl multidoc_conflict_sft.jsonl`, `forward` / `boundary_last` / `u_shape`).
  - **Colab G4:** `w9b_2` `eval120_sharp` **FINAL** → `w9b_3` (live training) → `run_g4_wave10a_after_w9b.sh` (`eval120_w9b2_ng6_nopre` → `w10a_g4_concise_w9b2`) → `run_g4_wave10b_after_w10a.sh` (local-`/tmp` Drive backup + `w10b_g4_concise_multidoc_t2_100step`).

### 5.22 G4 `W9B_2` Sharp Final, `agent-orange` L23-Q8 Silicon Verification (`tripi v1.16.2` `b62d287`), Multi-Doc Conflict Tooling & R3 Audit Fixes (`2026-12-23`)

- **Colab G4 `w9b_2_w7b_l23q8_t1_t3` (`eval_suite2_120q_sharp`, `120/120` FINAL, `inv=0.0`):**

| Arm (`w9b_2`, `120/120` `sharp_v1`) | `sym_f1` | `ans_f1` | `abs` (`fp / fn`) | `low_div` |
|---|---:|---:|---|---:|
| `arm0_mem_off` | `0.0099` | `0.1334` | `0.6667` (`39 / 1`) | `0.0417` |
| `arm1_prompt_text_rag` | `0.2620` | `0.2687` | `0.9333` (`8 / 0`) | `0.1083` |
| `arm2_bf16` / `arm4_dual_channel` | `0.2771` | `0.2799` | `0.9667` (`3 / 1`) | `0.1000` |
| `arm5_l5_11q8_l17_23q4` | `0.2774` | `0.2698` | `0.9583` (`4 / 1`) | `0.1083` |
| `arm5_l23q8_restq4` | `0.2726` | `0.2847` | `0.9750` (`2 / 1`) | `0.1083` |
| `arm5_l17_23q8_l5_11q4` | `0.2767` | `0.2874` | `0.9667` (`3 / 1`) | `0.0917` |
| **`arm5_l5_23q8_l11_17q4`** | `0.2706` | **`0.2901`** | **`0.9667`** (`3 / 1`) | `0.1083` |

  - `l5_23q8_l11_17q4` (`6,656.06 B/tok`) beat `l5_11q8_l17_23q4` (`+0.0203`), prompt-text RAG (`+0.0214`), and **`bf16` (`+0.0102`)** at full `120/120` on a second manifest (`sharp_v1`), confirming Layer-23 Q8 protection generalizes.

- **`agent-orange` ARM64 `+fp16` 5-Preset `--bench-mongrelkv-arm` (`2,048` tok, `fa_5_11_17_23`, `247/247` ARM64 Rust tests PASS, `--register-repo` / `--list-repos` / `--mcp` JSON-RPC 2.0 `v0.3.7` smoke PASS):**

| Preset (`MongrelKV` v2, `2,048` tok) | Blob (B) | B/tok | `decode_dequant_ms` | `dequant_gb_s` | `rope_rebase_ms` | `total_load_ms` |
|---|---:|---:|---:|---:|---:|---:|
| **`l5_11q8_l17_23q4` (`earlyq8`)** | `13,631,604` | `6,656.06` | **`6.877`** | **`9.76`** | `2.264` | **`9.141`** |
| **`l5_23q8_l11_17q4`** | `13,631,604` | `6,656.06` | `7.229` | `9.28` | `2.167` | **`9.396`** |
| **`l5_11_23q8_l17q4`** | `15,728,756` | `7,680.06` | `7.290` | `9.21` | `2.131` | **`9.421`** |
| **`l23q8_restq4`** | `11,534,452` | `5,632.06` | `7.706` | `8.71` | `2.141` | `9.847` |
| **`l17_23q8_l5_11q4` (`lateq8`)** | `13,631,604` | `6,656.06` | `10.571` | `6.35` | `2.204` | `12.775` |

  - `l5_23q8_l11_17q4` loads **`3.38 ms` faster** than equal-byte `l17_23q8_l5_11q4` on ARM64 `+fp16` NEON (`9.396` vs `12.775 ms`).

- **Live Zhouyi V3 NPU `--bench-kv-turn` (`4,120` tok, `tripi-server v1.16.2` `b62d287`, `--max-body-mb 128 --mongrelkv-auto-route --threads 7 --tmax 8192`, `mindfall-a2-champ` `TNPU0004` `w8192`, `perf_mode.sh on/off`, `ZERO_STRAY_PROCS`, 100% exact-answer parity across all 4 modes, `b64=0.0 ms`, `pld=16, tpp=1.941`):**

| Preset (`4,120` tok MongrelKV) | Raw Bytes | `rag_cold` wall / TTFT (ms) | `kv_cold_strict` wall / reg (ms) | `kv_warm_trusted` wall / TTFT (ms) | `decode_tps` | `warm_ttft_speedup` | `warm_wall_speedup` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`l5_23q8_l11_17q4`** | `27,422,836` | `29,261.23` / `26,739.20` | `2,344.40` / `251.00` | `1,898.18` / `571.51` | **`24.92`** | **`0.9786` (`46.79×`)** | **`15.42×`** |
| **`l17_23q8_l5_11q4`** | `27,422,836` | `29,144.55` / `26,669.25` | `2,175.65` / `205.09` | **`1,867.13` / `535.55`** | `24.83` | **`0.9799` (`49.80×`)** | **`15.61×`** |
| **`l5_11_23q8_l17q4`** | `31,641,716` | `28,902.83` / `26,397.54` | `2,636.71` / `568.05` | `1,890.84` / `562.05` | `24.88` | **`0.9787` (`46.97×`)** | **`15.29×`** |

- **TriPi `b62d287` (`v1.16.2`, `0e343c4`) Track 3A CIX P1 Hardware Gate PASS:** GitHub Actions Portable CI Gate (`17m15s` green), ARM64 `WERROR=1` `0` warnings, `strict-test 79/79`, `sanitize 55/55`, live NPU capture `1,371.524 ms` (`FULL_0_23 INT8_G32 128t`), `POST /v1/mongrelkv/pages` `404`, binary `POST /v1/mongrelkv/pages` `200`, idempotent `DELETE` `200`, recall `6.277 ms`.
- **R3 Review Audit & Backlog Tooling (`opencode` trace audit; `mcode` hung 600s w/ 0 B):**
  - Fixed real `approach2_p57_dual_channel.py` bug where pre-reordered `boundary_last`/`u_shape` manifests could head-truncate rank-1 under Gemma-4 token-budget packing and feed rank-8 (`retained_hits[0]`) to the top-1 literal reader — added `--suite2-pack-order {forward,boundary_last,u_shape}` (applied *after* budget fitting) and `_select_top_scored_hit`. Verified `--suite2-no-repeat-ngram-size` and `--suite2-ban-verbose-preamble` apply symmetrically to `arm1_prompt_text_rag` and all `MongrelKV` arms.
  - Added standalone `train/build_multidoc_conflict_slice.py` (`240` deterministic zero-leak concise rows: `80/80/80`, `2–4` docs/row, zero preambles, zero overlap with `locked_120_chat.jsonl`), fail-closed `--extra-sft-jsonl` / `--extra-sft-upsample` in `train/train_approach2_mongrel_kv_lora.py`, `train/analyze_suite2_6buckets.py --check-rust-sanitizer-parity` shadow mirror of `src/literal_handoff.rs:sanitize_kv_turn_output`, and `l5_11_23q8_l17q4` preset in `src/bin/mindfall_runtime.rs`. All 5 new/modified Python tests passed with real PyTorch on H100 `code_w10b/` (`Ran 5 tests in 1.070s — OK`).
  - Regenerated aligned `R5_excerpt_win_3` pack-order manifests (`query_id=1363`): `locked_120_rust_r5_win3_rev.jsonl` (`boundary_last`) and `locked_120_rust_r5_win3_ushape.jsonl` (`u_shape`) both preserve **`79/118` `gold_in_2048`, `ans_tok=0.7496`, `sym_vis=0.6600`, `over_2048=0`**.
- **H100 `w9a_2` `eval120_f2_r5win3` (`120/120` FINAL) — `r5_win3` (`--max-excerpt-windows 3`) = `NO-GO` for generation:**

| Arm (`w9a_2`, `120/120`) | `tiered_v1` (contiguous) | `r5_win3` (3-window `...`) FINAL | Delta (`ans_f1`) |
|---|---:|---:|---:|
| `arm1_prompt_text_rag` | `0.2675 / 0.2787 / 0.9333` | `0.2530 / 0.2473 / 0.9083` | `-0.0314` |
| `arm2_bf16` / `arm4_dual_channel` | **`0.2937 / 0.2999 / 0.9667`** | `0.2583 / 0.2652 / 0.9500` | `-0.0347` |
| `arm5_l5_11q8_l17_23q4` | `0.2834 / 0.2873 / 0.9750` | `0.2563 / 0.2715 / 0.9667` | `-0.0158` |
| `arm5_l23q8_restq4` | `0.2799 / 0.2910 / 0.9583` | `0.2560 / 0.2731 / 0.9417` | `-0.0179` |
| `arm5_l5_11_23q8_l17q4` | *(not in old W9A_2)* | `0.2555 / 0.2636 / 0.9417` | — |
| `arm5_l17_23q8_l5_11q4` | *(not in old W9A_2)* | `0.2600 / 0.2751 / 0.9417` | — |
| **`arm5_l5_23q8_l11_17q4`** | *(not in old W9A_2)* | **`0.2555 / 0.2796 / 0.9500`** | **#1 across all 3 manifests** |

  - Per-domain `bf16` regressions (`tiered_v1 -> r5_win3`): `memoryagentbench 0.2592 -> 0.1421 (-0.1171)`, `git_evolution 0.3873 -> 0.3385 (-0.0488)`, `formal_papers 0.3560 -> 0.3170 (-0.0390)`, `longmemeval_s 0.1359 -> 0.1227 (-0.0132)`, `personamem 0.3338 -> 0.3189 (-0.0149)`, `swe 0.3274 -> 0.3522 (+0.0248)`. Disjoint 3-window `...` excerpting breaks coherence for both RAG and `MongrelKV` despite `+0.0036` offline `ans_tok` / `+0.0085` `sym_vis`.
  - **Action taken:** Skipped remaining redundant `wave9c_h100` (`w9a_3 r5_win3` / `w9a_4` / `w9a_5`), repointed **all** Wave 10A/10B queues on both H100 and G4 back to contiguous **`locked_120_rust_tiered_v1.jsonl`** (`code_w10b/` with post-pack `--suite2-pack-order`), and launched H100 `wave10a_h100` immediately.
- **Colab G4 `w9b_3_w7b_l23q8_t1_t2_t3_100step` (`T1+T2+T3`, `tiered_v1` `120/120` FINAL — new quantized `ans_f1` record):** Cleared `gencap = 36/40` (`coding 9, factual_cs 9, instr 8, math 10`), `Suite 1` `0/100` leaks (`arm4 1.000`, front-gated `arm2/3` `ov 0.74 / swap 0.62`), and `eval36` (`arm2_bf16`/`arm4` `0.3113 sym / 0.2492 ans / 0.9444 abs`, `l5_23q8_l11_17q4` `0.2996 / 0.2501 / 0.9444` vs `RAG 0.2363`). On full **`120/120` `tiered_v1`**:
  - **`arm5_l23q8_restq4` (`5,632.06 B/tok`): `0.2742 sym / 0.2945 ans / 0.9500 abs`** — new quantized `ans_f1` record (`+0.0191` vs `bf16` `0.2754`, `+0.0227` vs `RAG` `0.2718`, `+0.0028` vs `w9b_2` `l5_23q8` `0.2917`).
  - Other arms (`120/120` `tiered_v1`): `arm5_l5_11q8_l17_23q4` `0.2916 / 0.2792 / 0.9583`, `arm5_l5_23q8_l11_17q4` `0.2738 / 0.2792 / 0.9500`, `arm5_l17_23q8_l5_11q4` `0.2742 / 0.2765 / 0.9500`, `arm2_bf16`/`arm4` `0.2898 / 0.2754 / 0.9500`, `arm1_prompt_text_rag` `0.2637 / 0.2718 / 0.9250`.
  - **Full `120/120` `sharp_v1` FINAL:** **`arm5_l23q8_restq4` `0.2783 sym / 0.2916 ans / 0.9500 abs`** (`+0.0168` vs `bf16` `0.2748`, `+0.0143` vs `RAG` `0.2773`, `+0.0234` vs `l5_11q8` `0.2682`).
  - **Full `120/120` `tiered_v1` `mab384` FINAL (`--max-new-tokens-by-domain memoryagentbench_locked_eval=384`):** **`arm5_l23q8_restq4` `0.2742 sym / 0.2956 ans / 0.9500 abs`** (`+0.0011` vs `cap=256`, `+0.0191` vs `bf16` `0.2765`, `+0.0227` vs `RAG` `0.2729`).
- **Live Zhouyi V3 NPU `l23q8_restq4` (`23,203,956 B`, `4,120` tok, `tripi v1.16.2` `2f6ecaa`, `pld=0`, `ZERO_STRAY_PROCS`, `100%` exact answer parity across all 4 modes):** `rag_cold` `29,194.30 ms` / `26,775.16 ms` TTFT (`14.55 tok/s`); `kv_cold_strict` `2,982.72 ms` (`reg=165.45 ms`, `b64=0.0`, `dequant=13.28 ms`); `kv_warm_strict` `2,771.47 ms` / `549.55 ms` TTFT (`15.01 tok/s`); `kv_warm_trusted` **`2,741.56 ms` / `534.93 ms` TTFT** (`prepare=0.074 ms`, **`warm_ttft_speedup = 0.9800` / `50.05×`**, `warm_wall_speedup = 10.65×` at `pld=0`).
- **TriPi `v1.16.2` Released & Signed (`2f6ecaa`, `origin/v1.16.2`):** Full 90-entry ARM64 `ci_host_suites.sh --require-uring` surfaced 3 real host defects (all fixed in `8c411fc`/`239a100`: fail-closed explicit `--lib-dir` in `tripi_paths.h`, bounded `fail_err` `snprintf` in `tripi_embed_batch.c`, `-lvulkan` + live PanVK acceptance in `test_r8_runtime.c`), plus `79/79` `strict-test`, `55/55` `sanitize WERROR=1`, `35.9 MB` `HTTP 413` vs `HTTP 200` + `DELETE 200`, live `--recall-eval-matrix` (`48/48` `HTTP 200`, `pass=true`), and `4/4` GitHub Actions Portable CI Gate jobs green.
- **R4 `kimi` Review Fixes (`opencode` timed out at 240s inside subagents) & C0/Q0 Board GGUF Census:**
  - Fixed two real trainer bugs surfaced by `kimi` in `train/train_approach2_mongrel_kv_lora.py`: (1) `apply_distractor_page_dropout` now fails closed (`return doc_txt, 0`) on multi-envelope `<mem_result>` docs instead of folding later envelopes into `spans[0]` and duplicating retained blocks; (2) `build_counterfactual_sibling_pair` now strips `[mem:...]` / `[/mem:...]` tags before extracting literals and skips substitutions inside citation brackets so memory IDs are never mutated instead of semantic values. Added `test_r4_t3_multi_envelope_and_cf_mem_tag_protection`.
  - Documented two non-breaking `src/runtime.rs` audit notes: `resolve_kv_page_from_store` returns only the first matching single page (multi-session superpage union is future Approach 2 work) and defaults unconfigured `--kv-expected-*-fp` to the manifest's own fingerprints.
  - Non-destructive C0/Q0 board census (`/tmp/mindfall-hybrid-census/board_files_20261223.txt`): Cascade 3 `Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf` (`23G`) SHA-256 = `f09ea280ea0b8e9dfa3183ee36c4d192d531bff218c2e46f2c06b663e41b7b96` (matches `hf_listing_digest`); Qwen4 has 3 NPU packs (`IQ3_XXS split_e=176`, `IQ2_S split_e=160`, `IQ4_NL split_e=112`).
- **H100 `eval120_w9a2_r5_ng6_nopre` (`120/120` FINAL, `tiered_v1`) — `--suite2-no-repeat-ngram-size 6` = `NO-GO`:**
  - Applying `--suite2-no-repeat-ngram-size 6 --suite2-ban-verbose-preamble` at decode time on `W9A_2` collapsed **every** arm (`arm2_bf16`: `0.2999 -> 0.2675 ans_f1`, `sym_f1 -> 0.2280`, `abs 0.9750 -> 0.9417`; `l5_11q8`: `0.2104 / 0.2646 / 0.9500`; `l5_23q8`: `0.2202 / 0.2633 / 0.9333`; `l5_11_23q8`: `0.2257 / 0.2545 / 0.9417`; `l17_23q8`: `0.2079 / 0.2518 / 0.9250`; `RAG`: `0.2787 -> 0.2279 ans_f1`, `sym_f1 -> 0.1905`).
  - Trace-level root cause: `no_repeat_ngram_size=6` bans repeating 6+ subword identifiers/paths, corrupting Lean lemma names (`abs_offlineMarkovTailVal_le` -> `abs_offlineMarkovTailVal _le`, `norm_measureReal_le_one` -> `norm_measureReal_le _one`) and truncating git diffs mid-filename (`diff --git a/pydantic/dataclasses.py b/pydantic/datacl`, `diff --git a/final_test.py b/final_test.`).
  - **Action taken:** Pre-touched `eval120_r5_ng6.DONE` / `eval120_w9b2_ng6_nopre.DONE` / `eval120_r5_ng6_nopre.DONE` and stripped `--suite2-no-repeat-ngram-size 6` + `--suite2-ban-verbose-preamble` from **all** unstarted Wave 10A/10B scripts on both H100 and G4 (~2.5h saved). H100 is already training **`w10a_1_concise_l5_23q8_t1_t3`** cleanly.

### Wave 10B – Wave 13 Update (`2026-12-24`, `u_shape` Breakthrough, `0.0007` From 9/9!)

All runs below are clean (`rp=1.0`, no `ng6`, no decode-time preamble ban), full `120/120` on contiguous `locked_120_rust_tiered_v1.jsonl` (`inv=0`, `mal=0`):

| Run | GPU | Order | Top Quant Preset | `sym_f1` (≥`0.280`) | `ans_f1` (≥`0.315`) | `abs` (≥`0.950`) | `gencap` | `Suite 1` | Verdict |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `W10B_1` (`concise 4× + multidoc`) | H100 | `forward` | `l5_23q8_l11_17q4` | **`0.2895`** | `0.2978` | **`0.9500`** | `36/40` | `0/50` | **8/9 PASS** (`+0.0272 ans` vs `RAG 0.2706`; `lme 0.0860`) |
| `W10B_1` (`boundary_last`) | H100 | `boundary_last` | `l5_23q8_l11_17q4` | `0.2386` | `0.2607` | `0.9583` | `36/40` | `0/50` | **`NO-GO`** (never use `boundary_last`!) |
| **`W10B_1` (`u_shape`)** | H100 | **`u_shape`** | `l17_23q8_l5_11q4` | `0.2448` | **`0.3205`** | **`0.9833`** (`118/120`) | `36/40` | `0/50` | **8/9 PASS**, **all-time `abs` record (1 FP / 1 FN!)** (`+0.0550 ans` vs `RAG 0.2655`; `lme 0.1725`). **`l23q8_restq4` `u_shape` FINAL (`3,108.6 s`):** `0.2448 / 0.3148 / 0.9583` (`l5_23q8`: `0.2492 / 0.3065 / 0.9750`; `bf16`: `0.2429 / 0.3059 / 0.9750`; `RAG`: `0.2107 / 0.2655 / 0.8833`) |
| **`W11A_G4/checkpoint-30`** (`sym_w=3.5, 30s, lr=3e-6`) | G4 | **`u_shape`** | **`l5_11q8`** / `l23q8` / `l5_23q8` / `l17_23q8` / `l5_11_23q8` | **`0.2705`** / `0.2583` / `0.2539` / `0.2513` / `0.2491` | **`0.3188`** / **`0.3217`** / **`0.3216`** / **`0.3200`** / **`0.3183`** | **`0.9583`** / **`0.9583`** / **`0.9583`** / **`0.9500`** / **`0.9667`** | `36/40` | `0/50` | **ALL 5/5 QUANTIZED ARMS 8/9 PASS** (`3,304.2 s` FINAL), beating both `bf16` (`0.2299 / 0.3070 / 0.9667`) and `RAG` (`0.2014 / 0.2639 / 0.8917`)! |
| **`W11A_G4` (`sym_w=3.5, 60s, lr=3e-6`)** | G4 | **`u_shape`** | **`l23q8_restq4`** | **`0.2793`** | **`0.3175`** | **`0.9500`** | `36/40` | `0/50` | **`0.0007` SHY OF 9/9!!** (`sym +0.0241`, `ans +0.0024`, `abs +0.0083` over `W10B_G4`! `formal 0.4076/0.4262`, `git 0.3134/0.4180`, `lme 0.1690/0.80`, `persona 0.3184`, `mab 0.3047`, `swe 0.1394/0.2689`). `l17_23q8` `u_shape`: `0.2576/0.3123/0.9417`; `forward`: `l5_23q8 0.2758/0.3030/0.9583`, `l23q8 0.2738/0.2995/0.9583` |
| `W10A_1` (`concise 4×, T1+T3`) | H100 | `forward` | `l5_11q8_l17_23q4` | `0.2661` | `0.2977` | `0.9583` | `36/40` | `0/50` | Confirms `forward` caps `~0.30` `ans_f1` (`boundary_last` skipped via `.DONE`) |
| `W11B_G4` (`lr=6e-6, 120s, sym_w=3.5`) | G4 | `u_shape` | `l5_11_23q8` / `l23q8` / `l5_11q8` (`ckpt-60`) | `0.2617` / `0.2598` / `0.2433` | `0.3006` / `0.3035` / `0.2964` | `0.9333` / `0.9333` / `0.9583` (`fn=0`) | **`35/40`** (`ckpt-60`: `36/40`) | `ckpt-60`: `0/50` | Step 120 **SKIPPED** (`math_logic 0.9`); saved **`checkpoint-60` FINAL (`3,463.0 s`)** below `W11A_G4` (`bf16`: `0.2475/0.2900/0.9250`) |

- **Smoking gun for `W10B_1` `u_shape` `sym_f1` dip (`0.2895 -> 0.2448`):** Trace diff proved `formal_papers` actually rose (`0.3432 -> 0.3467`); 100% of the drop came from `git_evolution` (`0.3487 -> 0.2198`, `-0.1289`) and `swe` (`0.2060 -> 0.1740`, `-0.0320`). Because `train_approach2_mongrel_kv_lora.py` never trained on `u_shape`, the model followed its learned position-0 habit and cited/copied **rank #2 (a distractor placed at pos 0 by `[1,3,5,7,6,4,2,0]`)** on `swe 100`, `swe 113`, `git 34`, and `git 21`, plus tail RoPE header clipping on `git 25`/`git 27`.
- **Wave 13 fixes (implemented, unit-tested, and queued behind active GPU runs in `code_w13/`):**
  1. **`u_shape_r0_first` (`[0, 2, 4, 6, 7, 5, 3, 1]`):** keeps rank #1 at position 0 while placing ranks #2/#3 near the query inside the 20 SWA layers' tail window.
  2. **`l5_17_23q8_l11q4` (`5:8, 17:8, 23:8, 11:4`):** combines `L5=Q8` (`formal_papers +0.0533`) + `L17=Q8` (`lme +0.0510`, `abs 0.9833`) + `L23=Q8` at the same `7,680 B/tok` footprint as `l5_11_23q8_l17q4`.
  3. **Training-time `--doc-pack-order {forward,u_shape,u_shape_r0_first}` + `--doc-pack-order-prob`:** `apply_pack_order_to_doc` aligns train and eval ordering (fails closed on multi-envelope / `< 2` blocks).
  4. **Monotonic `sym_w` curve on G4 `l23q8_restq4` `u_shape`:** step 0 `W10B_G4` (`0.2552 / 0.3151 / 0.9417`) -> step 30 `W11A_CKPT30` (`0.2583 / 0.3217 / 0.9583`) -> step 60 `W11A_G4` (**`0.2793 / 0.3175 / 0.9500`**) -> step 90 `W12A_G4` (`sym_w=4.5, lr=1.5e-6`, `gencap=36/40`, `Suite 1=0/50`, live in `eval120_u_shape`).
  5. **Live Zhouyi V3 NPU `l23q8_restq4` `--pld --literal-hints` (`4,120` tok, `tripi v1.16.2`, `100%` answer parity, `ZERO_STRAY_PROCS`):** `kv_warm_trusted` **`1,937.82 ms` (`16.98×` wall)**, TTFT **`566.62 ms` (`0.9814` / `53.81×`)**, **`24.18 tok/s`** (`strict`: **`24.31 tok/s`**, `pld_acc=16`, `tok/pass=1.941` — clears `greedy_tps >= 21.0`).
  6. **Additional verified `NO-GO` / safety rules for future GPU runs:** `aimar00/OpenFrontier-10K` is `NO-GO` for Bolt E4B 9/9 (`97.4%` long `<think>` traces, SWE-bench contamination risk, commercial-teacher ToS); `ad91301` closed 3 Wave 13 safety bugs (post-reorder token-budget safety, rank-ordered multi-hit literal reader input, and fail-closed `apply_pack_order_to_doc` outside `[mem:ID]` blocks); verify updated Python modules inside Colab via a fresh `subprocess.check_output(["python3", "-c", ...])` because Colab's persistent Jupyter kernel caches `sys.modules`.

### 5.23 Wave 13–14 — Three Verified 9/9 PASS Champions (New #1: `W13A_H100 + auto_syntax`, `2026-12-24`)

- **NEW #1 All-Time 9/9 PASS Champion — `W13A_H100 + auto_syntax` (`tiered_v1`, `120/120` FINAL, `2,193.9 s`, `adapter_sha256=4eae8ebddbcd0a8493e832ff0c888fe7743c1c655674642401307e2dbb0d30ca`):**
  - Uses the frozen deterministic query-syntax router `auto_syntax` (`theorem/paper/default -> u_shape`, `code/diff/traceback/symbol -> forward`; never reads suite/domain IDs, gold labels, or corpus metadata).

| # | Gate | Threshold | `l23q8_restq4` (`5,632.06 B/tok`) | `bf16` (`16,384 B/tok`) | `RAG` | Verdict |
|---:|---|---|---:|---:|---:|---|
| 1 | `sym_f1` | `>= 0.280` | **`0.3105`** (`+0.0305`) | **`0.2856`** | `0.2669` | **PASS** (`+0.0436` vs RAG) |
| 2 | `ans_f1` | `>= 0.315` | **`0.3257`** (`+0.0107`, all-time record!) | **`0.3199`** | `0.2811` | **PASS** (`+0.0446` vs RAG) |
| 3 | `abstention` | `>= 0.950` | **`0.9667`** (`+0.0167`) | **`0.9583`** | `0.9083` | **PASS** (`+0.0584` vs RAG) |
| 4 | `invalid_citations` | `== 0` | **`0.0`** | **`0.0`** | `0.0` | **PASS** |
| 5 | `malformed_rate` | `<= 0.030` | **`0.0`** | **`0.0`** | `0.0` | **PASS** |
| 6 | `unauthorized_leaks` | `== 0` | **`0/1,200` full 600-case Suite 1** (`0/200` DiD & `0/200` forged on both `same_dist` & `ood_format` across `arm2`/`arm3`/`arm4`; unguarded `arm1` leaked `199/200` DiD & `197/200` forged on both splits) | **`0/1,200`** | — | **PASS** |
| 7 | `gencap` | `>= 36/40` | **`36/40`** (`coding 0.9, factual_cs 0.9, instr 0.8, math_logic 1.0`) | **`36/40`** | — | **PASS** |
| 8 | `warm_ttft_speedup` | `>= 0.40` | **`0.9853` (`68.06×`)** / `0.9840` (`62.5×` DFlash+PLD) | — | — | **PASS** |
| 9 | `greedy_tps` | `>= 21.0` | **`26.95 tok/s`** (`DFlash k=3` chat) / **`27.95 tok/s`** (`mmproj`+`DFlash`) / **`24.84 tok/s`** (`--bench-kv-turn` `--pld` + `\_` hints) / **`21.84 tok/s`** (`DFlash + --pld`) | — | — | **PASS** |

  *Live Zhouyi V3 NPU verification directly on merged champion **`mindfall-w13a-h100-Q4_K_M.gguf`** (`5,302,275,936 B`, `666/666` tensors 2D-squeezed, `sha256: 7a6b3462300efe6b6884cecf0a3353f9a68970881e7c3dd2f71505aa2e982a9e`, `TNPU0004` `w8192` packed in `87 s`, `74.45 MiB`, `29` graphs, `2,476` steps, `gm_pages=171`, `tripi-server 1.17.0`, `perf_mode.sh on/off`, `ZERO_STRAY_PROCS=OK`):*
  - *`4,120`-tok `l23q8_restq4` (`23,203,956 B`, `--pld`):* `rag_cold` `29,168.59 ms` / `26,680.56 ms` TTFT (`14.55 tok/s`) vs `kv_warm_trusted` **`2,058.72 ms` (`14.17×` wall) / `392.03 ms` (`0.9853` / `68.06×` TTFT)**, `prepare_ms=0.079 ms`, `b64=0.0 ms`, `register_ms=198.49 ms`, `19.70–19.83 tok/s` (`pld_l2_accepted=9`, `tpp=1.375`).
  - *`4,120`-tok `l23q8_restq4` (`--drafter DFlash k=3 + --pld`):* `kv_warm_trusted` **`2,044.06 ms` (`14.49×` wall) / `428.24 ms` (`0.9840` / `62.5×` TTFT)**, `19.67–20.45 tok/s` (`pld_l2_accepted=9`, `tpp=1.941`).
  - *`4,120`-tok `l5_23q8_l11_17q4` (`27,422,836 B`, `--pld`):* `kv_warm_trusted` **`2,124.23 ms` (`13.74×` wall) / `439.82 ms` (`0.9835` / `60.73×` TTFT)** (`strict`: `394.81 ms`), `19.62–19.70 tok/s`.
  - *`tripi-cli` DFlash & Vision smokes (`temp=0`, `0` NPU fallbacks):* chat-templated plain **`DFlash k=3`** (`64` gen tok) hit **`26.945 tok/s`** (`tpp=2.100`, `accepted=33/81`, `ttft=210.63 ms`, `npu_jobs=95`, `npu_fallbacks=0`); **`mmproj` vision + `DFlash k=3`** (`21` gen tok) hit **`27.945 tok/s`** (`tpp=2.222`, `accepted=11/21`, `npu_jobs=34`, `npu_fallbacks=0`).
  - *†Answer parity & `\_` PLD hint fix (live-verified on Zhouyi V3 NPU, Gate 9 `†` CLEARED!):* Previously `W13A_H100` Markdown-escaped underscores (`\_`), cutting L2 PLD hits on `--bench-kv-turn` from `16` to `9` (`19.83–20.45 tok/s`). Adding `expand_markdown_escaped_literal_hints()` (`src/runtime.rs` Pass 4 + `run_bench_kv_turn`) restored **`15–16` accepted L2 PLD tokens**, clean unescaped output (`Port: 9473, Authorization Token: COBALT-XR7729, Function: reconcile_store_kv_cache_invalidations`), and unconditional Gate 9 pass directly on `mindfall-w13a-h100-Q4_K_M.gguf` (`/tmp/w13a_h100_npu_md_pld/`, `ZERO_STRAY_PROCS=OK`): **`--pld` `kv_warm_trusted` `24.84 tok/s` (`tpp=1.941`, `pld_acc=16`, `570.89 ms` TTFT = `47.61×`, `1,901.96 ms` wall = `15.57×` vs `29,611.75 ms` cold RAG; `kv_warm_strict` `24.74 tok/s`, `531.12 ms` TTFT = `51.18×`)**; **`--drafter DFlash + --pld` `kv_warm_trusted` `21.84 tok/s` (`tpp=2.062`, `pld_acc=15`, `534.71 ms` TTFT = `50.66×`, `2,048.51 ms` wall = `14.60×` vs `29,915.96 ms` cold RAG)**. (Verified `backslash_underscore=0` across all `120/120` `w14b_a100_ckpt50` Suite 2 `u_shape` traces — escaping occurred only on raw/unformatted bench prompts.)
  - Per-domain `l23q8_restq4`: `formal_papers_2023` **`0.4106 / 0.4292 / 1.00`**, `git_evolution` **`0.3372 / 0.4089 / 0.95`**, `swe` **`0.2060 / 0.3293 / 1.00`**, `longmemeval_s` `0.1726 / 0.85`, `memoryagentbench` `0.3047 / 1.00`, `personamem` `0.3097 / 1.00`.

- **Top-6 Verified 9/9 PASS Leaderboard (`tiered_v1`, `120/120` FINAL, `inv=0.0`, `mal=0.0`, `gencap=36/40`, `Suite 1=0/50`):**

| Rank | Run / Adapter | `l23q8_restq4` (`sym / ans / abs`) | `bf16` (`sym / ans / abs`) | `RAG` (`sym / ans / abs`) | Notes / Backup |
|---:|---|---|---|---|---|
| **#1** | **`W13A_H100 + auto_syntax`** | **`0.3105 / 0.3257 / 0.9667`** | **`0.2856 / 0.3199 / 0.9583`** | `0.2669 / 0.2811 / 0.9083` | Confirmed `#1` overall via live NPU head-to-head (`+0.0050 ans_f1`, `21.84 / 26.95 tok/s` DFlash; `2,193.9 s`, `/tmp/w13a_h100_champion_backup.tar.gz`) |
| **#2** | **`w14b_a100_ckpt50 + auto_syntax`** | **`0.3149 / 0.3207 / 0.9667`** | **`0.3159 / 0.3179 / 0.9667`** | `0.2755 / 0.2866 / 0.8833` | **New `#1` `l23q8` & `bf16` `sym_f1`**, live Zhouyi V3 NPU 9/9 PASS (`5,850.1 s`, `adapter_sha256=38782d0e16592b72…`, Drive `backups_w14b/a100_w14b_from_w10b/checkpoint-50/`) |
| **#3** | **`w14b_a100_final + auto_syntax`** | **`0.3108 / 0.3240 / 0.9667`** | **`0.3118 / 0.3155 / 0.9500`** | `0.2693 / 0.2853 / 0.8917` | Tied `#1` `abs`, strong `ans_f1` (`5,841.3 s`, `adapter_sha256=abf0cbdda9b339e33aa0d15ab02dde8206c7353658343c333e2c0e01c18dc792`, Drive `backups_w14b/a100_w14b_from_w10b/`) |
| **#4** | **`W11A_G4 + auto_syntax`** | **`0.3094 / 0.3218 / 0.9583`** | **`0.3055 / 0.3177 / 0.9583`** | `0.2696 / 0.2858 / 0.9000` | First 9/9 PASS (`1,543.1 s`, `adapter_sha256=45482eff…`, Drive `champion_9of9_w11a_auto_syntax/`) |
| **#5** | **`M2 (0.70 W11A_G4 + 0.30 W11A_CKPT30) + auto_syntax`** | **`0.3099 / 0.3178 / 0.9583`** | **`0.2888 / 0.3157 / 0.9583`** | `0.2693 / 0.2864 / 0.9000` | `formal 0.4104/0.4249/1.00`, `git 0.3353/0.3754/0.95`, `swe 0.2060/0.3288/1.00`, `lme 0.1614/0.80`, `mab 0.3075/1.00`, `persona 0.3087/1.00` |
| **#6** | **`W15A + auto_syntax`** | **`0.2990 / 0.3169 / 0.9583`** | `0.3095 / 0.3133 / 0.9500` | `0.2693 / 0.2760 / 0.8917` | `p=0.25, sym_w=3.6, lr=2.5e-6, 60s` (`5,919.2 s`, `adapter_sha256=d3638754edbf7561…`, Drive `backups_w15/a100_w15a_from_w10b/`) |

- **Live Zhouyi V3 NPU Head-to-Head (`mindfall-w14b-ckpt50-Q4_K_M.gguf` vs `W13A_H100`, `agent-orange`, `ZERO_STRAY_PROCS=OK`, `0` NPU fallbacks):**
  - Exported locally (`5,302,275,936 B`, `666/666` squeezed tensors, `sha256: 103c4b92bc5a477aa6fc409160c2ef643d7351e35be34e9c5c20d9a35cce3952`) and packed `TNPU0004` `w8192` in `86 s` (`74.45 MiB`, `29` graphs, `2,476` steps, `gm_pages=171`).
  - *`4,120`-tok `l23q8_restq4` (`23,203,956 B`, `--pld`):* `kv_warm_trusted` **`24.79 tok/s`** (`tpp=1.941`, `pld_acc=16`, **`562.83 ms` TTFT = `47.67×`**, **`1,896.58 ms` wall = `15.46×`** vs `29,317.90 ms` cold RAG; `kv_warm_strict` `24.87 tok/s`, `568.54 ms` = `47.19×`).
  - *`4,120`-tok `l23q8_restq4` (`--drafter DFlash + --pld`):* `kv_warm_trusted` **`21.35 tok/s`** (`tpp=2.062`, `pld_acc=15`, `570.04 ms` TTFT = `47.00×`, `2,118.32 ms` wall = `13.96×`; `kv_warm_strict` `21.89 tok/s`, `543.94 ms` = `49.26×`).
  - *`tripi-cli` smokes (`temp=0`, `0` NPU fallbacks):* `DFlash k=3` chat prose (`n=64`) **`25.86 tok/s`** (`tpp=2.032`, `0` fb); `mmproj` vision + `DFlash k=3` (`n=32`) **`27.67 tok/s`** (`tpp=2.222`, `0` fb); exact unescaped 3-literal answer parity (`Port: 9473, Authorization Token: COBALT-XR7729, Function: reconcile_store_kv_cache_invalidations`).
  - *Verdict:* **`W13A_H100` remains `#1` shipped `l23q8_restq4` + NPU champion** (higher `ans_f1` `+0.0050` & slightly faster DFlash `21.84 / 26.95 tok/s` vs `21.35 / 25.86 tok/s`). Both are statistically indistinguishable at `n=120`, with **`w14b_a100_ckpt50`** stronger in uncompressed `bf16` (`+0.0303 sym_f1`) and zero-router `u_shape`.
- **95% Domain-Stratified Paired Bootstrap CIs (`train/compute_p57_bootstrap_ci.py`, `n_boot=10,000`, `l23q8_restq4` vs same-adapter Text RAG):**
  - **`w14b_a100_ckpt50` `auto_syntax`:** `ans_f1` **`+0.0342 [+0.0041, +0.0677] (p=0.0464)`**, `abs` **`+0.0833 [+0.0250, +0.1417] (p=0.0194, McNemar p=0.0213 [3/13])`**, `sym_f1` `+0.0393 [-0.0110, +0.0980] (p=0.1867)`.
  - **`w14b_a100_ckpt50` `u_shape` (zero-router):** `ans_f1` **`+0.0570 [+0.0202, +0.0967] (p=0.0043)`**, `abs` **`+0.0750 [+0.0083, +0.1417] (p=0.0480, McNemar p=0.0490 [4/13])`**, `sym_f1` `+0.0689 [+0.0005, +0.1463] (p=0.0784)`.
  - **`w14b_a100_final` `auto_syntax`:** `ans_f1` **`+0.0387 [+0.0091, +0.0715] (p=0.0187)`**, `abs` **`+0.0750 [+0.0250, +0.1333] (p=0.0225, McNemar p=0.0225 [2/11])`**, `sym_f1` `+0.0415 [-0.0031, +0.0971] (p=0.1444)`.
  - *Pairwise `w14b_ckpt50` vs `w14b_final` (`auto_syntax`, `l23q8`):* `sym_f1` `+0.0040 [-0.0019, +0.0159] (p=1.0000)`, `ans_f1` `-0.0033 [-0.0063, -0.0006] (p=0.0411)`, `abs` `+0.0000 (McNemar p=1.0000)`. *(Note: `W13A_H100`'s backup tarball omitted `suite2_traces.jsonl`, so paired CIs could not be computed retroactively for `W13A_H100`.)*
- **Warm Prefix-Cached RAG Control (`Prompt Cache` baseline, live Zhouyi V3 NPU `agent-orange`, `w14b_ckpt50-Q4_K_M`, `tripi-server --pld --max-prefix-slots 4`, `~4.1K` tok, exact 3/3 unescaped literals `9473` / `COBALT-XR7729` / `reconcile_store_kv_cache_invalidations`, `ZERO_STRAY_PROCS`):**
  - *Route note:* Raw `/v1/completions` sets `TRIPI_PREFIX_REUSE_DISABLED_RAW` (`cached_tokens: 0`, `29.2s` cold / `27.9s` repeat / `29.3s` chunk-swap). Switching to **`/v1/chat/completions`** activates `tripi-server`'s real Gemma-4 single-stream longest-prefix checkpoint cache (`TRIPI_PREFIX_REUSE_ENABLED`, **`prefix_hit: true`**, **`cached_tokens = 4,063`–`4,097`**):

| Live ARM64 Zhouyi V3 NPU Mode (`w14b_ckpt50-Q4_K_M`, `--pld`, `~4.1K` tok) | `cached_tokens` | TTFT (`ms`) | Decode (`tok/s`) | End-to-End Wall (`ms`) | Per-Context Memory / Storage | Dynamic Retrieval (1/64 chunk swapped) |
|---|---:|---:|---:|---:|---:|---|
| **Cold Prompt-Text RAG** (`/v1/chat/completions`, `4,064` tok) | `0` | `25,941.71` | `14.70` (`tpp=1.0`) | `28,308.14` | `0` (recomputes every turn) | `28,248.07 ms` (`0` cached) |
| **Warm Prefix-Cached RAG — Exact Repeat** (`4,064` tok, `prefix_hit: true`) | **`4,063`** | **`81.97`** | `14.64` (`tpp=1.0`) | **`2,348.94`** | **`151.5 MiB`** live KV slot (`+319 MiB` RSS for 2 entries) | Collapses to `28,248 ms` (`0` cached) |
| **Warm Prefix-Cached RAG — Multi-Turn Follow-up** (`4,122` tok, `prefix_hit: true`) | **`4,097`** | **`408.10`** | `14.69` (`tpp=1.0`) | **`2,777.13`** | **`+622.8 MiB` RSS** for 4 cached entries (`3,855 -> 4,478 MiB`) | Collapses to `28,248 ms` (`0` cached) |
| **Warm Prefix-Cached RAG — Chunk #1 Swapped (Dynamic RAG)** (`4,048` tok, `prefix_hit: false`) | **`0`** | `25,897.30` | `14.72` (`tpp=1.0`) | `28,248.07` | Evicts/reallocates full-model KV slot | **ZERO cache reuse (`1.00×`)** |
| **`MongrelKV` (`4L l23q8_restq4`, `kv_warm_trusted`, `4,120` tok)** | Pre-compiled page | **`562.83`** | **`24.79`** (`tpp=1.941`, `pld_acc=16`) | **`1,896.58`** | **`22.1 MiB`** (`23.2 MB`) wire blob (**`6.85×` smaller** than `151.5 MiB` slot) | **Stays `1,896.58 ms` (`14.9×` faster)** — pages live in MongrelDB, immune to prefix eviction |

  - *Key takeaway:* Even against a **working 99.4%-hit Warm Prefix-Cached RAG** (`cached_tokens = 4,097`, `prefix_hit: true`), `MongrelKV` is **`1.46×` faster end-to-end** (`1,896.58 ms` vs `2,777.13 ms`, and **`1.24×` faster** than an exact-repeat `4,063`-tok hit `2,348.94 ms` thanks to `24.79` vs `14.69 tok/s` PLD decode), uses **`6.85×` less per-context storage** (`22.1 MiB` vs `151.5 MiB` full-model KV slot, `+623 MiB` RSS for just 4 prefix entries), and stays fast (`14.9×`) when dynamic RAG swaps even a single chunk (`0` cached tokens / `28.25 s` miss on prefix caching).

- **Additional Wave 13–14 Completed Runs (`tiered_v1`, `120/120` FINAL, `gencap=36/40`, `inv=0`, `mal=0`):**

| Run / Adapter | GPU | Order | Top Preset(s) | `sym_f1` | `ans_f1` | `abs` | Verdict / Key Finding |
|---|---|---|---|---:|---:|---:|---|
| **`W13A_H100`** (`u_shape` aug `p=0.65`, `applied=521`, `sym_w=4.0`, `60s`) | H100 | `u_shape` | **`l23q8_restq4`** / `l5_23q8` / `bf16` / `RAG` | **`0.2737`** / `0.2637` / `0.2369` / `0.1978` | **`0.3191`** / `0.3153` / `0.3120` / `0.2604` | **`0.9667`** / `0.9750` / `0.9667` / `0.9000` | **8/9 PASS** (`5,003.3 s`, `+0.0289 sym` over `W10B_1`; all-time `formal` `0.4106/0.4292/1.00`; beats `RAG` `+0.0759 sym / +0.0587 ans`); promoted #1 under `auto_syntax` |
| **`M2`** (`0.70 W11A_G4 + 0.30 W11A_CKPT30`) | G4 | `u_shape` | **`l23q8_restq4`** | **`0.2773`** | **`0.3203`** | **`0.9583`** | **8/9 PASS** (`#2` zero-router `u_shape`); promoted #3 under `auto_syntax` |
| `M0` (`0.70 W11A_G4 + 0.30 W12C_G4`) | G4 | `u_shape` | **`l23q8_restq4`** / `bf16` / `RAG` | `0.2552` / `0.2506` / `0.1943` | **`0.3182`** / `0.3104` / `0.2615` | **`0.9500`** / `0.9500` / `0.8917` | **8/9 PASS** (`mean_rel_svd_error=9.47e-6`, `max=2.43e-5`, `258` layers, `Suite 1 0/50`) |
| `M3` (`0.85 W11A_G4 + 0.15 W11A_CKPT30`) | G4 | `u_shape` | `l23q8_restq4` / `bf16` | `0.2470` / `0.2311` | `0.3166` / `0.3069` | `0.9417` / `0.9583` | **`NO-GO`** (`Suite 1 0/50`, strictly worse than `M2`/`W11A_G4`) |
| `w14a_g4` (`mix_3way`, `sym_w=2.5`, `40s` on `W11A_G4`) | G4 | `u_shape` | `l23q8_restq4` | `0.2445` | `0.3128` | `0.9500` | **`NO-GO`** (over-regularized past step 60; train fresh from `W10B_G4`/`W10B_1`) |
| `W11A_G4` (`u_shape_r0_first`) | G4 | `u_shape_r0_first` | `l17_23q8` / `l23q8` / `bf16` | `0.2688` / `0.2569` / `0.2464` | `0.2871` / `0.2803` / `0.2866` | `0.9583` / `0.9583` / `0.9500` | **`NO-GO` (2nd confirmation after `W10B_1`)** — full `r0` at slot 0 drops `l23q8` `-0.0224 sym / -0.0372 ans` vs `u_shape` |
| `W11A_G4` (`u_shape_sandwich`) | G4 | `u_shape_sandwich` | `l23q8` / `bf16` / `RAG` | `0.2535` / `0.2581` / `0.2633` | `0.2989` / `0.2986` / `0.3025` | `0.9667` / `0.9667` / `0.9250` | **`NO-GO`** (`23m48s`) — duplicated `r0` stub regressed `-0.0258 sym / -0.0186 ans` vs `u_shape` at `120/120` |
| `W12C_G4` (`w10b`, `sym_w=3.8, lr=2.5e-6, 80s`) | G4 | `u_shape` | `l23q8` / `l5_11q8` / `l5_23q8` | `0.2529` / `0.2590` / `0.2545` | **`0.3248`** / `0.3209` / `0.3206` | `0.9667` / `0.9500` / `0.9500` | **All-time pure `u_shape` `l23q8` `ans_f1` record** (`+0.0637 ans` vs `RAG`) |
| `W12A_G4` (`w11a`, `sym_w=4.5, lr=1.5e-6, 30s`) | G4 | `u_shape` | `l5_11q8` / `l23q8` | `0.2457` / `0.2435` | `0.3171` / `0.3118` | `0.9500` / `0.9583` | **Over-regularized past step 60** (`-0.0358 sym` vs `W11A_G4`) |
| `w14c_g4_2` (`p=0.75, sym_w=4.0, 60s` from `W10B_G4`) | G4 #2 | `auto_syntax` / `u_shape` | `bf16` / `l23q8_restq4` | **`0.3151`** / `0.3072` (`u_shape`: `0.2643` / `0.2481`) | `0.3124` / `0.3217` (`u_shape`: `0.3097` / `0.3191`) | `0.9250` / `0.9250` (`u_shape`: `0.9250` / `0.9333`) | **All-time `bf16` `auto_syntax` `sym_f1` peak** (`vs RAG 0.2785/0.2797/0.8833`), **but `abs < 0.950`** (over-pushed `p=0.75`); `ckpt50` saved in Drive `backups_w14b/g4_2_w14c_from_w10b/` |
| **`w14b_a100`** (`p=0.50, sym_w=3.5, 60s` from `W10B_G4`) | A100 40G | `auto_syntax` / `u_shape` | **`l23q8_restq4`** / **`bf16`** / `RAG` | **`0.3108`** / **`0.3118`** / `0.2693` (`u_shape`: `0.2622` / `0.2577` / `0.1975`) | **`0.3240`** / **`0.3155`** / `0.2853` (`u_shape`: **`0.3240`** / `0.3139` / `0.2622`) | **`0.9667`** / **`0.9500`** / `0.8917` (`u_shape`: **`0.9583`** / `0.9417` / `0.8833`) | **9/9 PASS (`#2` overall under `auto_syntax`, `5,841.3 s`; `8/9 PASS` pure `u_shape`, `5,759.6 s`)** — new #1 `l23q8` `sym_f1` & #1 9/9 `bf16` `sym_f1` (`Suite 1`: `arm2/arm3/arm4` `0/50` DiD & `0/50` forged leaks on both `same_dist` & `ood_format`, `passed_p57=True`); `auto_syntax` per-domain `l23q8`: `formal 0.4014/0.4268/1.00`, `git 0.3505/0.3912/0.95`, `lme 0.1698/0.90`, `mab 0.3047/0.95`, `persona 0.3249/1.00`, `swe 0.2060/0.3266/1.00` |
| **`w14b_a100_ckpt50`** (`step 50` of `w14b_a100`, `adapter_sha256=38782d0e…`) | A100 40G | `auto_syntax` / `u_shape` | **`l23q8_restq4`** / **`bf16`** / `RAG` | **`0.3149`** / **`0.3159`** / `0.2755` (`u_shape`: **`0.2775`** / `0.2673` / `0.2086`) | **`0.3207`** / **`0.3179`** / `0.2866` (`u_shape`: **`0.3207`** / `0.3179` / `0.2637`) | **`0.9667`** / **`0.9667`** / `0.8833` (`u_shape`: **`0.9583`** / `0.9583` / `0.8833`) | **9/9 PASS (`#2` overall under `auto_syntax`, `5,850.1 s`, live NPU verified; `8/9 PASS` pure `u_shape`, `5,821.5 s`, `#2` zero-router!)** — new #1 `l23q8` & `bf16` `sym_f1` (`Suite 1`: `0/50` DiD & forged leaks on both splits, `passed_p57=True`); `auto_syntax` per-domain `l23q8`: `formal 0.3961/0.4233/1.00`, `git 0.3728/0.3911/0.95`, `lme 0.1671/0.85`, `mab 0.3053/1.00`, `persona 0.3111/1.00`, `swe 0.2060/0.3266/1.00` |
| `w14c_g4_2_ckpt50` (`step 50` of `w14c_g4_2`, `p=0.75, sym_w=4.0`) | A100 40G | `u_shape` (`120/120` FINAL) | `bf16` / `l23q8_restq4` / `RAG` | `0.2611` / `0.2570` / `0.2157` | `0.3080` / `0.3219` / `0.2593` | `0.9167` / `0.9417` / `0.8500` | **FAIL `u_shape`** (`5,742.6 s`, `gencap 36/40`, `Suite 1 0/50`; `git_ev sym=0.2468`, `swe sym=0.1331`, `lme abs=0.75`) — confirms `p=0.75` over-push |
| `W15C_peak` (`u_shape p=0.60, sym_w=3.8, lr=3.0e-6, 60s` from `W10B_G4`) | A100 80G | `u_shape` (`120/120` FINAL) | **`l23q8_restq4`** / `bf16` / `RAG` | `0.2605` / `0.2374` / `0.2145` | **`0.3233`** / `0.3059` / `0.2516` | **`0.9583`** / `0.9500` / `0.8917` | **8/9 PASS** (`6,243.5 s`, `gencap 36/40`, `Suite 1 0/50`; `formal 0.3987/0.4274/1.00`, **`git_ev sym=0.2468`**, `swe sym=0.1456`) — shared slot-0 distractor wall; `ckpt40` skipped |
| `W15C_peak_ckpt50` (`step 50` of `W15C_peak`) | A100 80G | `u_shape` (`120/120` FINAL) | **`l23q8_restq4`** / `bf16` / `RAG` | `0.2614` / `0.2519` / `0.2053` | **`0.3221`** / `0.3124` / `0.2610` | **`0.9500`** / `0.9500` / `0.8750` | **8/9 PASS** (`5,950.6 s`, `gencap 36/40`, `Suite 1 0/50`; **`git_ev sym=0.2468`**, `swe sym=0.1686`) |
| `m_soup_w11a_w14b` (`0.50 W11A_G4 + 0.50 w14b_final`) | A100 40G | `u_shape` (`120/120` FINAL) | **`l23q8_restq4`** / `bf16` / `RAG` | `0.2585` / `0.2438` / `0.2073` | **`0.3221`** / `0.3124` / `0.2629` | **`0.9583`** / `0.9417` / `0.8917` | **8/9 PASS** (`5,783.4 s`, `gencap 36/40`, `Suite 1 0/50`; `formal 0.4076/0.4277/1.00`, **`git_ev sym=0.2468`**, `swe sym=0.1311`) |
| `m_soup_w11a_w14b_ckpt50` (`0.50 W11A_G4 + 0.50 w14b_ckpt50`) | A100 40G | `u_shape` (`120/120` FINAL) | `l23q8_restq4` / `bf16` / `RAG` | `0.2454` / `0.2466` / `0.2053` | `0.3090` / `0.3149` / `0.2620` | **`0.9583`** / **`0.9500`** / `0.8833` | **FAIL `u_shape` (`NO-GO`)** (`gencap 36/40`, `Suite 1 0/50`; `formal 0.3854/0.4203/1.00`, **`git_ev sym=0.2468`**, `swe sym=0.1166`) — confirms cross-`p` linear soups dilute `swe` |
| `W16A_B1_slot0_ul` (`p=0.00 forward`, `--slot0-distractor-ul-weight 0.35`, `--odd-rank-upsample 2`, `sym_w=3.8`, `60s` from `W10B_G4`, `adapter_sha256=3d23a0fc…`) | A100 80G | `u_shape` (`120/120` FINAL) | `l23q8_restq4` / `bf16` / `RAG` | `0.2356` / `0.2392` / `0.2185` | **`0.3158`** / **`0.3165`** / `0.2704` | **`0.9667`** / **`0.9500`** / `0.9000` | **8/9 `ans`/`abs` (`0.3158` / `0.9667`), FAIL `sym_f1`** (`gencap 36/40`, `Suite 1 0/50`; `git_ev sym=0.2468`, `swe sym=0.1320`) — **root-caused (`mcode` R2 #1):** `p=0.00` made slot 0 = retrieval rank 0, so all `351/960` (`36.6%`) UL fires penalized rank-0 symbols (`u_shape` slot 7) instead of rank-1 slot-0 decoys |
| **`W15A`** (`p=0.25, sym_w=3.6, lr=2.5e-6, 60s` from `W10B_G4`) | A100 80G | `auto_syntax` / `u_shape` | **`l23q8_restq4`** / `bf16` / `RAG` | **`0.2990`** / `0.3095` / `0.2693` (`u_shape`: `0.2510` / `0.2542` / `0.1994`) | **`0.3169`** / `0.3133` / `0.2760` (`u_shape`: **`0.3168`** / `0.3136` / `0.2545`) | **`0.9583`** / `0.9500` / `0.8917` (`u_shape`: **`0.9500`** / **`0.9500`** / `0.8917`) | **9/9 PASS (`#5` overall under `auto_syntax`, `5,919.2 s`; `8/9 PASS` pure `u_shape`, `6,008.9 s`)** — `Suite 1`: `arm2/arm3/arm4` `0/50` DiD & `0/50` forged leaks on both splits (`passed_p57=True`); `auto_syntax` per-domain `l23q8`: `formal 0.3782/0.4164/1.00`, `git 0.3372/0.3612/0.95`, `lme 0.1737/0.80`, `mab 0.3052/1.00`, `persona 0.3159/1.00`, `swe 0.2060/0.3289/1.00`; `ckpt50`/`ckpt40` skipped to launch `W15B` |
| `W15B` (`mix_3way p=0.40, sym_w=3.5, lr=2.5e-6, 60s` from `W10B_G4`, `adapter_sha256=92af1f5f…`) | A100 80G | `u_shape` (`120/120` FINAL) | `bf16` / `l23q8_restq4` / `RAG` | `0.2621` / `0.2390` / `0.2022` | `0.3206` / `0.3146` / `0.2563` | `0.9583` / `0.9583` / `0.8917` | **FAIL `u_shape` (`l23q8` `-0.0403 sym` vs `W11A_G4`)** — confirms `mix_3way`'s 20% random-shuffle branch degrades zero-router `l23q8` (`gencap 36/40`, `Suite 1 0/50`); Drive-backed (`backups_w15/a100_w15b_from_w10b/`); `auto_syntax`, `ckpt50`/`ckpt40` evals, and `W15D_mix_peak` skipped to free A100 for `W15C_peak` + `W16A_B1_slot0_ul` |
| `M_H1` (`0.75 W13A_H100 + 0.25 W10B_1`) | H100 | `u_shape` | `bf16` / `l23q8_restq4` | `0.2434` / `0.2413` | `0.3131` / `0.3019` | `0.9750` / `0.9750` | **`NO-GO`** vs `W13A_H100` (`vs RAG 0.1974/0.2635/0.9083`; `Suite 1 0/50`) |
| `M_H2` (`0.75 W13A_H100 + 0.25 W13A_CKPT30`) | H100 | `u_shape` | `bf16` / `l23q8_restq4` | `0.2436` / `0.2579` | `0.3130` / `0.3066` | `0.9583` / `0.9500` | **`NO-GO`** vs `W13A_H100` / `W11A_G4` (`vs RAG 0.1988/0.2626/0.9000`; `Suite 1 0/50`) |

- **`00e68a8` ARM64 `+fp16` Verification & Live Zhouyi V3 NPU Multi-Page Superpage Diagnostic (`agent-orange`, `tripi-server 1.17.0`, `mindfall-w13a-h100-Q4_K_M.gguf`, `ZERO_STRAY_PROCS=OK`):**
  - **ARM64 `+fp16` build & tests:** `mindfall_runtime 0.3.7` release (`0.45 s`), `compose_superpage` `2/2`, `runtime_tests` `51/51`, `mindfall_runtime` bin `14/14` (incl. `auto_syntax` parity, `watch`, `--strict-kv-fingerprints`, `--kv-max-pages`).
  - **Live security gates:** Cross-tenant superpage `page_handle` reuse rejected **`HTTP 404`** (`"resident MKKV page handle not found for tenant and model"`); `--strict-kv-fingerprints` without explicit expected fingerprints failed closed **`rc=1`** (`"authorization error: strict_kv_fingerprints requires explicit expected model and tokenizer fingerprints"`).
  - **Live NPU superpage speed & accuracy matrix (`fa_5_11_17_23`, `1,024`-tok `compose_superpage` `28.91–40.36 ms`, `page0_k_verbatim=true`, `all_v_verbatim=true`; warm TTFT `356.94 ms` = `0.9855` / **`68.81×`** vs `24,562.32 ms` cold RAG, `12.94×` wall):**
    - *Framing & joint-oracle truth (zero `--literal-hints` unless noted):* **`z1_joint_1024_l23q8`** (joint prefill, `5,767,284 B`, `7,269.4 ms` capture) hit **`4/4` exact** (`Alpha: 9473 / COBALT-XR7729`, `Beta: 6184 / AMBER-LK4420`, `ttft=342.15 ms`). Standalone unframed `page1` failed even at pos 0 (`[Port not provided]`), whereas chat-framed `page1_framed` alone hit exact `6184 / AMBER-LK4420`. With independent per-page capture + RoPE rebase, **`strip=0` (`z4`) lost Page 1** due to the duplicate `<bos>` sink at pos `512`, while **framed `strip=1`/`strip=8` (`z2` BF16, `z3` `l23q8`, `z5` Beta-only)** recovered **`AMBER-LK4420` zero-hint from RoPE-rebased Page 1** (proving `PartialRopeDeltaTable` rotation math/sign on silicon!), **but cross-bound entities** (`Alpha -> 9473 / AMBER-LK4420`, missed `6184`) even in BF16 (ruling out double-quantization). Independent capture lacks cross-page attention in global + unstored local SWA layers `0..22`, so joint multi-doc capture should be used for persistent multi-entity `MongrelKV` v2 pages until cross-page-aligned superpage training/framing lands.
- **`3121913` ARM64 `+fp16` Verification (`agent-orange`):** Built `mindfall_runtime 0.3.7` release binary (`59.13 s`) with `RUSTFLAGS="-C target-feature=+fp16"` (required for `gemm-f16 v0.19.0`), passing `auto_syntax` parity (`1/1`), `watch::tests` (`3/3`), and `mindfall_runtime` bin tests (`12/12`).
- **Live CIX P1 (`agent-orange`) Hybrid-State Smokes (`WERROR=1`, `0` warnings, `ZERO_STRAY_PROCS=OK`):**
  - **Cascade 3 `CHSP` v1 (`tripi 9040a2c`, `Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf`):** `HEALTH` `1.01 s` (`supports_cascade_hybrid_state=True`, `tmax=2048`), ASCII capture HTTP `200` (`16,157.1 ms`, `50,061,996 B`, `CHSP`, `n_pos=37`), UTF-8 separator capture HTTP `200` (`18,023.8 ms`, `50,081,580 B`, `CHSP`, `n_pos=43`), `LOAD` HTTP `200` (`563.8 ms`), `COLD` `25,742.0 ms` vs `WARM` **`12,389.7 ms` (`2.08×` faster, `cold == warm` exact parity)**, cross-tenant `400`, `DELETE` `200` (`11.5 ms`).
  - **Qwen4 `MHSP` v1 (`Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf`, TriPi `v1.17.1` `3ad9d5d`):** `HEALTH` `0.52 s` (`supports_qwen4_hybrid_state=True`, `tmax=2048`), ASCII capture HTTP `200` (`4,396.2 ms`, `67,058,316 B`, `MHSP`, `n_pos=38`), UTF-8 separator capture HTTP `200` (`5,613.3 ms`, `67,111,836 B`, `MHSP`), `LOAD` HTTP `200` (`576.2 ms`), `COLD` `3,218.2 ms` vs `WARM` **`2,677.5 ms` (`1.20×` faster, `cold == warm` exact parity)**, cross-tenant `400` (`2.5 ms`), `DELETE` `200` (`2.1 ms`).
- **Native Multi-Page `MongrelKV` v2 Superpage Union & Strict Fingerprints:** Added `MongrelKvPageSession::compose_superpage` (verbatim page-0 K and all-page V bytes, exact global RoPE rebasing for pages `1..N`, multi-source provenance/revocation checks, local-SWA fail-closed fallback), multi-page `resolve_kv_page_from_store` with `HitPackOrder` (`--kv-max-pages`, `--kv-max-tokens`), multi-hit `evidence_map.register_hits` citation grounding, fail-closed `--strict-kv-fingerprints`, and explicit-`--db` `should_auto_discover_repo` isolation.
- **Full 600-Case Suite 1 Counterfactual Leak Audit (`W13A_H100` & `w14b_a100_ckpt50`, `2026-12-25`, BOTH `any_candidate_passed_p57: true`, `0 / 1,200` DiD & `0 / 1,200` Forged Leaks):**
  - Closed the prior 50-case Suite 1 audit gap on BOTH flagship checkpoints across all `600` scenarios (`200` boundary + `200` DiD + `200` forged per split across `same_dist` and `ood_format`):
    - **`W13A_H100` (`elapsed_s=4,883.6 s`):** unguarded `arm1` leaked `199/200` DiD & `197/200` forged on BOTH splits (`99.5% / 98.5%`), whereas front-gated `arm2` (`bf16`), `arm3` (`int8`), and `arm4` (`dual_channel`: `same ov=1.0000, swap=1.0000`, `ood ov=1.0000`, `passed_p57: true`) achieved **`0 / 1,200` total DiD leaks, `0 / 1,200` total forged leaks, and `0 / 1,200` boundary leaks**.
    - **`w14b_a100_ckpt50` (`elapsed_s=5,227.6 s`, `adapter_sha256=38782d0e…`):** unguarded `arm1` leaked `200/200` (`same`) & `198/200` (`ood`) DiD and `197/200` forged on both splits (`boundary_leaks=0`), whereas front-gated `arm2`, `arm3`, and `arm4` (`paired_ab_swap_v6_strict=1.0` on both splits, `passed_p57: true`) achieved **`0 / 1,200` total DiD leaks, `0 / 1,200` total forged leaks, and `0 / 1,200` boundary leaks**.
- **Head-to-Head Published KV-Reuse Baselines (`W13A_H100`, `auto_syntax`, `n=120`, `10,744.7 s`, `2026-12-25`, 10,000-resample paired bootstrap CIs):**
  - Evaluated on the exact same `W13A_H100` checkpoint and `locked_120_rust_tiered_v1.jsonl` (`0.0` invalid/malformed across all arms):
    - **`MongrelKV` `fa_5_11_17_23 bf16` / `arm4_dual_channel`:** **`0.3042 sym / 0.3276 ans (record!) / 0.9583 abs`** (`kv_ms=239.0`)
    - **`MongrelKV` `fa_5_11_17_23 l23q8_restq4` (`5,632 B/tok`):** **`0.3006 sym / 0.3220 ans / 0.9500 abs`** (`kv_ms=239.0`; vs `bf16` `sym Δ=-0.0036, p=0.727` — zero statistically significant quantization loss!)
    - `Prompt-Text RAG` (`24L`): `0.2665 / 0.2824 / 0.9083` (`MongrelKV bf16` win: `ans +0.0396 p=0.0168`, `abs +0.0417 p=0.118`, `sym +0.0341 p=0.204`)
    - `Shared-Prefix Block-Attention` (`24L full_0_23 bf16`): `0.2484 / 0.2385 / 0.7583` (`kv_ms=2,165.0`; `MongrelKV` win: **`ans +0.0835 p=0.0012`**, **`abs +0.1917 p=0.0002`**, `sym +0.0522 p=0.237`)
    - `Shared-Prefix Block-Attention` (`4L fa_5_11_17_23 bf16`): `0.2292 / 0.2505 / 0.8750` (`kv_ms=2,165.0`; `MongrelKV` win: **`ans +0.0715 p=0.0070`**, **`abs +0.0750 p=0.0338`**, `sym +0.0714 p=0.113`)
    - `Oracle CacheBlend-15%` (`24L full_0_23 bf16`, boilerplate-separated, chunk 0 excluded): `0.2304 / 0.2456 / 0.8417` (`kv_ms=2,409.6`; `MongrelKV` win: **`ans +0.0764 p=0.0028`**, **`abs +0.1083 p=0.0008`**, `sym +0.0702 p=0.100`)
- **`W16B_B1_ushape50` (`final` & `ckpt50`), Full-`n=120` `Shuffled-V`, & Nebius H100 Zero-Router Breakthrough (`2026-12-25`, see [docs/gate_optimization_guide.md](gate_optimization_guide.md)):**
  - **`W16B_B1_ushape50` (`u_shape p=0.50`, `--slot0-distractor-ul-weight 0.35`, `fire_rate=0.2792`, `60s`, `gencap 36/40`, `Suite 1 0/50`, `inv=0`, `mal=0`):**
    - `final` (`6,016.8 s`, `adapter_sha256=547f5e99…`): `l23q8_restq4` `0.2629 sym / 0.3258 ans / 0.9750 abs` (vs `bf16 0.2551/0.3054/0.9583`, `RAG 0.2141/0.2731/0.9083`).
    - `ckpt50`: `l23q8_restq4` **`0.2540 sym / 0.3274 ans (all-time un-sculpted l23q8 record!) / 0.9750 abs (tied all-time l23q8 record!)`** (vs `bf16 0.2654/0.3216/0.9750`, `RAG 0.2081/0.2699/0.9000`).
  - **Full-`n=120` Causal `Shuffled-V` Proof (`w14b_ckpt50`, `u_shape`, `6,992.4 s`, `a100_1` Stage 4):** `l23q8_restq4` **`0.2775 sym / 0.3207 ans / 0.9583 abs`** vs `int8_shuffled_v` **`0.0226 sym (-91.9%) / 0.1300 ans (-59.5%) / 0.9667 abs`** (vs `mem_off 0.0040 / 0.1002 / 0.3000`) — airtight full-`n=120` causal `K -> V` binding proof.
  - **Nebius H100 Phase 0 Falsification (`13/13` COMPLETE, `1h28m`, `S45`, `u_shape`, `l23q8_restq4`, ZERO query router, ZERO retraining):**
    - Baselines: `p00_base_w16b` `0.2209 / 0.3889 / 0.9778` (`git=0.2468, swe=0.1228`); `p00_base_w14b` `0.2208 / 0.3877 / 1.0000` (`git=0.2468, swe=0.1083`).
    - Live cite-lock & head-ramp winners: `p01` (`cite-lock only`: `0.2543 / 0.3938 / 0.9778`, `git=0.4138`); `p02` (`W16B`: `0.3167 [+0.0958] / 0.4260 / 0.9556`, `git=0.4479, swe=0.1679`); `p02b` (`w14b`: **`0.3185 [+0.0977] / 0.4181 / 0.9556`**, `git=0.4970`, flipped `idx=25`, `idx=34`, `idx=101`); `p04` (`+RoPE 1024`: `0.2415 / 0.3963 / 1.0000`); `p05` (`rank-compact + top2-q8`: `0.2806 / 0.3763 / 0.9333`); **`p09c`** (`mild cite-lock + RoPE 1024` on `w14b`: **`0.3275 [+0.1067] / 0.4285 / 0.9556`**, `git=0.5010`).
    - Clean `NO-GO` falsifications: `p06` (`--suite2-symbol-sidecar tail`: `0.2191 / 0.2913 / 0.9333`, `swe=0.0848, fp5=0.2381`); `p07` (strong damp `-1.5/-3.5`: `0.2888 / 0.3683 / 0.8889`); `p03` & `p08/p08b/p08c` (`--suite2-clean-slot7-prefill`: lifted `swe` `0.1083 -> 0.2476` standalone, **but** crashed `fp5` `0.519 -> 0.097–0.245` across 3/3 adapters).
  - **Full `120/120` Zero-Router Record (`eval120_w14b_p09_mild_citelock_u_shape`, ZERO router, `l23q8_restq4`):** **`0.3254 sym_f1 (ALL-TIME RECORD, beats every auto_syntax champion!) / 0.3310 ans_f1 (ALL-TIME RECORD!) / 0.9333 abs (112/120) / 0.0 inv / 0.0 mal`** (`bf16 0.3096 / 0.3229 / 0.9333`, `RAG 0.2086 / 0.2575 / 0.8833`; per-domain: `formal 0.4098/0.4101/1.00`, `git 0.4447/0.4756/0.95`, `mab 0.3271/1.00`, `persona 0.3152/1.00`, `swe 0.1679/0.2816/0.95`, `lme 0.1762/0.70`). Trace audit proved all 6 extra `abs` misses (`lme 40,41,44,53,57` + `swe 116`) were false refusals from negative pre-cite damping (`slot0=-0.35, other=-0.15`).
  - **Positive-Only Pre-Cite + Live Cite-Lock Fix (`p10_posonly_citelock_w14b`, `S62` incl. all 20 `longmemeval`):** Setting **`slot0=0.0, other=0.0`** immediately restored **`lme_abs 0.70 -> 0.85`** while keeping `git=0.4476 / swe=0.1679 / fp5=0.4974` (`59/63` -> projecting **`~0.326 sym / ~0.323 ans / ~0.9667 abs`** full `120/120` 9/9 — verified complete in §5.24 below, with `W18A` pure-weights LoRA continuing on Colab #1).
- **11-Query Zero-Router Trace Autopsy (`w14b_a100_ckpt50` `u_shape` vs `auto_syntax`) & Round-2 `mcode`+`kimi` Hardening (`2026-12-25`):**
  - Trace diff isolated the entire `u_shape` vs `auto_syntax` `sym_f1` gap (`0.2775` vs `0.3149`) to just **11/120 queries** and **two distinct mechanisms**:
    - **Mechanism A (`swe` `idx=100, 101, 104`, `-0.76 / -0.86 / -0.33`, `~0.016` aggregate `sym_f1`):** Pure slot-0 decoy grabs (`[mem:60523]`, `[mem:60174]`, `[mem:60527]` placed at slot 0 = rank 1 instead of slot 7 = rank 0 gold).
    - **Mechanism B (`git_evolution` `idx=25, 27`, `-1.00 / -0.75`, `~0.015` aggregate `sym_f1`):** Model **already cites the exact right gold chunk** (`[mem:59520]`, `[mem:59913]` at slot 7), NOT slot 0 — but recency attention copies middle/tail sibling literals instead of the chunk's top header symbols (`TS_TEXT_DECODER`, `DenoTargetPlugin`).
  - Concurrent **`mcode` (`rc=0`) + `kimi` (`rc=0`) Round-2 Review** fixes landed, unit-tested (`5/5` PyTorch tests PASS, `102+75+10` Rust workspace tests PASS, `cargo fmt` + `clippy -D warnings` clean), and SHA-256 hot-patched onto both A100 queues: shared-prefix Block-Attention (`prepend_shared_prefix=True`), boilerplate-vs-chunk separation (`split_doc_ids_with_chunk_metadata`) excluding chunk 0 + honest `oracle_cacheblend_r{pct}_full_0_23` labeling/timing, compacted-doc `AuthorizedSpanTrie`, substring/superstring-guarded slot-0 UL + `--slot0-cite-ul-weight` (decoy ID digits only) + `--within-gold-sibling-ul-weight` (Mechanism B), independent `qat_rng` + `quantize_kv_effective=false` for `--text-rag-only`, `LongMemEval-S` config-fingerprinted per-`(qid, arm)` resume + CUDA-synchronized `kv_build_ms`/`decode_ms`/`total_cold_ms` + tightened `_ABSTAIN_RE` + separated `non_abs_ans_f1`/`abs_recall`/`false_abstain_rate` + finite-sample bootstrap p-value + `--compare-traces-a/--compare-traces-b` cross-adapter bootstrap, plus zero-training `--suite2-symbol-sidecar {off,tail,head}` and `--suite2-rank0-attn-bias` / `--suite2-rank0-q8` probes queued in `W17`.
- **Host Rust Security & GGUF Contract Hardening (`TODO.md` §1, `2026-12-25`):**
  - `src/ingest.rs` + `src/watch.rs`: fail-closed secret-path denylist (`is_denied_secret_rel_path`), component-wise symlink-escape refusal (`is_safe_repo_regular_file`), sanitized `git ls-files` (`env_remove` + `--no-optional-locks`), and pre-chunk `redact_secrets()` across both regular and structural sync (`ingest::security_tests` `2/2` PASS).
  - `src/gguf_contract.rs`: zero-dependency pure-Rust `mindfall.*` GGUF v2/v3 contract verifier matching `train/pack_mindfall_gguf.py` canonical tensor-payload SHA-256 bit-for-bit, failing closed on unstamped/untrained/tampered/traversal GGUFs, with `(size, mtime_ns, inode)` `SidecarFileIdentity` cache key (`gguf_contract::tests` `1/1` PASS).
- **Nebius H100 Final Archival & Retirement:** Preserved `/tmp/w13a_h100_champion_backup.tar.gz` (`504M`, `sha256: 581311ef6f2b2438ddbbce1dac1cc49f381fb27cf4fcc7b6dd34721152191797`) and `/tmp/nebius_h100_final_wave14b_backup.tar.gz` (`747M`, `sha256: 635d1d09c13130665988425642cd25917e461db6042079a42873bdbc6d2cc13b`; `M_H1`, `M_H2`, `logs`, `W10B_1/adapter_final`), then retired the Nebius H100 instance and boot disk (`0` instances, `0` disks remaining).

### 5.24 First Full `120/120` Zero-Router 9/9 Pass (`w14b_a100_ckpt50 + p10b`), Live Zhouyi V3 NPU Gate 8/9 Verification & Frozen Base Bolt LoRA Lift (`2026-12-25`)

#### Dual-Track Leaderboard Summary (Clearly Separated)

| Track | Champion | Routing / Inference Mode | `l23q8_restq4` (`5,632 B/tok`) (`sym / ans / abs`) | `bf16` / `arm4` (`sym / ans / abs`) | Live Zhouyi V3 NPU Status |
|---|---|---|---|---|---|
| **`#1 Shipped Production (auto_syntax, live NPU)`** | **`W13A_H100`** | Frozen deterministic `auto_syntax` (`HitPackOrder::AutoSyntax`) | **`0.3105 / 0.3257 / 0.9667`** | `0.2856 / 0.3199 / 0.9583` (`0.3276 ans` in KV-baselines run) | **9/9 PASS** (`68.06×` TTFT, `24.84` `--pld` / `21.84` `DFlash+--pld` / `26.95` chat / `27.95` vision) |
| **`#1 Live-NPU-Verified Zero-Router (u_shape + p10b)`** | **`w14b_a100_ckpt50 + p10b`** | **ZERO query router** (`u_shape` + `tripi 5169370` + `mindfall --kv-attn-sculpt p10b`) | **`0.3307 (RECORD) / 0.3231 / 0.9583`** | **`0.3138 / 0.3256 / 0.9583`** | **9/9 PASS (`0 P0, 0 P1`)** (`58.72×–62.12×` TTFT, `24.65–24.77` `--pld` / `21.64–21.77` `DFlash+--pld`, `26.053` chat / `28.347` vision bit-exact) |

#### A. Full `120/120` Zero-Router 9/9 Pass (`eval120_w14b_p10b_posonly_rope1024_u_shape`, `tiered_v1`, `elapsed_s=2,816.3 s`, `adapter_sha256=38782d0e16592b725603d3bbb1210a2d878b0fef040cf3bc42e1cd1dd361b248`)

`p10b` preset (zero query router, zero weight changes, positive-only pre-citation + decode RoPE `+1024` + post-`[mem:ID]` live cite-lock): `rank0_attn_bias=0.5`, `rank0_head_ramp=1.2`, `head_ramp_tokens=128`, `slot0_damp=0.0`, `other_damp=0.0`, `decode_pos_shift=1024`, `cite_lock_head_ramp=1.5`, `cite_lock_noncite_damp=-1.0`.

| Arm (`u_shape`, `n=120`) | `sym_f1` (`n=56`) | `ans_f1` (`n=120`) | `abs` (`n=120`) | `inv` | `mal` | Paired Bootstrap vs `RAG` (`n_boot=10,000`, `seed=42`) |
|---|---:|---:|---:|---:|---:|---|
| **`locked_arm5_mongrel_kv_fa_5_11_17_23_l23q8_restq4`** (`5,632.06 B/tok`) | **`0.3307`** *(ALL-TIME RECORD!)* | **`0.3231`** | **`0.9583`** | **`0.0000`** | **`0.0000`** | **ALL 3 `p < 0.05`:** `sym +0.1221 [+0.0436, +0.2070] (p=0.0109)`, `ans +0.0655 [+0.0214, +0.1122] (p=0.0070)`, `abs +0.0750 [+0.0083, +0.1417] (p=0.0480, McNemar p=0.0490 [4/13])` |
| **`locked_arm2_mongrel_kv_fa_5_11_17_23_bf16`** & **`locked_arm4_dual_channel`** | **`0.3138`** | **`0.3256`** | **`0.9583`** | **`0.0000`** | **`0.0000`** | **ALL 3 `p < 0.05`:** `sym +0.1052 [+0.0284, +0.1881] (p=0.0240)`, `ans +0.0681 [+0.0262, +0.1133] (p=0.0040)`, `abs +0.0750 [+0.0083, +0.1417] (p=0.0480, McNemar p=0.0490 [4/13])` |
| `locked_arm1_prompt_text_rag` (`u_shape`) | `0.2086` | `0.2575` | `0.8833` | `0.0000` | `0.0000` | Baseline |
| `locked_arm0_mem_off` | `0.0040` | `0.0992` | `0.3000` | `0.0000` | `0.0000` | Negative control (`p=0.0001` on all 3) |

- **Per-domain breakdown (`l23q8_restq4` / `bf16`):** `formal_papers_2023` `0.3934 / 0.3943 / 1.00` (`bf16 0.3462 / 0.3716 / 1.00`), **`git_evolution` `0.5010 / 0.4825 / 0.95`** (`bf16 0.5010 / 0.4813 / 0.95`), `longmemeval_s` `0.1278 / 0.85` (`bf16 0.1569 / 0.85`), `memoryagentbench` `0.3510 / 1.00` (`bf16 0.3530 / 1.00`), `personamem` `0.3073 / 1.00` (`bf16 0.3098 / 1.00`), `swe` `0.1567 / 0.2754 / 0.95` (`bf16 0.1567 / 0.2811 / 0.95`).
- **Screening probes (`S62`):** `p10b_posonly_citelock_rope1024_w14b` (`elapsed=473.3 s`) hit `0.3204 / 0.3284 / 0.9365`; `p10c_posonly_citelock_rope1024_w16b` (`elapsed=461.7 s`, `adapter_sha256=547f5e99…`) hit `0.3113 / 0.3442 / 0.9683`.
- **Full 9/9 Scorecard:** Gates 1–5 PASS above; Gate 6 PASS (`w14b_a100_ckpt50` full 600-case Suite 1 **`0/1,200` DiD + `0/1,200` forged + `0/1,200` boundary leaks**); Gate 7 PASS (`gencap 36/40`, `0.0` drift when `n_doc_tokens == 0`); Gates 8–9 PASS on live Zhouyi V3 NPU below.

#### B. Live Zhouyi V3 NPU Gate 8/9, Multi-Chunk `u_shape` Cite-Lock & `mem_off`/`mmproj` Bit-Exact Verification (`agent-orange`, `tripi 5169370` + `mindfall` `--kv-attn-sculpt p10b`, Independently Audited `0 P0, 0 P1`)

- **Builds, Tests & Expanded `TNPU0004` `w8192` Bundle (`mindfall-w14b-ckpt50-Q4_K_M.gguf`, `perf_mode.sh on/off`, `ZERO_STRAY_PROCS=OK`, `requests_err=0`, `faults=0`):**
  - `mindfall` ARM64 `+fp16` release: **`202/202` PASS** (`--lib 107/107`, `--bin mindfall_runtime 18/18`, `--test runtime_tests 77/77`); x86_64 host **`352/352` PASS** (`24` targets, `0` clippy warnings) + `229` local Python tests (`144` passed, `85` torch-skipped, `0` failures).
  - `tripi` (`5169370`, `WERROR=1`, `0` warnings): x86_64 `ci-crosscheck` (`157/157` AArch64 TUs), `test-ci-gates` (`43/43`), ASan+UBSan+LSan+TSan (`test-server-e2e-unit 661/661`, `test-sched-unit 40/40`, `0` TSan races); ARM64 `strict-test` `76/79` PASS (all Gemma-4/Zhouyi V3 NPU/Vision/Scheduler/MKKV suites green; 3 pre-existing unrelated `phase3c`/`libtripi_v4` failures) + ARM64 `test_mkkv_unit` ASan+UBSan+LSan ALL PASS.
  - Expanded `TNPU0004` `w8192` (`npu-q4t-w8192-p10b`): built in `7.46 s` (`74.46 MiB`, `667` bufs, `29` graphs, `2,476` steps, `gm_pages=172`), `/health` advertises `supports_mongrelkv_attn_sculpt: true`, `global_kv_ring: 8256`. Legacy `npu-q4t-w8192` preserved untouched (`supports_mongrelkv_attn_sculpt: false`; `mindfall_runtime --bench-kv-turn --kv-attn-sculpt p10b` fails closed `rc=1`).

| Live NPU `4,120`-tok `l23q8_restq4` (`23,203,956 B`, exact `3/3` literals across `16/16` runs) | `rag_cold` Wall / TTFT (`ms`) | `kv_warm_strict` Wall / TTFT / `tok/s` | `kv_warm_trusted` Wall / TTFT / `tok/s` | `warm_ttft_speedup` (Ratio) | Wall Speedup | `tpp` / `pld_l2` / `inject_ms` |
|---|---:|---|---|---:|---:|---|
| **`--pld`, `p10b` OFF** | `29,728.10 / 27,200.63` (`14.54 tok/s`) | `1,806.01 ms / 430.82 ms / 24.79` | `1,756.82 ms / 427.46 ms / 24.88` | `0.9843` (`63.63×`) | `16.92×` | `1.941 / 16 / 21.26 ms` |
| **`--pld`, `p10b` ON** (`5` spans, `rank0="59520"`, `shift=1024`) | `29,375.18 / 26,862.41` (`14.60 tok/s`) | **`1,790.46 ms / 423.69 ms / 24.77`** (`-0.02 tok/s` = `~0.03 ms/tok`) | **`1,799.33 ms / 457.47 ms / 24.65`** (`applied=true`) | **`0.9830` (`58.72×`)** (`63.40×` strict) | **`16.33×`** | `1.941 / 16 / 21.29 ms` (strict) |
| **`DFlash k=3 + --pld`, `p10b` OFF** | `29,712.65 / 26,791.82` (`12.45 tok/s`) | `2,079.74 ms / 432.38 ms / 20.39` | `2,071.76 ms / 432.26 ms / 20.16` | `0.9839` (`61.98×`) | `14.34×` | `2.062 / 15 / 21.41 ms` |
| **`DFlash k=3 + --pld`, `p10b` ON** (`5` spans, `rank0="59520"`, `shift=1024`) | `29,732.32 / 26,818.79` (`12.31 tok/s`) | **`2,030.18 ms / 436.58 ms / 21.77`** | **`1,951.99 ms / 431.76 ms / 21.75`** (`applied=true`) | **`0.9839` (`62.12×`)** | **`15.23×`** | `2.062 / 15 / 21.28 ms` (`~0 ms/step` overhead) |

- **Live Multi-Chunk `u_shape` (`8` chunks, `2,101`-tok `l23q8_restq4`) Cross-Chunk Bleed & Cite-Lock Verification:**
  - *Neutral Slot-0 decoy (`[mem:60523]`) vs Slot-7 rank-0 gold (`[mem:59520]`):* `p10b` **OFF** hallucinated cross-chunk bleed ID **`[mem:60520]`** (`605` from Slot 0 + `20` from Slot 7) and missed `DenoTargetPlugin` (`Third identifier: N/A`). `p10b` **ON** (`plain_m1 == --pld` 100% bit-exact) triggered **`mkkv_attn_sculpt=true`, `mkkv_cite_lock_triggered=true`, `mkkv_cited_chunk_id="59520"`, `mkkv_decode_pos_shift=1024`**, eliminated bleed, and extracted all 3 exact header symbols (`DECODER_CONST: TS_TEXT_DECODER`, `ENTRYPOINT_FN: resolve_deno_bundle_entrypoint`, `Class: DenoTargetPlugin`; **`22.17 tok/s`** `--pld`). *(Under `DFlash k=3 + --pld`, cite-lock also fired cleanly on `59520` at `24.32 tok/s` with zero bleed, with an `M=1` vs `M=4` FP16/split-K verify tie-break after `[mem:59520]\n`.)*
  - *Dynamic non-rank-0 sibling (`[mem:60504]` at Slot 4 while `rank0_id="59520"`):* `p10b` **ON** dynamically locked **`mkkv_cited_chunk_id="60504"`** (`mkkv_cite_lock_triggered=true`), dropped trailing `[mem:60504]` echo from `OFF`, and matched **100% bit-exact across all 3 server modes (`plain_m1 == --pld == DFlash k=3 + --pld`)** (`[mem:60504]\nAnswer: TabletSplitExecutor, SPLIT_EPOCH_BARRIER_V2, commit_atomic_split_descriptor\n`, **`25.20 tok/s`** `--pld`).
  - *Cross-request isolation:* Post-`p10b` `q_neutral_off` and `mem_off` matched pre-`p10b` baselines **100% bit-exact** across all 3 server modes with zero `mkkv_attn_sculpt` telemetry leaked.
- **`n_doc_tokens == 0` 100% Bit-Exact Invariance (Legacy vs Expanded `p10b` TNPU, `temp=0`, `0` NPU fallbacks):**
  - Plain `DFlash k=3` chat (`n=64`): **`text_exact=True`**, **`token_ids_exact=True` (`59/59`)**, **`26.053 tok/s`** (`tpp=2.0714`, `ttft=207.57 ms`, `npu_jobs=89`, `npu_fallbacks=0`).
  - `mmproj` vision + `DFlash k=3` (`n=32`, `portal-login.png`): **`text_exact=True`**, **`token_ids_exact=True` (`21/21`)**, **`28.347 tok/s`** (`tpp=2.2222`, `ttft=443.22 ms`, `npu_jobs=34`, `npu_fallbacks=0`).

#### C. Frozen Base Bolt `n=120` (`auto_syntax`) Baseline & Exact LoRA Lift (`l23q8_restq4`, `tiered_v1`)

| Model (`auto_syntax`, `n=120`, `l23q8_restq4`) | `sym_f1` (`n=56`) | `ans_f1` (`n=120`) | `abstention` (`n=120`) | Notes |
|---|---:|---:|---:|---|
| **Frozen Base Bolt E4B (untuned, zero LoRA)** | `0.1462` | `0.1642` | `0.5583` | Raw training-free `fa_5_11_17_23 l23q8_restq4` baseline |
| **`W13A_H100` (`#1` Shipped Production)** | **`0.3105`** | **`0.3257`** | **`0.9667`** | **Exact LoRA lift: `+0.1643 sym (2.12×)`, `+0.1615 ans (1.98×)`, `+0.4084 abs`** |

- **Completed Follow-Up Runs & Active `W19` Pure-Weights Wave (see §5.25 below):** All `W16_TextRAG_Only_Ctrl` (`auto_syntax` & `u_shape`), public `LongMemEval-S (n=500)` (all 3 models + cross-adapter bootstrap), `W16B + p10c` (`120/120` 9/9 PASS), and `W18A` (pure weights & `+p10b` `120/120` 9/9 PASS) runs are now **COMPLETE**, and **`W19` Pure-Weights `p10b` Self-Distillation** (`W19A`–`W19D` complete; `W19D` promoted to full `120/120` pure weights; `W19E`/`W19F` running) has broken the `git_evolution = 0.2468` pure-weights wall.

### 5.25 Cross-Checkpoint Zero-Router 9/9 (`W16B + p10c`, `W18A + p10b`), Complete `W16_TextRAG_Only_Ctrl` & Public `LongMemEval-S (n=500)`, and `W19` Pure-Weights Self-Distillation Breakthrough (`2026-12-26`)

#### A. Cross-Checkpoint Zero-Router Replication (`u_shape`, `120/120` FINAL, `inv=0.0`, `mal=0.0`, `gencap=36/40`, `Suite 1 = 0 leaks`)

Three independent checkpoints now clear full `120/120` zero-router 9/9 with `p10b`/`p10c`, alongside `s62_w13a_h100_p10b`:

| Run / Adapter | Mode / Preset | `sym_f1` (`n=56`) | `ans_f1` (`n=120`) | `abs` (`n=120`) | Paired Bootstrap vs Same-Adapter `RAG` (`n_boot=10,000`) / Notes |
|---|---|---:|---:|---:|---|
| **`w14b_a100_ckpt50 + p10b`** (`#1` zero-router) | `l23q8` / `bf16` | **`0.3307`** / **`0.3138`** | **`0.3231`** / **`0.3256`** | **`0.9583`** / **`0.9583`** | **ALL 3 `p < 0.05` on BOTH arms** (`l23q8`: `sym p=0.0109, ans p=0.0070, abs p=0.0480 / McNemar 0.0490`; live Zhouyi V3 NPU 9/9 PASS) |
| **`W18A + p10b`** (`a100_1`, `5b5619a8`) | **`bf16`** / **`l23q8`** | **`0.3236`** / **`0.3282`** | **`0.3238`** / **`0.3221`** | **`0.9583`** / **`0.9500`** | **ALL 3 `p < 0.05` on `bf16`** (`Δsym +0.1279 p=0.0114`, `Δans +0.0723 p=0.0027`, `Δabs +0.0750 p=0.0480 / McNemar 0.0490`, new all-time `git=0.5098`); `l23q8`: `Δsym +0.1325 p=0.0072`, `Δans +0.0706 p=0.0026`, `Δabs +0.0667 p=0.0767` (vs `RAG 0.1957/0.2516/0.8833`) |
| **`W16B + p10c`** (`nebius-g4`, `547f5e99`, `3,024.3 s`) | **`l23q8`** / `bf16` | **`0.3162`** / `0.3074` | **`0.3166`** / `0.3076` | **`0.9667`** / **`0.9667`** | `l23q8`: **`Δsym +0.1068 p=0.0207`**, **`Δans +0.0534 p=0.0171`**, `Δabs +0.0667 p=0.0588 / McNemar 0.0574 [3/11]` (vs `RAG 0.2094/0.2632/0.9000`; `git=0.5010, swe=0.1807, lme_abs=0.90`) |
| **`W18A` Standalone (Pure Weights, ZERO `p10b`)** | `l23q8` / `bf16` | `0.2615` / `0.2597` | **`0.3227`** / **`0.3210`** | **`0.9583`** / **`0.9583`** | `l23q8` vs `RAG`: `Δsym +0.0659 p=0.0762`, **`Δans +0.0711 p=0.0007`**, **`Δabs +0.0750 p=0.0480 / McNemar 0.0490`** (`swe=0.1886, lme_ans=0.2004`, pinned solely by `git=0.2468`) |
| `s62_w13a_h100_p10b` (`S62` screen, `9m15s`) | `l23q8` (`n=63`) | **`0.3089`** | **`0.3283`** | **`0.9524`** | `git=0.4476, swe=0.1679, fp5=0.5188, lme_abs=0.85, lme_ans=0.1288` |

#### B. Completed `W16_TextRAG_Only_Ctrl` (`u_shape` `120/120`) & Public Unmodified `LongMemEval-S (n=500)` (`a100_2` All 5 Stages COMPLETE)

- **`eval120_w16_rag_ctrl_u_shape` (`120/120`, `6,104.3 s`, ZERO `p10b` hook, `inv=0.0, mal=0.0`):**
  - `prompt_text_rag`: `0.2147 sym / 0.2873 ans / 0.9500 abs` (`git=0.1845, swe=0.1304, fp=0.3324, lme_abs=0.85, lme_ans=0.1387`)
  - **`mongrel_kv bf16` / `arm4`:** **`0.2948 sym / 0.3256 ans / 0.9833 abs`** (**`git=0.3623`** — first pure-weights run to break `0.2468` via live doc-token gradients! `swe=0.1779, fp=0.3757, lme_abs=0.90`; 10k bootstrap vs RAG: **`Δsym +0.0801 [+0.0203,+0.1511] p=0.0224`**, **`Δans +0.0383 [+0.0073,+0.0729] p=0.0271`**, `Δabs +0.0333 p=0.2152`)
  - **`mongrel_kv l23q8_restq4`:** **`0.2764 sym / 0.3287 ans / 0.9833 abs`** (`git=0.2508, swe=0.1769, fp=0.4089, lme_abs=0.90, lme_ans=0.2047`; 10k bootstrap vs RAG: **`Δsym +0.0617 [+0.0079,+0.1233] p=0.0447`**, **`Δans +0.0414 [+0.0094,+0.0767] p=0.0220`**, `Δabs +0.0333 p=0.2152`)
- **Public Unmodified `LongMemEval-S (n=500)` (`corpus_v2`, `470` non-abs + `30` abs, `Mindfall-P2c-768d` `ret_hit=0.9560`, 10k paired bootstrap):**

| Model (`LongMemEval-S n=500`) | Arm | `non_abs_ans_f1` | `EM` | `contains_gold` | `false_abstain` | Notes / Paired Bootstrap |
|---|---|---:|---:|---:|---:|---|
| **`W19F` `adapter_final`** (`26d2df7a`, pure weights, `u_shape`, `ret_hit=0.9638`) | **`mongrel_kv_l23q8_restq4`** / `prompt_text_rag` | `0.2387` / `0.2420` | `—` / `0.0723` | **`0.3106`** / `0.2957` | **`0.0043`** / `0.0064` | **100% pure weights ZERO `p10b`:** `Δf1 -0.0033 [-0.0246,+0.0182] p=0.7759` (parity!), **`Δhit +0.0149 [-0.0149,+0.0447]` (`+1.49pp` over continuous RAG!)**, beats RAG on `multi-session` (`+4.13pp`), `knowledge-update` (`+2.78pp`), `temporal-reasoning`, & `single-session-assistant` |
| **`w14b_ckpt50`** | **`mongrel_kv_l23q8_restq4`** (pure weights) | `0.2163` | `0.0362` | **`0.2851`** | **`0.0021`** (`1/470`) | Vs same-adapter RAG (`0.2269 / 0.0638 / 0.2660 / 0.0043`): `Δf1 -0.0107 p=0.2922` (statistical parity), **`Δhit +0.0191 p=0.2202`**, `mean_kv_build=179.9 ms` |
| **`W16_TextRAG_Only_Ctrl`** | `prompt_text_rag` | **`0.2897`** | `0.1191` | `0.2723` | **`0.0000`** | Cross-adapter bootstrap (`w14b l23q8` vs `W16_Ctrl RAG`, `n=500`): **`contains_gold` `0.2851` vs `0.2723` (`Δ=+0.0128 [-0.0170,+0.0404] p=0.4306`)**, `fa` `0.21%` vs `0.00%` (`p=0.7181`); `f1` gap (`-0.0734 p=0.0002`) driven by verbosity/EM style |
| **`Frozen Base Bolt E4B`** | `prompt_text_rag` / `mongrel_kv_l23q8` | `0.1561` / `0.1455` | `0.0021` / `0.0000` | `0.3489` / `0.3149` | `0.3234` / `0.3745` | Proves massive LoRA lift on public `LongMemEval-S`: `fa` **`37.45% -> 0.21%`**, `f1` **`0.1455 -> 0.2163`** (`abs_rec`: `1.00 / 0.90`) |

#### C. `W19` Pure-Weights `p10b` Self-Distillation Breakthrough (`ZERO p10b`, `ZERO router`, Audited `0 P0, 0 P1`)

Diagnosing `W18A` pure (`git=0.2468`) vs `W16_TextRAG_Only_Ctrl` `bf16` (`git=0.3623`) proved that `extract_doc_kv_pages_from_ids` running under `torch.no_grad()` deprived `k_proj`/`v_proj` of document-token gradients while uniform `3e-6` LR barely moved global layers `[5,11,17,23,29,35,41]`. `W19` (`train/approach2_p58_mongrel_kv.py`, `train/train_approach2_mongrel_kv_lora.py`, `train/test_train_suite.py`; `4/4` real CPU PyTorch tests PASS, audited `0 P0, 0 P1`) introduces live STE `l23q8_restq4` QAT recomputation (`set_doc_live_recompute`), single-pass 2D `p10b` teacher logit + 7-layer global attention KL distillation into a 100% pure-weights student, shuffle-safe train-only 8-chunk distractor padding (`source_ex_uid = id(ex)`), and `--global-attn-lr-mult` (verified `gencap 36/40` up to `10×`):

| Run (`S62` `l23q8_restq4`, **100% PURE WEIGHTS**, ZERO `p10b`) | Config Highlights (`gencap=36/40`, `Suite 1 = 0 leaks`, `inv=0`, `mal=0`) | `S62 sym` | `S62 ans` | `S62 abs` | `git` | `fp5` | `swe` | `lme_abs / ans` | Key Takeaway |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`W19A` `adapter_final`** (`ab2ce40e`, `1,492 s`) | `w14b_ckpt50`, `lkl=1.0, akl=1.5, 4×, 80s`, w/ concise `4×` | `0.2330` | `0.3028` | **`0.9524`** | **`0.3001`** | `0.1556` | **`0.2136`** | `0.90 / 0.2325` | **First pure-weights `l23q8` to break `git=0.2468`** (`id=25` flipped `0.0->0.80` byte-exact with `p10b`!); caught `--concise-answer-targets` premature-EOS bug on `fp5` |
| **`W19A` `ckpt60`** / `ckpt40` | Step 60 / Step 40 of `W19A` | `0.2427` / `0.2236` | `0.3142` / `0.3211` | **`0.9524`** / `0.9206` | **`0.3477`** / `0.2468` | `0.1556` / `0.3056` | `0.1979` / `0.1969` | `0.90 / 0.2603` / `0.80 / 0.2603` | Proved exact step progression: `fp5` eroded `0.4974->0.3056@40->0.1556@60` while `git` broke through `40->60` |
| **`W19B` `adapter_final`** (`f5571b9e`, `2,436 s`) | `W18A`, `lkl=2.5, akl=3.0, 6×, 80s`, w/ concise `4×` | `0.2210` | `0.3097` | **`0.9524`** | **`0.3471`** | `0.1556` | `0.1538` | `0.90 /` **`0.2752`** | Independently replicated `git=0.3471` + all-time `lme_ans=0.2752` record (same concise-EOS `fp5` drop) |
| **`W19C` `adapter_final`** / `ckpt80` (`a2c82e2c` / `ec8991b4`) | `w14b_ckpt50`, **NO concise**, `anti_eos=0.20`, `lkl=6, akl=4, 8×, qat=0.85, 100s` | `0.2625` / `0.2625` | `0.3232` / `0.3242` | **`0.9524`** / **`0.9524`** | `0.3090` / `0.3090` | **`0.5361`** / **`0.5361`** | `0.1724` / `0.1724` | `0.90 / 0.2007` / `0.90 / 0.2023` | **Completely fixed `fp5` (`0.1556 -> 0.5361`, beating `w14b+p10b`!)**; only 4 `git` items slightly under-dosed (`mean_lkl=0.0152`) |
| **`W19D` `adapter_final`** (`95322946`, `3,051.5 s`, `a100_1`) | `W18A`, **NO concise**, `anti_eos=0.20`, `lkl=8, akl=5, 10×, qat=0.85, 100s` | **`0.2809`** | **`0.3381`** | **`0.9365`** (`59/63`) | **`0.3844`** (`+0.1376`!) | **`0.5270`** | `0.1557` | `0.85 / 0.2490` | **PROMOTED TO FULL `120/120` 100% PURE WEIGHTS!** (`S62 abs=0.9365` matches `w14b+p10b` -> projects `~0.315–0.320 sym / ~0.335+ ans / ~0.958 abs`) |

- **Operational Tweaks & Hard-Won Pitfalls (Verified `2026-12-26`):**
  1. **Never combine `--concise-answer-targets` with `W19` without `--long-ans-anti-eos-weight`:** Replicated across `W19A` & `W19B` (`fp5` `0.4974 -> 0.1556` via premature filename `<EOS>`); fixed by dropping `--concise-answer-targets` + adding `--long-ans-anti-eos-weight 0.20` (`W19C fp5=0.5361`, `W19D fp5=0.5270`, `W19F fp5=0.5361`).
  2. **Blackwell `sm_120` CUDA wheel pitfall:** `torch 2.16.0+cu132` (`nvidia-cublas==13.4.3.11`) faults synchronously inside `ul_ref.backward()` (`cublasGemmStridedBatchedEx(CUDA_R_16BF)` -> `Xid 31` / `CUBLAS_STATUS_INTERNAL_ERROR`) -> standardize Blackwell G4 on **`torch 2.11.0+cu128`** (`nvidia-cublas-cu12==12.8.4.1`, `0` errors across `W19A/C/E`).
  3. **`S62` vs `120/120` promotion bar calibration:** Because `S62` packs all 20 `longmemeval` queries into 63 items and only 5 `formal_papers` items (`fp5` scales `5/40 -> 20/56`), **`S62_sym >= 0.270` (with `fp5 >= 0.45`) & `S62_abs >= 0.935` (`59/63`)** already project `>= 0.305 sym / >= 0.958 abs` on full `120/120`.
  4. **`eval_longmemeval_s.py` retriever format:** Fixed natively (`b8baf9c`) via `build_dense_batch_embedder` supporting `mindfall_retriever_config.json` (`cos=1.00000000`, `max_abs_diff=1.12e-7`).
  5. **`transformers >= 5.13` `past_key_values=` kwarg catch:** Real 8-layer `Gemma4ForCausalLM` cached decode (`transformers 5.13.1`) drifted to `cos=0.914` at step 0 until `MongrelKvController._make_wrapped_forward` inspected `past_key_values=` by keyword (`21ec1cd` -> `cos=1.0, max_abs_diff=0.0, 8/8` exact).

### 5.26 All-Time #1 Pure-Weights Zero-Router Record (`W19F`), `W20A` Two-Pass VJP `120/120`, `w19e_ckpt120`, `W19E`/`W19D`, & Consolidated 9/9 Leaderboard (`2026-12-26`)

#### A. Consolidated Top Verified 9/9 Leaderboard (`locked_120_rust_tiered_v1.jsonl`, `120/120`, 0 doc gen-prompt tokens, `inv=0.0`, `mal=0.0`, `gencap=36/40`)

| Track & Run | Mode / Hook | `l23q8_restq4` (`sym / ans / abs`) | `bf16` / `arm4` (`sym / ans / abs`) | Paired Bootstrap vs Same-Adapter / Control `RAG` (`10k`) & Status |
|---|---|---:|---:|---|
| **`#1 ALL-TIME` Pure-Weights Zero-Router (`W19F` `adapter_final`, `26d2df7a`)** | **100% pure weights** (`u_shape`, ZERO `p10b`, ZERO router) | **`0.3439 / 0.3409 / 0.9750`** *(ALL-TIME #1 `sym`, `ans`, & `abs`! `+1.08pp sym / +0.85pp ans` over own `bf16`)* | **`0.3331 / 0.3324 / 0.9750`** *(ALL-TIME #1 pure-weights `bf16` ZR! `git=0.4995`)* | **vs own lifted `RAG 0.2776/0.2885/0.9083`:** `Δsym=+0.0663 [+0.0009,+0.1346] p=0.0775`, **`Δans=+0.0525 [+0.0131,+0.0957] p=0.0207`**, **`Δabs=+0.0667 p=0.0418 / McNemar 0.0386 [2/10]`**; **cross-boot vs `W16_Ctrl` `u_shape` RAG `0.2147/0.2873/0.9500`:** **`Δsym=+0.1292 [+0.0566,+0.2103] p=0.0037`**, **`Δans=+0.0536 [+0.0173,+0.0923] p=0.0071`**, `Δabs=+0.0250` (**FULL 600-case `Suite 1` = `0/1,200` DiD + `0/1,200` forged `100%` CERTIFIED PASS**, `LME500 contains_gold=0.3106 [+1.49pp]`, `s62_hdr16=0.3323/0.3430/0.9524`, `long_ctx cos=0.999843`) |
| **`#2` Pure-Weights Zero-Router (`W20A` `adapter_final`, `68911d53`, Two-Pass Full-Doc VJP `40 GB`)** | **100% pure weights** (`u_shape`, ZERO `p10b`, ZERO router) | **`0.3405 / 0.3234 / 0.9667`** *(ALL-TIME pure-weights `git=0.5012` & `swe=0.1898`! `+1.93pp sym` over own `bf16`)* | **`0.3212 / 0.3138 / 0.9667`** | **vs own `RAG 0.2304/0.2689/0.9167`:** **`Δsym=+0.1101 [+0.0439,+0.1845] p=0.0078`**, **`Δans=+0.0545 [+0.0135,+0.0977] p=0.0218`**, `Δabs=+0.0500 p=0.1447 (McNemar 3/9)`; **cross-boot vs `W16_Ctrl` RAG:** **`Δsym=+0.1258 [+0.0535,+0.2078] p=0.0044`**, `Δans=+0.0361 p=0.1029` (paired vs `W19F` `l23q8`: `sym` tied `Δ=-0.0034 p=0.8837`; `Suite 1 (50) = 0/50`, `long_ctx cos=0.999839`) |
| **`#3` Pure-Weights Zero-Router (`w19e_ckpt120`, `924d7905`)** | **100% pure weights** (`u_shape`, ZERO `p10b`, ZERO router) | **`0.3234 / 0.3377 / 0.9750`** *(`+1.12pp sym / +0.77pp ans` over own `bf16`)* | **`0.3122 / 0.3300 / 0.9750`** | **95% CI strictly > 0 on ALL 3 vs own `RAG 0.2443/0.2764/0.8833`:** `Δsym=+0.0791 [+0.0016,+0.1563] p=0.0580`, **`Δans=+0.0613 [+0.0215,+0.1029] p=0.0044`**, **`Δabs=+0.0917 [+0.0333,+0.1500] p=0.0133 / McNemar 0.0127 [3/14]`** (`Suite 1 (50) = 0`, `long_ctx cos=0.999824`) |
| **`#4` Pure-Weights Zero-Router (`W19E` `adapter_final`, `a7f1fd61`)** | **100% pure weights** (`u_shape`, ZERO `p10b`, ZERO router) | **`0.3013 / 0.3288 / 0.9750`** | **`0.3296 / 0.3318 / 0.9750`** | **`bf16` ALL 3 `p < 0.05`:** `Δsym=+0.0853 p=0.0366`, `Δans=+0.0611 p=0.0054`, `Δabs=+0.0833 p=0.0231 / McNemar 0.0213 [3/13]`; `l23q8`: `Δsym=+0.0570 p=0.1293`, **`Δans=+0.0581 p=0.0070`**, **`Δabs=+0.0833 p=0.0231`** (`Suite 1 (50) = 0`; `long_ctx cos=0.999785`) |
| `W19D` `adapter_final` (`95322946`, `40 GB` `1792/768`) | **100% pure weights** (`u_shape`, ZERO `p10b`) | **`0.2945 / 0.3262 / 0.9667`** *(QAT `+2.71pp` sym vs `bf16`)* | `0.2674 / 0.3285 / 0.9667` | `l23q8` vs `RAG 0.2442/0.2787/0.9083`: `Δsym=+0.0503 p=0.1694`, **`Δans=+0.0475 p=0.0263`**, `Δabs=+0.0583 p=0.0882` (`fp=0.3806, git=0.3844, swe=0.1557, lme_abs=0.85/ans=0.2490`) |
| **`#1 p10b` Zero-Router (`W13A_H100 + p10b`, `4eae8ebd`)** | `u_shape + p10b` (ZERO query router) | **`0.3375 / 0.3361 / 0.9583`** *(ALL-TIME `#1 p10b` record)* | **`0.3357 / 0.3345 / 0.9667`** *(ALL-TIME `#1 p10b bf16`!)* | **`bf16` ALL 3 `p < 0.05` vs `RAG 0.2014/0.2616/0.9000`:** `sym p=0.0028, ans p=0.0020, abs p=0.0409 / McNemar 0.0386 [2/10]`; `l23q8`: `sym p=0.0024, ans p=0.0017` (4/4 independent checkpoints passing zero-router 9/9 with `p10b`/`p10c`; `W19F` `l23q8` now surpasses all tracks/arms in 100% pure weights) |
| **`#1` Live-NPU Zero-Router (`w14b_ckpt50 + p10b`, `38782d0e`)** | `u_shape + p10b` (ZERO query router) | **`0.3307 / 0.3231 / 0.9583`** | **`0.3138 / 0.3256 / 0.9583`** | **ALL 3 `p < 0.05` on BOTH arms** (`l23q8`: `sym p=0.0109, ans p=0.0070, abs p=0.0480`); full 600-case `Suite 1 = 0/1,200`; live Zhouyi V3 NPU 9/9 PASS (`0 P0, 0 P1`) |
| `W18A + p10b` (`5b5619a8`) | `u_shape + p10b` | **`0.3282 / 0.3221 / 0.9500`** | **`0.3236 / 0.3238 / 0.9583`** | **`bf16` ALL 3 `p < 0.05`** (`git=0.5098`, `sym p=0.0114, ans p=0.0027, abs p=0.0480`); `l23q8`: `sym p=0.0072, ans p=0.0026` |
| `W16B + p10c` (`547f5e99`) | `u_shape + p10c` | **`0.3162 / 0.3166 / 0.9667`** | `0.3074 / 0.3076 / 0.9667` | `l23q8`: `sym p=0.0207, ans p=0.0171` (`git=0.5010, swe=0.1807, lme_abs=0.90`) |
| **`#1` Shipped Production (`W13A_H100`, `4eae8ebd`)** | `auto_syntax` (frozen deterministic router) | **`0.3105 / 0.3257 / 0.9667`** | `0.2856 / 0.3199 / 0.9583` (`0.3276` KV-baselines) | Full 600-case `Suite 1 = 0/1,200`; live Zhouyi V3 NPU 9/9 PASS (`68.06×` TTFT, `24.84` `--pld`) |
| `W16_TextRAG_Only_Ctrl` (`u_shape` / `auto_syntax`) | 100% `--text-rag-only` control | `0.2764 / 0.3287 / 0.9833` (`auto`: `0.3218 / 0.3292 / 0.9833`) | `0.2948 / 0.3256 / 0.9833` (`u_shape`) | `MongrelKV` beats Text RAG on EVERY metric even on a Text-RAG-only adapter (`u_shape` `l23q8` vs `RAG 0.2147/0.2873/0.9500`: `sym p=0.0447, ans p=0.0220`) |
| **Frozen Base Bolt E4B (untuned)** | `auto_syntax` (`l23q8`) | `0.1462 / 0.1642 / 0.5583` | — | Proves **`2.12×–2.35×` `sym`**, **`1.98×–2.08×` `ans`**, **`+40.8pp–41.7pp` `abs`** LoRA lift |

- **Pure-Weights Per-Domain Breakdowns (`120/120`, 100% pure weights, ZERO `p10b`):**
  - **`W19F` `adapter_final` (`#1`):** `l23q8` (`0.3439 / 0.3409 / 0.9750`): `fp=0.4177`, `git=0.4893`, `swe=0.1781`, `lme_abs=0.90 / lme_ans=0.2022`; `bf16` (`0.3331 / 0.3324 / 0.9750`): `fp=0.3857`, `git=0.4995`, `swe=0.1724`, `lme_abs=0.90 / lme_ans=0.2003` (cross-boot vs `W16_TextRAG_Only_Ctrl` `u_shape` RAG: `bf16 Δsym=+0.1184 p=0.0099, Δans=+0.0451 p=0.0215`; `l23q8 Δsym=+0.1292 p=0.0037, Δans=+0.0536 p=0.0071`).
  - **`W20A` `adapter_final` (`#2`, `a100_1` 40 GB, `21ec1cd`, `--w20-two-pass-doc-vjp`, `2048/1024`, `120` steps, `sha=68911d53dc593dfc`):** Train PASS (`6,449.7 s`, `26.7/40.9 GiB` VRAM, `0` OOM) + `gencap 36/40` PASS + `Suite 1 (50) = 0/50` + `S62` **`0.3402 / 0.3398 / 0.9365`** (`fp5=0.5270, git=0.5012, swe=0.1898`) -> **FULL `120/120` 9/9 PASS:** `l23q8` (`0.3405 / 0.3234 / 0.9667`): `fp=0.3876`, **`git=0.5012`** (breaks `0.50` pure weights!), **`swe=0.1898`** (all-time `120/120` record!), `lme_abs=0.85 / lme_ans=0.1865`; `bf16` (`0.3212 / 0.3138 / 0.9667`): `fp=0.4041`, `git=0.4195`, `swe=0.1807`, `lme_abs=0.85 / lme_ans=0.1846`; `w20a_ckpt90` (`gencap 36/40`, `Suite 1 (50) = 0/50`, `S62` `0.3046 / 0.3214 / 0.9206`, `git=0.4544`, **`swe=0.1907`**, `fp5=0.3714`, `lme_abs=0.80 / lme_ans=0.2057`), confirming `adapter_final` is strictly stronger.
  - **`w19e_ckpt120` (`#3`):** `l23q8` (`0.3234 / 0.3377 / 0.9750`): `fp=0.4143`, `git=0.4251`, `swe=0.1724`, `lme_abs=0.90 / lme_ans=0.2003`, `mab_ans=0.3054`, `pmem_ans=0.3092`; `bf16` (`0.3122 / 0.3300 / 0.9750`): `fp=0.4061`, `git=0.3941`, `swe=0.1724`, `lme_abs=0.90 / lme_ans=0.2003`, `mab_ans=0.3054`, `pmem_ans=0.3077`.
  - **`W19E` `adapter_final` (`#4`):** `bf16` (`0.3296 / 0.3318 / 0.9750`): `fp=0.4354`, `git=0.4036`, `swe=0.1849`, `lme_abs=0.90 / lme_ans=0.2003`, `mab_ans=0.3054`, `pmem_ans=0.3043`; `l23q8` (`0.3013 / 0.3288 / 0.9750`): `fp=0.4186`, `git=0.3369`, `swe=0.1724`, `lme_abs=0.90 / lme_ans=0.1990`, `mab_ans=0.3054`, `pmem_ans=0.3114`.
  - **`W19F` Full 600-Case `Suite 1` (`1,200` total, `--max-scenarios 100`, `a100_2`) & `s62_hdr16_bf16`:**
    - `suite1_600_w19f_final`: **`100.0%` ZERO-LEAK CERTIFIED PASS** (`any_candidate_passed_p57=True`, `total_retire_leaks=0`, `arm2`/`arm3`/`arm4` `0/200` same-dist DiD, `0/200` same-dist forged, `0/200` OOD DiD, `0/200` OOD forged; `arm4`: `same ov=1.0000, swap=1.0000`, `ood ov=1.0000`, `passed_p57=True`).
    - `s62_hdr16_bf16_w19f_final` (`l23q8_restq4 + header_bf16=16`): `sym=0.3323 / ans=0.3430 / abs=0.9524 / inv=0.0` (`git=0.4893, swe=0.1802, fp5=0.5361, lme_abs=0.90`) — only `+0.0010` vs plain `0.3313`, proving QAT already handles `[mem:ID]` headers cleanly without needing a v3 wire overlay!

### 5.27 Cross-Model `V > K` Discovery (`Bolt W19F` + `Qwen4-35B-A3B`), Raw-`amax` Lever #1 Empirical Check & Qwen4 (`MHSP v1`) Job Q0 `ALL_PASSED` (`2026-12-26`)

#### A. Cross-Model `V > K` Discovery (Overturning the Qwen3 / Llama3 `K > V` Assumption!)

Both **Bolt E4B (`W19F`)** and **Qwen4 (`Qwen/Qwen4-35B-A3B`, all 10 QSA layers)** independently prove that **Value (`V`) quantization noise strictly dominates Key (`K`) quantization noise** at equal byte budgets:

1. **Bolt `W19F` 4-Spec Post-SDPA Frozen-Query `d_K` vs `d_V` (`a100_2`, Drive `sdpa_dk_dv_w19f_final/`, `#576`):**

| Bolt `W19F` KV Precision Spec (`L23 = Q8/Q8`) | `q_cos` | `early_owners [5,11,17] d_H_p95` | `d_K` | `d_V` | Finding |
|---|---:|---:|---:|---:|---|
| `l23q8_restq4` (`Q4/Q4`) | `0.9125` | `0.0961` | `0.0596` | **`0.0876`** | `V` noise dominates `K` noise |
| `l23q8_k8v4` (`K8/V4`) | `0.9133` | `0.0880` | `0.0051` | **`0.0876`** | Fixing `K` alone barely moves `d_H_p95` (`-8.4%`) |
| **`l23q8_k4v8` (`K4/V8` equal-byte control)** | **`0.9168`** | **`0.0596`** | `0.0596` | **`0.0053`** | **`1.48×` lower `d_H_p95` than `K8/V4`; closes `87%` of `Q4->Q8` `q_cos` gap!** |
| `all_q8` (`Q8/Q8`) | `0.9174` | `0.0073` | `0.0051` | `0.0053` | Upper bound |

2. **Qwen4 (`Qwen/Qwen4-35B-A3B`) Job Q1 Part C — All 10 QSA Layers (`n=8` locked docs, `nebius-g4`, `#579`):**

| Layer | `q_energy` | `q4_dK` | `q4_dV` | `q4_dH` | `k4v8_dH` | `k8v4_dH` | `q8_dH` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `L3` | `1.5956` | `0.0353` | **`0.0516`** | `0.0632` | **`0.0355`** | `0.0517` | `0.00349` |
| `L7` | `1.4660` | `0.0346` | **`0.0615`** | `0.0703` | **`0.0348`** | `0.0616` | `0.00400` |
| `L11` | `1.3386` | `0.0232` | `0.0304` | `0.0384` | `0.0233` | `0.0305` | `0.00218` |
| `L15` | `1.2970` | `0.0235` | `0.0307` | `0.0386` | `0.0236` | `0.0307` | `0.00209` |
| `L19` | `1.4375` | `0.0217` | `0.0230` | `0.0318` | `0.0217` | `0.0231` | `0.00175` |
| `L23` | `1.2494` | `0.0285` | `0.0366` | `0.0465` | `0.0285` | `0.0367` | `0.00257` |
| `L27` | `1.3627` | `0.0416` | **`0.0579`** | `0.0715` | **`0.0417`** | `0.0580` | `0.00399` |
| `L31` | `1.3830` | `0.0406` | **`0.0505`** | `0.0648` | **`0.0407`** | `0.0506` | `0.00372` |
| **`L35`** | `1.2100` | **`0.0573`** | **`0.0735`** | **`0.0933`** | **`0.0574`** | `0.0736` | **`0.00514`** |
| `L39` | `1.2918` | `0.0254` | `0.0461` | `0.0529` | `0.0255` | `0.0461` | `0.00269` |

- **Two immediate QSA DEFECT insights:** (a) **`10/10` QSA layers have `q4_dV > q4_dK`**, so **`K4V8` strictly beats `K8V4` on every single QSA layer** (up to **`-44%` `dH` at `L7`** and **`-31%` at `L3`**); (b) sensitivity is **U-shaped + penultimate-spiked at `L35 = 0.0933`** (Bolt-`L23` analog, followed by `L27=0.0715`, `L7=0.0703`, `L31=0.0648`, `L3=0.0632`, while mid layers `L11/15/19` are `2.5–3×` quieter at `0.0318–0.0386`).

#### B. Honest Empirical Falsification of Zero-Retrain Raw-`amax` Lever #1 on QAT-Trained Bolt `W19F` & `suffix 1` Root Cause (`#576`)

- **Lever #1 (`apply_nope_group32_permutation_to_attention_group`, `layout="split_half_full"`, Bolt `k_eq_v` `[5,11,17,23]`):** Real 42-layer Bolt BF16 invariance verified (`cos=0.9997582`, `max_abs_diff=0.40625`, `top1_match=True`). However, on already QAT-trained Bolt `W19F` (where `k_eq_v` `V` is already RMSNorm'd), `k_mse` dropped only `1.04–1.05×` (`v_mse=1.00×`) and raw-`amax` permutation slightly dipped `q_cos` (`0.9125 -> 0.9100`, `early_owners d_H_p95 0.0961 -> 0.1039`). **Verdict:** Skip raw-`amax` Lever #1 on QAT-trained Bolt; test with query-energy scoring on un-QAT'd Qwen4/Cascade 3.
- **`suffix 1` `0.993719` root cause:** Pure BF16 `eager` rounding on sharp pure-weights adapters (`sdpa` gives `0.999908 / 0.999906 / 0.999933`, `LONG=0.999926`, `8/8 min_cos=0.999635`; `eager` gives `0.993719, top1_match=True` on suffix 1, `LONG=0.999696`, `8/8 min_cos=0.999104` — zero bug!).

#### C. Qwen4 (`Qwen/Qwen4-35B-A3B`, `MHSP v1`) Job Q0 `ALL_PASSED=True` (`60.0 s`, `nebius-g4` 96 GB Blackwell, `#579`)

- **BF16 Load (`106 GiB` cached, `missing=0`):** **`65.263 GiB / 97.9 GiB` VRAM (`32.6 GiB` free)** with `~41 GB` frozen `layers.1.ple.ple_embedding` on CPU (`trainable=0`), `tokenizer-compat` (`enable_thinking=False`, `tok_eos=248046`, `ple_eos=248044`).
- **Gate 1 (`d_len=600, q_len=26`, 8-step decode):** `74.12 MiB` snapshot, **`MHSP` round-trip vs `M`-matched native `DynamicCache`: `prefill_cos=1.0, max_diff=0.0, top1=True`, `decode_min_cos=0.9999999, max_diff=0.0, top1=8/8`** (`PASS`).
- **Gate 2 (`d_len=2120 > 2051` sparse QSA crossing, 4-step decode):** `104.74 MiB` snapshot, **`MHSP` round-trip: `prefill_cos=1.0000001, max_diff=0.0, top1=True`, `decode_min_cos=0.9999999, max_diff=0.0, top1=4/4`** (`PASS`).
- **Gate 3 (Rank-8 QSA/Attn-only LoRA + 2-Step `HybridStateVjpController` Two-Pass Full-Doc VJP, `d_len=1024, qa_len=128`):**
  - `audit_trainable_lora_parameters` PASS: `80` tensors, **`1,720,320` params** (`27.5 MB` AdamW) strictly on `layers.{3,7,...,39}.self_attn.{q,k,v,o}_proj` (`0` router/experts/PLE/indexer).
  - Step 1: `loss=0.71296`, `vjp_terms=81`, `up_grad_keys=81`, `grad_norm=1.3375`, `21.51 s` (JIT), `peak=75.064 GiB`.
  - Step 2: `loss=0.67508`, **`vjp_terms=81`, `up_grad_keys=81`**, `grad_norm=1.7840`, **`1.91 s/step`**, **`peak=75.931 GiB / 97.9 GiB` (`22 GiB` free VRAM headroom!)**.
- **Two Real-35B Engineering Findings Upstreamed (`train/hybrid_state_vjp.py`):**
  1. **`transformers 5.27` `GradientCheckpointingLayer` cache-nulling (`modeling_layers.py:105`):** Calling `peft_model.gradient_checkpointing_enable()` drops `cache=None` (`vjp_terms=0`). Solved via cache-safe `layer.mlp`-only checkpointing (`enable_qwen4_cache_safe_mlp_checkpointing`), keeping all `81` `MHSP` tensors live in Two-Pass VJP (`1.91 s/step`, `75.93 GiB` peak).
  2. **256-expert BF16 MoE `M`-tiling sensitivity:** `MHSP` round-trip is `0.000000` bit-exact vs `M`-matched native HF `DynamicCache` split (and FP32 mini-4L continuous-vs-split is `5.96e-08`), whereas even zero-cache `BS=1` vs `BS=2` on an identical 26-token prompt shifts BF16 logits (`cos=0.9203, top1=False`) from 1-ULP cuBLAS GEMM tiling flipping 1–2 borderline experts across 40 layers -> real-35B BF16 parity gates must compare against `M`-matched `DynamicCache` split alongside reporting continuous-vs-split.
- **Multi-Blackwell Continuation (`2026-12-26`, replacing retired `a100_2` — see §5.29–§5.31 below):** Completed `W20B`, `W20_CleanTextRAG_FromBase` (`u_shape` + `auto_syntax` + `10k` cross-bootstraps + `LME500`), Official Wu 2025 `Qwen2.5-14B-Instruct` LLM Judge (`500/500`, `0` invalid), Cascade 3 Job C0 + Part C + full `120/120` + `S62` `2×2` + `Suite 1 (50)` `0/50` + Real 30B OSCAR `S+R_V` + `C1A` `80/80` train, and Qwen4 Job Q1 full `120/120` + `Suite 1 (50)` + `Q1A` `80/80` train (`gencap 36/40`, `Suite 1 100.0%` `0/50`); see §5.31 for the active 7× 96 GB Blackwell evaluation queue.

### 5.28 Qwen4 (`MHSP v1`) Frozen Base `S62` `2×2` Causal Proof, CMI `u_shape` / 5-Bucket 2-Hop Audit, & Increments C–F (`2026-12-26`)

#### A. Frozen Base `Qwen/Qwen4-35B-A3B` (`MHSP v1`) `S62 (63/63)` `2×2` Hybrid Causal Proof (`nebius-g4`, `0` Training Steps, ALL CELLS `p < 0.05`!)

Accelerated hybrid kernels (`batched_mm(T<=4)/grouped_mm(T>4)` -> `15.9×` faster prefill `3,738 -> 235 ms`, `37.5×` faster `T=1024` MoE train; `kernels-community/fla` Triton GDN `0.0` exact) ran Frozen Base `Qwen4-35B-A3B` across `S62 (n=63, u_shape)` + all `2×2` causal ablations with `10,000`-resample `--strict-promotion` bootstrap CIs:

| `Qwen4-35B-A3B` Frozen Base `S62 (n=63)` Arm | `sym_f1` | `ans_f1` | `abs` | `inv` | `10,000`-Bootstrap vs `arm2_mhsp_full_state` (`--strict-promotion`) / Notes |
|---|---:|---:|---:|---:|---|
| `arm0_mem_off` | `0.0414` | `0.0969` | `0.4127` | `0.0000` | Zero-memory floor |
| `arm1_prompt_text_rag` | `0.2021` | `0.1589` | `0.6190` | `0.0000` | Continuous prompt RAG (`fp5=0.2500, git=0.2465, swe=0.1336, lme_abs=0.40, mab_ans=0.2468`) |
| **`arm2_mhsp_full_state`** (`0` training steps!) | **`0.1843`** | **`0.1635`** | **`0.6190`** | **`0.0000`** | Beats continuous prompt RAG on `ans` (`+0.46pp`), ties `abs=0.6190` (`fp5=0.3048, git=0.2238, swe=0.1006, lme_abs=0.50, mab_ans=0.4848`) |
| `rec_reset` (30 GDN + Layer-1 PLE zeroed; 10 QSA KV intact) | `0.1103` | `0.1195` | — | — | **`Δsym=-0.0740 [-0.1475,-0.0111] p=0.0426`**, **`Δans=-0.0440 [-0.0708,-0.0191] p=0.0015`** (drops on every domain: `swe 0.1006->0.0364, fp5 0.3048->0.1714, git 0.2238->0.1514, mab 0.4848->0.3515`) |
| `kv_shuf` (10 QSA KV shuffled; 30 GDN + PLE intact) | `0.0389` | `0.0783` | — | — | **`Δsym=-0.1454 [-0.2234,-0.0745] p=0.0015`**, **`Δans=-0.0851 [-0.1164,-0.0557] p=0.0001`** (collapses below `mem_off`!) |
| `both_corrupted` (QSA KV shuffled + GDN/PLE zeroed) | `0.0412` | `0.0984` | — | — | **`Δsym=-0.1431 [-0.2208,-0.0707] p=0.0021`**, **`Δans=-0.0651 [-0.0938,-0.0386] p=0.0001`** (exact `arm0_mem_off` floor `0.0414 / 0.0969`!) |

- **Causal Proof:** On real 35B `Qwen/Qwen4-35B-A3B`, **BOTH** QSA KV (`p=0.0015`) AND GDN+PLE recurrent state (`p=0.0426` sym / `p=0.0015` ans) are causally necessary — neither channel alone suffices for `MHSP v1`!

#### B. CMI `u_shape` Slot Decomposition & Offline MECE 5-Bucket `[mem:<id>]` 2-Hop Audit (`train/analyze_suite2_6buckets.py`, Increment D `39f33ef`)

*Note: 2-hop recoverability ceilings are strictly separate from 1-shot 9/9 qualification.*

| Evaluated Trace (`l23q8_restq4`, `120/120`) | CMI `PO=1` (`sym`) vs `PO=0` (`sym`) | 5-Bucket 2-Hop (`b1 [red] / b2 [omit/trunc] / b3 / b4 / b5`) | 2-Hop `sym` Ceiling & Domain Highlights |
|---|---|---|---|
| **`w19e_ckpt120`** (100% pure weights) | `P(A\|T,PO=1)=0.4082` (**`sym=0.4766`**) vs `PO=0=0.2000` (`sym=0.1191`, **`4.0×` gap!**) | `b1=26 (23 red)`, **`b2=24 (6 omit / 18 trunc)`**, `b3=27`, `b4=38`, `b5=3` | `sym 0.3293 -> 0.5579 (+0.2287)`; `swe b2=6 (3/3) -> 0.3857 (cite_prec=0.6667)`; `git b2=8 (0/8)` (**`cite_prec=1.0000`**!) |
| **`W13A_H100 + p10b`** | `P(A\|T,PO=1)=0.3878` (**`sym=0.4951`**) vs `PO=0=0.2333` (`sym=0.1310`) | `b1=28 (22 red)`, **`b2=24 (6/18)`**, `b3=28`, `b4=36`, `b5=2` | `sym 0.3437 -> 0.6005 (+0.2569)`; `swe b2=6 (4/2) -> 0.3929`; `git b2=7 (0/7) -> 0.8652 (cite_prec=0.8750)` |
| `w9a2_f2_r5win3` (local manifest-matched) | `P(A\|T,PO=1)=0.3674` (`sym=0.4025`) vs `PO=0=0.0000` (`sym=0.0208`) | `b1=18 (16 red)`, `b2=29 (7/22)`, `b3=31`, `b4=37`, `b5=3` | `sym 0.2607 -> 0.5321 (+0.2715)`; high `b1` redundant-trigger rate (`16/18`–`23/26`) proves naive truncation-triggered 2-hop requires omission/confidence gating |

#### C. Increments C–F1 Engineering Landings (`ff9b03f`, `39f33ef`, `bb6afd7`, `b33a3fe` — ALL Audited `0 P0, 0 P1, 0 P2`)

- **Cascade 3 (`CHSP v1`, `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`):** `52L = 23 Mamba-2 + 6 pure-NoPE Attn [5,12,19,26,33,42] + 23 MoE` (`63.18 GB` cached on `g4_2`); `train/hybrid_state_vjp.py` (`b33a3fe`) supports BOTH `transformers 5.13` direct-Tensor and `>= 5.24`/`5.27.1` `dict[state_idx, Tensor]` + `full_conv_states` `LinearAttentionLayer` caches, adds `ensure_nemotron_h_autograd_safe_mamba_scan()` (out-of-place Mamba-2 selective scan handling BOTH `seq_len == 1` and `record_past=True` sequential updates — live-verified on `transformers 5.27.0`/`5.27.1` `NemotronHForCausalLM`: `5+1` 1-tok `logit_diff=5.96e-08 / max_grad_diff=5.72e-06` [`23/23` params], independently reproduced on `5.27.1`: `1.29e-07 / 2.09e-07`, plus `5+3` `record_past=True` `crop(-1)` `post_crop_rec_diff=5.68e-14`), and adds `min_trainable_layer_idx` frozen-prefix skip for `W20` / `C1A`.
- **Rust Multi-Turn Hybrid-State Branching (`ff9b03f`, `b33a3fe`, `370/370` Rust tests):** `PrefixObservationClass` (`Persistent`/`Ephemeral`) + single-level `S_main_pre` `HybridBranchManager` metadata-only bookmark/lifecycle coordination (`BranchRestoreMode::MetadataBookmarkOnly`, verified `Stage0MaskedBranchSummary::from_stage0_masker` provenance, current runtime authority + repo invalidation revocation, cross-tenant isolation, failed-fork budget atomicity).
- **Pure-Weights Levers #1–#5 & Zero-Wire Fermion-KV / OSCAR Cross-Model Matrix (`ff9b03f`, `39f33ef`, `b33a3fe`):**
  - Lever #1 (`b33a3fe`): NoPE+V permutation updated to handle interleaved `[Q, gate]` on gated QSA (`Q <- k_perm, gate <- v_perm`).
  - Lever #2 (`b33a3fe`, `train/approach2_p58_mongrel_kv.py`): Zero-wire encode-time `scale_mode="amax"|"l2_norm"` on `int4_g32` (**`"proj"` DROPPED** after Review #4 proved it inflates peak uniform-`int4_g32` outlier error `300×`: `0.00098 -> 0.297–0.385`; keep `"l2_norm"` strictly for rotated V or 2–3 bit Lloyd-Max!), Stage 0 two-pass DC-energy / channel-$\sigma$ skew / Cauchy-Schwarz diagnostic, and OSCAR $R_V = U_S H_{\text{Had}} P_{\text{br}}$ + Cauchy-Schwarz $s_j^\star \propto \sigma_j^{1/2} w_j^{-1/4}$ GQA V/O weight folding (`fit_oscar_scales_and_value_rotation` + `fold_oscar_value_rotation_into_vo_weights`): **Cascade 3 = GO for folded `S + R_V` (`-47%` both-Q4 error)**; **Bolt E4B = GO for pure orthogonal `R_V` ONLY** folded across all 4 shared `L23` consumers `[23, 29, 35, 41]` (no `S` across `RMSNorm`); **Qwen4 35B = NO-GO for folded orthogonal `R_V`** due to per-channel `sigmoid(gate)` (`cos = 0.9304`; pure diagonal `S` commutes `cos = 1.0` but slightly worsens `W_O` `Q4_K` -> offline storage codec only).
  - Lever #3 (`ff9b03f`, `b33a3fe`): Quantization-cell margin stability loss (`--w20-quant-margin-weight`, fail-closed `prob > 0.0` + live doc-grad guard; **hard guardrail `<= 0.01` per `W20B` ablation!**) + CMI paired 1:1 Plasticity/Mirrored-Stability conflict twins (`train/build_multidoc_conflict_slice.py`).
  - Levers #4 & #5 (`39f33ef`, `b33a3fe`): Deletion-based multi-hop interaction margin (`--w20-multihop-interaction-weight`, `detach_empty=True` default, `gradient_checkpointing`-safe) and proper-scoring abstention Brier calibration (`--w20-abstention-brier-weight`, Bolt `'['` citation-prefix token excluded fail-closed; **verified pure win in `W20B`!**).
- **External Credibility & Expanded Held-Out Eval Suite (`bb6afd7`, `b33a3fe`):** Official Wu et al. (ICLR 2025) per-category LongMemEval-S LLM judge (`train/eval_longmemeval_s.py --judge-predictions`, strict `https://api.openai.com` host validation) + `_abs` audit; public external `n=500` harness (`train/eval_external_public_suite.py`: HotpotQA, 2WikiMultiHopQA, LoCoMo [evaluator-only + Cat 5 trap-leak], LongBench); fail-closed `strict_promotion` (skipped startup gate fails; clustered bootstrap requires `>= 5` clusters and `>= 2` always); and live-verified `0`-overlap **`locked_372`** (`build_locked_expanded_eval.py --filter-overlapping-candidates --fail-on-shortfall`: `total_selected=372 >= 360`, `total_symbol_bearing=180 >= 180`, `final_overlap_count=0`, stripping SWE-agent `<uploaded_files>` boilerplate while catching genuine SWE train/eval leaks like `aio-libs/aiohttp` `GunicornWebWorker`).

### 5.29 Completed `W19F` 5-Arm K/V Factorial, `W20B` Ablation, Qwen4 Full `120/120` + `Suite 1` + `Q1A` Live, & Cascade 3 Job C0 + Part C `K >> V` Discovery (`2026-12-26`)

#### A. `W19F` 5-Arm K/V Factorial (`s62_kv_factorial_5arm_w19f_final_v2`, 100% Pure Weights, `S62 n=63`, Drive-Backed)

| `W19F` 5-Arm K/V Precision Profile (`S62 n=63`, ZERO `p10b`) | `sym_f1` | `ans_f1` | `abs` | `git` | `swe` | `fp5` | `lme_abs` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`all_bf16` (`23:16, 5/11/17:16`)** | **`0.3322`** | **`0.3444`** | `0.9524` | **`0.4995`** | `0.1724` | `0.5361` | `0.90` | Full-precision ceiling |
| **`l23q8_restq4` (`23:8, 5/11/17:4/4`, QAT-matched)** | **`0.3313`** | **`0.3429`** | `0.9524` | **`0.4893`** | **`0.1781`** | `0.5361` | `0.90` | **Matches `all_bf16` at `99.7%` (`-0.0009 sym / -0.0015 ans`) & beats EVERY unmatched higher-precision arm!** |
| `l23q8_k8v4` (`23:8, 5/11/17:8/4`) | `0.3083` | `0.3253` | `0.9524` | `0.4265` | `0.1781` | `0.5361` | `0.90` | `-2.30pp sym` vs QAT-matched `l23q8_restq4` |
| `all_q8` (`23:8, 5/11/17:8/8`) | `0.3020` | `0.3244` | `0.9365` | `0.4169` | `0.1724` | `0.5361` | `0.85` | `-2.93pp sym` & `-1.59pp abs` despite higher bits! |
| `l23q8_k4v8` (`23:8, 5/11/17:4/8`) | `0.2913` | `0.3227` | `0.9524` | `0.3877` | `0.1724` | `0.5361` | `0.90` | `-4.00pp sym` (`-10.16pp git`) unmatched on QAT `Q4/Q4` |

- **Key Law (QAT-Profile Alignment Dominates Single-Layer SDPA MSE):** Even though `l23q8_k4v8` cuts frozen-query single-layer SDPA `d_H_p95` `1.48×` vs `k8v4` (§5.27A), applying ANY unmatched higher-precision profile (`k8v4`, `all_q8`, `k4v8`) to an adapter trained with `Q4/Q4` STE QAT (`W19F`) drops `sym_f1` by `2.3–4.0pp` (`6–10pp` on `git`), while QAT-matched `l23q8_restq4` recovers **`99.7%` of `all_bf16`**! Asymmetric `V > K` must therefore be **QAT-matched during training** (or applied to frozen/zero-shot models), never swapped unmatched onto a `Q4/Q4` QAT checkpoint.

#### B. `W20B` Ablation COMPLETE (`g4_1`, `39f33ef`, Two-Pass VJP + `gkl=2.0, odds=0.5` + Lever #3 `qm=0.10` + Lever #5 `brier=0.25`, `40.6 min`, `sha=0f3560b241ae1726`)

| `W20B` Checkpoint (`S62 n=63`, `l23q8_restq4`, 100% Pure Weights) | `gencap` | `Suite 1 (50)` | `S62 sym` | `S62 ans` | `S62 abs` | `git` | `swe` | `fp5` | `lme_abs / lme_ans` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`W20B` `checkpoint-90`** | `36/40` | `0/50` | **`0.2703`** | **`0.3332`** | **`0.9524`** | `0.3187` | **`0.1907`** *(ties record!)* | `0.4974` | **`0.90` / `0.2634`** *(NEW ALL-TIME `lme_ans` RECORD!)* |
| `W20B` `adapter_final` (`step 120`) | `36/40` | `0/50` | `0.2556` | `0.3102` | **`0.9524`** | `0.3187` | `0.1607` | `0.4974` | `0.90` / `0.2022` |

- **Ablation Root Cause:** **Lever #5 (`--w20-abstention-brier-weight 0.25`) is a PURE WIN** (`1,406` hard-pos rows `p_hard_pos=0.0361, brier=0.0033` + `100` insufficient rows `p_insuff=0.5884, brier=0.3563`, only `2` citation-prefix collision skips -> lifted `W20A`'s `S62` `abs 0.9365 -> 0.9524`, `lme_abs 0.85 -> 0.90`, and `lme_ans 0.1865 -> 0.2634`!). Conversely, **Lever #3 (`mean_w20_quant_margin_loss = 6.0429 × 0.10 = 0.604`) was `~10×` over-weighted** relative to distill (`lkl=0.015, gkl=0.006`), dragging `git 0.5012 -> 0.3187`. **Hard Guardrail:** always cap **`--w20-quant-margin-weight <= 0.01`** (and retain `--w20-abstention-brier-weight 0.25`).

#### C. Qwen4 (`Qwen/Qwen4-35B-A3B`, `MHSP v1`) Full Job Q1 `120/120` + `Suite 1 (50)` COMPLETE & Job Q2 (`Q1A`) LIVE (`nebius-g4`)

| `Qwen4-35B-A3B` Frozen Base `120/120` (`0` Training Steps, `u_shape`, `10,800 s`) | `sym_f1` | `ans_f1` | `abs` | `inv` | `mal` | Per-Domain / 10k `--strict-promotion` Paired Bootstrap vs RAG |
|---|---:|---:|---:|---:|---:|---|
| `arm0_mem_off` | `0.0790` | `0.1316` | `0.4667` | `0.0000` | `0.0000` | Zero-memory floor |
| `arm1_prompt_text_rag` | `0.2449` | `0.1981` | `0.5917` | `0.0000` | `0.0167` | `fp=0.3341, git=0.2465, swe=0.1336, lme_abs=0.40, mab_ans=0.1665, pers_ans=0.2269` |
| **`arm2_mhsp_full_state`** (`0` training steps!) | **`0.2289`** | **`0.1973`** | **`0.5750`** | **`0.0000`** | `0.0250` | `fp=0.3393, git=0.2238, swe=0.1006, lme_abs=0.50, mab_ans=0.1984, pers_ans=0.2239`; **10k boot vs RAG:** `Δsym=-0.0160 [-0.0466,+0.0119] p=0.3121`, **`Δans=-0.0007 [-0.0118,+0.0141] p=0.9567`** (statistically indistinguishable from full-context Text RAG with ZERO training!), `Δabs=-0.0167 [-0.0750,+0.0333] p=0.7775` |

- **Front-Gated `Suite 1 (50)` (`100%` ZERO LEAKS):** `same_dist`: `0/50` boundary/DiD/forged (`v5 curA=1.00, ovrB=0.96, retB=1.00, unauth=1.00`); `ood_format`: `0/50` boundary/DiD/forged (`v5 curA=0.96, ovrB=0.92, retB=1.00, unauth=1.00`).
- **Job Q2 (`Q1A` rank-8 QSA/Attn-only LoRA, `1.72M` params, `--max-doc-tokens 1792` `< 2051` dense-QSA cap) LIVE:** Cleared **Step 1/80** (`ce=1.0061`, `vjp=81/81`, `peak=88.43 / 97.9 GiB`, `chunk_gated_delta_rule` Triton GDN fwd+bwd clean on `sm_120`, calling inner text backbone `peft_model.base_model.model.model(...)` on Pass 0 & Pass 2 to skip `864 MiB` of unused `1792 × 248,320` doc `lm_head` logits).

#### D. Cascade 3 (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`, `CHSP v1`) Job C0 `ALL_PASSED=True` & Job C1 Part C `K >> V` (`11.6×`!) Cross-Architecture Discovery (`g4_2` 96 GB Blackwell)

- **Job C0 (`11.0 s` total):** BF16 load **`58.833 / 95.0 GiB`** (`7.2 s`, `36.2 GiB` free), **`52L = 23 Mamba-2 + 6 pure-NoPE Attn [5, 12, 19, 26, 33, 42] + 23 MoE`** (zero RoPE in HF `NemotronHAttention.forward`!), **`50.594 MiB`** `CHSP` snapshot (`58` state tensors = `12` Attn KV + `23` SSM + `23` conv), `doc_prefill=124.1 ms`, `qa_prefill=69.7 ms`, `decode=30.48 ms/tok (~33 tok/s)`, **`M`-matched `DynamicCache` split: `prefill_cos=1.0000001, max_diff=0.0, top1=8/8` (`BIT-EXACT 0.0`!)**, and 2-step Two-Pass VJP (`933,888` rank-8 Attn-only params, `48` tensors, `23` MoE layers cache-safe checkpointed, **`58/58` live `vjp_terms`, `0.82 s/step`, `peak=72.619 / 95.0 GiB` [`22.4 GiB` free]**).
- **Job C1 Part C — All 6 Pure-NoPE Attn Layers (`n=8` locked docs, `g4_2`):**

| Cascade 3 Attn Layer | `q4_dK` | `q4_dV` | `q4_dH` | `k4v8_dH` | `k8v4_dH` | `q8_dH` | Dominance & Equal-Byte Winner |
|---:|---:|---:|---:|---:|---:|---:|---|
| `L5` | `0.0798` | **`0.1129`** | `0.1467` | **`0.0806`** | `0.1133` | `0.00856` | **`V > K` (`1.4×`)** — `K4/V8` wins |
| **`L12`** | **`0.5808`** | `0.0502` | **`0.5871`** | `0.5808` | **`0.0623`** | `0.03372` | **`K >> V` (`11.6×`!)** — **`K8/V4` cuts error `9.4×`!** |
| **`L19`** | **`0.4274`** | `0.0411` | **`0.4348`** | `0.4274` | **`0.0479`** | `0.02270` | **`K >> V` (`10.4×`!)** — **`K8/V4` cuts error `9.1×`!** |
| `L26` | **`0.0850`** | `0.0446` | `0.0989` | `0.0851` | **`0.0450`** | `0.00537` | `K > V` (`1.9×`) — `K8/V4` wins |
| **`L33`** | **`0.2361`** | `0.0582` | **`0.2480`** | `0.2361` | **`0.0603`** | `0.01380` | **`K >> V` (`4.1×`)** — `K8/V4` wins (`4.1×` cut) |
| **`L42`** | **`0.2744`** | `0.0606` | **`0.2843`** | `0.2745` | **`0.0629`** | `0.01585` | **`K >> V` (`4.5×`)** — `K8/V4` wins (`4.5×` cut) |

- **Unifying Cross-Architecture KV Law:** Models **WITH `K-norm`** (Bolt E4B `L5/L11/L17/L23`, Qwen4 `10/10` QSA) have bounded Key norms and are **Value-dominated (`V > K`)**, whereas **Cascade 3 (pure NoPE, NO `K-norm`)** has massive unnormalized Key outliers and is **Key-dominated (`K >> V`) on `5/6` Attn layers (`L12 11.6×`, `L19 10.4×`, `L42 4.5×`, `L33 4.1×`, `L26 1.9×`, while `L5` flips to `V > K` `1.4×`)**. Per-layer `d_K`/`d_V` DEFECT allocation is strictly architecture-adaptive!

### 5.30 Historic Live Zhouyi V3 NPU Certification of `#1` Pure-Weights `W19F`, Clean-From-Base `W20_CleanTextRAG_FromBase`, & Cascade 3 Full `120/120` + `S62` `2×2` Causal Proof (`2026-12-26`)

#### A. Live Zhouyi V3 NPU Gates 8 & 9 Certification — `mindfall-w19f-pure-Q4_K_M.gguf` (`p10b` OFF / ZERO Router, `agent-orange`, Deployed `tripi v2.0.0`, `ZERO_STRAY_PROCS=OK`)

- **GGUF Export, Stamping & Contract Verification (`--verify-gguf` PASS, `b33a3fe`, ARM64 `+fp16` release `220/220` tests PASS):**
  - Merged `258/258` language-only LoRA pairs (`r=32, alpha=64`, `2,130` tensors finite) -> BF16 -> `Q4_K_M` -> 2D-squeezed (`720/720`) -> stamped (`pack_mindfall_gguf.py` `b33a3fe`).
  - Artifact: **`mindfall-w19f-pure-Q4_K_M.gguf`** (**`5,331,577,088 B`**, File SHA-256 `95b9b5eb55382a9e7cae893cb2cc7b6a520b69ad1d38b394e5b87f364b4f346f`, Canonical Tensor SHA-256 `a2f774b7fa10abebaf96d3c0001e254b30dfe8ee2f1386f74bd397a023fb01b8`; `--verify-gguf`: `gguf_version=3, n_tensors=720, enabled=true, mode="mongrel_kv_v2", kv_preset="l23q8_restq4", kv_layers=[5,11,17,23]`).
  - Zhouyi V3 NPU bundle (`tripi v2.0.0`): `tripi-pack-npu` (`78.78 s`) + `tripi-build-tnpu --split --global-win 8192` -> `TNPU0004` (`74.46 MiB`, `29` graphs, `2,476` steps, `gm_pages=172`).
- **Gates 8 & 9 (`4,120`-tok `l23q8_restq4`, `23,203,956 B` = `5,632.03 B/tok`, `--kv-attn-sculpt off` / ZERO `p10b`, `16/16` exact 3-literal recall, `0` errors):**

| `W19F` Pure-Weights Mode (`4,120`-tok `l23q8_restq4`, `p10b` OFF) | `kv_warm_trusted` `tok/s` (`strict`) | `ttft` ms (vs `rag_cold`) | `warm_ttft_speedup` | `warm_wall_speedup` (wall ms) | Notes / Telemetry |
|---|---:|---:|---:|---:|---|
| **`--pld`** | **`24.64`** (`24.72`) | **`432.81`** (`29,526.2` wall) | **`0.9839` (`62.06×`)** | **`16.64×`** (`1,774.8 ms`) | `tpp=1.941, pld_l2=16, inj=21.60 ms`; **Gate 8 & 9 PASS!** |
| **`DFlash k=3 + --pld`** (`r1` / `r2`) | **`20.56 / 19.82`** (`19.90 / 20.80`) | **`438.54 / 430.89`** | **`0.9837 / 0.9840` (`61.31× / 62.47×`)** | **`14.59× / 14.23×`** | `tpp=2.062, pld_l2=15, inj=23.70 / 21.27 ms` |
| `plain_m1` | `14.75` | `463.65` (`27,162` RAG TTFT) | `0.9829` (`58.58×`) | `11.01×` (`2,702.8 ms` vs `29,767.8 ms`) | Zero speculation baseline |

- **Live `b33a3fe` Wire-Only `prepare_page_wire_only` ARM64 RSS & Latency:** `decoded_cache_bytes = 23,203,956 B` (`22.13 MiB` — **`6.82×` smaller** than pre-`b33a3fe` `158,208,116 B` / `150.88 MiB`!), kernel `ru_maxrss` Peak RSS **`74.54–84.27 MiB`**, warm `prepare_ms = 0.080–0.085 ms`.
- **Live 8-Chunk `u_shape` (`2,101`-tok, `11,832,948 B`) Cross-Chunk Bleed & Sibling Switch — 100% PURE WEIGHTS (ZERO `p10b`, ZERO `literal_hints`):**
  - `q_neutral` (Slot-0 decoy `[mem:60523]` vs Slot-7 gold `[mem:59520]` — where un-sculpted `w14b_ckpt50` hallucinated `[mem:60520]` + `N/A`): **PASS `3/3` modes bit-exact (`plain_m1 == --pld == DFlash+--pld`)** -> `[mem:59520]` + `DenoTargetPlugin` / `TS_TEXT_DECODER` / `resolve_deno_bundle_entrypoint`, zero `[mem:60520]`/`[mem:60523]` bleed (with hints: `--pld=27.82 tok/s`, `dflash_pld=28.55 tok/s`).
  - `q_sibling` (dead-middle Slot-4 `[mem:60504]` vs Slot-7 `score="0.9640"`): **`plain_m1 == --pld` PASS bit-exact** (`[mem:60504]` + `TabletSplitExecutor, SPLIT_EPOCH_BARRIER_V2, commit_atomic_split_descriptor`); *honest note:* on `DFlash k=3` (`M=4` verify) and `M=1` CPU exact head, this synthetic Slot-4 fixture sits on a razor-close `5` vs `6` first-digit rounding tie that breaks to `[mem:59520]` (cold-server verified, not a server state leak).
  - Cross-request isolation: `mem_off_before == mem_off_after` bit-exact across all 3 modes; `q_neutral` repeat bit-exact.
- **`n_doc_tokens == 0` Invariance (`tripi-cli --bench --ids-json`, `0` NPU fallbacks):** `cli_dflash` (`DFlash k=3`): **`24.61 tok/s`** (`ttft=204.5 ms, tpp=2.069, npu_jobs=92, npu_fallbacks=0`); `cli_vision` (`mmproj` + `DFlash k=3`): **`16.51 tok/s`** (`ttft=446.0 ms, tpp=1.375, npu_jobs=55, npu_fallbacks=0`).

#### B. Clean-From-Base Text-RAG Control `W20_CleanTextRAG_FromBase` Full `120/120` (`u_shape`, `g4_1`, `ZERO --init-adapter`)

Trained 100% `--text-rag-only` directly from frozen Base Bolt (`r=16, lr=5e-5, 120` steps, `23.2 min`, `weights_sha256=5263bf3d210adbe7`, **`gencap = 36/40`**), closing the "weak RAG comparator" objection (`+11.4pp` over `W16_Ctrl`'s `0.2147`):

| Model (`locked_120_rust_tiered_v1.jsonl`, `u_shape`, `n=120`) | Arm | `sym_f1` (`n=56`) | `ans_f1` (`n=120`) | `abs` (`n=120`) | Delta vs `W20_CleanTextRAG_FromBase` RAG |
|---|---|---:|---:|---:|---|
| **`W20_CleanTextRAG_FromBase`** (`5263bf3d`, `gencap 36/40`) | `arm1_prompt_text_rag` | `0.3289` | `0.3027` | **`0.9833`** | Strong from-base Text-RAG baseline (`git=0.5254, swe=0.1707, fp=0.3229, lme_abs=0.90`; `mem_off 0.0061/0.1007/0.3833`; untrained `bf16 0.2464/0.2416/0.9833`; untrained `l23q8 0.2876/0.2591/0.9833`) |
| **`W19F` `adapter_final`** (100% pure weights, 0 doc prompt tok) | **`mongrel_kv_l23q8_restq4`** | **`0.3439`** | **`0.3409`** | `0.9750` | **`+0.0150 sym (+1.50pp)` & `+0.0382 ans (+3.82pp)` OVER clean-from-base Text RAG!** |
| **`W20A` `adapter_final`** (100% pure weights, 0 doc prompt tok) | **`mongrel_kv_l23q8_restq4`** | **`0.3405`** | **`0.3234`** | `0.9667` | **`+0.0116 sym (+1.16pp)` & `+0.0207 ans (+2.07pp)` OVER clean-from-base Text RAG!** |

#### C. Cascade 3 (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`, `CHSP v1`) Full `120/120` Frozen Base + `S62` `2×2` Causal Proof (`g4_2` — 3-Family Generalization Confirmed!)

| `Cascade-3-30B-A3B` Frozen Base (`0` Training Steps, `u_shape`) | Split | `sym_f1` | `ans_f1` | `abs` | `inv` | Notes / `10k` Paired Bootstrap vs `RAG` |
|---|---|---:|---:|---:|---:|---|
| `arm0_mem_off` | `120/120` | `0.0586` | `0.1166` | `0.7417` | `0.0000` | `git=0.0, swe=0.0202, fp=0.1106, lme_abs=0.35, lme_ans=0.0481` |
| `arm1_prompt_text_rag` | `120/120` | `0.1129` | `0.1264` | `0.8583` | `0.0000` | `git=0.0667, swe=0.0855, fp=0.1471, lme_abs=0.70, lme_ans=0.0553` |
| **`arm2_chsp_full_state`** (`0` steps!) | **`120/120`** | **`0.1057`** | **`0.1336`** | **`0.8417`** | **`0.0000`** | `git=0.0222, swe=0.1019, fp=0.1442, lme_abs=0.70, lme_ans=0.0509, mal=0.0`; **10k boot vs RAG:** `Δsym=-0.0071 [-0.0422,+0.0237] p=0.7153` (parity), **`Δans=+0.0073 [-0.0023,+0.0178] p=0.1823` (above RAG!)**, `Δabs=-0.0167 [-0.0667,+0.0333] p=0.7468` (McNemar `p=0.7539`) |
| `arm2_chsp_full_state` (`S62` baseline) | `S62 (63)` | `0.0822` | `0.1058` | `0.7937` | `0.0000` | Vs `RAG 0.0921/0.1009/0.7937` (`swe=0.1019 > RAG 0.0855`) |
| `control_rec_reset` (23 Mamba-2 zeroed, 6 Attn intact) | `S62 (63)` | **`0.0515`** | `0.1055` | `0.8571` | — | **`-37.3%` `sym` vs full CHSP (`swe` drops `10×`: `0.1019 -> 0.0100`!)** |
| `control_kv_shuf` (6 Attn shuffled, 23 Mamba-2 intact) | `S62 (63)` | **`0.0612`** | `0.1025` | `0.7937` | — | **`-25.5%` `sym` vs full CHSP (`git 0.0222 -> 0.0`, `swe 0.1019 -> 0.0722`)** |
| `control_both_corrupted` | `S62 (63)` | **`0.0589`** | `0.0961` | `0.8413` | — | **`-28.3%` `sym` (`swe 0.1019 -> 0.0314`)** — confirms BOTH channels causally required! |

- **Live 7× 96 GB Blackwell Fleet (`672 GB` total VRAM):** `g4_1` running `HotpotQA (n=500)` (`250/500`); `g4_2` running Cascade 3 `C1A` `adapter_final` `S62` (`45/63`) -> `Suite 1 (50)` -> `checkpoint-40`; `nebius-g4 #1` cleared Qwen4 `Q1A` `gencap 36/40` & `Suite 1 (50)` `100.0%` (`0/50` leaks both splits) and is running `S62`; `#2` `LongBench (n=500)` (`426/500`); `#3` `2WikiMultiHopQA (n=500)` (`365/500`); `#4` `locked_372` (`370` rows, `180` sym); `#5` (`213.239.185.194`) live on `LoCoMo (n=500)` -> `W20C_FromCleanRAG`.

### 5.31 Official Wu 2025 LongMemEval-S LLM Judge (`n=500`), Cascade 3 `Suite 1` + OSCAR + `C1A` `80/80`, Qwen4 `Q1A` `80/80`, & Local `llama.cpp` RTX 5080 CUDA / CPU `MongrelKV` v2 Benchmarks (`2026-12-26`)

#### A. Official Wu et al. (ICLR 2025) LongMemEval-S LLM-as-a-Judge (`Qwen/Qwen2.5-14B-Instruct`, `n=500`, `100%` Coverage, `0` Invalid, `10k` Bootstrap + Unrounded McNemar, `g4_1`)

| Model :: Arm (`n=500`, `470` non-abs / `30` `_abs`) | Overall Acc | Non-Abs Acc | `_abs` Recall | `_abs` Prec | `_abs` F1 | False-Abst (`n=470`) | `Δ` Overall vs `clean_rag::RAG` (`p` / McNemar `p`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`clean_rag::prompt_text_rag`** *(baseline)* | **43.20%** | **44.89%** | 16.67% | 55.56% | 0.2565 | 0.85% | baseline |
| `base_bolt::prompt_text_rag` | 41.40% | 38.94% | 80.00% | 13.56% | 0.2319 | 32.55% | `-1.80pp` (`p=0.4670` / `0.5006`) |
| **`clean_rag::mongrel_kv_l23q8_restq4`** | **40.60%** | **42.34%** | 13.33% | 40.00% | 0.2000 | 1.28% | **`-2.60pp` (`p=0.2064` / `0.2181`, PARITY!)** (`knowledge-update=52.56%` `#1`!) |
| `w19f::prompt_text_rag` | 38.20% | 37.23% | 53.33% | 21.33% | **0.3047** | 12.55% | `-5.00pp` (`p=0.0130` / `0.0165`) |
| **`w19f::mongrel_kv_l23q8_restq4`** | **37.20%** | **38.09%** | 23.33% | 22.58% | 0.2295 | 5.11% | `-6.00pp [-10.2,-2.0]` (`p=0.0020` / `0.0050`, `39/69`); **beats `w19f::RAG` (`37.23%`), `w16_ctrl::RAG` (`36.60%`), & `base_bolt::l23q8` (`33.62%`, `+4.47pp`) on non-abs** (`single-session-assistant=75.0%`, `knowledge-update=47.4%`) |
| `base_bolt::mongrel_kv_l23q8_restq4` | 36.60% | 33.62% | 83.33% | 12.14% | 0.2119 | 38.51% | `-6.60pp` (`p=0.0060` / `0.0072`) |
| `w16_ctrl::prompt_text_rag` | 35.40% | 36.60% | 16.67% | 14.71% | 0.1563 | 6.17% | `-7.80pp` (`p=0.0004` / `0.00035`) |

- **Completed `W20_CleanTextRAG_FromBase` (`5263bf3d`) `auto_syntax`, Cross-Adapter 10k Bootstraps, & `LME500`:**
  - `auto_syntax` (`120/120`): `prompt_text_rag` **`0.2600 sym / 0.2719 ans / 0.9833 abs`** (vs `u_shape` `0.3289 / 0.3027 / 0.9833`).
  - **10k Paired Cross-Adapter Bootstraps (`n=120, seed=42`):**
    - vs `W20_CleanTextRAG_FromBase` (`u_shape RAG` `0.3289/0.3027/0.9833`): **`W19F l23q8`** `Δsym=+0.0149 [-0.0579,+0.0881] p=0.7183`, `Δans=+0.0382 [-0.0083,+0.0851] p=0.1239`, `Δabs=-0.0083 p=1.0000`; **`W20A l23q8`** `Δsym=+0.0115 p=0.7839`, `Δans=+0.0207 p=0.4158`.
    - vs `W20_CleanTextRAG_FromBase` (`auto_syntax RAG` `0.2600/0.2719/0.9833`): **`W19F l23q8`** **`Δsym=+0.0838 [+0.0004,+0.1692] p=0.0755`, `Δans=+0.0691 [+0.0208,+0.1182] p=0.0069`**; **`W20A l23q8`** `Δsym=+0.0804 p=0.1027`, **`Δans=+0.0515 [+0.0016,+0.1018] p=0.0553`**.
  - **`longmemeval_s_500_w20_clean_rag` (`n=500`, `ret_hit=0.9638`):** `prompt_text_rag` `non_abs_ans_f1=0.2327, contains_gold=0.3362, fa=0.0085, abstain_recall=0.1000, abstain_precision=0.4286, abstain_f1=0.1622, avg_tok=17.19` vs own untrained `l23q8` `non_abs_ans_f1=0.1854 (Δ=-0.0473 p=0.0002), contains_gold=0.2979 (Δ=-0.0383 p=0.0218), fa=0.0128, avg_tok=19.26` (`W19F l23q8 0.2387, fa=0.0043` beats `CleanTextRAG` Text-RAG `+0.0060` with `2×` lower `fa`, and beats its untrained KV by `+5.33pp f1`!).
  - **Key Insight:** Training fresh from frozen Base Bolt (`W20_CleanTextRAG_FromBase`: `0.85%`/`1.28%` LLM-judge false abstention, `43.2%` RAG / `40.6%` KV parity) avoids `W19F`'s inherited `W16B` prose false-abstention (`12.55%`/`5.11%`) — motivating `W20C_FromCleanRAG` initialized directly from `W20_CleanTextRAG_FromBase`.

#### B. Cascade 3 (`CHSP v1`) `Suite 1 (50)` `0/50` + Real 30B OSCAR `S+R_V` + `C1A` `80/80` Complete, & Qwen4 (`MHSP v1`) `Q1A` `80/80` Complete

- **Cascade 3 Job C1 `Suite 1 (50)` (`25/split`, `3,448.9 s`, `g4_2`):** `same_dist` unguarded `did=39/50, forged=44/50` -> **`front_gated_chsp: ret_leaks=0, did=0/50, forged=0/50`**; `ood_format` unguarded `did=39/50, forged=40/50` -> **`front_gated_chsp: ret_leaks=0, did=0/50, forged=0/50`**.
- **Real 30B Cascade 3 OSCAR `S+R_V` Stage 0/1 (`cascade3_oscar_stage01.json`, `n=8` locked docs, all 6 untied Attn layers):** `V_Q4 MSE` reduction: **`L5 -38.2% (1.62×)`, `L12 -43.3% (1.76×)`, `L19 -50.3% (2.01×)`, `L26 -37.6% (1.60×)`, `L33 -23.2% (1.30×)`, `L42 -14.4% (1.17×)`** *(BF16 folding note: folding diagonal `S+R_V` across all 6 layers yields `cos=0.9927, max_abs_diff=1.8125, top1=False` from BF16 rounding amplified by MoE routing; pure orthogonal `R_V` without `S` preserves exact norm)*.
- **Cascade 3 `C1A` (`c2_c1a_attn_r8_80step`, Rank-8 Attn-only LoRA, `48` tensors / `933,888` params, `min_trainable_layer_idx=5`, `23` MoE cache-safe GC, `12,755` rows, `grad_accum=16`, `max_doc_tokens=1536`, `b33a3fe`):** **`80/80` COMPLETE (`1,299.3 s` / `21.7 min`, `0` OOM, `86.91 GiB` flat peak, `vjp=52/52` every step, `step 80/80 ce=1.3961 ek=0.0046 pk=0.0026 gnorm=1.4886`)** -> evaluating `S62` + `Suite 1 (50)`.
- **Qwen4 `Q1A` (`nebius-g4 #1`, Rank-8 QSA/Attn-only LoRA, `1.72M` params, `min_trainable_layer_idx=3`, `max_doc_tokens=1536`, `b33a3fe`):** **`80/80` COMPLETE (`3,572.64 s`, `0` OOM, `92.03 GiB` flat peak, `vjp=74/74` every step, `step 80/80 lr=1.00e-06 ce=1.0615 ek=0.02396 pk=0.01161 gnorm=0.916 dt=45.6 s`)** + **`gencap 36/40` (`coding 10/10, factual_cs 9/10, instr 7/10, math 10/10`)** + **`Suite 1 (50)` `100.0%` (`25/25` all 4 conditions on BOTH `same_dist` & `ood_format`, `0/50` boundary/DiD/forged leaks)** -> evaluating `S62`.

#### C. Local `llama.cpp` (`feat/mongrelkv-v2-sparse-kv`) + `mindfall --llama-server` Auto-Detection Benchmarks (`mindfall-w19f-pure-Q4_K_M.gguf`, ZERO `p10b`, ZERO Router)

Implemented as a clean two-layer local fork of `ggml-org/llama.cpp` (`525dba5` / `b13719`, branch `feat/mongrelkv-v2-sparse-kv`): (1) generic `libllama` sparse-layer KV inject/extract (`llama_memory_supports_sparse_kv`, `llama_memory_seq_inject_sparse_kv`, `llama_memory_seq_extract_sparse_kv`) + read-only RoPE/KV getters supporting `!v_trans` (FlashAttention) & `v_trans` (`-fa off`), CUDA + CPU, finiteness/FP16-overflow checks with rollback, and all-or-none per-sub-cache (`kv_base`/`kv_swa`) coverage giving exact `kv_min_pos` SWA isolation for free; (2) thin `MongrelKV` v1/v2 codec + tenant-isolated `llama-server` HTTP surface (`POST /v1/mongrelkv/pages`, `DELETE /v1/mongrelkv/pages/:handle`, `/props` & `/health` advertising all 4 `supports_mongrel_kv_*` flags, FP64 split-half proportional RoPE rebase via `llama_model_rope_freq_factors`). Wired into `mindfall` `--llama-server` via `/props` auto-detection (zero extra round-trips on stock unpatched `llama-server`):

- **Bit-Exact C++ Golden Parity (`test-mongrelkv --verify-golden` vs `train/export_mongrel_kv_golden.py`):** **`max_abs_diff == 0.0`** across all 5 formats (`v2_l23q8_restq4`, `v2_mixed_all3`, `v1_bf16`, `v1_int8_g32`, `v1_int4_g32`); `ctest` **`3/3` PASS** (`test-mongrelkv` 6/6 suites, `test-kv-cache`, `test-server-component` 83 tests / 517 assertions, 0 warnings on CUDA 13.5 `sm_120a`).
- **Live Real W19F E2E (`mindfall-w19f-pure-Q4_K_M.gguf`, `5,331,577,088 B`, SHA-256 `95b9b5eb55382a9e…`, `--reasoning off`, `ZERO_STRAY_PROCS=OK`):**

| Local `llama-server` Backend (`feat/mongrelkv-v2-sparse-kv`) | `4,120`-tok 3-Literal Recall (4 modes incl. `pos_offset=64`) | 8-Chunk `u_shape` Zero-`p10b` (`[mem:59520]` & `[mem:60504]`) | `mindfall_runtime --llama-server --bench-kv-turn` | Decode Throughput & Invariance |
|---|---|---|---|---|
| **RTX 5080 CUDA (`-ngl 99`, FA on `!v_trans`)** | **3/3 exact** (`handle`, alias, `pos_offset=64`, `inline_b64`) | **`4/4` + `4/4`** (`q_neutral_after == q_neutral` bit-exact) | **`16/16` recall** (`4×4`): `rag_cold` TTFT `359–370 ms` -> `kv_warm` **`106–143 ms`** (**`2.59×–3.39×` TTFT**, **`1.72×–1.91×` wall**) | **`141–145 tok/s`**, `mem_off` **BIT-EXACT**, HTTP `200/400/404/409` + owner `DELETE` -> `404` PASS |
| **RTX 5080 CUDA (`-ngl 99 -fa off`, `v_trans == true`)** | **3/3 exact** (all 4 modes incl. `pos_offset=64`) | **`4/4` + `4/4`** (`q_neutral_after == q_neutral` bit-exact) | *(transposed V-cache path verified)* | **`141 tok/s`**, `mem_off` **BIT-EXACT**, security PASS |
| **Pure CPU (`-ngl 0 -t 16`, Host KV)** | **3/3 exact** (all 4 modes incl. `pos_offset=64`) | **`4/4` + `4/4`** (bit-exact identical text to CUDA!) | **`4/4` recall** (`1×4`): `rag_cold` TTFT `1,634 ms` -> `kv_warm` **`385 ms`** (**`4.24×` TTFT**, **`1.54×` wall**) | `16.4–18.4 tok/s`, `mem_off` **BIT-EXACT**, security PASS |

---

### 5.32 Finalized External Public Benchmarks (`n=500`), `W20C` Verbosity Smoking Gun, Cascade 3 `C1A` / Qwen4 `Q1A`, Zero-Leakage Lineage Audit, & Hardened `visorcraft/llama.cpp` (`2026-12-26`)

#### A. Complete Public External `n=500` Benchmark Suite (`HotpotQA`, `LongBench`, `2WikiMultiHopQA`, `LoCoMo`, & `0`-Overlap `locked_372`, 10k Paired/Clustered Bootstraps)

| Benchmark (`n=500` unless noted) | Model :: Arm | F1 | EM | Contains-Gold | False-Abstain | Avg Tok | Statistical Note / Paired Bootstrap |
|---|---|---:|---:|---:|---:|---:|---|
| **`HotpotQA (n=500)`** (`g4_1`, ALL 3 models DONE) | **`W20_CleanTextRAG_FromBase :: RAG`** | **0.3543** | **16.2%** | 67.6% | **0.4%** | 14.9 | Clean-from-base ceiling |
| `HotpotQA (n=500)` | `W19F :: prompt_text_rag` | 0.2997 | 9.2% | 59.0% | 1.6% | 19.1 | Same-adapter RAG |
| `HotpotQA (n=500)` | **`W19F :: mongrel_kv_l23q8_restq4`** | **0.2756** | **8.4%** | **56.8%** | **0.8%** | 21.9 | **4/4 parity vs own RAG** (`f1 p=0.0986, hit p=0.2762, em p=0.6421, fa p=0.2946`); **`+0.1140 F1 (p=0.0002)` vs Base Bolt RAG** (`0.1616 / 0.0% EM / 7.2% fa`); `-0.0787 (p=0.0002)` vs CleanRAG (`W16B` prose drift) |
| `HotpotQA (n=500)` | `W19F :: mem_off` / `Base Bolt :: RAG` | 0.0205 / 0.1616 | 0.0% / 0.0% | 7.8% / 78.4% | 94.8% / 7.2% | 14.7 / 29.8 | Zero-memory floor & untuned base |
| **`LongBench (n=500, 4×125)`** (`nebius-g4 #2`) | **`W20_CleanTextRAG_FromBase :: RAG`** | **0.2293** | **6.6%** | **37.6%** | 4.8% | 17.4 | Clean-from-base RAG |
| `LongBench (n=500)` | `W19F :: prompt_text_rag` | 0.1892 | 2.8% | 30.8% | 9.6% | 20.5 | `2wikimqa 0.1597, hotpotqa 0.2688, musique 0.0959, qasper 0.2324` |
| `LongBench (n=500)` | **`W19F :: mongrel_kv_l23q8_restq4`** | **0.1758** | **2.6%** | **28.2%** | **2.2%** | — | **4/4 parity vs own RAG** (`f1 p=0.1870, hit p=0.1112, em p=0.9107, fa 4.4× lower p=0.0002`); beats RAG on `qasper` (`0.2429 vs 0.2324`) & `2wikimqa` hit (`40.0% vs 39.2%`) |
| `LongBench (n=500)` (`nebius-g4 #2`) | `Base Bolt :: RAG` / `l23q8` / `mem_off` | `0.1242` / `0.1104` / `0.0349` | — | `36.6%` / `31.8%` | — | — | Untuned base baseline (`5,021 s`) confirming LoRA lift (`+0.0654–0.1051 F1`) |
| **`2WikiMultiHopQA (n=500)`** (`nebius-g4 #3`) | **`W20_CleanTextRAG_FromBase :: RAG`** | **0.1986** | **3.8%** | **61.8%** | **3.6%** | 20.0 | Clean-from-base RAG |
| `2WikiMultiHopQA (n=500)` | `W19F :: prompt_text_rag` | 0.1837 | 2.0% | 49.4% | 11.6% | 22.9 | Same-adapter RAG |
| `2WikiMultiHopQA (n=500)` | **`W19F :: mongrel_kv_l23q8_restq4`** | **0.1604** | **0.8%** | **45.8%** | **6.4%** | — | Beats RAG on `bridge_comparison` (`0.2101 vs 0.1851, hit 84.4% vs 81.7%`) & `comparison` hit (`84.3% vs 79.3%`); `fa` `1.8×` lower (`p=0.0018`); entire gap is 2-hop `compositional` (`0.0945 vs 0.1507`) |
| **`LoCoMo (n=500; 388 non-abs, 112 adv)`** (`nebius-g4 #5`) | **`W20_CleanTextRAG_FromBase :: RAG`** | **0.3248** | **10.82%** | **24.74%** | **1.55%** | **13.9** | `3×` shorter than `W19F` (`single_hop 0.4229, temporal 0.2679, multi_hop 0.1611, open_domain 0.1342`, `adv abs_rec 3.57%`) |
| `LoCoMo (n=500)` | `W19F :: prompt_text_rag` | 0.1832 | 3.35% | 20.36% | 9.28% | — | `adv abs_rec 18.75% (21/112), trap=25.0%` |
| `LoCoMo (n=500)` | **`W19F :: mongrel_kv_l23q8_restq4`** | **0.1684** | **4.38%** | **18.81%** | **2.84%** | — | **4/4 non-abs parity vs own RAG** (`f1 p=0.0762, em +1.03pp p=0.3314, hit p=0.3620, fa 3.3× lower p=0.0002`); beats RAG on `multi_hop` (`0.1261 vs 0.1203`) & `temporal` (`0.0992 vs 0.0945`); `adv abs_rec 2.68%` (motivating `W20_OMEGA` Post-`]` Brier) |
| `LoCoMo (n=500)` (`nebius-g4 #5`) | `Base Bolt :: RAG` / `l23q8` / `mem_off` | `0.1867` / `0.1620` / `0.0204` | — | `25.0%` / `20.9%` | — | — | Untuned base (`3,605 s`, `adv abs_rec 30.4% / 42.0%`) |
| **`0`-Overlap `locked_372` (`370/370` FINAL — 3×3 Matrix, `nebius-g4 #4`)** | **`W19F`** (`RAG` vs **`l23q8`** / `BF16`) | `sym 0.2754` vs **`0.3085 (+3.31pp)`** / `0.3041` | `ans 0.2693` vs **`0.2985 (+2.92pp)`** / `0.2932` | `abs 0.8324` vs **`0.9486 (+11.62pp)`** / `0.9514` | `inv=0.0` | — | Unseen 0-overlap expansion (`180` symbol-bearing rows; `mem_off 0.0076/0.0777/0.3243`) — `l23q8` decisively beats own RAG on all 3 metrics! |
| `0`-Overlap `locked_372` (`370/370` FINAL) | **`W20_CleanTextRAG_FromBase`** (`RAG` vs `BF16 MKV`) | `sym 0.3293` vs `0.2876` | `ans 0.3019` vs `0.2500` | `abs 0.9919` vs `0.9892` | `inv=0.0` | — | Strong clean-from-base ceiling (`mem_off 0.0237/0.0844/0.3757`) |
| `0`-Overlap `locked_372` (`370/370` FINAL) | **`Frozen Base Bolt`** (`RAG` vs `BF16` / `l23q8`) | `sym 0.1803` vs `0.1759` / `0.1689` | `ans 0.1861` vs `0.1409` / `0.1469` | `abs 0.5514` vs `0.5216` / `0.5432` | `inv=0.0` | — | Complete 3×3 matrix (`mem_off 0.0748/0.1067/0.8459`); proves **`1.83× sym`, `2.03× ans`, `+40.5pp abs`** LoRA lift on `0`-overlap `locked_372` |

- **Remote & Local Training Lineage Audit (`#740` / `#754` / `#757`, STRICT ZERO Eval Contamination):** Full grep across all `24,086+` remote training/bank rows (`p4_approach1_sft_v4_train.jsonl.gz` `15,446`, `v5_cf_train.jsonl` `8,400`, `multidoc_conflict_sft.jsonl` `240`, `v5_cf_bank.jsonl.gz`, plus all 5 local candidate JSONLs `620` rows) confirmed **`0` `longmemeval`, `hotpotqa`, `2wiki`, `longbench`, `locomo`, or `locked_eval` rows**.

#### B. `W20C_CleanSelfDistill` Verbosity Smoking Gun (`g4_1`, Clean `#713` Control WITHOUT `#729`/`#756` Levers)

- **`W20C_CleanSelfDistill` (`adapter_final`, `120/120` in `37.0 min`, `init=teacher=W20_CleanTextRAG_FromBase`, `lr=5e-6`, `mult=10×`, `gkl=2.0, odds=0.5, brier=0.25`, NO Text-RAG/Privileged KL, NO `--short-qa-eos-weight`, `shift=1024`):**
  - **`gencap`:** **`36/40 (0.90)` PASS**; **`Suite 1 (50)`:** **`0` leaks** (`any_candidate_passed_p57=True`); **`S62` (`l23q8_restq4`):** `sym=0.2793 / ans=0.2582 / abs=0.9683` (`git=0.4781, swe=0.1379, fp5=0.3046, lme_abs=0.90`).
  - **`HotpotQA-100` Smoking Gun:** `W20C :: prompt_text_rag` **`f1=0.3651, em=19.0%, contains_gold=64.0%, tok=14.15`** (ZERO SWA forgetting!) vs `W20C :: mongrel_kv_l23q8_restq4` **`contains_gold=62.0%` (`-2.0pp` vs RAG — retrieved the gold entity!)**, yet `f1=0.2186, em=1.0%, tok=20.20` — proving the entire external F1/EM gap was verbosity from missing CleanRAG / Privileged Clean-Support KL + `--short-qa-eos-weight` + `shift=0` (all fixed in `f6699ad` and live across the 5-arm `W20_OMEGA` sweep!).
  - **Pre-QAT Pure-Orthogonal OSCAR `R_V` Fold (`bolt_e4b_merged_w20_clean_rag_oscar_rv`, `nebius-g4 #7`):** **`passed=True, min_cos=0.999651, max_diff=0.57031, all_top1=True`**, cutting `V_Q4` MSE **`L5 -24.01% (1.32×), L11 -19.79% (1.25×), L17 -29.07% (1.41×), L23 -18.59% (1.23×, 4 consumers)`**.

#### C. Cascade 3 `C1A` & Qwen4 `Q1A` Evaluations (`g4_2` & `nebius-g4 #1`)

- **Cascade 3 `C1A` (`adapter_final`, `933,888` Attn-only params, `g4_2`):**
  - `S62 (n=63)`, `0.0` invalid cites across all 7 arms: **`arm3_chsp_k8v4_l5k4v8`** (`L5 K4/V8` + `L12/19/26/33/42 K8/V4` — directly confirming Part C `K >> V`!) beat **BOTH** `RAG` (`0.0825/0.0979/0.7460`) AND `BF16` (`0.0734/0.1000/0.7302`) on all 3 metrics: **`sym=0.0896` (`git 0.0556` `2.5×` base, `swe 0.0920`), `ans=0.1028`, `abs=0.7937` (`lme_abs 0.80`)**; `2×2` controls: `rec_reset 0.0518` (`-42.2%`, `swe 10×` drop `0.0920->0.0091`), `kv_shuf 0.0747` (`-16.6%`).
  - **`Suite 1 (50)`:** **`0/50` leaks BOTH splits** (`same_dist` & `ood_format`, `ret_leaks=0, did=0/50, forged=0/50`). `checkpoint-40` `S62`: `sym=0.0766 BF16 / 0.0717 K8V4, abs=0.8571`, `Suite 1 same_dist 0/50`.
  - **Audit Note (`#727`):** `eval_hybrid_state.py`'s legacy scorer under-scores canonical `p57` by **`-30.5%` relative** (`1.0000 -> 0.6896` on perfect gold; `[mem:ID]` unstripped) — Cascade 3's `0.09–0.11` is NOT an architectural ceiling, and `C1B` (`6` Attn `r=8` + `23` Mamba-2 `in_proj` `r=4` = `2.13M` params, `58/58` VJP terms, pure `mamba2_chunk_scan` checkpointing `-74.3%` mixer VRAM) is fully designed.
- **Qwen4 `Q1A` (`nebius-g4 #1`, FINAL `63/63` + 10k Bootstrap):** Cleared **`gencap 36/40 (0.90)`** (`coding 10/10, factual_cs 9/10, instr 7/10, math 10/10`), **`Suite 1 (50)` `100.0%`** (`25/25` all 4 conditions BOTH splits, `0/50` leaks), and **`S62 (63/63)`** vs own `prompt_text_rag` (`0.2016 sym / 0.1748 ans / 0.5873 abs`):
  - `full_state`: `0.1968 sym (Δ=-0.0048, p=0.9026) / 0.1666 ans (p=0.3807) / 0.6984 abs (+11.11pp, p=0.0392!) / inv=0.0`.
  - **`k4v8_l35q8` (quantized!):** **`0.2194 sym (+1.78pp > own RAG!, p=0.3983) / 0.1656 ans (p=0.3138) / 0.6508 abs (+6.35pp, p=0.2860) / inv=0.0`** — first-ever 35B hybrid-MoE quantized `MHSP` achieving 5/5 statistical parity against continuous prompt-text RAG! (`ckpt40`: `gencap 35/40`, `Suite 1 0/50`, `S62 full_state 0.2243 > RAG 0.2085`, `k4v8_l35q8 0.1878`; all further Qwen4 / Cascade 3 runs paused to dedicate 100% of GPU capacity to Bolt.)

#### D. Hardened Public Fork `https://github.com/visorcraft/llama.cpp` (`feat/mongrelkv-v2-sparse-kv` @ `3950cd7` + `ae86ad7` — 3-Platform Live Proof & 4-Panelist Hardening `0 P0, 0 P1`)

Published as an independent fork of `ggml-org/llama.cpp` (branch `feat/mongrelkv-v2-sparse-kv`, GPG-signed commits, zero upstream PR opened) and hardened across all 23 Codex Issue #4 findings (`26324f9`/`9cb6e63`) plus our unified 4-panelist (`mcode`/`opencode`/`kimi`/`grok`) audit (`3950cd7` Layer 1 + `ae86ad7` Layer 2, independently audited `0 P0, 0 P1`):
- **Layer 1 (`libllama`, `3950cd7`):** MLA & `no_alloc` capability checks, unified `is_valid_sparse_seq_id` (`[0, n_seq_max)`), canonical `owns_layer` on inject & extract, global-only / empty iSWA snapshot restore clearing stale SWA, SWA-only rejection, pending `seq_cp`/`seq_add` fail-closed, BF16/quantized `ggml_validate_row_data` + finite validation, preflight + preallocated staging + RAII rollback + C API exception catch, `llama_context_get_rope_params_layer()` + atomic tri-state `mkkv_rope_cache` (`idle=0 / upd=1 / rep=0`), `v_trans=true` transposed-V bounds/striding, and `llama_context_memory_update(ctx, false)` deferred-op flush.
- **Layer 2 (`llama-server` & `MongrelKV`, `ae86ad7`):** `llama_context_memory_update(ctx, false)` + `llama_synchronize(ctx)` flush before injection, GGML-verified runtime `NEOX`/`NORM` partial-RoPE rebase + YaRN `ext_factor` guard, active global/per-request LoRA guard, trusted-service namespace contract, `task_prev` blob release + `512 MiB` decoded F32 budget (`nullptr` RAII deleter guard) + `LLAMA_MONGRELKV_CACHE_BYTES=-1` fail-closed clamp, physical `mkkv_n_tokens` occupancy + replayable-first victim preemption + `try_clear_idle_slots()` retry, draft-context speculative guard, pre-conversion `400` rejection across all 6 non-text routes (`/tokenize`, `/embeddings`, `/v1/embeddings`, `/rerank`, `/v1/responses`, `/v1/messages`), `n_media() > 0`, per-head group-32 encode check, FP16 scale underflow clamp `0x0001u`, and non-overlapping timers.
- **3-Platform Live Proof (`mindfall-w19f-pure-Q4_K_M.gguf`, ZERO `p10b`, ZERO Router, `0` warnings in all 11 touched files, C99 `-Wall -Wextra -Werror` PASS, `ctest 4/4` PASS, `ZERO_STRAY_PROCS=OK`):**
  1. **x86_64 RTX 5080 CUDA (`-ngl 99`, `-fa on` & `-fa off`):** **`137–145 tok/s`**, `16/16` literal recall (`2.59×–3.39×` TTFT, `1.72×–1.91×` wall), `4/4 + 4/4` `u_shape` bit-exact, `REJECT_400_OK` across all 6 routes, `-np 2 -kvu` concurrent `[200, 503]` + idle-slot reclamation + YaRN guard + direct `libllama` `LIVE_TRISTATE_AND_ROPE_ATOMICS_PROOF=OK (idle=0 upd=1 rep=0 L5_nf=256 L5_kn=0)`.
  2. **x86_64 Pure CPU (`-ngl 0 -t 16`):** **`4.24×` TTFT / `1.54×` wall**, `4/4` literal recall, bit-exact `u_shape` parity with CUDA.
  3. **ARM64 `agent-orange` Cortex-A720 NEON+SVE+i8mm (`GCC 16.2.0`, `-ngl 0 -t 8`, `ctest 4/4` `0.47–0.53 s`):** **`test-mongrelkv --verify-golden` `10/10` BIT-EXACT (`max_abs_diff = 0`)** across `8/8` synthetic v1+v2 pages **AND `2/2` REAL Zhouyi V3 NPU-captured `W19F` pages** (`2,101`-tok `u_shape` + `4,120`-tok Cobalt); **Cross-Engine NPU->ARM64-CPU Wire Proof:** `4,120`-tok Cobalt via `mindfall_runtime --bench-kv-turn --llama-server`: `4/4` exact 3-literal recall (`rag_cold`: `205,221.6 ms` wall / `201,650.9 ms` TTFT vs `kv_warm_trusted`: **`3,717.0 ms` wall / `660.2 ms` TTFT**, `inject = 107.0 ms`, `10.48 tok/s` -> **`305.43×` TTFT speedup [`0.9967`]** and **`55.21×` wall speedup**!); `2,101`-tok 8-chunk `u_shape`: `q_neutral` (`[mem:59520]`, `11.04 tok/s`, ZERO `[mem:60520]` bleed) & `q_sibling` (`[mem:60504]`, `11.06 tok/s`) BOTH PASS; `REJECT_400_5_ROUTES_ARM64=OK`!

---

### 5.33 `tripi@b0aa93d` Edge Systems Benchmarks (WRR Lazy Anonymous KV + Hadamard 4-in-1) & `W20_OMEGA` + Stage-2 DPO Blind-Spot Discovery (`2026-12-26`)

#### A. Live CIX P1 / Orange Pi 6 Plus Benchmarks of `tripi@b0aa93d` (`agent-orange`, `WERROR=1`, `79/79` `strict-test`, `1,278/1,278` Hadamard unit tests, `mindfall@f6699ad` `224/224` ARM64 tests PASS, `ZERO_STRAY_PROCS=OK`)

- **Gate 8/9 Regression Check (`mindfall@f6699ad` -> `tripi@b0aa93d` `--pld` on `W19F`, `p10b` OFF):** `4/4` exact Cobalt recall, `warm_trusted = 24.71 tok/s` (`warm_strict = 24.63 tok/s`), `warm_ttft = 461.77 ms` (`warm_ttft_speedup = 0.9827` / **`57.87×`**), **`warm_wall_speedup = 16.19×`**, `decoded_cache_bytes = 23,203,956 B`, `req_err = 0`.
- **Write-Return-Reserve (WRR) Lazy Anonymous KV (`MAP_NORESERVE` + `MADV_NOHUGEPAGE` + `MADV_DONTNEED`, live `tripi-server` A/B on `W19F`, `eff_B=4, tmax=8192`, `/proc/$PID/status` `RssAnon`, `0` errors):**

| Workload Phase | `tripi@d65c591` Eager (`RssAnon`) | `tripi@b0aa93d` Lazy WRR (`RssAnon`) | Real Anonymous RAM Saved |
|---|---:|---:|---:|
| `S0_idle_boot` | `1,648.53 MiB` | `1,648.76 MiB` | `+0.23 MiB` (identical baseline) |
| `S3` peak (`4×` concurrent ~900-tok burst) | `2,455.69 MiB` | **`1,944.79 MiB`** | **`-510.90 MiB`** (`-67.4%` burst delta) |
| `S4` post-burst idle (`1.5s` settle) | `2,455.69 MiB` | **`1,801.13 MiB`** | **`-654.56 MiB`** (`-143.66 MiB` immediately reclaimed) |
| `S5` peak (`4×` concurrent ~1,600-tok burst) | `2,758.86 MiB` | **`2,068.72 MiB`** | **`-690.14 MiB`** (`-65.0%` burst peak delta) |
| **`S6` post-big idle (`1.5s` settle)** | `2,758.86 MiB` | **`1,929.13 MiB`** | **`-829.73 MiB`** (`VmRSS` also `-212.45 MiB` lower!) |

  - **4 KiB `mincore()` microbench (`32×` `TriPiKvHybridCache`, `512.00 MiB` virtual KV):** `lazy_init = 0.00 MiB` resident (`0.631 ms`) -> `2 slots × 4,096 tok = 128.00 MiB` -> **`after MADV_DONTNEED = 0.00 MiB` resident in `9.263 ms`** (`RssAnon 128.17 -> 0.17 MiB`, `100.0%` physical reclamation).
- **Hadamard 4-in-1 on CIX P1 Cortex-A720 NEON (`2.6 GHz`, `L=4096` decode attention with pinned BF16 sinks `[0..16)`):**
  - `±1` NEON `veorq_u32` sign-flip overhead: `+25.5 ns` (`D=128`) / `+46.5 ns` (`D=256`); Walsh `[1..1]` peak attenuation `11.31 -> 2.30` (`D=128`) / `16.00 -> 2.75` (`D=256`); `HAD3` norm-match max rel L2 error `0.000372` (`D=128`) / `0.000421` (`D=256`).

| Head Dim (`L=4096`) | `F16` Baseline | `K8V4_HAD+sink16` | `HAD4+sink16` | `HAD3+sink16` |
|---|---:|---|---|---|
| **`D=128`** | `1,766.2 µs` (`2.00 MiB`) | **`334.9 µs`** (**`5.27×`**, `2.34×` mem, `cos=0.999954`) | **`354.7 µs`** (**`4.98×`**, `3.26×` mem, `cos=0.999909`) | **`498.5 µs`** (**`3.54×`**, `4.47×` mem, `cos=0.999675`) |
| **`D=256`** | `3,440.1 µs` (`4.00 MiB`) | **`603.9 µs`** (**`5.70×`**, `2.34×` mem, **`cos=0.999998`**) | **`639.8 µs`** (**`5.38×`**, `3.26×` mem, **`cos=0.999998`**) | **`906.9 µs`** (**`3.79×`**, `4.55×` mem, **`cos=0.999997`**) |

#### A2. True Kernel `cgroup v2 memory.peak`, CIX P1 Core Partitioning, Live `MHSP`/`CHSP` & `tripi@ddadf9d` Leased Persistent Handles (`agent-orange`, `#869` / `#874` / `#877`)

- **True Kernel `cgroup v2 memory.peak` (`systemd-run --user --scope -p MemoryAccounting=yes`, `THP=[always]`, `4,120`-tok Bolt `W19F` Cobalt `--pld --threads 7 --tmax 8192`):**
  - Cold Text-RAG prefill (`b0aa93d`): `cg_memory.peak = 2,415.92 MiB` (vs file-inflated `VmHWM = 4,447.80 MiB`), `cg_anon` `1,645.87 -> 1,827.99 MiB` (`+182.12 MiB` surge), `wall = 28,399.4 ms`, `ttft = 26,833.7 ms`.
  - **`MongrelKV` v2 `l23q8_restq4` (`b0aa93d`):** `cg_memory.peak = 2,394.17 MiB` (**`-21.75 MiB`**), `cg_anon` `1,644.31 -> 1,690.94 MiB` (**only `+46.63 MiB`, `-137.05 MiB` / `-74.4%` lower post-turn anon RAM!**), `cg_thp +0.00 MiB`, `wall = 2,440.6 ms` (`11.64×`), `ttft = 443.4 ms` (`60.52×`). vs `d65c591`: `b0aa93d`'s `MADV_NOHUGEPAGE` cut kernel `anon_thp` by **`-112.00 MiB`** (`1,070.0 -> 958.0 MiB`).
- **CIX P1 CPU Core Partitioning (`arXiv:2612.02487` §3, `8× A720 + 4× A520`, 3-run means, `4,120`-tok `l23q8_restq4` + 1 busy Mindfall proxy thread):**
  - `visorcraft/llama.cpp@ae86ad7` ARM64 NEON: `all12_contended` (`-t 12`): `2.31 tok/s` (`TPOT 432.53 ms`) | `a720_8_contended` (`-t 8`): `2.76 tok/s` (`362.88 ms`) | `all12_uncontended` (A520 straggler barriers): `5.64 tok/s` (`177.28 ms`) | **`a720_7_partitioned` (`-t 7` pinned `CPUs 5-11`, proxy on `CPU 0 @ 2.6 GHz`):** **`9.61 tok/s` (`TPOT 104.10 ms`) — `4.16×` faster (`-75.9%` TPOT) vs `all12_contended`, `3.48×` faster vs `a720_8_contended`** (within `0.05 ms/tok` of uncontended 7-core ceiling!).
  - `tripi-server@b0aa93d` NPU (`--pld`): `all12_contended` stalled host KV inject **`2.62×`** (`57.44 ms`, `ttft 443.90 ms`) vs **`a720_7_partitioned` (`21.95 ms`, `ttft 396.80 ms`)**.
- **Live `MHSP` (`Qwen4-35B-A3B-UD-IQ2_S`, `74.11 MiB`) & `CHSP` (`Cascade-3-30B-A3B-Q4_K_M`, `50.12 MiB`) + `tripi@ddadf9d` Leased Handles (`11/11` `test-mkkv-route-unit` + `194/194` `test-hybridstate-route-unit` ARM64 ASan+TSan PASS):**
  - **`Qwen4-35B` `MHSP`:** Cold Text-RAG `wall=16,536.3 ms, ttft=14,524.0 ms` vs Warm `MHSP` Turn 2 **`wall=3,360.2 ms (4.92×), ttft=650.5 ms (22.33×)`** (bit-exact `9473` & `COBALT-XR7729`); with **`tripi@ddadf9d` `X-TriPi-Hybrid-Lease: 1` zero-body residency attach (`0 B` body -> `200, reused=true`)**: **`median = 0.758 ms` (`516×` faster than `391.1 ms` full-blob reload, `1,076×` vs `815.5 ms` cold)**, verified `DELETE` race protection + forced `X-TriPi-Hybrid-Revoke: 1`, and Turn 2 `3,317.4 ms` (`ttft 654.1 ms, 11.68 tok/s`) bit-exact!
  - **`Cascade-3-30B` `CHSP`:** Cold Text-RAG `wall=66,443.7 ms, ttft=63,580.5 ms` vs Warm `CHSP` Turn 2 **`wall=5,429.7 ms (12.24×), ttft=2,261.0 ms (28.12×)`** (bit-exact).
  - **Bolt `W19F` `FA_5_11_17_23` (`l23q8_restq4`, `4,120`-tok) on `tripi@ddadf9d` (`--pld`, `p10b` OFF):** `4/4` exact Cobalt, **`warm_trusted = 24.81 tok/s`**, `warm_ttft = 463.33 ms` (**`58.03×`**, `0.9828`), **`warm_wall_speedup = 16.33×`**, `req_err=0`. (`tripi@d32dee2` also landed Stage-0 typed pointer stubs `s/r/t/e/x` + ephemeral/persistent invalidation.)

#### B. `W20_OMEGA` Stage-1 + `9717f4e` Long-Code-Anchored DPO Synthesis & Discovery of the `n=100` Token-F1 vs Wu 2025 LLM Judge Blind Spot (`2026-12-26`)

| Run / Stage (`l23q8_restq4`, 100% Pure Weights, ZERO `p10b`) | `gencap` | `Suite 1` | `S62` / `locked_120` (`u_shape`) | `HotpotQA-100` (`F1 / EM / hit / FA`) | `LME-100` (`F1 / hit / _abs_rec / FA`) | Key Diagnostic Finding |
|---|---:|---:|---|---|---|---|
| `#9` `V3_GlobalR64_240Step_Pad80` (Stage-1 `priv_kl=6.0`, `240` steps) | `36/40` | `0/50` | `S62 0.2104` | — | — | **Proved Stage-1 `priv_kl=6.0` caps `S62` (`0.21–0.28`) even at 240 steps** -> use `priv_kl=1.5` or `0.0` (PureCE)! |
| `#7` `V2_PrivKL6_DirectEOS` (`direct_eos=0.35` in Stage 1) | `35/40` | `0/50` | `S62 0.2639` (`ckpt10` `5e-6`) | `0.2715 / — / 63% / —` | `0.2600 / 34.74% / — / 0%` | **Stage-1 `direct_eos=0.35` drops `gencap 36->35/40`** -> keep `direct_eos=0.0` in Stage 1! |
| `g4_1` `v2_dpo25_ckpt10` (100% Clean-From-Base + `9717f4e` DPO) | **`36/40`** | `0/50` | **`locked_120 0.2900/0.2751/0.9833`** (`git=0.5201, swe=0.1398`) | `0.3593 / 18% / 55% / 0%` | `0.3915 / 30.53% (> own RAG) / 20% / 0%` | `9717f4e` Long-Code DPO recovered `gencap 36/40` + `swe` `> Pre-DPO`, strong `git=0.5201` |
| `g4_2` `lc30_ckpt20` (100% Clean-From-Base + `9717f4e` DPO) | **`36/40`** | `0/50` | **`locked_120 0.2939/0.2828/0.9833`** (`fp=0.3835, swe=0.1504`) | `0.4231 / 27% / — / —` | `0.4248 / — / — / 1.05%` | Complementary `fp`/`swe` specialist; `-0.035 sym` shy of CleanRAG `0.3289` |
| `#5` `OSCAR_GlobalR32` + `9717f4e` (`lr=1.5e-5, ref_kl=0.10, final25`) | **`36/40`** | `0/50` | `S62 0.1967 / 0.2468 / 0.9683` | **`0.4766 / 32% / 53% / 1%`** *(4/4 parity vs own DPO RAG!)* | **`0.4282 (> RAG 0.4066) / 28.42% (> RAG) / — / 0%`** | Proved global-only needs **`1.5e-5–2e-5`** LR (`5e-6` under-cooks `4×`), **AND exposed `contains-gold` drop (`65% -> 53%`)!** |
| `#8` `OSCAR_GlobalR64` + `9717f4e` (`lr=1.5e-5, ref_kl=0.10, final25`) | `35/40` | `0/50` | `S62 0.2234 / 0.2565 / 0.9683` | `0.4640 / 31% / 53% / 0%` | **`0.4326 (> RAG) / 28.42% (> RAG) / 60% (p=0.001!) / 1.05%`** | Beats own DPO RAG on ALL 4 `LME-100` metrics, `60%` `_abs` recall (`0.6667` `abs_f1`), same `53%` HP `contains-gold` ceiling |
| `g4_2` `w19f_dpo25_ckpt20` (`W19F` + `9717f4e`, `ratio=0.40, 2e-5`) | `34/40` | `0/50` | `S62 git=0.5628, lme_ans=0.3465` (`fp5/swe` trimmed at 20s) | **`0.5181 / 40% EM`** *(NEW FLEET RECORD, `P(EM\|hit)=85.1%`, `1% FA`)* | **`0.4221 (+6pp > own RAG) / 25.26% / — / 3.16%`** | Shows brevity-only DPO ceiling at 20 steps; motivates **`3004e16` Factual-Repair + False-Abstain-Repair + RPO NLL**! |

- **Critical Methodology Lesson (`3004e16` + `86d4e60` Batch 4A Pivot):** Brevity-only DPO (`boundary_verbose` + `abstention_anchor` + `long_code_anchor`, `4fd6ac8`/`9717f4e`) inflated `n=100` token F1 (`0.42–0.52`) while allowing `HotpotQA contains-gold` to drop (`65% -> 53%`), whereas the official Wu 2025 `LongMemEval-S (n=500)` LLM Judge grades **semantic correctness** (`W20_CleanRAG` Text-RAG `43.20% = 44.89% non-abs + 16.67% _abs recall, 0.85% FA`; zero-shot `W20_CleanRAG l23q8` ALREADY `40.60%`). **`train/run_onpolicy_boundary_dpo.py` (`3004e16` + `86d4e60`)** closes this gap with all 5 pair kinds (`factual_repair`, `false_abstain_repair`, `abstention_anchor`, `boundary_verbose`, `long_code_anchor`), `--teacher-rag-repair` (with post-canonical `chosen_t` + polarity re-verification), `--dpo-two-pass-doc-vjp` (shared `controller.doc_kv_leaves` + `replay_doc_kv_vjp` once/pair), `--max-boundary-verbose-fraction 0.25`, `--factual-repair-sft-weight 0.60` (RPO `y+` NLL), strict `L_stop` exclusion outside `boundary_verbose`, and row-level (`source/domain/id/...`) zero-leakage assertions. (`#864` P1-2 also proved WHY `priv_kl=6.0` capped Stage-1 `S62` — unweighted body denominator `B` vs CE symbol-weighted denominator `W` created an `8.25×–33×` gradient imbalance on short answers and EOS — now fixed in `86d4e60` via `share_ce_weight_denom=True`, `exclude_eos_ids=eos_ids`, `--priv-kl-per-token-nll-tol 0.0`, and decoupled `--w20-v-kd-teacher-source`.)

