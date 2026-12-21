# Mindfall

Native Rust persistent neural memory substrate, controlled retrieval benchmark harness, and offline GPU training suite for coupling LLMs directly with **MongrelDB** (`mongreldb-core 0.70.4`).

## Key Capabilities

- **100% Rust on MongrelDB (Zero Python / Zero PyO3):** Schema, bi-temporal writes/supersessions, `O(log N)` cutoff-aware BM25 sparse encoding, hybrid Dense + Sparse + Recency retrieval, native `<mem_query>` / `<mem_write>` / `<mem_supersede>` / `<mem_retire>` / `<mem_noop/>` protocol execution, and runtime inference orchestration all link directly in-process against crates.io `mongreldb-core = "0.70.4"`.
- **Pure-Rust Neural Embedder (`src/embedder.rs`):** `CandleBertEmbeddingProvider` loads our fine-tuned `Mindfall-P2c-768d` (`model.safetensors` + `tokenizer.json`) statically via `candle-transformers` on both `x86_64` and `aarch64` (Orange Pi 6 Plus) with zero external shared libraries.
- **Incremental Git Repository Sync (`src/ingest.rs`):** `ingest_repo` and `sync_repo` chunk tracked files, skip unchanged chunks (zero re-embedding), atomically `<mem_supersede>` edited chunks, and retire deleted files with zero stale active hits.
- **Unified Runtime (`mindfall_runtime`):** Supports `--embedder-dir` (or `MINDFALL_EMBEDDER_DIR`, failing closed unless `--allow-hash-embedder` is explicitly passed), `--ingest-repo`, `--sync-repo` (with `--structural` for declaration-aware chunking + `memory_edges`, preserving unchanged edges and historical `supersedes` links), `--canary` / `--canary-file` (P1.11 fail-closed snapshot-pinned health/isolation probes), `--verify-ledger` (P1.3 handle-based hash-chained turn ledger check eliminating the previous check/reopen race, optional `--ledger-hmac-key-env <VAR>` for 64-char hex HMAC anchor verification; refuses empty/missing-head keyed ledgers and prevents HMAC downgrade on open), `--exec-span`, interactive multi-turn `--repl` with compact `[turn_provenance ...]` trailers, OpenAI-compatible HTTP/1.1 `--serve` (loopback-only or Bearer `--api-key`, server-owned system prompt, read-only by default unless `--allow-writes`, fail-closed `<mem_retire>` behind `--allow-retire` with per-turn cap `2`, returning clean `final_answer` by default with `--show-trace` opt-in), `TriPiBackend` (`tripi-cli` & `tripi-server` `/v1/chat/completions` + official `assistant_prefill` continuation with `/v1/completions` fallback, `GET /v1/models` & `GET /health` capability discovery, warm multi-turn `set_chat_history` reset, code-aware `budget_query_hits`, stop-sequence tag recovery, KV prefix pinning, `--repeat-penalty`, `--context-window`, `DFlash` `--drafter-k 3`, and `--mmproj`), feature-gated `llama-ffi` (`llama.h`), `mongreldb-core 0.70.4` native snapshot-pinned principal APIs (`query_for_current_principal_at_snapshot` / `search_for_current_principal_at_snapshot`) + `O(|row_ids|)` point lookup, fast authorized fresh reads (`search_with_records` + `get_memories_by_row_ids`), opt-in pure-Rust Stage-2 reranking (`--reranker-dir` with Candle `ms-marco-MiniLM-L-6-v2` or lexical exact-symbol reranking), exact-symbol sidecar boosting (`<mem_query symbols="...">`), source-attributed deduplicated `--parent-window`, opt-in `--compact-tokens <N>` (`Full` default), write-time deduplication, 2-hop `low_confidence` refinement hints, cooperative prefetch (opt-in when `--reranker-dir` is set), and atomic idle episodic consolidation (`--consolidate`).
- **Offline GPU Training Suite (`train/`, `data_scripts/`):** Contrastive 768d retriever training (`train_retriever_150m.py`), Approach 1 language-only LoRA SFT + exact-copy symbol weighting (`--symbol-loss-weight`, `--profile v4.2`, `--init-adapter` warm-start) + Online Live-Retriever RPO (`train_approach1_lora.py`, `run_online_rpo.py`, keeping vision/audio/mmproj 100% frozen), automatic GGUF 4D→2D squeezing for TriPi (`squeeze_gguf_2d.py`), grounded dataset builders (`build_v2_grounded_datasets.py`, `build_v3_approach1_datasets.py`, `build_v4_approach1_datasets.py`, `build_v5_counterfactual_dataset.py`), strict un-leaked closed-loop/RAG/no-memory eval (`eval_approach1.py` with `--compact-tokens` and `--repo-aliases-json`), 40-item general-capability retention suite (`eval_general_capability.py`), offline failure-attribution analyzer (`analyze_failure_breakdown.py`), Approach 2 mid-layer cross-attention fusion (`approach2_cross_attn.py` v1 → v4), v5 probes/trials (`approach2_v5_*.py`), Approach 2 v6–v6.4 RoPE bidirectional cross-attention literal channel (`approach2_v6_literal_channel.py`), `P5.2`–`P5.2d` zero-token query emitter (`approach2_p52_query_emitter.py`), `P5.3`–`P5.3c` 384d pocket emulator (`approach2_p53_pocket_emulator.py`), and `P5.8` v2 **MongrelKV** (database-backed LLM KV-cache memory) layer-depth bake-off (`approach2_p58_mongrel_kv.py`).

## Documentation

- [AGENTS.md](AGENTS.md) — Repository layout, invariants, and verification gates.
- [docs/architecture.md](docs/architecture.md) — End-to-end architecture, 3-table bi-temporal schema, and Approach 1 v3–v4.1 / Approach 2 v3–v6.1 design.
- [docs/protocol.md](docs/protocol.md) — Native `<mem_query>` / `<mem_result>` / `<mem_write>` / `<mem_supersede>` / `<mem_retire>` / `<mem_noop/>` protocol, opaque `<mem_result>` handling, and `-100` SFT masking specification.
- [docs/benchmarks.md](docs/benchmarks.md) — Verified P0, P1 → P2c retrieval ladder, `v0.2.0` 63.5K retrieval benchmark, Approach 1 v1–v4 + Phase B Stage 1 strict un-leaked baseline, live Orange Pi 6 Plus TriPi hardware results, and Approach 2 v1–v6 comparisons.
- [docs/deployment-tripi.md](docs/deployment-tripi.md) — Packing `TNPU0004` and running `mindfall_runtime` + TriPi (`DFlash` + `mmproj`) natively on ARM64 / Zhouyi V3 NPU.
- [docs/roadmap.md](docs/roadmap.md) — Evidence-driven milestones (`v0.2.0` → `v0.3.0` → `v0.4.0`) and Approach 2 research gates.

## Headline Verified Benchmarks

### Retrieval Ladder (`52,163` chunks, `538` queries, 6 domains, `candidate_k=50`)

| Run | P1 (`bge-small` 384d) nDCG@10 | P2c (`Mindfall-P2c-768d`) nDCG@10 | P2c Hit@10 | P2c Rec@10 | Stale@10 | P2c p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| **R2** (Exact Dense) | 0.441 | **0.500** (`+0.059`) | 0.747 | 0.551 | **0.000** | 2.65 / 3.86 |
| **R3** (Dense HNSW) | 0.415 | **0.467** (`+0.052`) | 0.706 | 0.515 | **0.000** | 1.95 / 64.80 |
| **R6** (Code-Aware Sparse) | 0.493 | 0.493 | 0.786 | 0.570 | **0.000** | 2.00 / 58.72 |
| **R7** (Dense + Sparse RRF) | 0.476 | **0.529** (`+0.053`) | 0.825 | 0.615 | **0.000** | 4.17 / 69.42 |
| **R1** (Normalized Hybrid + Recency) | 0.482 | **0.544** (`+0.062`) | **0.874** | **0.659** | **0.000** | 4.17 / 69.42 |

### Approach 1 (`NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` → `Q4_K_M-tripi2d.gguf`, Closed-Loop Eval on `63,508` Unseen Chunks)

| Metric (`locked_120_chat` unless noted) | v1 (`r=16`) | v2 Clean (`v0.1.1`) | **v3 (`adapter_sft`, `w_sym=2.5`)** | v2 Clean `dev_120` | v3 `dev_120` |
|---|---:|---:|---:|---:|---:|
| **Exact-symbol fidelity (answer-only)** | 0.0605 | 0.2408 (`4.0×`) | **`0.3723`** (**`+54.6%`** vs v2, **`6.15×`** vs v1) | n/a | n/a |
| **Answer Token F1** | 0.0908 | 0.1986 | **`0.2246`** (**`+13.1%`** vs v2) | n/a | n/a |
| **Mode routing accuracy** | 0.7000 | 0.7833 | **`0.8583`** (`+7.50 pts` vs v2) | **1.0000** | **1.0000** |
| **Citation grounding rate (chronological)** | 0.0000 | **0.9800** (`0.0200` hall.) | `0.9652` (`-1.48 pts` vs v2; `0.0348` hall.) | — | — |
| **Memory recall (live 63.5K bank)** | — | **0.7008** | `0.6921` (`-0.87 pts` vs v2) | — | — |
| **`<mem_query>` syntax validity** | 0.9417 | **0.9917** | `0.9583` (`-3.34 pts` vs v2) | **1.0000** | **1.0000** |
| **Abstention accuracy** | 0.9833 | **0.9833** | **0.9833** | **1.0000** | **1.0000** |

*v3 trade-off note: Exact-copy symbol weighting (`--symbol-loss-weight 2.5`) delivers large gains on exact-symbol fidelity (`+54.6%`), Answer F1 (`+13.1%`), and unseen mode routing (`+7.50 pts`), with small dips relative to v2 Clean on citation grounding (`0.9800 -> 0.9652`), query syntax (`0.9917 -> 0.9583`), and memory recall (`0.7008 -> 0.6921`).*

- **Approach 1 v4.1 SFT & Fixed Phase A Online RPO (`v0.3.0` released at `064048c`, dual-NAS + live ARM64 verified, see [docs/benchmarks.md](docs/benchmarks.md) §3.9–§3.10):** Zero `default_prefix`, zero alias fallback over the `63,508`-chunk unseen corpus (`459` steps, `final_loss=0.2979`). Decisively beat uniform-BM25 `base_external_rag`: Exact-symbol F1 **`0.2523–0.2537`** vs `0.1639` (`+54%–55%`), Answer F1 **`0.2870–0.2933`** vs `0.1850` (`+55%–59%`), **`1.0000`** citation grounding (`295/295`, `0` hallucinations), gold citation recall **`0.3024–0.3190`** vs `0.2686`, abstention **`0.9500–0.9583`** vs `0.5000`, temporal `as_of` **`1.0000`** (`13/13` locked, `8/8` dev), and **`gencap_v41_sft 36/40` (`0.9000`)**. Fixed Phase A Online RPO (`500` prompts, `187` pairs, ReDoS fixed) tied `gencap 36/40` while regressing `dev_full` abstention (`-0.0917`) and `c200` `symF1` (`-0.0202`), so **`v41_sft` is retained** and exported as **`mindfall-nemotron-bolt-e4b-v41-Q4_K_M-tripi2d.gguf`** (`5,302,275,936 B`, `666/666` squeezed tensors, `sha256: 01a0e7d67d6cb7f567c2a8c81d4ff7b5d8fd68f3204ede6a4fea736b56c21849`; SHA-256 verified on `huahin`, `nas`, and `agent-orange`). **Approach 1 `v4.2`** (`--profile v4.2`, warm-start 1 full epoch at `lr=5e-5`, `loss=0.0692`) eliminated locked supersede FPs (`21 -> 0`) and pushed `v42_rpo_locked_full` to `symF1=0.2606 / syntax=1.0000 / mode=0.8583 / grounding=1.0000`, **but** degraded abstention (`0.9500 -> 0.9083` SFT / `0.8583` RPO; `dev_full=0.8167`) and `gencap 35/40`, so **`v4.1 SFT` remains our active champion** (see [docs/benchmarks.md](docs/benchmarks.md) §3.12).

### Approach 2 (Mid-Layer Cross-Attention Fusion over Frozen `7.94B` Decoder)
- **v2 (Single 768d CLS vector, `top_k=8`):** Broke out of v1 bank collapse (`0.0542` live Recall@8 on 63.5K unseen chunks, `0.1207` F1 vs `0.1045` frozen base), but `learned` did not beat `shuffled` (`0.1266` F1).
- **v3 (Multi-Slot Compressed KV `S=16, d_kv=384`, `top_k=4`, `12,288 B/chunk`):** Achieved **`98.0%`** retrieval recall on unseen counterfactual overrides, **`100.0%`** zero-leakage on `retire_b`/`unauthorized`, and **`0.0854` Recall@4** on 63.5K locked chunks at stricter `top_k=4` (vs. v2's `0.0542` Recall@8 at `top_k=8`, `p50=1,732 ms`), though in Suite 2 `learned` (F1 `0.1315`, symbol `0.0408`) still trailed `shuffled` (F1 `0.1480`, symbol `0.0524`) and `oracle` override compliance remained `0.0000` under the narrow `2%`-open scalar gate (`|gate| ≈ 0.02`).
- **v4 (Completed & Codex-Audited — Layer-8 `S=16` slots, 3 taps `14,26,38`, residual-RMS-matched per-channel zero-init gate `[d_model]` with `10×` gate LR, `--answer-loss-weight 4.0`, divergent-token counterfactual unlikelihood):** Achieved **`max_diff = 0.00e+00`** at step 0 (`59.2M` trainable / `7.94B` frozen params, final gates `{14: 0.121, 26: 0.206, 38: 0.139}`, `12,288 B/chunk` FP16) and monotonic Suite 2 F1 (`disabled 0.1045 < shuffled 0.1324 < learned 0.1423 < oracle 0.1486`; `learned` union recall `0.1167`). Forensic check retracted the apparent `historical_a` `0.07 -> 0.25` lift (**all `25/25` successes were pretrained default ports; `0/75` synthetic literals recovered**), and `override_b`/`oracle` stayed `0.0000` (`0.0295` learned exact-symbol vs Approach 1 v3's `0.3723`).
- **v5 Micro-Trials & v6 → v6.3e / `P5.3c` / `P5.2c` (`v0.3.0`, see [docs/benchmarks.md](docs/benchmarks.md) §4.5–§4.8):**
  - **v5 probes:** Unpooled layer-8 states retained **`0.94`** exact literal reconstruction vs **`0.60`** pooled-16 and **`0.00`** v4-compressed-16; pure-latent additive cross-attention (`Trial 3`) stayed **`0.00`** on `override_b`, while the supervised span reader (`Trial 2`) broke off zero (**`0.39`** `override_b` same/OOD).
  - **v6.1 (`21/23`) → v6.2 (`23/23` OOD PASS):** Disjoint sibling distractor augmentation cleared **`23/23` gates on `ood_format`** (`1.000` across all positive, swap, stress, boundary, and DiD probes, `0` leaks) and `22/23` on `same_dist` (1 `neg_unrelated_doc` leak).
  - **v6.3e (`P5.5` Set-Level Biaffine Reader over real non-oracle BM25):** Proved **`0 / 1,200` `forbidden_slot_copy`** across all DiD subtypes (`retire_b`, `unauthorized`, `forged`); 100% of `zero_shot_v62`'s `37/38` `did_forbidden_k5` non-abstentions were tenant-1 `active_sibling_fp` on `-restricted`.
  - **`P5.3c + P5.5` Combined Zero-Bolt-Doc-State K=5:** Superseded-aware `4.77M`-param `PocketEmulator384` runs at **`1.188 ms`** GPU FP32 (`1.301 ms` BF16, `10.557 ms` CPU FP32) vs. **true truncated Bolt layers `0..8` `10.261 ms`** (**`8.64×` speedup**, bit-exact `0.00e+00` hook parity) and scores **`1.000 / 1.000`** on `oracle_k1`, `top1/3/5`, `hard_near_miss_k5`, and **`absent_gold_k5` (`0` leaks)** with **`0 / 600` `forbidden_slot_copy`**.
  - **`P5.2d` (*research-only; CC-BY-SA-4.0 quarantined*) (`BidirectionalQueryEmitter`, `12.0M` params):** **`0.4349 ms`** GPU (**`7.96×` faster** than P2c `3.4634 ms`, `1.9065 ms` CPU), **`no_prefix_strict` `90.59%` `Hit@10` (`0.5633`) / `88.22%` `Rec@5` (`0.3804`)** vs `A_hybrid` (`formal_papers` `3.5×` dense / `+50%` hybrid), and **`scoped_prefix` `99.0% / 96.2%`**. *(Historical `P5.2c`/`P5.2d` included `squad`/`hotpotqa` `CC-BY-SA-4.0` and `mteb/scifact` [`CC-BY-NC` upstream claims] and are ineligible for commercial promotion; `approach2_p52_query_emitter.py` now excludes all three and enforces a fail-closed `COMMERCIAL_CLEAN_LICENSES` allowlist.)*
  - **`v6.4 + P5.3c` (bidirectional reverse-prefix sibling negatives):** Cut `did_forbidden_k5` `active_sibling_fp` **75%** (`72 -> 18`, `0/600` `forbidden_slot_copy`, `1.176 ms` GPU FP32 = `8.72×` vs truncated Bolt `0..8`), with an `absent_gold_k5` tradeoff (`1.00 -> 0.90/0.94`), so `v6.2` remains preserved alongside `v6.4` (`EVAL_HARD_NEAR_MISS_SUFFIXES` now isolated for `split != "train"`).
  - **`P5.8` v2 (MongrelKV layer-depth bake-off, `max_scenarios_per_split=25` matched, `mem_off_max_abs_diff=0.0`):** Discovered the 7-layer **`top_17_23`** sweet spot (`18,432` BF16 / `9,792` Q8 / `5,184` Q4 B/tok theoretical; `same 0.88/1.00/0.88`, `ood 0.96/0.92/0.88` zero-shot boundary-delimited recall — beating both `full_0_23` `0.84` and `oracle_text` `0.84/0.88`), lossless fake INT8 (`1.00/0.92`), and `override_b`-matching fake INT4 (`0.84/0.88`, rounding sensitivity only; `same_dist` `current_a` `0.76` / `swap` `0.64` below oracle), while confirming unguarded raw MongrelKV leaks `31–44/50` DiD probes without DB/`CrossDocSpanReader` front-gating.
  - **`P5.7` Front-Gated Dual-Channel (`MongrelKV top_17_23` + `PocketEmulator384` + `v6.2`):** **`passed_p57: True` (`13/13` checks)** — `arm4` scored **`1.000 / 1.000 / 1.000`** on both splits (`0/100` DiD & forged leaks, `literal_span` only; `fallback_coverage.dual_channel_fallback_exercised: false`); front-gating `arm2`/`arm3` cut DiD leaks **`87/94 → 0/0`** and forged **`87/95 → 0/0`** (`1.000` abstention, lossless fake-INT8). **`P5.2e` (declared commercial-clean allowlist, `n=118`, `45,111` queries, triple-verified `OK`; see Codex R6 note on row-level license checks in `docs/benchmarks.md` §4.10):** `no_prefix_strict` **`0.7867` `Hit@10` / `0.7094` `Rec@5`** (`scoped_prefix`: **`0.8899 / 0.8207`**; 5/6 domains near parity, regression isolated to `formal_papers` because `nemotron_science_rqa` yielded `18` rows under `400`-char filter). **`v6.5` (1,200 steps)** rejected (`cell_base_to_base_copy=0.74`); **`v6.2` remains champion**. Option C Priority 1 matched RAG (`rag_k3_n96` `0.1203`, `rag_k5_n256` `0.1639` exact 4-decimal parity) is complete; fixed `P5.7 Suite 2` chat-template (5 arms incl. `dual_channel`) → `v6.5 2,000` steps is running on G4 (see [docs/benchmarks.md](docs/benchmarks.md) §4.10).
- **Verification Status:** Phase 0–6 native Rust substrate complete (`32` new modules + `10` phase integration test suites, **`120/120` x86_64 Rust tests** across `23` harnesses, `cargo fmt --check` + `clippy --all-targets` + `clippy --lib --features llama-ffi` clean, live `TurnLedger` wired into `--exec-span` / `--scripted` / `--repl` / `--serve --allow-writes` with Codex Round-6 HMAC & empty-ledger hardening) and **`97/97` Python tests** (`bare python3` without Torch: `0` errors, `42` cleanly skipped). *Zero catastrophic forgetting across Approach 1 checkpoints (`gencap_base 34/40`, `v3 35/40`, `v4 36/40`, `v4.1 36/40`, `v4.2 35/40`).*

### Live Edge Hardware (`agent-orange` Orange Pi 6 Plus ARM64 + Zhouyi V3 NPU)
- **TriPi `v1.11.3` + `MongrelDB 0.70.4` 6-Gate Regression Matrix (`npu-q4t-w8192`, `Q6_K` NEON fused top-k):** All **6/6 gates PASS** — `/health` (`effective_context_window=8192`, `has_fused_topk=true`, `supports_assistant_prefill=true`), greedy DFlash **`23.33 tok/s`** (`tau=2.065`), `assistant_prefill` **`WARM == COLD` exact match** (TTFT `1,646.6 -> 758.4 ms`, cross-tenant/conv isolated), `rp=1.08` **`8.57 tok/s`** (**`12.2×`** speedup vs `0.7 tok/s`, **`EXACT PARITY: True`** vs `--no-spec`), uncompacted `C3b` on `8192`, and `C4b`/`C4c` warm multi-turn Turn 1+2 (see [docs/benchmarks.md](docs/benchmarks.md) §3.11).
- **Approach 1 `v4.1` (`v0.3.0`, `TNPU0004` + `DFlash k=3` + `mmproj` + `tripi-server 1.10.0` + `mongreldb-core 0.70.3`):** Packed `TNPU0004` in **`91 s`** (`74.45 MiB`, `29` graphs, `2,476` steps, `gm_pages=170`); Protocol Test A **`pp=99.40 / dec=18.64 tok/s`** (`tau=1.59`, `ttft=603.6 ms`, `rss=5,121.9 MiB`, `0` NPU fallbacks, zero memorized `prefix=`); Vision Test B **`pp=89.65 / dec=19.00 tok/s`** (`tau=1.53`, `ttft=502.0 ms`, `rss=5,417.2 MiB`, `0` NPU fallbacks, accurate rose-and-butterfly caption); Test C (`mindfall_runtime v0.3.0` + `tripi-server 1.10.0` ready in `20 s`, `kv_mib=55.50`, `rss_mib=5,115.92`) ingested `48` files / `858` chunks (`~27 min` ARM64 FP32 CPU BERT), persisted `<mem_write id="896">`, ran `--consolidate`, and returned `--serve` `HTTP 200` (`mindfall_memory_ops=1`, `usage=2,439 / 206 / 2,645`) while logging a cold-probe behavioral issue (`<mem_query mode="hybrid">Use</mem_query>` truncated 1-word query + `diff` loop; see [docs/benchmarks.md](docs/benchmarks.md) §3.10).
- **Approach 1 v3 (`v0.2.0`, `TNPU0004` + `DFlash k=3` + `mmproj` + `tripi-server 1.7.3` + `mongreldb-core 0.70.3`):** Packed `TNPU0004` in **`68.14 s`** (`74.45 MiB`, `29` graphs, `2,476` steps); Vision Test B **`pp=113.64 / dec=16.81 tok/s`** (`tau=1.89`, accurate mascot caption, `0` NPU fallbacks); Protocol Test A **`16.08 tok/s`** (`tau=1.56`); `tripi-server 1.7.3` loaded in **`15.66 s`** (`Pss=5.00 GiB / Rss=5.00 GiB / Swap=0 kB`, `22 GiB` available, direct `/v1/chat/completions` **`227 ms`**, `/v1/completions` `280–412 ms`); pure-Rust ARM64 `mindfall_runtime` ingested `39` files (`583` chunks), persisted `<mem_write>` (`id=584`), retrieved `[mem:584]` rank `#1` (`score=0.8587`) in a fresh process with Candle `ms-marco-MiniLM-L-6-v2` (`--reranker-dir`), verified `--compact-tokens 120` and atomic `--consolidate`, and completed OpenAI `--serve` HTTP 200 in **`8.54 s`** (`503 / 79` real server tokens).
- **Approach 1 v2 (`v0.1.1`):** `TNPU0004` packed in `87.15 s`, Protocol `14.63 tok/s` (`pp=98.82`), Vision `19.60 tok/s` (`pp=91.33`), `--serve` HTTP 200 in `10.93 s` (`822 / 93` tokens).

## Weights & Release Assets

- **GitHub Releases (`v0.1.1+`):** Attach standalone `mindfall_runtime-linux-x86_64`, `mindfall_runtime-linux-aarch64`, `mindfall-p2c-768d.tar.gz` (`165 MB` compressed, `model.safetensors` SHA-256 `041b59016ae773f5c6d30d632a0ea182d5ba5b3d410c24eb27a3439ed416771a`), and `SHA256SUMS.txt`.
- **Approach 1 v2 Model GGUF (`v0.1.1`):** `mindfall-v2-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf` (`5.30 GB`, SHA-256 `591ca8c0b57b976567bf8061167938c699b067ad3e54189f58cdd71f5f0891d7`), paired with NVIDIA's official companion files (`Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf` and `Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf`).
- **Approach 1 v3 Model GGUF (`v0.2.0`):** `mindfall-v3-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf` (`5.30 GB`, `666/666` tensors auto-squeezed to 2D, SHA-256 `b37bd040effa8551cb23847b74415be6687a3ac7c304d5934c4418fc9fb1e284`), drop-in compatible with the same official `DFlash` and `mmproj` companions.
- **Approach 1 v4.1 Model GGUF (`v0.3.0`):** `mindfall-nemotron-bolt-e4b-v41-Q4_K_M-tripi2d.gguf` (`5,302,275,936 B`, `666/666` tensors auto-squeezed to 2D, `gemma4`, SHA-256 `01a0e7d67d6cb7f567c2a8c81d4ff7b5d8fd68f3204ede6a4fea736b56c21849`), drop-in compatible with the same official `DFlash` and `mmproj` companions.
- **Opt-In Stage-2 Reranker (`v0.2.0`):** `cross-encoder/ms-marco-MiniLM-L-6-v2` (`87 MB`, Apache-2.0), loaded natively in Rust via Candle when `--reranker-dir` is passed.

## Quick Start

```bash
# Build & verify
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy --lib --features llama-ffi -- -D warnings
cargo test

# Offline trainer unit tests
python3 -m py_compile train/*.py data_scripts/*.py
python3 -m unittest discover -s train -p 'test_*.py'

# Ingest or incrementally sync a git repository with Mindfall-P2c-768d
cargo run --release --bin mindfall_runtime -- \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --sync-repo /path/to/your/repo

# Interactive REPL or OpenAI-compatible HTTP proxy backed by TriPi (DFlash + mmproj)
cargo run --release --bin mindfall_runtime -- \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --tripi-cli /path/to/tripi-cli \
  --model /path/to/mindfall-v2-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf \
  --drafter /path/to/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf \
  --drafter-k 3 \
  --mmproj /path/to/Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf \
  --repl

# Or drive a running tripi-server directly (auto-discovers served model via GET /v1/models)
cargo run --release --bin mindfall_runtime -- \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --tripi-server 127.0.0.1:8000 \
  --prompt "Query your memory for DFlash settings and cite [mem:<id>]."
```
