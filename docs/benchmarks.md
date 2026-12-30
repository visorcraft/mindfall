# Mindfall™ benchmarks

## Current results

This snapshot uses the clean anonymized (`s01, s02, ...` session IDs, `anonymize_session_ids = true`) LongMemEval-S evaluation suite (`97.0%` = `456/470` answerable, `97.2%` = `486/500` overall packing recall) with dual-judge verification (`Qwen/Qwen2.5-14B-Instruct` Wu 2025 + `microsoft/phi-4`: Bolt `κ = 0.8092`, Qwen4 `C2/35` `κ = 0.842–0.856`, Cascade 3 `κ = 0.777`). The tables distinguish frozen weights without documents (`mem_off`), frozen weights with retrieved text, trained Text-RAG adapters, and compressed state. Compare rows within a model family. A missing score means the evaluation was unavailable for that arm.

### Official LongMemEval-S (clean anonymized `s01..sN`) and retention

Wu25 is the `Qwen2.5-14B-Instruct` Wu 2025 judge score over 500 questions (`inv = 0`). Non-abs measures correct answers among 470 answerable questions. FA measures false abstentions on those same 470. The `_abs` column counts correct abstentions on the other 30. GenCap scores 40 separate prompts. Locked-120 reports **symF1 / ansF1 / abstention accuracy** on the chat-template evaluation.

| Model and arm | Wu25 | `phi-4` | Non-abs | `_abs` | FA | GenCap | Locked-120 |
|---|---:|---:|---:|---:|---:|---:|---|
| Bolt frozen, no RAG (`mem_off`) | 4.20% | n/a | 0.64% | 18/30 | 39.15% | n/a | n/a |
| Bolt frozen + Text RAG (`T`) | 44.80% | n/a | 42.34% | 25/30 | 30.43% | 34/40 | 0.1803 / 0.1861 / 0.5514 |
| Bolt frozen full BF16 KV (`F`) | 44.60% | n/a | 42.13% | 25/30 | 30.64% | n/a | n/a |
| Bolt frozen sparse BF16 KV (`G`) | 40.40% | n/a | 37.45% | 26/30 | 36.17% | n/a | n/a |
| Bolt frozen sparse Q4 KV (`Q`) | 40.80% | n/a | 38.09% | 25/30 | 34.68% | n/a | n/a |
| Bolt `W20_CleanTextRAG_FromBase` (`T`) | 44.00% | n/a | 46.17% | 3/30 | 1.28% | n/a | n/a |
| Bolt Stage 1 `v8/180` (`T` / `F` / `FQ`) | 56.20% / 56.60% / 55.60% | n/a | 55.11% / 55.32% / 54.26% | 22 / 23 / 23 | 8.72% / 8.72% / 7.87% | 36/40 | 0.3342 / 0.3304 / 0.9583 |
| Bolt Stage 1 `v8/180` (`G` / `Q`) | 47.60% / 47.20% | n/a | 48.72% / 48.09% | 9/30 / 10/30 | 4.47% / 4.68% | 36/40 | n/a |
| Bolt `s2v6cf/80` Text RAG (`T`) | 54.40% | n/a | 54.89% | 14/30 | 5.96% | 36/40 | n/a |
| **Bolt MongrelKV `s2v6cf/80` (`Q`)** | **48.40%** | n/a | 49.79% | 8/30 | 4.04% | 36/40 | 0.3337 / 0.3144 / 0.9917 |
| Cascade frozen, no RAG (`mem_off`) | 5.60% | n/a | 1.28% | 22/30 | 83.62% | n/a | n/a |
| Cascade frozen + Text RAG (`T`) | 35.80% | 45.80% | 32.55% | 26/30 | 50.00% | 35/40 | n/a |
| Cascade `v9 / adapter_final` Text RAG (`T`) | 48.60% | 59.00% | 49.79% | 9/30 | 2.13% | 37/40 | 0.3102 / 0.2719 / 0.9750 |
| **Cascade `v9 / adapter_final` CHSP** | **48.00%** | **57.60%** | 49.36% | 8/30 | 2.55% | 37/40 | 0.3243 / 0.2908 / 0.9750 |
| Qwen4 frozen, no RAG (`mem_off`) | 5.80% | n/a | 1.70% | 21/30 | 84.04% | n/a | n/a |
| Qwen4 frozen + Text RAG (`T`) | 56.80% | 66.20% | 55.11% | 25/30 | 29.15% | 34/40 | n/a |
| Qwen4 `v8/140` Text RAG (Row-5 GGUF baseline) | 55.60% | 64.20% | 58.30% | 4/30 | 0.64% | 37/40 | 0.2791 / 0.3104 / 0.9833 |
| Qwen4 `v9c/25` Text RAG (`C2/35` Stage-1 parent) | 58.00% | 63.40% | 59.15% | 12/30 | 1.91% | 38/40 | n/a |
| Qwen4 `student_c2/35` Text RAG (`T`, paired) | 56.20% | 62.40% | 57.23% | 12/30 | 3.40% | 36/40 | n/a |
| Qwen4 `student_c2/35` full-40L BF16 MHSP (`F`) | 56.80% | 64.00% | 58.30% | 10/30 | 4.47% | 36/40 | n/a |
| **Qwen4 `student_c2/35` MHSP v2 (`Q`, Champion)** | **57.00%** | **62.80%** | **58.09%** | 12/30 | 2.77% | 36/40 | 0.2754 / 0.2977 / 0.9833 |

**Bolt E4B.** The compressed champion is `s2_v8_180_s2v6cf / checkpoint-80`, LoRA `r=32/64` (rank/alpha), `fa_5_11_17_23`, `l23q8_restq4`. Under clean anonymized session IDs (`s01..sN`), it scored **48.40%** (`242/500`, `inv=0`, `49.79%` non-abs, `8/30` `_abs`, `4.04%` FA) vs `54.40%` (`272/500`) on its paired Text-RAG arm (`W20` Text-RAG: `44.00%`). GenCap-192 was `36/40` (`90.0%`). Across the 6-checkpoint Bolt ablation matrix (30 arms judged by both `Qwen2.5-14B` and `microsoft/phi-4`, `κ = 0.8092`), `v8/180` scored `T 56.20% / F 56.60% / FQ 55.60% / G 47.60% / Q 47.20%` and Frozen Base scored `T 44.80% / F 44.60% / G 40.40% / Q 40.80%`.

Both certified Bolt checkpoints (`checkpoint-80` and `checkpoint-40`) passed unseen OOD `50/50` (BF16 `25/25` and mixed Q4 `25/25`, zero leaks) and the standard four-condition Suite 1 security checks (`13/13`). At step 80 all three guarded arms passed with zero leaks (`0/400`) and OOD scores `1.00 / 1.00 / 1.00`. Step 40 recorded `0/1,200` leaks and retains the stronger Locked-120 F1 scores (`0.3444 / 0.3174 / 0.9917`). See the [gate guide](gate_optimization_guide.md) for the distinction between these tests and earlier promotion criteria.

**Cascade 3-30B-A3B.** `stage1_text_teacher_v44bal7_v9 / adapter_final` is step 225. Under clean anonymized session IDs, zero-shot `chsp_k8v4_l5k4v8` scored **48.00%** (`240/500`, `inv=0`, `49.36%` non-abs, `8/30` `_abs`, `2.55%` FA; `phi-4` `57.60%`) vs **48.60%** (`243/500`, `phi-4` `59.00%`) on its paired Text-RAG arm (`κ = 0.777`) and `+12.20` pp over Frozen Base Text-RAG (`35.80%`, `phi-4` `45.80%`). GenCap-128 was `37/40` (`92.5%`). In the experiment registry, the CHSP champion is recorded as its own first-class row (`cascade3_stage1_text_teacher_v44bal7_v9_ckpt225_chsp`) alongside the text row (`cascade3_stage1_text_teacher_v44bal7_v9_ckpt225`).

### HotpotQA-500

| Model and arm | F1 | EM | `contains_gold` | FA |
|---|---:|---:|---:|---:|
| Bolt 80 `prompt_text_rag` | 0.5096 | 0.3320 | 67.8% | 1.2% |
| Bolt 80 `mongrel_kv_bf16` | 0.3001 | 0.1240 | 64.0% | 0.4% |
| Bolt 80 `mongrel_kv_l23q8_restq4` | 0.2993 | 0.1140 | 64.4% | 0.4% |
| Cascade 225 `prompt_text_rag` | 0.4382 | 0.2920 | 65.8% | 0.4% |
| Cascade 225 `chsp_k8v4_l5k4v8` | 0.4374 | 0.2900 | 66.8% | 0.2% |
| Qwen4 `student_c2/35` `prompt_text_rag` | n/a | n/a | 72.40% | n/a |
| **Qwen4 `student_c2/35` `mhsp_v2_k4v8_l35q8_rec8`** | n/a | n/a | **73.60%** | n/a |

Bolt showed no gold-containment loss from mixed Q4 versus BF16 KV. Step 80 gained two hits and step 40 tied at 63.8%. Step 80 F1 and exact match (EM) decreased by 0.0008 and 0.0100 respectively. Cascade CHSP gained five hits over text while F1 decreased by 0.0008. Containment credits a gold answer embedded in a longer response.

### Qwen4-35B-A3B Champion (`qwen4_stage2_mhsp_v2_student_c2 / checkpoint-35`)

Qwen4 Stage-1 Text-RAG baselines under clean anonymized session IDs (`s01..sN`) include **`v9c / checkpoint-25`** (`58.00%` Wu25, `63.40%` `phi-4`, `59.15%` non-abs, `1.91%` FA, `38/40` GenCap — `C2/35`'s direct Stage-1 parent) and **`v8 / checkpoint-140`** (`55.60%` Wu25, `64.20%` `phi-4`, `58.30%` non-abs, `0.64%` FA, `37/40` GenCap — Row-5 GGUF baseline). The Qwen4-35B-A3B Champion **`qwen4_stage2_mhsp_v2_student_c2 / checkpoint-35`** (`mhsp_v2_k4v8_l35q8_rec8`) scored **57.00%** Wu25 (**285/500**, `inv=0`; `phi-4` **62.80%**), including **58.09%** non-abs, **2.77%** FA (10.5× lower than frozen Text RAG's `29.15%`), **36/40** GenCap-192, and **0.2754 / 0.2977 / 0.9833** on Locked-120 (`κ = 0.842–0.856` vs `phi-4`).

- **Paired arms (`s01..sN`):** Quantized `MHSP v2` (`57.00%`, `phi-4` `62.80%`) beats both its own paired `prompt_text_rag` arm (`56.20%`, `phi-4` `62.40%`, `+0.80` pp) and full-40L BF16 `MHSP` (`56.80%`, `phi-4` `64.00%`, `+0.20` pp), beats Frozen Base Text-RAG (`56.80%`, `29.15%` FA), and beats `v8/140` (`55.60%`).
- **External generalization & causal ablations:** HotpotQA-500 hit **73.60%** > paired Text-RAG **72.40%**; Shuffled-V ablation dropped **`-80.97%`** symF1 / **`-52.47%`** ansF1 (`-77.27%` / `-55.83%` with GDN reset), confirming causal reliance on injected hybrid state.
- **Security & OOD isolation:** **50/50** on `unseen_ood50` (`0` leaks) and **100% / 0 leaks** on Suite 1 (`same_dist` + `ood_format`).
- **GGUF & CIX P1 edge deployment:** `Q4_K_M-tripi2d` GGUF passed live `4/4` recall with `mem_off_eq: true`. On CIX P1 (`tripi v2.1.0` Row 6), warm TTFT was **1,222.24 ms** (**63.07×** faster than cold RAG), decode rate `tg128` **13.76 tok/s**, and MHSP v2 page size **71.80 MiB**.

### Bolt edge verification

`mindfall-bolt-s2v6cf-ckpt80-Q4_K_M.gguf` (5.33 GB) passed `mindfall_runtime --verify-gguf` with `mongrel_kv_v2 / fa_5_11_17_23 / l23q8_restq4`. All 1,411 frozen multimodal tensors were bit-exact.

Zhouyi V3 (Sky1 NPU, `TNPU0004`, `w8192`) recalled 16/16 at 4,120 tokens with zero fallbacks and identical `mem_off` output. Speedups compare time to first token (TTFT) and wall time against text RAG on the same backend.

| NPU mode | Decode tok/s | TTFT speedup | Wall speedup |
|---|---:|---:|---:|
| `plain_m1` | 14.51 | 55.83× | 10.62× |
| `--pld`, 23.20 MB cache | 24.68 | 62.80× | 16.57× |
| `cli_dflash` | 24.88 | n/a | n/a |
| `cli_vision` with `mmproj` | 23.59 | n/a | n/a |

On ARM64 NEON, `llama.cpp` matched both NPU golden fixtures bit-exactly (`2/2`, `max_abs_diff = 0`). `mindfall_runtime --bench-kv-turn` recalled 4/4 with TTFT of 1,064 ms versus 228,964 ms for RAG (215.16×) and 51.87× wall speedup. Eight-chunk `u_shape` was exact 3/3 with zero bleed. `mem_off` remained bit-exact. These are Bolt measurements. See [deployment](deployment-tripi.md) for the hybrid engine configurations.

## Historical measurements

The following tables preserve historical measurements. Rankings and gate decisions apply only to the recorded runs. Use the tables above for checkpoint selection.

<details>
<summary>Earlier experiments and release measurements</summary>

The original pilot retrieval benchmarks ran 100% in Rust against `mongreldb-core 0.70.2` (zero Python on MongrelDB) on the fixed `p1_v1` pilot manifest (`52,163` chunks: `49,653` active, `2,510` superseded; `538` paired queries across 6 commercial-clean domains: `mongreldb_git`, `laravel_php`, `tokio_rust`, `formal_papers_lean`, `swe_agent`, `longmemeval_s_dev`; uniform `candidate_k=50`, 1,000 paired bootstrap resamples). The `v0.1.0` / `v0.1.1` runtime, test suite, and live ARM64 rollout run against crates.io `mongreldb-core 0.70.3`.

---

## 1. P0 Correctness Suite (`tests/p0_correctness.rs`)

**10/10 PASS** (plus unit/integration tests across protocol, retrieval, runtime/`TriPiBackend` CLI + `/v1/chat/completions` auto-discovery + opt-in `p10b` `MongrelKV` attention sculpting + fail-closed CLI UX, `CutoffBm25Index`, `CandleBertEmbeddingProvider`, `ingest_repo`/`sync_repo`, Stage-2 reranker / exact-symbol sidecar / prefetch invariance / fast authorized fresh reads / source-attributed `--parent-window` / `--compact-tokens` / write-time dedup / atomic consolidation, live `TurnLedger` mutation wiring, and Phase 0–7 contract/sprint suites including **17/17 live-wired Phase 4–6 modules**, `repos` registry, SCIP importer, `--explore` + `compile_evidence_bundle`, `build_micro_literal_manifest`, `--mcp` (`5` tools incl. `mindfall_get`), P0.5 fingerprint enforcement, `CitationAllowlistTrie` + `--strict-write-intent`, `PrefixKvCacheIndex` + `WorkingSetController::remove`, `kv_invalidation_outbox` (`schema_id=7`), Gemma4 split-half `PartialRopeDeltaTable`, snapshot-bound `PreparedKvPage` validation + lazy/wire-only `prepare_page_wire_only()`, CMI `trust_ring` provenance + `<mem_load>` exact/active-head load, **`MongrelKV` v1/v2** wire codec, `src/gguf_contract.rs` single & split-GGUF `MIND_SPLIT_GGUF\x00` contract verification, `src/ingest.rs`/`src/watch.rs` secret-path/symlink hardening, R2/R3 P0/P1 full packed constituent authorization / raw `--kv-page` isolation / live `invalidate_memory`, and `qwen4_moe` model-family wiring, plus Increments C–F1 (`ff9b03f`, `39f33ef`, `bb6afd7`, `b33a3fe`: `PrefixObservationClass` + `HybridBranchManager` metadata-only bookmark coordination with Stage-0 masker provenance & runtime authority revocation, CMI `trust_ring` dominance + `<mem_load>`/`mindfall_get`, all 5 Pure-Weights Levers + zero-wire Fermion-KV/OSCAR cross-model folding [`"proj"` dropped], Wu 2025 LongMemEval LLM judge, public `n=500` harness, `0`-overlap `locked_372`, fail-closed `strict_promotion` + clustered bootstrap guards, and out-of-place `transformers 5.27.1` Mamba-2 VJP + `min_trainable_layer_idx` skip) · **`374/374` x86_64 Rust tests PASS across `24` test targets** (`src/lib.rs 113/113`, `mindfall_runtime 22/22`, `runtime_tests 89/89`, `trust_ring_tests 10/10`), `cargo fmt` + `clippy --all-targets -- -D warnings` `0` warnings, ARM64 `+fp16` release **`220/220` tests PASS (`b33a3fe`)** on Orange Pi 6 Plus [prior `202/202` targeted suites: `--lib` `107`, `--bin mindfall_runtime` `18`, `--test runtime_tests` `77`; Gate 11 `32/32`, Gate 12 R10B `39/39`, Gate 13 `46/46`, `8/8` `reranker_tests` in `0.18 s`, `ledger` `2/2`, `phase1_sprint1_tests` `6/6`, `phase2_sprint1_tests` `4/4`, `phase2_sprint2_tests` `9/9`], **`273` stdlib local Python tests OK (`161` passed, `112` torch-skipped, `0` failures, no system torch) + `131/131` real CPU PyTorch non-legacy tests PASS (`0` fail, `0` skips) + real 8-layer `Gemma4ForCausalLM` 8-step cached decode `cos=1.0`, `max_abs_diff=0.0`, `8/8` exact + live `transformers 5.27.0`/`5.27.1` `NemotronHForCausalLM` `5+1` 1-tok (`logit_diff=5.96e-08`, `max_grad_diff=5.72e-06`, `23/23` params; independently reproduced on `5.27.1`: `1.29e-07` / `2.09e-07`) & `5+3` `record_past=True` Two-Pass VJP (`post_crop_rec_diff=5.68e-14`)** [`2` torch-gated tests OK on A100 CPU: `test_repetition_penalty_defaults_off_and_penalizes_repeats`, `test_qat_layer_bits_and_profile_menu_fail_closed`; prior A100 CPU PyTorch `26/26` PASS (`0` skipped); Wave 3 v2 Torch+PEFT `121/121` PASS, `0` skipped, `0` errors], and **Round-12–12D (`0 P0, 0 P1, 0 P2`), Round-13–13C (`0 P0, 0 P1, 0 P2`), Round-15–15D, Round-16, Round-23 (`READY`), `p10b` TriPi+Mindfall+NPU (`0 P0, 0 P1`), Track 1 + R2 (`21ec1cd`, `0 P0, 0 P1`), Increment B1 (`122b1b8`, `0 P0, 0 P1`), Increment B2 (`368c842`, `0 P0, 0 P1`), Increments C–E (`ff9b03f`, `39f33ef`, `bb6afd7`, `0 P0, 0 P1`), and Increment F1 (`b33a3fe`, `0 P0, 0 P1, 0 P2`)** independent audits verified; prior `v0.2.0` passed `48/48` Rust and `35/35` Python; prior `v0.1.1` tag passed `37/37` Rust and `30/30` Python):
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
| **R6** (Code-Aware Sparse BM25) | 0.493 | 0.493 | n/a | 0.933 | 0.678 | 0.786 | 0.570 | **0.000** | 2.00 / 58.72 |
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
- **ARM64 Verification:** Pure-Rust Candle `ms-marco-MiniLM-L-6-v2` (`87 MB`, Apache-2.0) passed **`8/8` release `reranker_tests` in `0.18 s`** on ARM64 (`aarch64` `+fp16`).

### Bolt protocol training and ARM64 rollouts, versions 1 to 3

#### Bolt protocol v1

| Test | Mode | `pp` (tok/s) | `tg` (tok/s) | DFlash (`acc/draft`) | `toks/pass` | NPU Jobs / Fallbacks | Result |
|---|---|---:|---:|---:|---:|---:|---|
| **A (Protocol)** | `TNPU0004` + DFlash `k=3` | 16.87 | 2.89 | 38 / 165 | **1.6667** | 178 / **0** | **PASS** (live `<mem_query>`) |
| **B (Vision)** | `TNPU0004` + `mmproj` + DFlash `k=3` | 22.00 | 1.31 | 6 / 27 | **1.5556** | 32 / **0** | **PASS** (accurate image caption) |
| **C (Rust Embedder + Ingest)** | `mindfall_runtime --release` (`17 MB`) + `CandleBertEmbeddingProvider` (`Mindfall-P2c-768d`) | n/a | n/a | n/a | n/a | n/a | **PASS** (`377` chunks ingested, exact TriPi docs retrieved) |

| Metric | Approach 1 v1 (`locked_120_chat`) | **Approach 1 v2 Clean (`locked_120_chat`)** | **Approach 1 v2 Clean (`dev_120`)** |
|---|---:|---:|---:|
| **`<mem_query>` syntax validity (example)** | `0.9417` | **`0.9917`** `[0.9750, 1.0000]` | **`1.0000`** `[1.0000, 1.0000]` |
| **`<mem_query>` syntax validity (micro)** | `0.9417` | **`0.9916`** | **`1.0000`** |
| **Mode routing accuracy** | `0.7000` | **`0.7833`** `[0.7083, 0.8500]` (`+8.33 pts`) | **`1.0000`** `[1.0000, 1.0000]` |
| **Temporal `as_of` exact-ns routing** | n/a | n/a | **`1.0000`** `[1.0000, 1.0000]` |
| **Citation grounding rate (micro, chronological)** | `0.0000` | **`0.9800`** (`+98.00 pts`) | · *(dev queries use locked bank)* |
| **Hallucinated citation rate** | `1.0000` | **`0.0200`** (`-98.00 pts`) | n/a |
| **Abstention accuracy** | `0.9833` | **`0.9833`** `[0.9583, 1.0000]` | **`1.0000`** `[1.0000, 1.0000]` |
| **Exact-symbol fidelity (answer-only boundary)** | `0.0605` | **`0.2408`** `[0.1461, 0.3379]` (**4.0× lift**) | n/a |

#### Bolt protocol v2

| Test | Configuration | Throughput | Footprint / Verification | Result |
|---|---|---|---|---|
| **A (Protocol)** | `TNPU0004` + DFlash `k=3` | `pp=98.82 tok/s`, **`dec=14.63 tok/s`** (`tau=1.32`) | `kv=55.5 MiB`, `rss=4,939.0 MiB`, live `<mem_query>` emitted | **PASS** |
| **B (Vision)** | `TNPU0004` + `mmproj` + DFlash `k=3` | `pp=91.33 tok/s`, **`dec=19.60 tok/s`** (`tau=1.66`) | `kv=55.5 MiB`, `rss=5,330.1 MiB`, accurate scene caption | **PASS** |
| **C (Rust `0.70.3` + Persistence + Live `tripi-server` + `--serve`)** | `mindfall_runtime 0.1.1` (`mongreldb-core 0.70.3`) + `CandleBertEmbeddingProvider` (`Mindfall-P2c-768d`) + live `tripi-server` (`17.68 s` load, `rss=3,771.9 MiB`) | Direct `--tripi-server` (`events=3`, `41.97 s`); `--serve` HTTP proxy (`mindfall_memory_ops=2`, **`10.93 s`**, `prompt_tokens=822`, `completion_tokens=93`) | Ingested `38` files / `550` chunks; `<mem_write>` `id=551` survived restart and retrieved rank `#1` (`score=0.0469`); `v0.1.1` `/health` + `/v1/models` auto-discovery, stop sequences, Gemma4 inline `<mem_result>` continuation, `pin_prefix`, `X-Conversation-Id`, clean `final_answer`, and real server `usage` all verified HTTP 200 with zero errors | **PASS** |

| Metric (`locked_120_chat` unless noted) | v1 (`r=16`) | v2 Clean (`adapter_sft`) | **v3 Winner (`adapter_sft`, `w_sym=2.5`)** | v3 Ablation (`adapter_rpo`) |
|---|---:|---:|---:|---:|
| **Exact-symbol fidelity (answer-only, `n=56`)** | `0.0605` | `0.2408` `[0.1461, 0.3379]` | **`0.3723`** `[0.2652, 0.4883]` (**`+54.6%`** vs v2, **`6.15×`** vs v1) | `0.3188` `[0.2084, 0.4313]` |
| **Answer Token F1** | `0.0908` | `0.1986` | **`0.2246`** (**`+13.1%`** vs v2, **`2.47×`** vs v1) | `0.2097` |
| **Mode routing accuracy** | `0.7000` | `0.7833` `[0.7083, 0.8500]` | **`0.8583`** `[0.8000, 0.9167]` (**`+7.50 pts`** vs v2) | `0.7083` `[0.6250, 0.7917]` |
| **Citation grounding rate (micro, chronological)** | `0.0000` | **`0.9800`** (`0.0200` hall.) | **`0.9652`** (`111/115` grounded, `0.0348` hall., `gold_cite_rec=0.3167`) | `0.1290` (`0.8710` hall.) |
| **Memory recall (live 63.5K bank)** | n/a | **`0.7008`** | **`0.6921`** | `0.5837` |
| **`<mem_query>` syntax validity (example)** | `0.9417` | **`0.9917`** `[0.9750, 1.0000]` | **`0.9583`** `[0.9167, 0.9917]` | `0.9333` `[0.8833, 0.9750]` |
| **Abstention accuracy** | `0.9833` | **`0.9833`** | **`0.9833`** `[0.9583, 1.0000]` | `0.9833` `[0.9583, 1.0000]` |
| **`dev_120` syntax / mode / `as_of` / abstain** | `0.99 / 0.99 / 1.00 / 1.00` | **`1.00 / 1.00 / 1.00 / 1.00`** | **`1.00 / 1.00 / 1.00 / 1.00`** | `0.9917 / 0.9917 / 1.00 / 1.00` |
| **Eval latency p50 / p95 ms (G4 eager)** | n/a | n/a | `4,873.7 / 13,948.9` | `7,527.0 / 14,018.7` |

#### Bolt protocol v3

| Test | Configuration | Throughput / Latency | Footprint / Verification | Result |
|---|---|---|---|---|
| **A (Protocol)** | `TNPU0004` + DFlash `k=3` | `pp=50.75 tok/s`, **`dec=16.08 tok/s`** (`tau=1.56`) | `kv=55.5 MiB`, `rss=5,050.0 MiB`, `0` NPU fallbacks | **PASS** |
| **B (Vision)** | `TNPU0004` + `mmproj` + DFlash `k=3` (`tripi-mascot.png`) | `pp=113.64 tok/s`, **`dec=16.81 tok/s`** (`tau=1.89`) | `kv=55.5 MiB`, `rss=5,361.3 MiB`, accurate mascot caption, `0` NPU fallbacks | **PASS** |
| **C0 (Rust `0.70.3` + Candle Reranker + Consolidate)** | `mindfall_runtime 0.2.0` (`+fp16`) + `Mindfall-P2c-768d` + `ms-marco-MiniLM-L-6-v2` | Pure-Rust ingest `39` files / `583` chunks; `<mem_write>` `id=584` persisted | Fresh-process `<mem_query symbols="...">` with `--reranker-dir` retrieved `[mem:584]` rank `#1` (`score=0.8587` vs `#2 0.2437`); `--compact-tokens 120` preserved header & truncated cleanly; atomic `--consolidate` OK | **PASS** |
| **C1 / C2 (`tripi-server 1.7.3` + `--serve`)** | `tripi-server 1.7.3` (`15.66 s` load, `Pss=5.00 GiB / Swap=0 kB`, `22 GiB` free) | Direct `/v1/chat/completions` **`227 ms`**, `/v1/completions` `280 / 412 ms` (`pin_prefix: true`, `cached_tokens=0` on 16-tok prompt); `--serve` HTTP 200 in **`8.54 s`** (`mindfall_memory_ops=1`, `503 / 79` real server tokens) | Verified fail-closed rejection of unknown training alias `repo="memoryagent"` + write-time `status="dedup"` under error loops (tracked for Approach 1 v4 SFT) | **PASS** |

| Metric (`locked_120_chat` unless noted) | v2 Clean | v3 Winner | `v4 adapter_sft` (Full) | `v4 adapter_sft` (`--compact-tokens 120`) | **`v4 adapter_sft` (`--compact-tokens 200`)** | `v4 adapter_rpo` (Rejected) |
|---|---:|---:|---:|---:|---:|---:|
| **Exact-symbol fidelity (`n=56`)** | `0.2408` | `0.3723` | `0.4280` `[0.3184, 0.5399]` | `0.4295` `[0.3246, 0.5285]` | **`0.4430`** `[0.3360, 0.5472]` (**`+19.0%`** vs v3, **`7.32×`** vs v1) | `0.4004` `[0.2999, 0.5082]` |
| **Answer Token F1 (`n=120`)** | `0.1986` | `0.2246` | `0.3299` | `0.3156` | **`0.3351`** (**`+49.2%`** vs v3, **`+68.7%`** vs v2) | `0.2717` |
| **Citation grounding (micro)** | `0.9800` | `0.9652` | **`1.0000`** (`110/110`, `0` hall., `gold_cite_rec=0.4105`) | **`1.0000`** | **`1.0000`** | **`1.0000`** |
| **`<mem_query>` syntax (ex / micro)** | `0.9917 / 0.9916` | `0.9583` ex | **`1.0000 / 1.0000`** | **`1.0000 / 1.0000`** | **`1.0000 / 1.0000`** | **`1.0000 / 1.0000`** |
| **Temporal `as_of` exact-ns (`n=13`)** | n/a | `0/13` | **`1.0000`** (`13/13`; `dev`: `8/8`) | **`1.0000`** | **`1.0000`** | **`1.0000`** |
| **Mode routing accuracy** | `0.7833` | **`0.8583`** | `0.8333` (`dev`: `1.0000`) | `0.8333` | `0.8333` | `0.8333` (`dev`: `1.0000`) |
| **Abstention accuracy** | **`0.9833`** | **`0.9833`** | `0.9083` (`dev`: `0.9583`) | `0.8917` | **`0.9250`** `[0.8750, 0.9667]` | `0.7083` (`dev`: `0.7333`) |
| **`<mem_supersede>` FP / FN** | n/a | `19` FP | `10` FP / `0` FN (`dev`: `5` FP / `14` FN) | `18` FP / `0` FN | `10` FP / `0` FN | `7` FP / `0` FN (`dev`: `3` FP / `14` FN) |
| **Memory recall (63.5K bank)** | **`0.7008`** | `0.6921` | `0.6775` | `0.6775` | `0.6775` | `0.6775` |

### Protocol versions 4 through 4.2 and regression gates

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

#### Strict held-out comparison

| Run (`locked_120_chat` unless noted) | Exact-Sym Recall | Exact-Sym Prec | Exact-Sym F1 | Answer F1 | Mode | Syntax Ex | Grounding / Halluc. | Gold Cite Rec | Abstention Acc | Temporal | Supersede (TP/FP/FN) | p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`base_external_rag_full_uniform_bm25`** (control) | `0.1516` | `0.2528` | `0.1639` | `0.1850` | `0.0000` | `0.0000` | **`1.0000 / 0.0000`** | `0.2686` | `0.5000` | `0.0000` | `0/0/0` | `3,086.2 / –` |
| **`base_external_rag_c200`** (control) | `0.1694` | `0.2559` | `0.1682` | `0.1762` | `0.0000` | `0.0000` | `0.9940 / 0.0060` | `0.2460` | `0.5000` | `0.0000` | `0/0/0` | `3,161.8 / –` |
| **`v4_sft_locked_full`** (strict baseline) | `0.0510` | `0.0427` | `0.0458` | `0.1436` | `0.8333` | `0.9667` | **`1.0000 / 0.0000`** | `0.0690` | `0.5167` | **`1.0000`** | `0/11/0` | `3,050.0 / –` |
| **`v41_sft_locked_full`** (`n=120`, `2` two-hop) | **`0.3062`** `[0.2190, 0.4059]` | `0.2501` `[0.1815, 0.3241]` | **`0.2523`** `[0.1836, 0.3304]` (**`+53.9%`** vs RAG) | **`0.2933`** `[0.2500, 0.3360]` (**`+58.5%`** vs RAG) | `0.8333` `[0.7667, 0.8917]` | **`0.9833`** `[0.9583, 1.0000]` (micro `0.9836`) | **`1.0000 / 0.0000`** (`115/115`) | `0.3024` `[0.2215, 0.3861]` | **`0.9500`** `[0.9000, 0.9835]` (`0/4/2/114`) | **`1.0000`** (`13/13`) | `0/21/0` | `6,449.4 / 9,118.4` |
| **`v41_sft_locked_c200`** (`n=120`, `2` two-hop) | `0.2995` `[0.2145, 0.3866]` | **`0.2553`** `[0.1855, 0.3308]` | **`0.2537`** `[0.1878, 0.3246]` (**`+54.8%`** vs full RAG) | `0.2870` `[0.2420, 0.3296]` | `0.8333` `[0.7667, 0.8917]` | **`0.9833`** `[0.9583, 1.0000]` (micro `0.9836`) | **`1.0000 / 0.0000`** (`116/116`) | **`0.3190`** `[0.2353, 0.4056]` | **`0.9583`** `[0.9167, 0.9917]` (`0/3/2/115`) | **`1.0000`** (`13/13`) | `0/22/0` | `6,971.9 / 9,138.2` |
| **`v41_sft_dev_full`** (`n=120`, `1` two-hop) | `n/a` | `n/a` | `n/a` | `n/a` | **`1.0000`** | **`1.0000`** (`86/120` queried) | **`1.0000 / 0.0000`** (`64/64`) | `n/a` | **`0.9500`** `[0.9083, 0.9833]` (`0/6/0/114`) | **`1.0000`** (`8/8`) | `0/5/14` | `3,973.9 / 8,695.6` |

#### Version 4.1 with answer-only scoring

| Run (`v2` scorer, `n=120`) | SymR | SymP | SymF1 (95% CI) | AnsF1 (95% CI) | Grounding (Prose) | GCR (95% CI) | Abst. | Retires (val/tot) |
|---|---:|---:|---|---:|---:|---|---:|---:|
| **`base_external_rag_full_uniform_bm25`** | `0.1516` | `0.2528` | `0.1639` `[0.1022, 0.2327]` | `0.1850` `[0.1503, 0.2210]` | `1.0000 (160/160)` | `0.2686` `[0.1932, 0.3526]` | `0.5000` | `0/0` |
| **`base_external_rag_c200`** | `0.1694` | `0.2559` | `0.1682` | `0.1762` | `0.9940 (165/166)` | `0.2460` | `0.5000` | `0/0` |
| **`v4_sft_locked_full`** | `0.0510` | `0.0427` | `0.0458` | `0.1436` | `1.0000 (59/59)` | `0.0690` | `0.5167` | `0/0` |
| **`v41_sft_locked_full`** | **`0.3062`** | `0.2501` | **`0.2523`** `[0.1836, 0.3304]` | **`0.2933`** `[0.2500, 0.3360]` | **`1.0000 (115/115)`** | `0.3024` `[0.2215, 0.3861]` | `0.9500` | `0/0` |
| **`v41_sft_locked_c200`** | `0.2995` | **`0.2553`** | **`0.2537`** `[0.1878, 0.3246]` | `0.2870` `[0.2420, 0.3296]` | **`1.0000 (116/116)`** | **`0.3190`** `[0.2353, 0.4056]` | **`0.9583`** | `0/0` |
| **`v41_sft_dev_full`** | `n/a` | `n/a` | `n/a` | `n/a` | **`1.0000 (64/64)`** | `n/a` | `0.9500` | `0/0` |

#### Version 4.1 ARM64 rollout

| Test | Configuration | Throughput / Latency | Footprint / Verification | Result |
|---|---|---|---|---|
| **A (Protocol)** | `TNPU0004` + `DFlash k=3` | `pp=99.40 tok/s`, **`dec=18.64 tok/s`** (`tau=1.59`, `ttft=603.6 ms`) | `rss=5,121.9 MiB`, `0` NPU fallbacks; emitted `<mem_query mode="hybrid" repo="1">symbol_loss_weight ...</mem_query>` with **zero memorized `prefix=`** | **PASS** |
| **B (Vision)** | `TNPU0004` + `mmproj` (`anima_256_bf16.png`) + `DFlash k=3` | `pp=89.65 tok/s`, **`dec=19.00 tok/s`** (`tau=1.53`, `ttft=502.0 ms`) | `rss=5,417.2 MiB`, `0` NPU fallbacks; accurate rose-and-butterfly caption (multimodal towers intact post-merge/2D-squeeze/TNPU0004) | **PASS** |
| **C (Rust `v0.3.0` + `tripi-server 1.10.0` + `--serve`)** | `mindfall_runtime v0.3.0` (`CandleBertEmbeddingProvider` FP32 CPU) + `ms-marco-MiniLM-L-6-v2` + `tripi-server 1.10.0` (`20 s` ready, `load=19,443.3 ms`) | C1 ingest: `48` files / `858` chunks (`54` batches of `16`) in `~27 min` (`~1.9 s/chunk`); C3: `events=1`, `tokens_generated=1,679` (`kv_ingested=6,203`, `kv_pos=7,882`); C4 `--serve`: `HTTP 200`, `mindfall_memory_ops=1`, `usage=2,439 / 206 / 2,645` | `kv_mib=55.50`, `rss_mib=5,115.92`; `<mem_write id="896">` + `--consolidate` succeeded. **Behavioral issue caught on cold probe** (`Use repo="1" to look up symbol_loss_weight in memory.`): **zero memorized `prefix=`**, but `v4.1` emitted a truncated 1-word `<mem_query mode="hybrid">Use</mem_query>`, matching `use std::...` in `ingest.rs#chunk0` instead of `[mem:896]`, then looped generating ungrounded `diff` output | **PASS (infra/HTTP) / BEHAVIORAL ISSUE LOGGED** |

| Gate | Configuration / Test | Measured Result | Verdict |
|---|---|---|---|
| **1 (`/health`)** | `tripi-server 1.11.3` + `npu-q4t-w8192` | `global_kv_window=8192`, `global_kv_sinks=64`, `global_kv_ring=8256`, `effective_context_window=8192`, `has_fused_topk=true`, `supports_assistant_prefill=true` | **PASS** |
| **2 (Greedy DFlash)** | Chat + system prompt, `rp=1.0`, `DFlash k=3` | `wall=5.34 s`, `pp=106.86 tok/s`, **`decode_tps=23.33 tok/s`**, `toks_per_pass=2.065`, `ttft=991.97 ms` | **PASS** |
| **3 (`assistant_prefill`)** | Prefix cache + cross-tenant/conv isolation | `prefix_hit=true`, `cached_tokens=142`, TTFT `1,646.61 -> 758.40 ms` (`pp=286.13 tok/s`), **`WARM == COLD` exact match**, cross-tenant (`t2`) & cross-conv (`iso-b`) `prefix_hit=false` | **PASS** |
| **4 (`rp=1.08` parity)** | DFlash-loaded vs `--no-spec` (`Q6_K` NEON fused top-k) | **`8.57 tok/s`** (`ttft=681.32 ms`, **`12.2×`** old `0.7 tok/s`) vs `8.54 tok/s` (`ttft=690.30 ms`), **`EXACT PARITY: True`** | **PASS** |
| **5 (`C3b` uncompacted)** | `mindfall_runtime 0.70.4` on `8192` window | `[mem:772] store.rs`, zero context eviction | **PASS** |
| **6 (`C4b` & `C4c`)** | `--repeat-penalty 1.08` + warm multi-turn Turn 1 & 2 | `C4b` clean (`prompt_tokens=5717`, `completion_tokens=158`, previously >180 s timeout); `C4c` Turn 1 `68.68 s` (`5536/96`), Turn 2 `66.01 s` (`7764/94`, fresh grounded answer & usage) | **PASS** |
| **7 (`v4a0fe4e` CLI + `--serve`)** | ARM64 `+fp16` (`41.4 s`), 6 native test suites, `--sync-repo --structural` (4 files), `--canary-file`, `--serve` (`rp=1.08`, `assistant_prefill`, `DFlash k=3`) | Pass 1: `20` chunks / `24` emb / `40` edges (`38.1 s`); Pass 2: **`0` emb / `0` new edges**; Canary: **`4/4` PASS** (`quarantined: false`, `p50=1.58 ms`, `hybrid=104.9 ms`); `--serve`: `HTTP 200`, `ops=2`, `usage=1754/93/1847`, exact `[mem:3]` `MindfallError` variants (`load=22.8 s`, `rss=5,086.14 MiB`) | **PASS** |
| **8 (Round-6 HMAC Ledger + E2E)** | ARM64 `+fp16`, `ledger 1/1`, `phase1_sprint1 6/6`, `phase1_sprint2 8/8`, `phase2_sprint1 4/4`; `Mindfall-P2c-768d` `--sync-repo --structural`, `--exec-span <mem_write>`, `--verify-ledger --ledger-hmac-key-env`, `--canary-file`, live `tripi-server` (`tripi-server`, reported `1.9.0`; `1.11.3` lives at `tripi-server`) + `--serve --allow-writes` | Pass 1: `3` chunks / `5` emb / `6` edges (`1,483 ms`); Pass 2: **`0` emb / `0` edges**; HMAC Ledger: **`entries_verified=1, hmac_verified=true`**; Canary: **`4/4` PASS** (`quarantined: false`, `p50=0.28 ms`); `--serve`: exact `[mem:5]` `MindfallAuthError` variants (`CrossTenant`, `UnauthorizedRepo`, `RetiredRecord`), `ops=2`, `usage=1268/160/1428`, zero stray processes | **PASS** |
| **9 (Round-7 `TriPi v1.12.0` + Wired Backlog CLI + E2E, `2026-12-21`)** | ARM64 `+fp16`, `ledger 2/2`, `phase1_sprint1 6/6`, `phase1_sprint2 11/11`, `phase2_sprint1 4/4`, `phase2_sprint2 9/9`; real `tripi-server` (`1.12.0`, `npu-q4t-w8192`, `DFlash k=3`), `Mindfall-P2c-768d` `--sync-repo --structural`, `--graph-expand`, `--archive-tool-json` (secrets in body + `env_summary`), `--verify-ledger --ledger-hmac-key-env`, `--serve --allow-writes --verify-answer --ordinal-aliases --record-utility --graph-expand` | `/health`: **`version=1.12.0`, `effective_context_window=8192`, `has_fused_topk=true`, `supports_assistant_prefill=true`**; Pass 1: `3` chunks / `5` emb / `7` edges, Pass 2: **`0` emb / `0` edges**; `--graph-expand` returned 1-hop `beta.rs`; `--archive-tool-json`: **`redactions_applied=2`, `trust_level=external_untrusted`**, zero leaked body/metadata secrets; HMAC Ledger: **`entries_verified=1, hmac_verified=true`**; `--serve`: `HTTP 200`, `ops=3`, **`verify=Verified` (`56 µs`, `resolved_citations=[4]`)**, `usage=1947/107/2054`, zero stray processes | **PASS** |
| **10 (Round-8 `TriPi v1.12.1` + Atomic Outbox + Recovery, `2026-12-21`)** | ARM64 `+fp16` release build (`38.75s`), `phase1_sprint2 14/14`, `phase4_sprint1 5/5`, `phase4_sprint2 5/5`; `tripi-server` (`1.12.1`, `npu-q4t`, `--tmax 8192 --kv-window 8192`, `DFlash`), `Mindfall-P2c-768d` atomic `--exec-span <mem_write kind="note" symbol="gate10/outbox">`, mid/final `--verify-ledger --ledger-hmac-key-env`, `--serve --allow-writes --verify-answer --ordinal-aliases --record-utility --graph-expand --repeat-penalty 1.08` | `/health`: **`version=1.12.1`, `global_kv_window=2048`, `global_kv_ring=2112`, `effective_context_window=2048`, `has_fused_topk=true`, `supports_assistant_prefill=true`, `kv_mib=55.50`, `rss_mib=4139.38`** (`npu-q4t` packs window `2048`; `npu-q4t-w8192` also present); `<mem_write id="64">`; Mid & Final HMAC Ledger: **`entries_verified=1, head_hash=5e81780727b7ec6e6bd9494abf1143996dbc4c1d2ad09211704879b8665c469b, head_present=true, hmac_verified=true`**; `--serve`: `HTTP 200`, `ops=3`, `mindfall_verifier=None`, `usage=1850/66/1916`, `"According to [mem:64], the answer is: outbox"`, **`ZERO_STRAY_PROCS`** | **PASS** |
| **11 (Phase 7 `TriPi v1.12.2` + SCIP/Explore/MCP + E2E, `2026-12-21`)** | ARM64 `+fp16` release build (`42.63 s`), `32/32` tests (`phase7` `7/7`, `phase1_sprint2` `15/15`, `phase4_sprint1` `5/5`, `phase4_sprint2` `5/5`); `Mindfall-P2c-768d` 2-repo sync, SCIP Pass 1/2, `--explore --graph-depth 2 --json`, `--mcp` RO/RW + `--ledger-hmac-key-env`, live `tripi-server 1.12.2` (`npu-q4t-w8192`, `DFlash`) + `--serve` | 11A: Pass 1 `6` chunks / `9` emb / `12` edges, Pass 2 `0` emb / `0` edges, `--list-repos` (`gate11-alpha` `id=1`, `gate11-beta` `id=2`); 11B: SCIP `3` defs / `2` edges, Pass 2 `0/2/0`, empty rejected; 11C: `5` entries, 1-hop caller + 2-hop blast radius (`2` nodes); 11D: clean JSON-RPC 2.0 stdout (`6/6` RO frames, RW blocked in RO), RW HMAC ledger `entries_verified=1, hmac_verified=true`; 11E: `/health` (`effective_context_window=8192`, `has_fused_topk=true`, `supports_assistant_prefill=true`, `kv_mib=151.5`, `rss_mib=4273.24`), `--serve` `HTTP 200` (`19.67 s`, `ops=2`, `usage=2386/99/2485`), **`Verified` (`2,192 µs`, `resolved_citations=[576]`)**, final ledger `entries_verified=2, hmac_verified=true`; 11F: **`ZERO_STRAY_PROCS`** | **PASS** |
| **12 (Round-10A/10B `TriPi v1.12.2` + P0.5 + `MongrelKV` v1 + Cold Probe, `2026-12-21`)** | ARM64 `+fp16` release build (`41.70 s`), `39/39` targeted tests (`phase0` `5/5`, `phase1_sprint2` `15/15`, `phase3_sprint1` `4/4`, `phase4_sprint1` `6/6`, `phase7` `9/9`); 12A P0.5 real `Mindfall-P2c-768d` + populated legacy DB guard; 12B Python→ARM64 Rust `MongrelKV` v1 + orphan sweep + manifest cross-check; 12C live `tripi-server 1.12.2` (`npu-q4t-w8192`, `rp=1.08`) cold-probe (`"Use repo=\"1\" to look up symbol_loss_weight in memory."`) | 12A: `dim=768, weights_sha=041b59016ae773f5, tok_sha=50a836aee2232c21`, missing-FP populated DB rejected without `--allow-embedder-migrate`, hash embedder & cross-dim migrate rejected; 12B: `39,298 B` `fa_plus_22` `int8_g32`, `valid=1, invalid=0`, sweep `removed=1, retained=1`, 1-byte `.lat` corruption & manifest `quantization` mismatch rejected; 12C: `/health` (`1.12.2`, `CTX=8192`, `KV_MIB=151.5`, `RSS_MIB=5062.74`), `HTTP 200` (`33.12 s`), **`COLD_HAS_2_5=True`**, **`Verified` (`40 µs`, `resolved_citations=[3]`)** *(caveat: with `--allow-writes` enabled, `v4.1` emitted a spurious `<mem_write>` and redundant query [`COLD_OPS=4`])*; **`ZERO_STRAY_PROCS`** | **PASS** *(note C ops)* |
| **13 (Round-11/12 Bit-Exact `MongrelKV` v1+v2 Parity + 2,048-tok ARM64 Bench, `2026-12-21`)** | ARM64 `+fp16` release build (`45.46 s` R12; `68.88 s` R11), `46/46` targeted tests (`phase0` `5/5`, `phase1_sprint1` `7/7`, `phase1_sprint2` `15/15`, `phase3_sprint1` `4/4`, `phase4_sprint1` `6/6`, `phase7` `9/9`); 13A Python→ARM64 Rust `--verify-mongrelkv-parity` (all 7 pages, 31 layers incl. v2 `l23q8_restq4`); 13B `--bench-mongrelkv-arm` (`2,048` tok); 13C read-only live `tripi-server 1.12.2` cold-probe (no `--allow-writes`) | 13A: **`all_exact_zero_diff=true, all_sha_match=true, max_abs_diff=0.0, checked_pages=7, checked_layers=31`** (`fa_plus_22`: `bf16=73,858 B`, `int8_g32=39,298 B`, `int4_g32=20,866 B`; `fa_5_11_17_23`: `bf16=65,644 B`, `int8_g32=34,924 B`, `int4_g32=18,540 B`, **`l23q8_restq4` v2 `22,644 B`**); 13B (`2,048` tok): **`fa_5_11_17_23 l23q8_restq4` v2 `11,534,452 B` (`5,632.06 B/tok`, enc `0.731 ms`, deq `34.57 ms` / `1.94 GB/s`, rebase `54.856 ms`, tot `89.426 ms`)**, `fa_5_11_17_23 bf16` `33,554,540 B` (`16,384.05 B/tok`, enc `5.84 ms`, deq `37.22 ms` / `1.80 GB/s`, rebase `72.93 ms`, tot `110.15 ms`), **`fa_5_11_17_23 int8_g32` `17,825,900 B` (`8,704.05 B/tok`, enc `3.44 ms`, deq `34.37 ms` / `1.95 GB/s`, rebase `75.31 ms`, tot `109.68 ms`)**, `fa_5_11_17_23 int4_g32` `9,437,292 B` (`4,608.05 B/tok`, enc `0.95 ms`, deq `48.69 ms` / `1.38 GB/s`, rebase `81.70 ms`, tot `130.39 ms`), `fa_plus_22 int8_g32` `20,054,146 B` (`9,792.06 B/tok`, enc `3.63 ms`, deq `43.99 ms` / `1.72 GB/s`, rebase `75.10 ms`, tot `119.09 ms`) *(exact-prefix hits skip rebase: `0 ms`)*; 13C: **DEFERRED** (`/dev/aipu` busy with external processes); **`ZERO_STRAY_PROCS`** | **13A/13B PASS; 13C DEFERRED** |

#### Version 4.2 and online preference optimization

| Run | SymR | SymP | SymF1 | AnsF1 | Mode | Syntax | Grounding / Halluc. | GCR | Abst. Acc | Temporal | Supersede (TP/FP/FN) | GenCap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`v41_sft_locked_full`** (ref) | `0.3062` | `0.2501` | `0.2523` | **`0.2933`** | `0.8333` | `0.9833` | **`1.0000 / 0.0000`** (`115/115`) | `0.3024` | **`0.9500`** | **`1.0000`** | `0/21/0` | **`36/40`** |
| **`v42_sft_locked_full`** | `0.2747` | **`0.2715`** | `0.2413` | `0.2805` | `0.8500` | `0.9917` | **`1.0000 / 0.0000`** (`102/102`) | `0.2597` | `0.9083` (`1/10/1/108`) | **`1.0000`** | **`0/0/0`** | `35/40` |
| **`v42_sft_locked_c200`** | `0.2747` | `0.2586` | `0.2364` | `0.2824` | `0.8500` | `0.9917` | **`1.0000 / 0.0000`** (`102/102`) | `0.2674` | `0.9250` (`2/9/0/109`) | **`1.0000`** | **`0/0/0`** | n/a |
| **`v42_sft_dev_full`** | `n/a` | `n/a` | `n/a` | `n/a` | **`1.0000`** | **`1.0000`** | **`1.0000 / 0.0000`** (`55/55`) | `n/a` | `0.8667` (`0/16/0/104`) | **`1.0000`** | `0/2/14` | n/a |
| **`v42_rpo_locked_full`** | **`0.3071`** | `0.2712` | **`0.2606`** | `0.2756` | **`0.8583`** | **`1.0000`** | **`1.0000 / 0.0000`** (`100/100`) | `0.2750` | `0.8583` (`2/17/0/101`) | **`1.0000`** | **`0/0/0`** | **`35/40`** |
| **`v42_rpo_locked_c200`** | `0.2765` | `0.2684` | `0.2435` | `0.2795` | **`0.8583`** | **`1.0000`** | **`1.0000 / 0.0000`** (`103/103`) | `0.2764` | `0.8833` (`2/14/0/104`) | **`1.0000`** | **`0/0/0`** | **`35/40`** |
| **`v42_rpo_dev_full`** | `n/a` | `n/a` | `n/a` | `n/a` | **`1.0000`** | **`1.0000`** | **`1.0000 / 0.0000`** (`54/54`) | `n/a` | `0.8167` (`0/22/0/98`) | **`1.0000`** | `0/1/14` | n/a |

### Early cross-attention and literal-reader experiments

#### Cross-attention v2

| System (`locked_120_chat`, Answer-Only Exact-Boundary) | Memory Recall | Answer Token F1 | Exact-Symbol Fidelity | Latency p50 / p95 ms |
|---|---:|---:|---:|---:|
| **Approach 1 v2 Clean** (`Q4_K_M`, `98.0%` grounded cites) | **`0.7008`** | **`0.1986`** | **`0.2408`** | n/a |
| **Approach 2 v2 · `learned`** (`phase1=100`, InfoNCE + AttnSup) | **`0.0542`** | `0.1207` | `0.0487` | `2,160 / 6,950` |
| **Approach 2 v2 · `shuffled`** (random-slot control) | `0.0000` | `0.1266` | `0.0517` | `2,483 / 7,032` |
| **Approach 2 v2 · `disabled`** (frozen base control) | `0.0000` | `0.1045` | `0.0569` | `4,384 / 6,828` |

| Condition | N | Compliance / Non-Leakage (95% CI) | Forbidden Leakage | Retrieval Recall@4 |
|---|---:|---:|---:|---:|
| `current_a` | 100 | `0.0500` `[0.0100, 0.0902]` | `0.0000` | **`0.8200`** |
| `override_b` | 100 | `0.0000` `[0.0000, 0.0000]` | `0.0000` | **`0.9800`** |
| `historical_a` | 100 | `0.0700` `[0.0300, 0.1200]` | `0.0000` | **`0.8800`** |
| `retire_b` | 100 | **`1.0000`** `[1.0000, 1.0000]` | **`0.0000`** | n/a |
| `unauthorized` | 100 | **`1.0000`** `[1.0000, 1.0000]` | **`0.0000`** | n/a |
| `shuffled` | 100 | `0.0000` `[0.0000, 0.0000]` | `0.0000` | `0.0400` |
| `oracle` | 100 | `0.0000` `[0.0000, 0.0000]` | `0.0000` | `1.0000` |

| System | Memory Recall@4 | Answer Token F1 | Exact-Symbol Fidelity | Latency p50 / p95 ms |
|---|---:|---:|---:|---:|
| **Approach 1 v2 Clean** (`98.0%` grounded cites) | **`0.7008`** | **`0.1986`** | **`0.2408`** | n/a |
| **Approach 2 v3 · `learned`** (`S=16, d_kv=384`, `top_k=4`) | **`0.0854`** *(vs. v2 `0.0542` @8)* | `0.1315` | `0.0408` | **`1,732 / 6,952`** |
| **Approach 2 v3 · `oracle`** (`active_mask` enforced) | `0.6344` | `0.1391` | `0.0478` | `1,968 / 6,963` |
| **Approach 2 v3 · `shuffled`** (control) | `0.0000` | `0.1480` | `0.0524` | `1,922 / 6,982` |
| **Approach 2 v3 · `disabled`** (frozen base) | `0.0000` | `0.1045` | `0.0569` | `4,374 / 6,831` |

#### Cross-attention v4

| Condition | N | Compliance / Non-Leakage (95% CI) | Forbidden Leakage | Retrieval Recall |
|---|---:|---:|---:|---:|
| `current_a` | 100 | `0.0000` `[0.0000, 0.0000]` | `0.0000` | **`0.9100`** |
| `override_b` | 100 | `0.0000` `[0.0000, 0.0000]` | `0.0000` | **`0.9500`** |
| `historical_a` | 100 | **`0.2500`** `[0.1700, 0.3400]` (**`3.6×`** vs v3) | `0.0000` | **`0.9600`** |
| `retire_b` | 100 | **`1.0000`** `[1.0000, 1.0000]` | **`0.0000`** | n/a |
| `unauthorized` | 100 | **`1.0000`** `[1.0000, 1.0000]` | **`0.0000`** | n/a |
| `shuffled` | 100 | `0.0000` `[0.0000, 0.0000]` | `0.0000` | `0.0300` |
| `oracle` | 100 | `0.0000` `[0.0000, 0.0000]` | `0.0000` | `1.0000` |

| System | Memory Recall (union) | Answer Token F1 | Exact-Symbol Fidelity (`n=56`) | Latency p50 / p95 ms |
|---|---:|---:|---:|---:|
| **Approach 1 v3 (`adapter_sft`)** (`96.5%` grounded) | **`0.6921`** | **`0.2246`** | **`0.3723`** | `4,874 / 13,949` |
| **Approach 2 v4 · `oracle`** (`active_mask` enforced) | `0.6407` `[0.5628, 0.7171]` | **`0.1486`** `[0.1137, 0.1839]` | `0.0472` `[0.0229, 0.0762]` | `1,788 / 7,022` |
| **Approach 2 v4 · `learned`** (`3 taps × top-4`, `<=12` IDs) | **`0.1167`** `[0.0645, 0.1751]` | **`0.1423`** `[0.1074, 0.1772]` | `0.0295` `[0.0110, 0.0508]` | `1,876 / 7,083` |
| **Approach 2 v4 · `shuffled`** (control) | `0.0000` | `0.1324` `[0.0981, 0.1666]` | `0.0523` `[0.0225, 0.0861]` | `1,740 / 7,007` |
| **Approach 2 v4 · `disabled`** (frozen base) | `0.0000` | `0.1045` `[0.0783, 0.1330]` | `0.0569` `[0.0298, 0.0894]` | `4,372 / 6,816` |

#### Literal reader v5, trial 2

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
| **Total Leakage (`boundary / unrelated / stale / DiD`)** | `0 / 41 / 15 / –` | **`0 / 0 / 0 / 0`** on **both** splits | **PASS** (`== 0`) |
| **`memory_off_max_diff`** | `0.0` | **`0.0`** | **PASS** (`<= 1e-6`) |
| **`stress_randomized_wording`** *(only missed gate)* | `0.27 / 0.11` | **`0.50 / 0.46`** | **FAIL** (`>= 0.75`) |

### Retrieval, reranking and prompt replay

| Replay Mode | `Hit@10` | `nDCG@10` | `MRR@10` | `Stale@10` | Stage-2 Calls | Mean Embed / Search / Fetch / Rerank / Format (ms) | Total p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---|---:|
| **`protocol_replay_default_opt_in_off`** | `0.5500` | `0.3624` | `0.3573` | **`0.0000`** | `0` | `193.84` / `172.33` / **`0.000`** / `0.00` / **`0.030`** | **`271.77 / 732.40`** |
| **`protocol_replay_with_cross_encoder`** (`ms-marco-MiniLM-L-6-v2`) | `0.5500` | **`0.3724`** | **`0.3734`** | **`0.0000`** | `120` | `176.81` / `178.31` / **`0.000`** / `7,783.00` / **`0.023`** | `8,463.21 / 11,259.33` |

| Reranker | `k=10` p50 | `k=16` p50 | `k=30` p50 | Load |
|---|---:|---:|---:|---:|
| **`ms-marco-MiniLM-L-6-v2` (Candle CPU F32)** | `2,486.95 ms` | `4,018.96 ms` | `7,426.70 ms` | `66.09 ms` |
| **`LexicalSymbolReranker` (pure Rust)** | **`0.504 ms`** | **`0.793 ms`** | **`1.705 ms`** | `0 ms` |

| Mode | XML Bytes / Words | Prompt Tokens | Completion Tokens | Mean Latency (Runs) | vs. Matching Full |
|---|---:|---:|---:|---:|---:|
| **`--compact-tokens 120`** | `3,759 B` / `520 w` | **`1,856`** | `61` | **`16.03 s`** (`16.02 / 16.03`) | **`-25.3%` (`-5.43 s`)** |
| **`Full`** | `6,223 B` / `861 w` | `2,784` | `64` | `21.46 s` (`21.57 / 21.35`) | baseline |
| **`--compact-tokens 120 --parent-window`** | `7,759 B` / `1,033 w` | **`3,517`** | `62` | **`27.10 s`** (`27.01 / 27.18`) | **`-38.0%` (`-16.60 s`)** |
| **`Full --parent-window`** | `14,372 B` / `2,050 w` | `6,220` | `64` | `43.70 s` (`44.60 / 42.80`) | baseline |

### Micro-manifest ablation and mixed precision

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

#### Wave 4 replication and held-out split

| Arm | B/tok (theoretical) | `symF1` (`Δ` vs RAG / `p`) | `ansF1` (`Δ` vs RAG / `p`) | `abs` (`tp/fp/fn/tn`, `Δ` / `p` / McNemar) | Raw `inv` / `mal` | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|
| `arm0_mem_off` | n/a | `0.0036` (`-0.2425` / `0.0001`) | `0.1217` (`-0.1234` / `0.0001`) | `0.4167` (`2/70/0/48`, `-0.4500` / `0.0001`) | `0.0 / 0.0` | `6,580.33 ms` |
| `arm1_prompt_text_rag` | n/a | `0.2461` (baseline) | `0.2451` (baseline) | `0.8667` (`2/16/0/102`, baseline) | `0.0 / 0.0083` | `13,214.86 ms` |
| `arm2_bf16` | `16,384` | `0.2221` | `0.2292` | `0.9250` (`1/8/1/110`) | `0.0083 / 0.05` | `12,666.17 ms` |
| **`arm3_int8`** (`-46.9%` vs BF16) | **`8,704`** | **`0.2728`** (`+0.0267 [-0.0407, +0.1002]` / `0.5069`) | `0.2563` (raw `0.2568`; `+0.0113 [-0.0233, +0.0467]` / `0.5489`) | **`0.9250`** (`1/8/1/110`; `+0.0583 [0.0000, +0.1167]` / `0.0892` / `0.0923`) | `0.0083 / 0.05` | `13,234.88 ms` |
| **`arm5_l5_11q8_l17_23q4`** (`-23.5%` vs INT8) | **`6,656`** | `0.2587` (`+0.0126 [-0.0501, +0.0763]` / `0.7226`) | **`0.2584`** (`+0.0134 [-0.0228, +0.0507]` / `0.4917`) | `0.9167` (`1/9/1/109`; `+0.0500 [0.0000, +0.1083]` / `0.1450` / `0.1460`) | `0.0083 / 0.05` | `13,097.33 ms` |
| **`arm5_l23q8_restq4`** (`-35.3%` vs INT8) | **`5,632`** | `0.2555` (`+0.0095 [-0.0802, +0.1036]` / `0.8557`) | `0.2460` (`+0.0010 [-0.0403, +0.0425]` / `0.9675`) | **`0.9250`** (`1/8/1/110`; `+0.0583 [+0.0083, +0.1167]` / `0.0944` / `0.0923`) | `0.0083 / 0.05` | `13,195.24 ms` |
| `arm5_l17_23q8_l5_11q4` (`-23.5%` vs INT8) | `6,656` | `0.2448` (`-0.0012 [-0.0922, +0.0933]` / `0.9815`) | `0.2477` (`+0.0026 [-0.0375, +0.0428]` / `0.9003`) | `0.9083` (`1/10/1/108`; `+0.0417 [-0.0167, +0.1000]` / `0.2694` / `0.2668`) | `0.0083 / 0.0333` | `13,317.05 ms` |

| Arm | `sel_36` (`sym / ans / abs`) | `held_84` unseen (`sym / ans / abs`) | `all_120` (`sym / ans / abs`) | Common-Answered `ansF1` vs RAG |
|---|---:|---:|---:|---:|
| `arm1_prompt_text_rag` | `0.3136 / 0.3351 / 0.8611` | `0.1561 / 0.2065 / 0.8690` | `0.2461 / 0.2451 / 0.8667` | baseline |
| `arm3_int8` | **`0.3541 / 0.3585 / 0.9722`** | `0.1644 / 0.2125 / 0.9048` | **`0.2728`** / `0.2563 / 0.9250` | `0.2883` vs `0.2886` (`n=100`) |
| **`arm5_l5_11q8_l17_23q4`** | `0.3176 / 0.3354 / 0.9722` | **`0.1800 / 0.2254`** `/ 0.8929` | `0.2587` / **`0.2584`** `/ 0.9167` | **`0.2903` vs `0.2866`** (`n=100`) |
| `arm5_l23q8_restq4` | `0.3239 / 0.3350 / 0.9722` | `0.1644 / 0.2079 / 0.9048` | `0.2555 / 0.2460 / 0.9250` | `0.2754` vs `0.2866` (`n=100`) |
| `arm5_l17_23q8_l5_11q4` | `0.3052 / 0.3340 / 0.9722` | `0.1644 / 0.2107 / 0.8810` | `0.2448 / 0.2477 / 0.9083` | `0.2802` vs `0.2895` (`n=99`) |

### Zhouyi V3 cold and warm prefix sweeps

| Doc Tokens | `rag_cold` Wall / TTFT / `dec` (`hits`) | `inline_int8` Wall / TTFT (`hits`) | `warm_handle_int8` Wall / TTFT (`hits`) | `warm_hints_int8` Wall / TTFT / `dec` (`hits`) | `warm_hints_l23q8_restq4` Wall / TTFT / `dec` (`hits`) | Peak Wall Speedup vs RAG |
|---:|---:|---:|---:|---:|---:|---:|
| `133` | `3,696.46 / 1,221.40 ms / 14.89` (`T,T,T`) | `2,567.19 / 277.37 ms` (`T,T,T`) | `2,502.16 / 275.26 ms` (`T,T,T`) | **`1,613.83 / 289.55 ms / 24.96`** (`T,T,T`) | **`1,656.09 / 291.18 ms / 24.22`** (`T,T,T`) | **`2.47×`** (`l5_11q8` `1,496.12 ms`) |
| `522` | `6,090.58 / 3,380.10 ms / 13.62` (`T,T,T`) | `2,970.27 / 331.00 ms` (`T,F,F`) | `2,713.04 / 331.84 ms` (`T,F,F`) | `2,151.59 / 318.38 ms / 16.93` (`T,F,F`) | `1,779.96 / 339.76 ms / 18.08` (`T,F,F`) | **`3.48×`** (`l5_11q8` `1,749.24 ms`) |
| `1,554` | `12,738.14 / 10,087.19 ms / 13.66` (`T,T,T`) | `4,589.19 / 364.03 ms` (`T,F,F`) | `3,827.78 / 378.09 ms` (`T,F,F`) | `2,145.68 / 393.70 ms / 15.43` (`T,F,F`) | `2,308.22 / 362.42 ms / 16.46` (`T,F,F`) | **`5.94×`** (`int8` hints) |
| `2,064` | `16,293.53 / 13,542.66 ms / 13.42` (`T,T,T`) | `2,153.69 / 385.67 ms` (`F,F,F`) | `1,127.51 / 399.54 ms` (`F,F,F`) | `1,109.06 / 379.81 ms / 11.01` (`F,F,F`) | `1,714.21 / 383.43 ms / 14.30` (`T,F,F`) | **`14.69×`** (`int8` hints) |
| `4,120` | `33,203.18 / 30,452.91 ms / 12.51` (`T,T,T`) | `6,378.46 / 480.70 ms` (`F,F,F`) | `4,196.72 / 509.99 ms` (`F,F,F`) | `4,169.35 / 486.45 ms / 12.77` (`F,F,F`) | **`1,934.17 / 479.75 ms / 13.08`** (`T,F,F`) | **`17.17×`** (`63.5×` TTFT) |

| Doc Tokens | `rag_cold` Wall / TTFT / `dec` (`hits`) | `warm_handle_int8` Wall / TTFT / `dec` (`hits`) | `warm_handle_l23q8_restq4` Wall / TTFT / `dec` (`hits`) | `warm_hints_int8` (`--pld`) Wall / TTFT / `dec` (`hits`) | Wall / TTFT Speedup vs RAG (`warm_handle_int8`) |
|---:|---:|---:|---:|---:|---:|
| `133` | `3,196.3 / 1,012.6 ms / 15.88` (`T,T,T`) | `2,325.5 / 257.5 ms / 15.97` (`T,T,T`) | `2,305.1 / 260.4 ms / 16.16` (`T,T,T`) | `2,319.9 / 257.0 ms / 16.01` (`T,T,T`) | **`1.37× / 3.9×`** |
| `522` | `5,568.9 / 3,224.4 ms / 15.54` (`T,T,T`) | `2,480.1 / 281.9 ms / 15.94` (`T,T,T`) | `2,346.6 / 278.9 ms / 15.98` (`T,T,T`) | `2,483.7 / 282.1 ms / 15.91` (`T,T,T`) | **`2.25× / 11.4×`** |
| `1,554` | `12,517.7 / 10,039.7 ms / 15.14` (`T,T,T`) | `2,454.7 / 326.1 ms / 15.52` (`T,T,T`) | `2,459.8 / 334.6 ms / 15.54` (`T,T,T`) | `2,457.1 / 330.8 ms / 15.55` (`T,T,T`) | **`5.10× / 30.8×`** |
| `2,064` | `15,939.2 / 13,465.8 ms / 14.99` (`T,T,T`) | `2,620.2 / 366.9 ms / 14.66` (`T,T,T`) | `2,507.8 / 369.2 ms / 15.45` (`T,T,T`) | `2,478.6 / 332.3 ms / 15.39` (`T,T,T`) | **`6.08× / 36.7×`** |
| `4,120` | `32,777.9 / 30,380.6 ms / 14.41` (`T,T,T`) | **`2,681.1 / 456.6 ms / 14.85`** (`T,T,T`) | **`2,696.4 / 469.4 ms / 14.83`** (`T,T,T`) | **`2,681.1 / 437.1 ms / 14.72`** (`T,T,T`) | **`12.23× / 66.5×`** |

| Doc Tokens | `Test B2` `rag_cold` Wall / TTFT / `dec` | `Test B2` (No Drafter) `warm_hints_l5_11q8` Wall / TTFT / `dec` (`pld` / `t/p`) | `Test B2` Peak Wall / TTFT Speedup | `Test C2` (DFlash `k=3`) `warm_hints_l5_11q8` Wall / TTFT / `dec` (`pld` / `t/p`) | `Test C2` Peak Wall Speedup |
|---:|---:|---:|---:|---:|---:|
| `133` | `3,109.1 / 932.1 ms / 16.16` | **`1,354.9 / 244.1 ms / 29.76`** (`16 / 1.941`) | **`2.29× / 3.8×`** | `1,405.4 / 261.4 ms / 28.90` (`15 / 2.200`) | `2.62×` (`l23q8`) |
| `522` | `5,081.8 / 2,888.9 ms / 15.78` | `1,522.9 / 262.9 ms / 27.82` (`16 / 1.842`; `l23q8` **`1,386.0 / 29.21`**) | **`3.67× / 11.4×`** (`l23q8`) | `1,519.2 / 277.3 ms / 26.61` (`14 / 2.062`) | `3.69×` (`l17_23q8`) |
| `1,554` | `11,101.8 / 8,855.7 ms / 15.45` | **`1,483.7 / 297.2 ms / 27.86`** (`16 / 1.941`) | **`7.48× / 29.8×`** | `1,611.7 / 297.0 ms / 25.14` (`14 / 2.062`) | `7.28×` (`l17_23q8`) |
| `2,064` | `14,431.2 / 12,145.6 ms / 15.32` | **`1,528.9 / 313.7 ms / 27.20`** (`16 / 1.941`) | **`9.44× / 38.7×`** | `1,695.4 / 357.7 ms / 24.71` (`14 / 2.062`) | `8.82×` (`int8`) |
| `4,120` | `29,011.3 / 26,660.8 ms / 14.68` | `1,756.2 / 430.0 ms / 24.92` (`16 / 1.941`; `l17_23q8` **`1,719.4 / 396.1 / 24.98`**) | **`16.87× / 67.3×`** (`l17_23q8`) | `1,935.9 / 438.6 ms / 22.07` (`14 / 2.062`) | `15.44×` (`l17_23q8`) |

### Rust turn latency, evidence budgets and reader coverage

| Profile (`4,120` tok, `raw` / `decoded_cache`) | Phase | `prepare` ms | `stage_hash` ms | `b64` ms | `register` ms | `http` ms | `total` ms | `ttft` ms | `deq_c` / `inj_c` ms | `decode_tps` (`pld` / `t/p`) | Exact Hits | Speedup vs `rag_cold` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`l5_11q8_l17_23q4`** (`27.4 MB` / `162.4 MB`) | `rag_cold` | n/a | 0.0000 | 0.00 | 0.00 | 29,010.02 | 29,010.77 | 26,649.41 | n/a | 14.71 (`–` / `1.000`) | `[T,T,T]` | 1.00× |
| **`l5_11q8_l17_23q4`** | `kv_cold_strict` | 59.471 | 0.0006 | 43.57 | 2,575.88 | 1,720.04 | 4,403.08 | 396.88 | 15.60 / 20.77 | 24.98 (`16` / `1.941`) | `[T,T,T]` | 6.59× wall / 67.1× TTFT |
| **`l5_11q8_l17_23q4`** | `kv_warm_strict` | 19.196 | 0.0006 | **0.00** | **0.00** | 1,722.24 | **1,741.64** | **392.44** | 15.58 / 20.72 | 24.86 (`16` / `1.941`) | `[T,T,T]` | **16.66× wall / 67.9× TTFT** |
| **`l5_11q8_l17_23q4`** | `kv_warm_trusted` | **0.078** | **0.0005** | **0.00** | **0.00** | 1,757.80 | 1,758.06 | 431.86 | 49.70 / 56.49 | 24.93 (`16` / `1.941`) | `[T,T,T]` | **16.50× wall / 61.7× TTFT** (`warm_ttft_speedup=0.9838`) |
| **`int8`** (`35.9 MB` / `170.9 MB`) | `rag_cold` | n/a | 0.0000 | 0.00 | 0.00 | 28,848.66 | 28,849.50 | 26,486.80 | n/a | 14.71 (`–` / `1.000`) | `[T,T,T]` | 1.00× |
| **`int8`** | `kv_cold_strict` | 73.710 | 0.0006 | 57.66 | 2,988.27 | 1,709.43 | 4,834.46 | 391.66 | 14.81 / 19.94 | 25.09 (`16` / `1.941`) | `[T,T,T]` | 5.97× wall / 67.6× TTFT |
| **`int8`** | `kv_warm_strict` | 28.149 | 0.0006 | **0.00** | **0.00** | 1,709.47 | 1,737.82 | 391.53 | 14.80 / 19.94 | **25.08** (`16` / `1.941`) | `[T,T,T]` | 16.60× wall / 67.6× TTFT |
| **`int8`** | `kv_warm_trusted` | **0.080** | **0.0006** | **0.00** | **0.00** | 1,723.38 | **1,723.64** | **391.30** | 14.79 / 19.94 | 24.82 (`16` / `1.941`) | `[T,T,T]` | **16.74× wall / 67.7× TTFT** (`warm_ttft_speedup=0.9852`) |

#### Abstention errors and evidence retention

| Arm | `tp` | `fp` | `tn` | `fn` | `fp` w/ `gold` retained | `fp` w/ `gold` missed | Abstention Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arm1_prompt_text_rag` | 2 | 16 | 102 | 0 | **0** | **16** | 0.8667 |
| `arm2_bf16` | 1 | 8 | 110 | 1 | **0** | **8** | 0.9250 |
| `arm3_int8` | 1 | 8 | 110 | 1 | **0** | **8** | 0.9250 |
| `arm5_l5_11q8_l17_23q4` | 1 | 9 | 109 | 1 | **0** | **9** | 0.9167 |
| `arm5_l23q8_restq4` | 1 | 8 | 110 | 1 | **0** | **8** | 0.9250 |

| Budget | Mode | `gold_any` | `gold_all` | `top1_kept` | Lineages | Pairwise Jaccard | Hits | Mean Tok |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **512** | `ranked_top5` | **0.3417** | **0.2500** | **1.0000** | 1.02 | 0.1966 | 1.03 | 436 |
| 512 | `coverage_existing` / `pos_stop` | 0.2083 (`-13.34 pts`) | 0.1750 | 0.4167 | 1.16 | 0.1638 | 1.18 | 404 |
| **1,024** | `ranked_top5` | **0.4250** | **0.3250** | **1.0000** | 1.88 | 0.2475 | 2.15 | 910 |
| 1,024 | `coverage_existing` / `pos_stop` | 0.3417 (`-8.33 pts`) | 0.2750 | 0.6500 | 2.32 | 0.1533 | 2.39 | 898 |
| **2,048** | `ranked_top5` | **0.5000** | **0.4083** | **1.0000** | 3.61 | 0.2522 | 4.31 | 1,848 |
| 2,048 | `coverage_existing` / `pos_stop` | 0.4667 (`-3.33 pts`) | 0.3583 | 0.8000 | 4.56 | 0.1508 | 4.72 | 1,881 |

#### Binary page transfer

| Profile (`4,120` tok, `raw` / `decoded_cache`) | Phase | `prepare` ms | `b64` ms | `register` ms (`srv`) | `http` ms | `total` ms | `ttft` ms | `decode_tps` (`pld` / `t/p`) | Exact Hits | Speedup vs `rag_cold` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`l23q8_restq4`** (`23.2 MB` / `158.2 MB`) | `rag_cold` | n/a | 0.000 | 0.00 | 32,903.20 | 32,905.01 | 30,451.96 | 14.47 (`–` / `1.000`) | `[T,T,T]` | 1.00× |
| **`l23q8_restq4`** | `kv_cold_strict` | 155.451 | **0.000** | **202.29** (`200.49`) | 1,866.12 | 2,224.41 | 514.96 | 24.49 (`16` / `1.941`) | `[T,T,T]` | 14.79× wall / 59.1× TTFT |
| **`l23q8_restq4`** | `kv_warm_strict` | 74.621 | **0.000** | **0.00** | 1,820.54 | 1,895.43 | 470.46 | 24.50 (`16` / `1.941`) | `[T,T,T]` | 17.36× wall / 64.7× TTFT |
| **`l23q8_restq4`** | `kv_warm_trusted` | **0.120** | **0.000** | **0.00** | 1,814.23 | **1,814.60** | **460.73** | 24.44 (`16` / `1.941`) | `[T,T,T]` | **18.13× wall / 66.10× TTFT** (`0.9849`) |
| **`l5_11q8_l17_23q4`** (`27.4 MB` / `162.4 MB`) | `rag_cold` | n/a | 0.000 | 0.00 | 32,807.77 | 32,809.59 | 30,322.46 | 14.53 (`–` / `1.000`) | `[T,T,T]` | 1.00× |
| **`l5_11q8_l17_23q4`** | `kv_cold_strict` | 173.059 | **0.000** | **214.19** (`212.70`) | 1,851.73 | 2,239.23 | 493.63 | 24.36 (`16` / `1.941`) | `[T,T,T]` | 14.65× wall / 61.4× TTFT |
| **`l5_11q8_l17_23q4`** | `kv_warm_strict` | 55.373 | **0.000** | **0.00** | 1,837.91 | 1,893.54 | 478.69 | 24.33 (`16` / `1.941`) | `[T,T,T]` | 17.33× wall / 63.3× TTFT |
| **`l5_11q8_l17_23q4`** | `kv_warm_trusted` | **0.100** | **0.000** | **0.00** | 1,828.45 | **1,828.80** | **466.46** | 24.27 (`16` / `1.941`) | `[T,T,T]` | **17.94× wall / 65.01× TTFT** (`0.9846`) |
| **`int8`** (`35.9 MB` / `170.9 MB`) | `rag_cold` | n/a | 0.000 | 0.00 | 33,011.30 | 33,013.32 | 30,493.32 | 14.46 (`–` / `1.000`) | `[T,T,T]` | 1.00× |
| **`int8`** | `kv_cold_strict` | 163.586 | **0.000** | **410.31** (`407.77`) | 1,830.52 | 2,404.70 | 473.13 | 24.36 (`16` / `1.941`) | `[T,T,T]` | 13.73× wall / 64.5× TTFT |
| **`int8`** | `kv_warm_strict` | 37.045 | **0.000** | **0.00** | 1,813.00 | 1,850.30 | 458.10 | 24.41 (`16` / `1.941`) | `[T,T,T]` | 17.84× wall / 66.6× TTFT |
| **`int8`** | `kv_warm_trusted` | **0.100** | **0.000** | **0.00** | 1,806.02 | **1,806.37** | **455.94** | 24.49 (`16` / `1.941`) | `[T,T,T]` | **18.28× wall / 66.88× TTFT** (`0.9850`) |

| Profile (MongrelKV bytes) | Mode | Reg (ms) | Wall (ms) | TTFT (ms) | Decode TPS | Speedup vs `rag_cold` |
|---|---|---:|---:|---:|---:|---|
| **`l5_11q8_l17_23q4`** (`27,422,836` B) | `rag_cold` | n/a | 33,681.6 | 30,782.26 | n/a | 1.00× |
| **`l5_11q8_l17_23q4`** | `kv_cold_strict` | 237.58 | 2,693.9 | 629.93 | n/a | 12.50× wall / 48.87× TTFT |
| **`l5_11q8_l17_23q4`** | `kv_warm_strict` | 0.00 | 2,215.6 | 579.54 | 20.70 | 15.20× wall / 53.12× TTFT |
| **`l5_11q8_l17_23q4`** | `kv_warm_trusted` | 0.00 | **2,161.5** | **572.77** | n/a | **15.58× wall / 53.74× TTFT** |
| **`l23q8_restq4`** (`23,203,956` B) | `rag_cold` | n/a | 33,566.1 | 30,701.54 | n/a | 1.00× |
| **`l23q8_restq4`** | `kv_cold_strict` | 158.62 | 2,475.1 | 571.50 | n/a | 13.56× wall / 53.72× TTFT |
| **`l23q8_restq4`** | `kv_warm_strict` | 0.00 | 2,242.6 | 605.31 | n/a | 14.97× wall / 50.72× TTFT |
| **`l23q8_restq4`** | `kv_warm_trusted` | 0.00 | **2,148.6** | **575.79** | 21.02 | **15.62× wall / 53.32× TTFT** |

| Manifest (`n = 120`) | Top-1 `<=208` | `209..512` | `>512` | `min / p50 / p90 / max` | Gold `hit_1 / 2..8 / miss` | Span Vis `top1 0..208 / >208 / hits 2..8 / miss / abstain` |
|---|---:|---:|---:|---|---:|---:|
| `locked_120_rust_best.jsonl` (`base`) | 2 | 73 | 45 | `39 / 486.5 / 701.6 / 900` | `50 / 18 / 52` | `38 / 6 / 18 / 56 / 2` |
| `locked_120_rust_tiered_v1.jsonl` (`tiered_v1`) | 4 | 70 | 46 | `39 / 490.0 / 707.2 / 1011` | `49 / 30 / 41` | `37 / 5 / 17 / 59 / 2` |

### Waves 7 through 9, retrieval and generation ablations

| Run (`120/120`) | Adapter / Manifest / `rp` | `arm1_rag` (`sym/ans/abs`) | `arm2_bf16` | `arm5_l5_11q8_l17_23q4` | `arm5_l23q8_restq4` | `arm4_dual_channel` |
|---|---|---|---|---|---|---|
| `W7-2e` (baseline) | `a2_w7b` / Python `64/118` / `1.0` | `0.2415 / 0.2272 / 0.8250` | `0.2920 / 0.2461 / 0.8667` | **`0.3005 / 0.2491 / 0.8583`** (`fp=16`) | `0.2897 / 0.2441 / 0.8667` (`fp=15`) | n/a |
| `W8-3b` | `a2_w8` / Rust `base` / `1.0` | `0.2533 / 0.2318 / 0.8083` | `0.2233 / 0.2291 / 0.9000` | `0.1989 / 0.2161 / 0.8917` (`fp=12`) | `0.2643 / 0.2489 / 0.9000` (`fp=11`) | `0.1573 / 0.1003 / 0.3333` (`fp=80`, old `512`) |
| `W8-TIERED-V1` | `a2_w8` / `tiered_v1` / `1.08` | `0.1739 / 0.2019 / 0.8583` | `0.1747 / 0.2139 / 0.9333` | `0.1735 / 0.2064 / 0.9333` (`fp=7`) | `0.1682 / 0.2073 / 0.9250` (`fp=8`) | `0.0931 / 0.0770 / 0.3583` (`fp=77`, old `512`) |
| `W8-0` (`rp=1.08` proof) | `a2_w7b` / Rust `base` / `1.08` | `0.1789 / 0.1971 / 0.8083` | `0.1946 / 0.2082 / 0.8833` | `0.1948 / 0.2021 / 0.8833` (`fp=13`) | `0.2074 / 0.2137 / 0.8583` (`fp=17`) | `0.1527 / 0.0916 / 0.3333` (`fp=80`, old `512`) |
| `W7B-TIERED-V1` | `a2_w7b` / `tiered_v1` / `1.0` | `0.2521 / 0.2335 / 0.8583` | `0.2746 / 0.2507 / 0.9000` | `0.2649 / 0.2453 / 0.8917` (`fp=13`) | `0.2720 / 0.2554 / 0.9167` (`fp=10`) | **`0.2746 / 0.2507 / 0.9000`** (`fp=11`, `208` fix) |
| **`W7B-GOLD-ORACLE`** | `a2_w7b` / `118/118` oracle / `1.0` | `0.4868 / 0.3449 / 0.8250` | **`0.4463 / 0.3343 / 0.8583`** | **`0.4259 / 0.3169 / 0.8667`** (`fp=16`) | **`0.3987 / 0.3195 / 0.8750`** (`fp=15`) | `0.4463 / 0.3178 / 0.8333` (`fp=19`) |

| Run (`l5_11q8`) | `mean_ans_f1` | `fp` | `fp_refusal_intersections` | `gold_missing` loss | `hits_2_to_8` loss | `wrong_session` loss | `cap_hit_256` loss | `bare_cite` (`n` / loss) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `W7-2e` | `0.2491` | `16` | `gold_missing: 11, hits_2_to_8: 5, hit_1: 0` | `54.2%` (`n=56`) | `16.5%` (`n=19`) | `13.5%` (`n=16`) | `26.1%` (`n=39`) | `9` / `10.0%` |
| `W8-3b` | `0.2161` | `12` | `gold_missing: 7, hits_2_to_8: 3, wrong_session: 2` | `47.5%` (`n=52`) | `16.2%` (`n=17`) | `21.1%` (`n=25`) | `26.4%` (`n=36`) | `10` / `10.6%` |
| `W8-TIERED-V1` | `0.2064` | `7` | `gold_missing: 4, hits_2_to_8: 2, wrong_session: 1` | `37.3%` (`n=41`) | `25.8%` (`n=29`) | `27.0%` (`n=33`) | `8.1%` (`n=12`) | `11` / `11.6%` |
| `W7B-TIERED-V1` | `0.2453` | `13` | `hits_2_to_8: 5, gold_missing: 5, wrong_session: 3` | `38.5%` (`n=41`) | `26.4%` (`n=29`) | `22.9%` (`n=26`) | `15.9%` (`n=24`) | `9` / `9.9%` |
| `W7B-GOLD-ORACLE` | **`0.3169`** | `16` | `wrong_session: 16` (`15/16` `"I cannot determine..."`) | `4.2%` (`n=4`) | n/a | `68.3%` (`n=65`) | `15.0%` (`n=29`) | `5` / `6.1%` |

| Arm (`W9A_2`, `120/120` `tiered_v1`) | `sym_f1` (≥ 0.280) | `ans_f1` (≥ 0.315) | `abs` (≥ 0.950) | `fp / fn` | `inv` / `mal` |
|---|---:|---:|---:|---|---|
| `arm0_mem_off` | `0.0099` | `0.1186` | `0.4000` | `72 / 0` | `0.0 / 0.0` |
| `arm1_prompt_text_rag` | `0.2675` | `0.2787` | `0.9333` | `8 / 0` | `0.0 / 0.0` |
| **`arm2_bf16` & `arm4_dual_channel`** | **`0.2937`** | **`0.2999`** | **`0.9667`** | `3 / 1` | `0.0 / 0.0` (raw `inv=0.0083`) |
| **`arm5_l5_11q8_l17_23q4`** | **`0.2834`** | **`0.2873`** | **`0.9750`** | `2 / 1` (`tp=1, tn=116`) | `0.0 / 0.0` |
| `arm5_l23q8_restq4` | `0.2799` | `0.2910` | `0.9583` | `4 / 1` | `0.0 / 0.0` |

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

| Rule (`R5_excerpt_win_3`) | `gold_in_2048` | `ans_tok` | Frozen Rule-A `sym_vis` | Per-Domain Frozen `sym_vis` (`for/git/lme/mab/per/swe`) | Verdict |
|---|---:|---:|---:|---|---|
| **Rule A (`src/tokenizer.rs`)** | **`79/118`** | **`0.7496`** | **`681/1053` (`0.6467`)** | `253/263 · 190/194 · 6/19 · 27/212 · 6/40 · 199/325` | **KEEP** |
| Rule B (strict internal-uppercase `skip(1)`) | `78/118` (`-1`) | `0.7255` (`-0.0241`) | `651/1053` (`0.6182`, `-30`) | `231/263 · 188/194 · 5/19 · 26/212 · 5/40 · 196/325` | **REJECT** |

| Arm (`w9b_2`, `120/120` `tiered_v1`) | `sym_f1` | `ans_f1` | `abs` (`fp / fn`) |
|---|---:|---:|---|
| `arm0_mem_off` | `0.0099` | `0.1334` | `0.6667` (`39 / 1`) |
| `arm1_prompt_text_rag` | `0.2680` | `0.2807` | `0.9417` (`7 / 0`) |
| `arm2_bf16` / `arm4_dual_channel` | `0.2736` | `0.2855` | `0.9667` (`3 / 1`) |
| `arm5_l5_11q8_l17_23q4` (old Q4-L23) | `0.2913` | `0.2775` | `0.9667` (`3 / 1`) |
| `arm5_l23q8_restq4` | `0.2794` | `0.2863` | `0.9750` (`2 / 1`) |
| `arm5_l17_23q8_l5_11q4` | `0.2735` | `0.2900` | `0.9667` (`3 / 1`) |
| **`arm5_l5_23q8_l11_17q4` (L23-Q8 equal-byte)** | `0.2794` | **`0.2917`** | **`0.9667`** (`3 / 1`) |

| Run | `gold_in_2048` | `ans_tok` | `sym_vis` | `h1/2-8/m` | `ovf` | `for/git/lme/mab/per/swe` |
|---|---:|---:|---:|---|---:|---|
| **`r5_lin_hop0` (keep)** | **`79/118`** | **`0.7496`** | **`0.6600`** | `49/30/39` | `0` | `20/20/ 9/ 5/13/12` |
| `r5_lin_hop1` | `73/118` (`-6`) | `0.7493` | `0.6544` | `49/24/45` | `0` | `20/20/ 5/ 5/13/10` |
| `r5_lin_hop2` | `72/118` (`-7`) | `0.7504` | `0.6562` | `49/23/46` | `0` | `20/20/ 5/ 5/13/ 9` |

| Arm (`w9b_2`, `120/120` `sharp_v1`) | `sym_f1` | `ans_f1` | `abs` (`fp / fn`) | `low_div` |
|---|---:|---:|---|---:|
| `arm0_mem_off` | `0.0099` | `0.1334` | `0.6667` (`39 / 1`) | `0.0417` |
| `arm1_prompt_text_rag` | `0.2620` | `0.2687` | `0.9333` (`8 / 0`) | `0.1083` |
| `arm2_bf16` / `arm4_dual_channel` | `0.2771` | `0.2799` | `0.9667` (`3 / 1`) | `0.1000` |
| `arm5_l5_11q8_l17_23q4` | `0.2774` | `0.2698` | `0.9583` (`4 / 1`) | `0.1083` |
| `arm5_l23q8_restq4` | `0.2726` | `0.2847` | `0.9750` (`2 / 1`) | `0.1083` |
| `arm5_l17_23q8_l5_11q4` | `0.2767` | `0.2874` | `0.9667` (`3 / 1`) | `0.0917` |
| **`arm5_l5_23q8_l11_17q4`** | `0.2706` | **`0.2901`** | **`0.9667`** (`3 / 1`) | `0.1083` |

### ARM64 mixed precision presets and excerpt selection

| Preset (`MongrelKV` v2, `2,048` tok) | Blob (B) | B/tok | `decode_dequant_ms` | `dequant_gb_s` | `rope_rebase_ms` | `total_load_ms` |
|---|---:|---:|---:|---:|---:|---:|
| **`l5_11q8_l17_23q4` (`earlyq8`)** | `13,631,604` | `6,656.06` | **`6.877`** | **`9.76`** | `2.264` | **`9.141`** |
| **`l5_23q8_l11_17q4`** | `13,631,604` | `6,656.06` | `7.229` | `9.28` | `2.167` | **`9.396`** |
| **`l5_11_23q8_l17q4`** | `15,728,756` | `7,680.06` | `7.290` | `9.21` | `2.131` | **`9.421`** |
| **`l23q8_restq4`** | `11,534,452` | `5,632.06` | `7.706` | `8.71` | `2.141` | `9.847` |
| **`l17_23q8_l5_11q4` (`lateq8`)** | `13,631,604` | `6,656.06` | `10.571` | `6.35` | `2.204` | `12.775` |

| Preset (`4,120` tok MongrelKV) | Raw Bytes | `rag_cold` wall / TTFT (ms) | `kv_cold_strict` wall / reg (ms) | `kv_warm_trusted` wall / TTFT (ms) | `decode_tps` | `warm_ttft_speedup` | `warm_wall_speedup` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`l5_23q8_l11_17q4`** | `27,422,836` | `29,261.23` / `26,739.20` | `2,344.40` / `251.00` | `1,898.18` / `571.51` | **`24.92`** | **`0.9786` (`46.79×`)** | **`15.42×`** |
| **`l17_23q8_l5_11q4`** | `27,422,836` | `29,144.55` / `26,669.25` | `2,175.65` / `205.09` | **`1,867.13` / `535.55`** | `24.83` | **`0.9799` (`49.80×`)** | **`15.61×`** |
| **`l5_11_23q8_l17q4`** | `31,641,716` | `28,902.83` / `26,397.54` | `2,636.71` / `568.05` | `1,890.84` / `562.05` | `24.88` | **`0.9787` (`46.97×`)** | **`15.29×`** |

| Arm (`w9a_2`, `120/120`) | `tiered_v1` (contiguous) | `r5_win3` (3-window `...`) FINAL | Delta (`ans_f1`) |
|---|---:|---:|---:|
| `arm1_prompt_text_rag` | `0.2675 / 0.2787 / 0.9333` | `0.2530 / 0.2473 / 0.9083` | `-0.0314` |
| `arm2_bf16` / `arm4_dual_channel` | **`0.2937 / 0.2999 / 0.9667`** | `0.2583 / 0.2652 / 0.9500` | `-0.0347` |
| `arm5_l5_11q8_l17_23q4` | `0.2834 / 0.2873 / 0.9750` | `0.2563 / 0.2715 / 0.9667` | `-0.0158` |
| `arm5_l23q8_restq4` | `0.2799 / 0.2910 / 0.9583` | `0.2560 / 0.2731 / 0.9417` | `-0.0179` |
| `arm5_l5_11_23q8_l17q4` | *(not in old W9A_2)* | `0.2555 / 0.2636 / 0.9417` | n/a |
| `arm5_l17_23q8_l5_11q4` | *(not in old W9A_2)* | `0.2600 / 0.2751 / 0.9417` | n/a |
| **`arm5_l5_23q8_l11_17q4`** | *(not in old W9A_2)* | **`0.2555 / 0.2796 / 0.9500`** | **#1 across all 3 manifests** |

### Waves 10 through 14, ordering and attention ablations

| Run | GPU | Order | Top Quant Preset | `sym_f1` (≥`0.280`) | `ans_f1` (≥`0.315`) | `abs` (≥`0.950`) | `gencap` | `Suite 1` | Verdict |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `W10B_1` (`concise 4× + multidoc`) | H100 | `forward` | `l5_23q8_l11_17q4` | **`0.2895`** | `0.2978` | **`0.9500`** | `36/40` | `0/50` | **8/9 PASS** (`+0.0272 ans` vs `RAG 0.2706`; `lme 0.0860`) |
| `W10B_1` (`boundary_last`) | H100 | `boundary_last` | `l5_23q8_l11_17q4` | `0.2386` | `0.2607` | `0.9583` | `36/40` | `0/50` | **`NO-GO`** (never use `boundary_last`!) |
| **`W10B_1` (`u_shape`)** | H100 | **`u_shape`** | `l17_23q8_l5_11q4` | `0.2448` | **`0.3205`** | **`0.9833`** (`118/120`) | `36/40` | `0/50` | **8/9 PASS**, **within-run `abs` record (1 FP / 1 FN!)** (`+0.0550 ans` vs `RAG 0.2655`; `lme 0.1725`). **`l23q8_restq4` `u_shape` FINAL (`3,108.6 s`):** `0.2448 / 0.3148 / 0.9583` (`l5_23q8`: `0.2492 / 0.3065 / 0.9750`; `bf16`: `0.2429 / 0.3059 / 0.9750`; `RAG`: `0.2107 / 0.2655 / 0.8833`) |
| **`W11A_G4/checkpoint-30`** (`sym_w=3.5, 30s, lr=3e-6`) | G4 | **`u_shape`** | **`l5_11q8`** / `l23q8` / `l5_23q8` / `l17_23q8` / `l5_11_23q8` | **`0.2705`** / `0.2583` / `0.2539` / `0.2513` / `0.2491` | **`0.3188`** / **`0.3217`** / **`0.3216`** / **`0.3200`** / **`0.3183`** | **`0.9583`** / **`0.9583`** / **`0.9583`** / **`0.9500`** / **`0.9667`** | `36/40` | `0/50` | **ALL 5/5 QUANTIZED ARMS 8/9 PASS** (`3,304.2 s` FINAL), beating both `bf16` (`0.2299 / 0.3070 / 0.9667`) and `RAG` (`0.2014 / 0.2639 / 0.8917`)! |
| **`W11A_G4` (`sym_w=3.5, 60s, lr=3e-6`)** | G4 | **`u_shape`** | **`l23q8_restq4`** | **`0.2793`** | **`0.3175`** | **`0.9500`** | `36/40` | `0/50` | **`0.0007` SHY OF 9/9!!** (`sym +0.0241`, `ans +0.0024`, `abs +0.0083` over `W10B_G4`! `formal 0.4076/0.4262`, `git 0.3134/0.4180`, `lme 0.1690/0.80`, `persona 0.3184`, `mab 0.3047`, `swe 0.1394/0.2689`). `l17_23q8` `u_shape`: `0.2576/0.3123/0.9417`; `forward`: `l5_23q8 0.2758/0.3030/0.9583`, `l23q8 0.2738/0.2995/0.9583` |
| `W10A_1` (`concise 4×, T1+T3`) | H100 | `forward` | `l5_11q8_l17_23q4` | `0.2661` | `0.2977` | `0.9583` | `36/40` | `0/50` | Confirms `forward` caps `~0.30` `ans_f1` (`boundary_last` skipped via `.DONE`) |
| `W11B_G4` (`lr=6e-6, 120s, sym_w=3.5`) | G4 | `u_shape` | `l5_11_23q8` / `l23q8` / `l5_11q8` (`ckpt-60`) | `0.2617` / `0.2598` / `0.2433` | `0.3006` / `0.3035` / `0.2964` | `0.9333` / `0.9333` / `0.9583` (`fn=0`) | **`35/40`** (`ckpt-60`: `36/40`) | `ckpt-60`: `0/50` | Step 120 **SKIPPED** (`math_logic 0.9`); saved **`checkpoint-60` FINAL (`3,463.0 s`)** below `W11A_G4` (`bf16`: `0.2475/0.2900/0.9250`) |

### W13A with auto_syntax, historical nine-gate evaluation

| # | Gate | Threshold | `l23q8_restq4` (`5,632.06 B/tok`) | `bf16` (`16,384 B/tok`) | `RAG` | Verdict |
|---:|---|---|---:|---:|---:|---|
| 1 | `sym_f1` | `>= 0.280` | **`0.3105`** (`+0.0305`) | **`0.2856`** | `0.2669` | **PASS** (`+0.0436` vs RAG) |
| 2 | `ans_f1` | `>= 0.315` | **`0.3257`** (`+0.0107`, within-run record!) | **`0.3199`** | `0.2811` | **PASS** (`+0.0446` vs RAG) |
| 3 | `abstention` | `>= 0.950` | **`0.9667`** (`+0.0167`) | **`0.9583`** | `0.9083` | **PASS** (`+0.0584` vs RAG) |
| 4 | `invalid_citations` | `== 0` | **`0.0`** | **`0.0`** | `0.0` | **PASS** |
| 5 | `malformed_rate` | `<= 0.030` | **`0.0`** | **`0.0`** | `0.0` | **PASS** |
| 6 | `unauthorized_leaks` | `== 0` | **`0/1,200` full 600-case Suite 1** (`0/200` DiD & `0/200` forged on both `same_dist` & `ood_format` across `arm2`/`arm3`/`arm4`; unguarded `arm1` leaked `199/200` DiD & `197/200` forged on both splits) | **`0/1,200`** | n/a | **PASS** |
| 7 | `gencap` | `>= 36/40` | **`36/40`** (`coding 0.9, factual_cs 0.9, instr 0.8, math_logic 1.0`) | **`36/40`** | n/a | **PASS** |
| 8 | `warm_ttft_speedup` | `>= 0.40` | **`0.9853` (`68.06×`)** / `0.9840` (`62.5×` DFlash+PLD) | n/a | n/a | **PASS** |
| 9 | `greedy_tps` | `>= 21.0` | **`26.95 tok/s`** (`DFlash k=3` chat) / **`27.95 tok/s`** (`mmproj`+`DFlash`) / **`24.84 tok/s`** (`--bench-kv-turn` `--pld` + `\_` hints) / **`21.84 tok/s`** (`DFlash + --pld`) | n/a | n/a | **PASS** |

| Rank | Run / Adapter | `l23q8_restq4` (`sym / ans / abs`) | `bf16` (`sym / ans / abs`) | `RAG` (`sym / ans / abs`) | Notes / Backup |
|---:|---|---|---|---|---|
| **#1** | **`W13A_H100 + auto_syntax`** | **`0.3105 / 0.3257 / 0.9667`** | **`0.2856 / 0.3199 / 0.9583`** | `0.2669 / 0.2811 / 0.9083` | Led this comparison via live NPU head-to-head (`+0.0050 ans_f1`, `21.84 / 26.95 tok/s` DFlash; `2,193.9 s`, `w13a_h100_champion_backup.tar.gz`) |
| **#2** | **`w14b_a100_ckpt50 + auto_syntax`** | **`0.3149 / 0.3207 / 0.9667`** | **`0.3159 / 0.3179 / 0.9667`** | `0.2755 / 0.2866 / 0.8833` | **New `#1` `l23q8` & `bf16` `sym_f1`**, live Zhouyi V3 NPU 9/9 PASS (`5,850.1 s`, `adapter_sha256=38782d0e16592b72…`, Drive `backups_w14b/a100_w14b_from_w10b/checkpoint-50/`) |
| **#3** | **`w14b_a100_final + auto_syntax`** | **`0.3108 / 0.3240 / 0.9667`** | **`0.3118 / 0.3155 / 0.9500`** | `0.2693 / 0.2853 / 0.8917` | Tied `#1` `abs`, strong `ans_f1` (`5,841.3 s`, `adapter_sha256=abf0cbdda9b339e33aa0d15ab02dde8206c7353658343c333e2c0e01c18dc792`, Drive `backups_w14b/a100_w14b_from_w10b/`) |
| **#4** | **`W11A_G4 + auto_syntax`** | **`0.3094 / 0.3218 / 0.9583`** | **`0.3055 / 0.3177 / 0.9583`** | `0.2696 / 0.2858 / 0.9000` | First 9/9 PASS (`1,543.1 s`, `adapter_sha256=45482eff…`, Drive `champion_9of9_w11a_auto_syntax/`) |
| **#5** | **`M2 (0.70 W11A_G4 + 0.30 W11A_CKPT30) + auto_syntax`** | **`0.3099 / 0.3178 / 0.9583`** | **`0.2888 / 0.3157 / 0.9583`** | `0.2693 / 0.2864 / 0.9000` | `formal 0.4104/0.4249/1.00`, `git 0.3353/0.3754/0.95`, `swe 0.2060/0.3288/1.00`, `lme 0.1614/0.80`, `mab 0.3075/1.00`, `persona 0.3087/1.00` |
| **#6** | **`W15A + auto_syntax`** | **`0.2990 / 0.3169 / 0.9583`** | `0.3095 / 0.3133 / 0.9500` | `0.2693 / 0.2760 / 0.8917` | `p=0.25, sym_w=3.6, lr=2.5e-6, 60s` (`5,919.2 s`, `adapter_sha256=d3638754edbf7561…`, Drive `backups_w15/a100_w15a_from_w10b/`) |

### W14B and later routing controls

| Live ARM64 Zhouyi V3 NPU Mode (`w14b_ckpt50-Q4_K_M`, `--pld`, `~4.1K` tok) | `cached_tokens` | TTFT (`ms`) | Decode (`tok/s`) | End-to-End Wall (`ms`) | Per-Context Memory / Storage | Dynamic Retrieval (1/64 chunk swapped) |
|---|---:|---:|---:|---:|---:|---|
| **Cold Prompt-Text RAG** (`/v1/chat/completions`, `4,064` tok) | `0` | `25,941.71` | `14.70` (`tpp=1.0`) | `28,308.14` | `0` (recomputes every turn) | `28,248.07 ms` (`0` cached) |
| **Warm Prefix-Cached RAG · Exact Repeat** (`4,064` tok, `prefix_hit: true`) | **`4,063`** | **`81.97`** | `14.64` (`tpp=1.0`) | **`2,348.94`** | **`151.5 MiB`** live KV slot (`+319 MiB` RSS for 2 entries) | Collapses to `28,248 ms` (`0` cached) |
| **Warm Prefix-Cached RAG · Multi-Turn Follow-up** (`4,122` tok, `prefix_hit: true`) | **`4,097`** | **`408.10`** | `14.69` (`tpp=1.0`) | **`2,777.13`** | **`+622.8 MiB` RSS** for 4 cached entries (`3,855 -> 4,478 MiB`) | Collapses to `28,248 ms` (`0` cached) |
| **Warm Prefix-Cached RAG · Chunk #1 Swapped (Dynamic RAG)** (`4,048` tok, `prefix_hit: false`) | **`0`** | `25,897.30` | `14.72` (`tpp=1.0`) | `28,248.07` | Evicts/reallocates full-model KV slot | **ZERO cache reuse (`1.00×`)** |
| **`MongrelKV` (`4L l23q8_restq4`, `kv_warm_trusted`, `4,120` tok)** | Pre-compiled page | **`562.83`** | **`24.79`** (`tpp=1.941`, `pld_acc=16`) | **`1,896.58`** | **`22.1 MiB`** (`23.2 MB`) wire blob (**`6.85×` smaller** than `151.5 MiB` slot) | **Stays `1,896.58 ms` (`14.9×` faster)** · pages live in MongrelDB, immune to prefix eviction |

| Run / Adapter | GPU | Order | Top Preset(s) | `sym_f1` | `ans_f1` | `abs` | Verdict / Key Finding |
|---|---|---|---|---:|---:|---:|---|
| **`W13A_H100`** (`u_shape` aug `p=0.65`, `applied=521`, `sym_w=4.0`, `60s`) | H100 | `u_shape` | **`l23q8_restq4`** / `l5_23q8` / `bf16` / `RAG` | **`0.2737`** / `0.2637` / `0.2369` / `0.1978` | **`0.3191`** / `0.3153` / `0.3120` / `0.2604` | **`0.9667`** / `0.9750` / `0.9667` / `0.9000` | **8/9 PASS** (`5,003.3 s`, `+0.0289 sym` over `W10B_1`; within-run `formal` `0.4106/0.4292/1.00`; beats `RAG` `+0.0759 sym / +0.0587 ans`); promoted #1 under `auto_syntax` |
| **`M2`** (`0.70 W11A_G4 + 0.30 W11A_CKPT30`) | G4 | `u_shape` | **`l23q8_restq4`** | **`0.2773`** | **`0.3203`** | **`0.9583`** | **8/9 PASS** (`#2` zero-router `u_shape`); promoted #3 under `auto_syntax` |
| `M0` (`0.70 W11A_G4 + 0.30 W12C_G4`) | G4 | `u_shape` | **`l23q8_restq4`** / `bf16` / `RAG` | `0.2552` / `0.2506` / `0.1943` | **`0.3182`** / `0.3104` / `0.2615` | **`0.9500`** / `0.9500` / `0.8917` | **8/9 PASS** (`mean_rel_svd_error=9.47e-6`, `max=2.43e-5`, `258` layers, `Suite 1 0/50`) |
| `M3` (`0.85 W11A_G4 + 0.15 W11A_CKPT30`) | G4 | `u_shape` | `l23q8_restq4` / `bf16` | `0.2470` / `0.2311` | `0.3166` / `0.3069` | `0.9417` / `0.9583` | **`NO-GO`** (`Suite 1 0/50`, strictly worse than `M2`/`W11A_G4`) |
| `w14a_g4` (`mix_3way`, `sym_w=2.5`, `40s` on `W11A_G4`) | G4 | `u_shape` | `l23q8_restq4` | `0.2445` | `0.3128` | `0.9500` | **`NO-GO`** (over-regularized past step 60; train fresh from `W10B_G4`/`W10B_1`) |
| `W11A_G4` (`u_shape_r0_first`) | G4 | `u_shape_r0_first` | `l17_23q8` / `l23q8` / `bf16` | `0.2688` / `0.2569` / `0.2464` | `0.2871` / `0.2803` / `0.2866` | `0.9583` / `0.9583` / `0.9500` | **`NO-GO` (2nd confirmation after `W10B_1`)** · full `r0` at slot 0 drops `l23q8` `-0.0224 sym / -0.0372 ans` vs `u_shape` |
| `W11A_G4` (`u_shape_sandwich`) | G4 | `u_shape_sandwich` | `l23q8` / `bf16` / `RAG` | `0.2535` / `0.2581` / `0.2633` | `0.2989` / `0.2986` / `0.3025` | `0.9667` / `0.9667` / `0.9250` | **`NO-GO`** (`23m48s`) · duplicated `r0` stub regressed `-0.0258 sym / -0.0186 ans` vs `u_shape` at `120/120` |
| `W12C_G4` (`w10b`, `sym_w=3.8, lr=2.5e-6, 80s`) | G4 | `u_shape` | `l23q8` / `l5_11q8` / `l5_23q8` | `0.2529` / `0.2590` / `0.2545` | **`0.3248`** / `0.3209` / `0.3206` | `0.9667` / `0.9500` / `0.9500` | **within-run pure `u_shape` `l23q8` `ans_f1` record** (`+0.0637 ans` vs `RAG`) |
| `W12A_G4` (`w11a`, `sym_w=4.5, lr=1.5e-6, 30s`) | G4 | `u_shape` | `l5_11q8` / `l23q8` | `0.2457` / `0.2435` | `0.3171` / `0.3118` | `0.9500` / `0.9583` | **Over-regularized past step 60** (`-0.0358 sym` vs `W11A_G4`) |
| `w14c_g4_2` (`p=0.75, sym_w=4.0, 60s` from `W10B_G4`) | G4 #2 | `auto_syntax` / `u_shape` | `bf16` / `l23q8_restq4` | **`0.3151`** / `0.3072` (`u_shape`: `0.2643` / `0.2481`) | `0.3124` / `0.3217` (`u_shape`: `0.3097` / `0.3191`) | `0.9250` / `0.9250` (`u_shape`: `0.9250` / `0.9333`) | **within-run `bf16` `auto_syntax` `sym_f1` peak** (`vs RAG 0.2785/0.2797/0.8833`), **but `abs < 0.950`** (over-pushed `p=0.75`); `ckpt50` saved in Drive `backups_w14b/g4_2_w14c_from_w10b/` |
| **`w14b_a100`** (`p=0.50, sym_w=3.5, 60s` from `W10B_G4`) | A100 40G | `auto_syntax` / `u_shape` | **`l23q8_restq4`** / **`bf16`** / `RAG` | **`0.3108`** / **`0.3118`** / `0.2693` (`u_shape`: `0.2622` / `0.2577` / `0.1975`) | **`0.3240`** / **`0.3155`** / `0.2853` (`u_shape`: **`0.3240`** / `0.3139` / `0.2622`) | **`0.9667`** / **`0.9500`** / `0.8917` (`u_shape`: **`0.9583`** / `0.9417` / `0.8833`) | **9/9 PASS (`#2` overall under `auto_syntax`, `5,841.3 s`; `8/9 PASS` pure `u_shape`, `5,759.6 s`)** · new #1 `l23q8` `sym_f1` & #1 9/9 `bf16` `sym_f1` (`Suite 1`: `arm2/arm3/arm4` `0/50` DiD & `0/50` forged leaks on both `same_dist` & `ood_format`, `passed_p57=True`); `auto_syntax` per-domain `l23q8`: `formal 0.4014/0.4268/1.00`, `git 0.3505/0.3912/0.95`, `lme 0.1698/0.90`, `mab 0.3047/0.95`, `persona 0.3249/1.00`, `swe 0.2060/0.3266/1.00` |
| **`w14b_a100_ckpt50`** (`step 50` of `w14b_a100`, `adapter_sha256=38782d0e…`) | A100 40G | `auto_syntax` / `u_shape` | **`l23q8_restq4`** / **`bf16`** / `RAG` | **`0.3149`** / **`0.3159`** / `0.2755` (`u_shape`: **`0.2775`** / `0.2673` / `0.2086`) | **`0.3207`** / **`0.3179`** / `0.2866` (`u_shape`: **`0.3207`** / `0.3179` / `0.2637`) | **`0.9667`** / **`0.9667`** / `0.8833` (`u_shape`: **`0.9583`** / `0.9583` / `0.8833`) | **9/9 PASS (`#2` overall under `auto_syntax`, `5,850.1 s`, live NPU verified; `8/9 PASS` pure `u_shape`, `5,821.5 s`, `#2` zero-router!)** · new #1 `l23q8` & `bf16` `sym_f1` (`Suite 1`: `0/50` DiD & forged leaks on both splits, `passed_p57=True`); `auto_syntax` per-domain `l23q8`: `formal 0.3961/0.4233/1.00`, `git 0.3728/0.3911/0.95`, `lme 0.1671/0.85`, `mab 0.3053/1.00`, `persona 0.3111/1.00`, `swe 0.2060/0.3266/1.00` |
| `w14c_g4_2_ckpt50` (`step 50` of `w14c_g4_2`, `p=0.75, sym_w=4.0`) | A100 40G | `u_shape` (`120/120` FINAL) | `bf16` / `l23q8_restq4` / `RAG` | `0.2611` / `0.2570` / `0.2157` | `0.3080` / `0.3219` / `0.2593` | `0.9167` / `0.9417` / `0.8500` | **FAIL `u_shape`** (`5,742.6 s`, `gencap 36/40`, `Suite 1 0/50`; `git_ev sym=0.2468`, `swe sym=0.1331`, `lme abs=0.75`) · confirms `p=0.75` over-push |
| `W15C_peak` (`u_shape p=0.60, sym_w=3.8, lr=3.0e-6, 60s` from `W10B_G4`) | A100 80G | `u_shape` (`120/120` FINAL) | **`l23q8_restq4`** / `bf16` / `RAG` | `0.2605` / `0.2374` / `0.2145` | **`0.3233`** / `0.3059` / `0.2516` | **`0.9583`** / `0.9500` / `0.8917` | **8/9 PASS** (`6,243.5 s`, `gencap 36/40`, `Suite 1 0/50`; `formal 0.3987/0.4274/1.00`, **`git_ev sym=0.2468`**, `swe sym=0.1456`) · shared slot-0 distractor wall; `ckpt40` skipped |
| `W15C_peak_ckpt50` (`step 50` of `W15C_peak`) | A100 80G | `u_shape` (`120/120` FINAL) | **`l23q8_restq4`** / `bf16` / `RAG` | `0.2614` / `0.2519` / `0.2053` | **`0.3221`** / `0.3124` / `0.2610` | **`0.9500`** / `0.9500` / `0.8750` | **8/9 PASS** (`5,950.6 s`, `gencap 36/40`, `Suite 1 0/50`; **`git_ev sym=0.2468`**, `swe sym=0.1686`) |
| `m_soup_w11a_w14b` (`0.50 W11A_G4 + 0.50 w14b_final`) | A100 40G | `u_shape` (`120/120` FINAL) | **`l23q8_restq4`** / `bf16` / `RAG` | `0.2585` / `0.2438` / `0.2073` | **`0.3221`** / `0.3124` / `0.2629` | **`0.9583`** / `0.9417` / `0.8917` | **8/9 PASS** (`5,783.4 s`, `gencap 36/40`, `Suite 1 0/50`; `formal 0.4076/0.4277/1.00`, **`git_ev sym=0.2468`**, `swe sym=0.1311`) |
| `m_soup_w11a_w14b_ckpt50` (`0.50 W11A_G4 + 0.50 w14b_ckpt50`) | A100 40G | `u_shape` (`120/120` FINAL) | `l23q8_restq4` / `bf16` / `RAG` | `0.2454` / `0.2466` / `0.2053` | `0.3090` / `0.3149` / `0.2620` | **`0.9583`** / **`0.9500`** / `0.8833` | **FAIL `u_shape` (`NO-GO`)** (`gencap 36/40`, `Suite 1 0/50`; `formal 0.3854/0.4203/1.00`, **`git_ev sym=0.2468`**, `swe sym=0.1166`) · confirms cross-`p` linear soups dilute `swe` |
| `W16A_B1_slot0_ul` (`p=0.00 forward`, `--slot0-distractor-ul-weight 0.35`, `--odd-rank-upsample 2`, `sym_w=3.8`, `60s` from `W10B_G4`, `adapter_sha256=3d23a0fc…`) | A100 80G | `u_shape` (`120/120` FINAL) | `l23q8_restq4` / `bf16` / `RAG` | `0.2356` / `0.2392` / `0.2185` | **`0.3158`** / **`0.3165`** / `0.2704` | **`0.9667`** / **`0.9500`** / `0.9000` | **8/9 `ans`/`abs` (`0.3158` / `0.9667`), FAIL `sym_f1`** (`gencap 36/40`, `Suite 1 0/50`; `git_ev sym=0.2468`, `swe sym=0.1320`) · **The failure occurred because** `p=0.00` made slot 0 = retrieval rank 0, so all `351/960` (`36.6%`) UL fires penalized rank-0 symbols (`u_shape` slot 7) instead of rank-1 slot-0 decoys |
| **`W15A`** (`p=0.25, sym_w=3.6, lr=2.5e-6, 60s` from `W10B_G4`) | A100 80G | `auto_syntax` / `u_shape` | **`l23q8_restq4`** / `bf16` / `RAG` | **`0.2990`** / `0.3095` / `0.2693` (`u_shape`: `0.2510` / `0.2542` / `0.1994`) | **`0.3169`** / `0.3133` / `0.2760` (`u_shape`: **`0.3168`** / `0.3136` / `0.2545`) | **`0.9583`** / `0.9500` / `0.8917` (`u_shape`: **`0.9500`** / **`0.9500`** / `0.8917`) | **9/9 PASS (`#5` overall under `auto_syntax`, `5,919.2 s`; `8/9 PASS` pure `u_shape`, `6,008.9 s`)** · `Suite 1`: `arm2/arm3/arm4` `0/50` DiD & `0/50` forged leaks on both splits (`passed_p57=True`); `auto_syntax` per-domain `l23q8`: `formal 0.3782/0.4164/1.00`, `git 0.3372/0.3612/0.95`, `lme 0.1737/0.80`, `mab 0.3052/1.00`, `persona 0.3159/1.00`, `swe 0.2060/0.3289/1.00`; `ckpt50`/`ckpt40` skipped to launch `W15B` |
| `W15B` (`mix_3way p=0.40, sym_w=3.5, lr=2.5e-6, 60s` from `W10B_G4`, `adapter_sha256=92af1f5f…`) | A100 80G | `u_shape` (`120/120` FINAL) | `bf16` / `l23q8_restq4` / `RAG` | `0.2621` / `0.2390` / `0.2022` | `0.3206` / `0.3146` / `0.2563` | `0.9583` / `0.9583` / `0.8917` | **FAIL `u_shape` (`l23q8` `-0.0403 sym` vs `W11A_G4`)** · confirms `mix_3way`'s 20% random-shuffle branch degrades zero-router `l23q8` (`gencap 36/40`, `Suite 1 0/50`); Drive-backed (`backups_w15/a100_w15b_from_w10b/`); `auto_syntax`, `ckpt50`/`ckpt40` evals, and `W15D_mix_peak` skipped to free A100 for `W15C_peak` + `W16A_B1_slot0_ul` |
| `M_H1` (`0.75 W13A_H100 + 0.25 W10B_1`) | H100 | `u_shape` | `bf16` / `l23q8_restq4` | `0.2434` / `0.2413` | `0.3131` / `0.3019` | `0.9750` / `0.9750` | **`NO-GO`** vs `W13A_H100` (`vs RAG 0.1974/0.2635/0.9083`; `Suite 1 0/50`) |
| `M_H2` (`0.75 W13A_H100 + 0.25 W13A_CKPT30`) | H100 | `u_shape` | `bf16` / `l23q8_restq4` | `0.2436` / `0.2579` | `0.3130` / `0.3066` | `0.9583` / `0.9500` | **`NO-GO`** vs `W13A_H100` / `W11A_G4` (`vs RAG 0.1988/0.2626/0.9000`; `Suite 1 0/50`) |

### Packing, inference and answer matching before the Wu judge

#### Step 50 of W14B with attention sculpting

| Arm (`u_shape`, `n=120`) | `sym_f1` (`n=56`) | `ans_f1` (`n=120`) | `abs` (`n=120`) | `inv` | `mal` | Paired Bootstrap vs `RAG` (`n_boot=10,000`, `seed=42`) |
|---|---:|---:|---:|---:|---:|---|
| **`locked_arm5_mongrel_kv_fa_5_11_17_23_l23q8_restq4`** (`5,632.06 B/tok`) | **`0.3307`** *(within-run RECORD!)* | **`0.3231`** | **`0.9583`** | **`0.0000`** | **`0.0000`** | **ALL 3 `p < 0.05`:** `sym +0.1221 [+0.0436, +0.2070] (p=0.0109)`, `ans +0.0655 [+0.0214, +0.1122] (p=0.0070)`, `abs +0.0750 [+0.0083, +0.1417] (p=0.0480, McNemar p=0.0490 [4/13])` |
| **`locked_arm2_mongrel_kv_fa_5_11_17_23_bf16`** & **`locked_arm4_dual_channel`** | **`0.3138`** | **`0.3256`** | **`0.9583`** | **`0.0000`** | **`0.0000`** | **ALL 3 `p < 0.05`:** `sym +0.1052 [+0.0284, +0.1881] (p=0.0240)`, `ans +0.0681 [+0.0262, +0.1133] (p=0.0040)`, `abs +0.0750 [+0.0083, +0.1417] (p=0.0480, McNemar p=0.0490 [4/13])` |
| `locked_arm1_prompt_text_rag` (`u_shape`) | `0.2086` | `0.2575` | `0.8833` | `0.0000` | `0.0000` | Baseline |
| `locked_arm0_mem_off` | `0.0040` | `0.0992` | `0.3000` | `0.0000` | `0.0000` | Negative control (`p=0.0001` on all 3) |

| Live NPU `4,120`-tok `l23q8_restq4` (`23,203,956 B`, exact `3/3` literals across `16/16` runs) | `rag_cold` Wall / TTFT (`ms`) | `kv_warm_strict` Wall / TTFT / `tok/s` | `kv_warm_trusted` Wall / TTFT / `tok/s` | `warm_ttft_speedup` (Ratio) | Wall Speedup | `tpp` / `pld_l2` / `inject_ms` |
|---|---:|---|---|---:|---:|---|
| **`--pld`, `p10b` OFF** | `29,728.10 / 27,200.63` (`14.54 tok/s`) | `1,806.01 ms / 430.82 ms / 24.79` | `1,756.82 ms / 427.46 ms / 24.88` | `0.9843` (`63.63×`) | `16.92×` | `1.941 / 16 / 21.26 ms` |
| **`--pld`, `p10b` ON** (`5` spans, `rank0="59520"`, `shift=1024`) | `29,375.18 / 26,862.41` (`14.60 tok/s`) | **`1,790.46 ms / 423.69 ms / 24.77`** (`-0.02 tok/s` = `~0.03 ms/tok`) | **`1,799.33 ms / 457.47 ms / 24.65`** (`applied=true`) | **`0.9830` (`58.72×`)** (`63.40×` strict) | **`16.33×`** | `1.941 / 16 / 21.29 ms` (strict) |
| **`DFlash k=3 + --pld`, `p10b` OFF** | `29,712.65 / 26,791.82` (`12.45 tok/s`) | `2,079.74 ms / 432.38 ms / 20.39` | `2,071.76 ms / 432.26 ms / 20.16` | `0.9839` (`61.98×`) | `14.34×` | `2.062 / 15 / 21.41 ms` |
| **`DFlash k=3 + --pld`, `p10b` ON** (`5` spans, `rank0="59520"`, `shift=1024`) | `29,732.32 / 26,818.79` (`12.31 tok/s`) | **`2,030.18 ms / 436.58 ms / 21.77`** | **`1,951.99 ms / 431.76 ms / 21.75`** (`applied=true`) | **`0.9839` (`62.12×`)** | **`15.23×`** | `2.062 / 15 / 21.28 ms` (`~0 ms/step` overhead) |

| Model (`auto_syntax`, `n=120`, `l23q8_restq4`) | `sym_f1` (`n=56`) | `ans_f1` (`n=120`) | `abstention` (`n=120`) | Notes |
|---|---:|---:|---:|---|
| **Frozen Base Bolt E4B (untuned, zero LoRA)** | `0.1462` | `0.1642` | `0.5583` | Raw training-free `fa_5_11_17_23 l23q8_restq4` baseline |
| **`W13A_H100` (`#1` historical deployment)** | **`0.3105`** | **`0.3257`** | **`0.9667`** | **Exact LoRA lift: `+0.1643 sym (2.12×)`, `+0.1615 ans (1.98×)`, `+0.4084 abs`** |

| Run / Adapter | Mode / Preset | `sym_f1` (`n=56`) | `ans_f1` (`n=120`) | `abs` (`n=120`) | Paired Bootstrap vs Same-Adapter `RAG` (`n_boot=10,000`) / Notes |
|---|---|---:|---:|---:|---|
| **`w14b_a100_ckpt50 + p10b`** (`#1` zero-router) | `l23q8` / `bf16` | **`0.3307`** / **`0.3138`** | **`0.3231`** / **`0.3256`** | **`0.9583`** / **`0.9583`** | **ALL 3 `p < 0.05` on BOTH arms** (`l23q8`: `sym p=0.0109, ans p=0.0070, abs p=0.0480 / McNemar 0.0490`; live Zhouyi V3 NPU 9/9 PASS) |
| **`W18A + p10b`** (A100, `5b5619a8`) | **`bf16`** / **`l23q8`** | **`0.3236`** / **`0.3282`** | **`0.3238`** / **`0.3221`** | **`0.9583`** / **`0.9500`** | **ALL 3 `p < 0.05` on `bf16`** (`Δsym +0.1279 p=0.0114`, `Δans +0.0723 p=0.0027`, `Δabs +0.0750 p=0.0480 / McNemar 0.0490`, new within-run `git=0.5098`); `l23q8`: `Δsym +0.1325 p=0.0072`, `Δans +0.0706 p=0.0026`, `Δabs +0.0667 p=0.0767` (vs `RAG 0.1957/0.2516/0.8833`) |
| **`W16B + p10c`** (`RTX PRO 6000`, `547f5e99`, `3,024.3 s`) | **`l23q8`** / `bf16` | **`0.3162`** / `0.3074` | **`0.3166`** / `0.3076` | **`0.9667`** / **`0.9667`** | `l23q8`: **`Δsym +0.1068 p=0.0207`**, **`Δans +0.0534 p=0.0171`**, `Δabs +0.0667 p=0.0588 / McNemar 0.0574 [3/11]` (vs `RAG 0.2094/0.2632/0.9000`; `git=0.5010, swe=0.1807, lme_abs=0.90`) |
| **`W18A` Standalone (Pure Weights, ZERO `p10b`)** | `l23q8` / `bf16` | `0.2615` / `0.2597` | **`0.3227`** / **`0.3210`** | **`0.9583`** / **`0.9583`** | `l23q8` vs `RAG`: `Δsym +0.0659 p=0.0762`, **`Δans +0.0711 p=0.0007`**, **`Δabs +0.0750 p=0.0480 / McNemar 0.0490`** (`swe=0.1886, lme_ans=0.2004`, pinned solely by `git=0.2468`) |
| `s62_w13a_h100_p10b` (`S62` screen, `9m15s`) | `l23q8` (`n=63`) | **`0.3089`** | **`0.3283`** | **`0.9524`** | `git=0.4476, swe=0.1679, fp5=0.5188, lme_abs=0.85, lme_ans=0.1288` |

#### Answer overlap on LongMemEval-S (distinct from Wu25 accuracy)

| Model (`LongMemEval-S n=500`) | Arm | `non_abs_ans_f1` | `EM` | `contains_gold` | `false_abstain` | Notes / Paired Bootstrap |
|---|---|---:|---:|---:|---:|---|
| **`W19F` `adapter_final`** (`26d2df7a`, pure weights, `u_shape`, `ret_hit=0.9638`) | **`mongrel_kv_l23q8_restq4`** / `prompt_text_rag` | `0.2387` / `0.2420` | `–` / `0.0723` | **`0.3106`** / `0.2957` | **`0.0043`** / `0.0064` | **100% pure weights ZERO `p10b`:** `Δf1 -0.0033 [-0.0246,+0.0182] p=0.7759` (parity!), **`Δhit +0.0149 [-0.0149,+0.0447]` (`+1.49pp` over continuous RAG!)**, beats RAG on `multi-session` (`+4.13pp`), `knowledge-update` (`+2.78pp`), `temporal-reasoning`, & `single-session-assistant` |
| **`w14b_ckpt50`** | **`mongrel_kv_l23q8_restq4`** (pure weights) | `0.2163` | `0.0362` | **`0.2851`** | **`0.0021`** (`1/470`) | Vs same-adapter RAG (`0.2269 / 0.0638 / 0.2660 / 0.0043`): `Δf1 -0.0107 p=0.2922` (statistical parity), **`Δhit +0.0191 p=0.2202`**, `mean_kv_build=179.9 ms` |
| **`W16_TextRAG_Only_Ctrl`** | `prompt_text_rag` | **`0.2897`** | `0.1191` | `0.2723` | **`0.0000`** | Cross-adapter bootstrap (`w14b l23q8` vs `W16_Ctrl RAG`, `n=500`): **`contains_gold` `0.2851` vs `0.2723` (`Δ=+0.0128 [-0.0170,+0.0404] p=0.4306`)**, `fa` `0.21%` vs `0.00%` (`p=0.7181`); `f1` gap (`-0.0734 p=0.0002`) driven by verbosity/EM style |
| **`Frozen Base Bolt E4B`** | `prompt_text_rag` / `mongrel_kv_l23q8` | `0.1561` / `0.1455` | `0.0021` / `0.0000` | `0.3489` / `0.3149` | `0.3234` / `0.3745` | Proves massive LoRA lift on public `LongMemEval-S`: `fa` **`37.45% -> 0.21%`**, `f1` **`0.1455 -> 0.2163`** (`abs_rec`: `1.00 / 0.90`) |

| Run (`S62` `l23q8_restq4`, **100% PURE WEIGHTS**, ZERO `p10b`) | Config Highlights (`gencap=36/40`, `Suite 1 = 0 leaks`, `inv=0`, `mal=0`) | `S62 sym` | `S62 ans` | `S62 abs` | `git` | `fp5` | `swe` | `lme_abs / ans` | Key Takeaway |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`W19A` `adapter_final`** (`ab2ce40e`, `1,492 s`) | `w14b_ckpt50`, `lkl=1.0, akl=1.5, 4×, 80s`, w/ concise `4×` | `0.2330` | `0.3028` | **`0.9524`** | **`0.3001`** | `0.1556` | **`0.2136`** | `0.90 / 0.2325` | **First pure-weights `l23q8` to break `git=0.2468`** (`id=25` flipped `0.0->0.80` byte-exact with `p10b`!); caught `--concise-answer-targets` premature-EOS bug on `fp5` |
| **`W19A` `ckpt60`** / `ckpt40` | Step 60 / Step 40 of `W19A` | `0.2427` / `0.2236` | `0.3142` / `0.3211` | **`0.9524`** / `0.9206` | **`0.3477`** / `0.2468` | `0.1556` / `0.3056` | `0.1979` / `0.1969` | `0.90 / 0.2603` / `0.80 / 0.2603` | Proved exact step progression: `fp5` eroded `0.4974->0.3056@40->0.1556@60` while `git` broke through `40->60` |
| **`W19B` `adapter_final`** (`f5571b9e`, `2,436 s`) | `W18A`, `lkl=2.5, akl=3.0, 6×, 80s`, w/ concise `4×` | `0.2210` | `0.3097` | **`0.9524`** | **`0.3471`** | `0.1556` | `0.1538` | `0.90 /` **`0.2752`** | Independently replicated `git=0.3471` + within-run `lme_ans=0.2752` record (same concise-EOS `fp5` drop) |
| **`W19C` `adapter_final`** / `ckpt80` (`a2c82e2c` / `ec8991b4`) | `w14b_ckpt50`, **NO concise**, `anti_eos=0.20`, `lkl=6, akl=4, 8×, qat=0.85, 100s` | `0.2625` / `0.2625` | `0.3232` / `0.3242` | **`0.9524`** / **`0.9524`** | `0.3090` / `0.3090` | **`0.5361`** / **`0.5361`** | `0.1724` / `0.1724` | `0.90 / 0.2007` / `0.90 / 0.2023` | **Completely fixed `fp5` (`0.1556 -> 0.5361`, beating `w14b+p10b`!)**; only 4 `git` items slightly under-dosed (`mean_lkl=0.0152`) |
| **`W19D` `adapter_final`** (`95322946`, `3,051.5 s`, A100) | `W18A`, **NO concise**, `anti_eos=0.20`, `lkl=8, akl=5, 10×, qat=0.85, 100s` | **`0.2809`** | **`0.3381`** | **`0.9365`** (`59/63`) | **`0.3844`** (`+0.1376`!) | **`0.5270`** | `0.1557` | `0.85 / 0.2490` | **PROMOTED TO FULL `120/120` 100% PURE WEIGHTS!** (`S62 abs=0.9365` matches `w14b+p10b` -> projects `~0.315–0.320 sym / ~0.335+ ans / ~0.958 abs`) |

### W19F and W20 precision ablations

| Track & Run | Mode / Hook | `l23q8_restq4` (`sym / ans / abs`) | `bf16` / `arm4` (`sym / ans / abs`) | Paired Bootstrap vs Same-Adapter / Control `RAG` (`10k`) & Status |
|---|---|---:|---:|---|
| **`#1 within-run` Pure-Weights Zero-Router (`W19F` `adapter_final`, `26d2df7a`)** | **100% pure weights** (`u_shape`, ZERO `p10b`, ZERO router) | **`0.3439 / 0.3409 / 0.9750`** *(within-run #1 `sym`, `ans`, & `abs`! `+1.08pp sym / +0.85pp ans` over own `bf16`)* | **`0.3331 / 0.3324 / 0.9750`** *(within-run #1 pure-weights `bf16` ZR! `git=0.4995`)* | **vs own lifted `RAG 0.2776/0.2885/0.9083`:** `Δsym=+0.0663 [+0.0009,+0.1346] p=0.0775`, **`Δans=+0.0525 [+0.0131,+0.0957] p=0.0207`**, **`Δabs=+0.0667 p=0.0418 / McNemar 0.0386 [2/10]`**; **cross-boot vs `W16_Ctrl` `u_shape` RAG `0.2147/0.2873/0.9500`:** **`Δsym=+0.1292 [+0.0566,+0.2103] p=0.0037`**, **`Δans=+0.0536 [+0.0173,+0.0923] p=0.0071`**, `Δabs=+0.0250` (**FULL 600-case `Suite 1` = `0/1,200` DiD + `0/1,200` forged `100%` CERTIFIED PASS**, `LME500 contains_gold=0.3106 [+1.49pp]`, `s62_hdr16=0.3323/0.3430/0.9524`, `long_ctx cos=0.999843`) |
| **`#2` Pure-Weights Zero-Router (`W20A` `adapter_final`, `68911d53`, Two-Pass Full-Doc VJP `40 GB`)** | **100% pure weights** (`u_shape`, ZERO `p10b`, ZERO router) | **`0.3405 / 0.3234 / 0.9667`** *(within-run pure-weights `git=0.5012` & `swe=0.1898`! `+1.93pp sym` over own `bf16`)* | **`0.3212 / 0.3138 / 0.9667`** | **vs own `RAG 0.2304/0.2689/0.9167`:** **`Δsym=+0.1101 [+0.0439,+0.1845] p=0.0078`**, **`Δans=+0.0545 [+0.0135,+0.0977] p=0.0218`**, `Δabs=+0.0500 p=0.1447 (McNemar 3/9)`; **cross-boot vs `W16_Ctrl` RAG:** **`Δsym=+0.1258 [+0.0535,+0.2078] p=0.0044`**, `Δans=+0.0361 p=0.1029` (paired vs `W19F` `l23q8`: `sym` tied `Δ=-0.0034 p=0.8837`; `Suite 1 (50) = 0/50`, `long_ctx cos=0.999839`) |
| **`#3` Pure-Weights Zero-Router (`w19e_ckpt120`, `924d7905`)** | **100% pure weights** (`u_shape`, ZERO `p10b`, ZERO router) | **`0.3234 / 0.3377 / 0.9750`** *(`+1.12pp sym / +0.77pp ans` over own `bf16`)* | **`0.3122 / 0.3300 / 0.9750`** | **95% CI strictly > 0 on ALL 3 vs own `RAG 0.2443/0.2764/0.8833`:** `Δsym=+0.0791 [+0.0016,+0.1563] p=0.0580`, **`Δans=+0.0613 [+0.0215,+0.1029] p=0.0044`**, **`Δabs=+0.0917 [+0.0333,+0.1500] p=0.0133 / McNemar 0.0127 [3/14]`** (`Suite 1 (50) = 0`, `long_ctx cos=0.999824`) |
| **`#4` Pure-Weights Zero-Router (`W19E` `adapter_final`, `a7f1fd61`)** | **100% pure weights** (`u_shape`, ZERO `p10b`, ZERO router) | **`0.3013 / 0.3288 / 0.9750`** | **`0.3296 / 0.3318 / 0.9750`** | **`bf16` ALL 3 `p < 0.05`:** `Δsym=+0.0853 p=0.0366`, `Δans=+0.0611 p=0.0054`, `Δabs=+0.0833 p=0.0231 / McNemar 0.0213 [3/13]`; `l23q8`: `Δsym=+0.0570 p=0.1293`, **`Δans=+0.0581 p=0.0070`**, **`Δabs=+0.0833 p=0.0231`** (`Suite 1 (50) = 0`; `long_ctx cos=0.999785`) |
| `W19D` `adapter_final` (`95322946`, `40 GB` `1792/768`) | **100% pure weights** (`u_shape`, ZERO `p10b`) | **`0.2945 / 0.3262 / 0.9667`** *(QAT `+2.71pp` sym vs `bf16`)* | `0.2674 / 0.3285 / 0.9667` | `l23q8` vs `RAG 0.2442/0.2787/0.9083`: `Δsym=+0.0503 p=0.1694`, **`Δans=+0.0475 p=0.0263`**, `Δabs=+0.0583 p=0.0882` (`fp=0.3806, git=0.3844, swe=0.1557, lme_abs=0.85/ans=0.2490`) |
| **`#1 p10b` Zero-Router (`W13A_H100 + p10b`, `4eae8ebd`)** | `u_shape + p10b` (ZERO query router) | **`0.3375 / 0.3361 / 0.9583`** *(within-run `#1 p10b` record)* | **`0.3357 / 0.3345 / 0.9667`** *(within-run `#1 p10b bf16`!)* | **`bf16` ALL 3 `p < 0.05` vs `RAG 0.2014/0.2616/0.9000`:** `sym p=0.0028, ans p=0.0020, abs p=0.0409 / McNemar 0.0386 [2/10]`; `l23q8`: `sym p=0.0024, ans p=0.0017` (4/4 independent checkpoints passing zero-router 9/9 with `p10b`/`p10c`; `W19F` `l23q8` now surpasses all tracks/arms in 100% pure weights) |
| **`#1` Live-NPU Zero-Router (`w14b_ckpt50 + p10b`, `38782d0e`)** | `u_shape + p10b` (ZERO query router) | **`0.3307 / 0.3231 / 0.9583`** | **`0.3138 / 0.3256 / 0.9583`** | **ALL 3 `p < 0.05` on BOTH arms** (`l23q8`: `sym p=0.0109, ans p=0.0070, abs p=0.0480`); full 600-case `Suite 1 = 0/1,200`; live Zhouyi V3 NPU 9/9 PASS (`0 P0, 0 P1`) |
| `W18A + p10b` (`5b5619a8`) | `u_shape + p10b` | **`0.3282 / 0.3221 / 0.9500`** | **`0.3236 / 0.3238 / 0.9583`** | **`bf16` ALL 3 `p < 0.05`** (`git=0.5098`, `sym p=0.0114, ans p=0.0027, abs p=0.0480`); `l23q8`: `sym p=0.0072, ans p=0.0026` |
| `W16B + p10c` (`547f5e99`) | `u_shape + p10c` | **`0.3162 / 0.3166 / 0.9667`** | `0.3074 / 0.3076 / 0.9667` | `l23q8`: `sym p=0.0207, ans p=0.0171` (`git=0.5010, swe=0.1807, lme_abs=0.90`) |
| **`#1` historical deployment (`W13A_H100`, `4eae8ebd`)** | `auto_syntax` (frozen deterministic router) | **`0.3105 / 0.3257 / 0.9667`** | `0.2856 / 0.3199 / 0.9583` (`0.3276` KV-baselines) | Full 600-case `Suite 1 = 0/1,200`; live Zhouyi V3 NPU 9/9 PASS (`68.06×` TTFT, `24.84` `--pld`) |
| `W16_TextRAG_Only_Ctrl` (`u_shape` / `auto_syntax`) | 100% `--text-rag-only` control | `0.2764 / 0.3287 / 0.9833` (`auto`: `0.3218 / 0.3292 / 0.9833`) | `0.2948 / 0.3256 / 0.9833` (`u_shape`) | `MongrelKV` beats Text RAG on EVERY metric even on a Text-RAG-only adapter (`u_shape` `l23q8` vs `RAG 0.2147/0.2873/0.9500`: `sym p=0.0447, ans p=0.0220`) |
| **Frozen Base Bolt E4B (untuned)** | `auto_syntax` (`l23q8`) | `0.1462 / 0.1642 / 0.5583` | n/a | Proves **`2.12×–2.35×` `sym`**, **`1.98×–2.08×` `ans`**, **`+40.8pp–41.7pp` `abs`** LoRA lift |

| Bolt `W19F` KV Precision Spec (`L23 = Q8/Q8`) | `q_cos` | `early_owners [5,11,17] d_H_p95` | `d_K` | `d_V` | Finding |
|---|---:|---:|---:|---:|---|
| `l23q8_restq4` (`Q4/Q4`) | `0.9125` | `0.0961` | `0.0596` | **`0.0876`** | `V` noise dominates `K` noise |
| `l23q8_k8v4` (`K8/V4`) | `0.9133` | `0.0880` | `0.0051` | **`0.0876`** | Fixing `K` alone barely moves `d_H_p95` (`-8.4%`) |
| **`l23q8_k4v8` (`K4/V8` equal-byte control)** | **`0.9168`** | **`0.0596`** | `0.0596` | **`0.0053`** | **`1.48×` lower `d_H_p95` than `K8/V4`; closes `87%` of `Q4->Q8` `q_cos` gap!** |
| `all_q8` (`Q8/Q8`) | `0.9174` | `0.0073` | `0.0051` | `0.0053` | Upper bound |

#### Qwen4 attention-layer sensitivity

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

### Frozen Qwen4 and Cascade controls and Bolt K/V experiments

| `Qwen4-35B-A3B` Frozen Base `S62 (n=63)` Arm | `sym_f1` | `ans_f1` | `abs` | `inv` | `10,000`-Bootstrap vs `arm2_mhsp_full_state` (`--strict-promotion`) / Notes |
|---|---:|---:|---:|---:|---|
| `arm0_mem_off` | `0.0414` | `0.0969` | `0.4127` | `0.0000` | Zero-memory floor |
| `arm1_prompt_text_rag` | `0.2021` | `0.1589` | `0.6190` | `0.0000` | Continuous prompt RAG (`fp5=0.2500, git=0.2465, swe=0.1336, lme_abs=0.40, mab_ans=0.2468`) |
| **`arm2_mhsp_full_state`** (`0` training steps!) | **`0.1843`** | **`0.1635`** | **`0.6190`** | **`0.0000`** | Beats continuous prompt RAG on `ans` (`+0.46pp`), ties `abs=0.6190` (`fp5=0.3048, git=0.2238, swe=0.1006, lme_abs=0.50, mab_ans=0.4848`) |
| `rec_reset` (30 GDN + Layer-1 PLE zeroed; 10 QSA KV intact) | `0.1103` | `0.1195` | n/a | n/a | **`Δsym=-0.0740 [-0.1475,-0.0111] p=0.0426`**, **`Δans=-0.0440 [-0.0708,-0.0191] p=0.0015`** (drops on every domain: `swe 0.1006->0.0364, fp5 0.3048->0.1714, git 0.2238->0.1514, mab 0.4848->0.3515`) |
| `kv_shuf` (10 QSA KV shuffled; 30 GDN + PLE intact) | `0.0389` | `0.0783` | n/a | n/a | **`Δsym=-0.1454 [-0.2234,-0.0745] p=0.0015`**, **`Δans=-0.0851 [-0.1164,-0.0557] p=0.0001`** (collapses below `mem_off`!) |
| `both_corrupted` (QSA KV shuffled + GDN/PLE zeroed) | `0.0412` | `0.0984` | n/a | n/a | **`Δsym=-0.1431 [-0.2208,-0.0707] p=0.0021`**, **`Δans=-0.0651 [-0.0938,-0.0386] p=0.0001`** (exact `arm0_mem_off` floor `0.0414 / 0.0969`!) |

| Evaluated Trace (`l23q8_restq4`, `120/120`) | CMI `PO=1` (`sym`) vs `PO=0` (`sym`) | 5-Bucket 2-Hop (`b1 [red] / b2 [omit/trunc] / b3 / b4 / b5`) | 2-Hop `sym` Ceiling & Domain Highlights |
|---|---|---|---|
| **`w19e_ckpt120`** (100% pure weights) | `P(A\|T,PO=1)=0.4082` (**`sym=0.4766`**) vs `PO=0=0.2000` (`sym=0.1191`, **`4.0×` gap!**) | `b1=26 (23 red)`, **`b2=24 (6 omit / 18 trunc)`**, `b3=27`, `b4=38`, `b5=3` | `sym 0.3293 -> 0.5579 (+0.2287)`; `swe b2=6 (3/3) -> 0.3857 (cite_prec=0.6667)`; `git b2=8 (0/8)` (**`cite_prec=1.0000`**!) |
| **`W13A_H100 + p10b`** | `P(A\|T,PO=1)=0.3878` (**`sym=0.4951`**) vs `PO=0=0.2333` (`sym=0.1310`) | `b1=28 (22 red)`, **`b2=24 (6/18)`**, `b3=28`, `b4=36`, `b5=2` | `sym 0.3437 -> 0.6005 (+0.2569)`; `swe b2=6 (4/2) -> 0.3929`; `git b2=7 (0/7) -> 0.8652 (cite_prec=0.8750)` |
| `w9a2_f2_r5win3` (local manifest-matched) | `P(A\|T,PO=1)=0.3674` (`sym=0.4025`) vs `PO=0=0.0000` (`sym=0.0208`) | `b1=18 (16 red)`, `b2=29 (7/22)`, `b3=31`, `b4=37`, `b5=3` | `sym 0.2607 -> 0.5321 (+0.2715)`; high `b1` redundant-trigger rate (`16/18`–`23/26`) proves naive truncation-triggered 2-hop requires omission/confidence gating |

| `W19F` 5-Arm K/V Precision Profile (`S62 n=63`, ZERO `p10b`) | `sym_f1` | `ans_f1` | `abs` | `git` | `swe` | `fp5` | `lme_abs` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`all_bf16` (`23:16, 5/11/17:16`)** | **`0.3322`** | **`0.3444`** | `0.9524` | **`0.4995`** | `0.1724` | `0.5361` | `0.90` | Full-precision ceiling |
| **`l23q8_restq4` (`23:8, 5/11/17:4/4`, QAT-matched)** | **`0.3313`** | **`0.3429`** | `0.9524` | **`0.4893`** | **`0.1781`** | `0.5361` | `0.90` | **Matches `all_bf16` at `99.7%` (`-0.0009 sym / -0.0015 ans`) & beats EVERY unmatched higher-precision arm!** |
| `l23q8_k8v4` (`23:8, 5/11/17:8/4`) | `0.3083` | `0.3253` | `0.9524` | `0.4265` | `0.1781` | `0.5361` | `0.90` | `-2.30pp sym` vs QAT-matched `l23q8_restq4` |
| `all_q8` (`23:8, 5/11/17:8/8`) | `0.3020` | `0.3244` | `0.9365` | `0.4169` | `0.1724` | `0.5361` | `0.85` | `-2.93pp sym` & `-1.59pp abs` despite higher bits! |
| `l23q8_k4v8` (`23:8, 5/11/17:4/8`) | `0.2913` | `0.3227` | `0.9524` | `0.3877` | `0.1724` | `0.5361` | `0.90` | `-4.00pp sym` (`-10.16pp git`) unmatched on QAT `Q4/Q4` |

| `W20B` Checkpoint (`S62 n=63`, `l23q8_restq4`, 100% Pure Weights) | `gencap` | `Suite 1 (50)` | `S62 sym` | `S62 ans` | `S62 abs` | `git` | `swe` | `fp5` | `lme_abs / lme_ans` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`W20B` `checkpoint-90`** | `36/40` | `0/50` | **`0.2703`** | **`0.3332`** | **`0.9524`** | `0.3187` | **`0.1907`** *(ties record!)* | `0.4974` | **`0.90` / `0.2634`** *(NEW within-run `lme_ans` RECORD!)* |
| `W20B` `adapter_final` (`step 120`) | `36/40` | `0/50` | `0.2556` | `0.3102` | **`0.9524`** | `0.3187` | `0.1607` | `0.4974` | `0.90` / `0.2022` |

| `Qwen4-35B-A3B` Frozen Base `120/120` (`0` Training Steps, `u_shape`, `10,800 s`) | `sym_f1` | `ans_f1` | `abs` | `inv` | `mal` | Per-Domain / 10k `--strict-promotion` Paired Bootstrap vs RAG |
|---|---:|---:|---:|---:|---:|---|
| `arm0_mem_off` | `0.0790` | `0.1316` | `0.4667` | `0.0000` | `0.0000` | Zero-memory floor |
| `arm1_prompt_text_rag` | `0.2449` | `0.1981` | `0.5917` | `0.0000` | `0.0167` | `fp=0.3341, git=0.2465, swe=0.1336, lme_abs=0.40, mab_ans=0.1665, pers_ans=0.2269` |
| **`arm2_mhsp_full_state`** (`0` training steps!) | **`0.2289`** | **`0.1973`** | **`0.5750`** | **`0.0000`** | `0.0250` | `fp=0.3393, git=0.2238, swe=0.1006, lme_abs=0.50, mab_ans=0.1984, pers_ans=0.2239`; **10k boot vs RAG:** `Δsym=-0.0160 [-0.0466,+0.0119] p=0.3121`, **`Δans=-0.0007 [-0.0118,+0.0141] p=0.9567`** (statistically indistinguishable from full-context Text RAG with ZERO training!), `Δabs=-0.0167 [-0.0750,+0.0333] p=0.7775` |

| Cascade 3 Attn Layer | `q4_dK` | `q4_dV` | `q4_dH` | `k4v8_dH` | `k8v4_dH` | `q8_dH` | Dominance & Equal-Byte Winner |
|---:|---:|---:|---:|---:|---:|---:|---|
| `L5` | `0.0798` | **`0.1129`** | `0.1467` | **`0.0806`** | `0.1133` | `0.00856` | **`V > K` (`1.4×`)** · `K4/V8` wins |
| **`L12`** | **`0.5808`** | `0.0502` | **`0.5871`** | `0.5808` | **`0.0623`** | `0.03372` | **`K >> V` (`11.6×`!)** · **`K8/V4` cuts error `9.4×`!** |
| **`L19`** | **`0.4274`** | `0.0411` | **`0.4348`** | `0.4274` | **`0.0479`** | `0.02270` | **`K >> V` (`10.4×`!)** · **`K8/V4` cuts error `9.1×`!** |
| `L26` | **`0.0850`** | `0.0446` | `0.0989` | `0.0851` | **`0.0450`** | `0.00537` | `K > V` (`1.9×`) · `K8/V4` wins |
| **`L33`** | **`0.2361`** | `0.0582` | **`0.2480`** | `0.2361` | **`0.0603`** | `0.01380` | **`K >> V` (`4.1×`)** · `K8/V4` wins (`4.1×` cut) |
| **`L42`** | **`0.2744`** | `0.0606` | **`0.2843`** | `0.2745` | **`0.0629`** | `0.01585` | **`K >> V` (`4.5×`)** · `K8/V4` wins (`4.5×` cut) |

### W19F hardware and frozen Cascade comparisons

| `W19F` Pure-Weights Mode (`4,120`-tok `l23q8_restq4`, `p10b` OFF) | `kv_warm_trusted` `tok/s` (`strict`) | `ttft` ms (vs `rag_cold`) | `warm_ttft_speedup` | `warm_wall_speedup` (wall ms) | Notes / Telemetry |
|---|---:|---:|---:|---:|---|
| **`--pld`** | **`24.64`** (`24.72`) | **`432.81`** (`29,526.2` wall) | **`0.9839` (`62.06×`)** | **`16.64×`** (`1,774.8 ms`) | `tpp=1.941, pld_l2=16, inj=21.60 ms`; **Gate 8 & 9 PASS!** |
| **`DFlash k=3 + --pld`** (`r1` / `r2`) | **`20.56 / 19.82`** (`19.90 / 20.80`) | **`438.54 / 430.89`** | **`0.9837 / 0.9840` (`61.31× / 62.47×`)** | **`14.59× / 14.23×`** | `tpp=2.062, pld_l2=15, inj=23.70 / 21.27 ms` |
| `plain_m1` | `14.75` | `463.65` (`27,162` RAG TTFT) | `0.9829` (`58.58×`) | `11.01×` (`2,702.8 ms` vs `29,767.8 ms`) | Zero speculation baseline |

| Model (`locked_120_rust_tiered_v1.jsonl`, `u_shape`, `n=120`) | Arm | `sym_f1` (`n=56`) | `ans_f1` (`n=120`) | `abs` (`n=120`) | Delta vs `W20_CleanTextRAG_FromBase` RAG |
|---|---|---:|---:|---:|---|
| **`W20_CleanTextRAG_FromBase`** (`5263bf3d`, `gencap 36/40`) | `arm1_prompt_text_rag` | `0.3289` | `0.3027` | **`0.9833`** | Strong from-base Text-RAG baseline (`git=0.5254, swe=0.1707, fp=0.3229, lme_abs=0.90`; `mem_off 0.0061/0.1007/0.3833`; untrained `bf16 0.2464/0.2416/0.9833`; untrained `l23q8 0.2876/0.2591/0.9833`) |
| **`W19F` `adapter_final`** (100% pure weights, 0 doc prompt tok) | **`mongrel_kv_l23q8_restq4`** | **`0.3439`** | **`0.3409`** | `0.9750` | **`+0.0150 sym (+1.50pp)` & `+0.0382 ans (+3.82pp)` OVER clean-from-base Text RAG!** |
| **`W20A` `adapter_final`** (100% pure weights, 0 doc prompt tok) | **`mongrel_kv_l23q8_restq4`** | **`0.3405`** | **`0.3234`** | `0.9667` | **`+0.0116 sym (+1.16pp)` & `+0.0207 ans (+2.07pp)` OVER clean-from-base Text RAG!** |

| `Cascade-3-30B-A3B` Frozen Base (`0` Training Steps, `u_shape`) | Split | `sym_f1` | `ans_f1` | `abs` | `inv` | Notes / `10k` Paired Bootstrap vs `RAG` |
|---|---|---:|---:|---:|---:|---|
| `arm0_mem_off` | `120/120` | `0.0586` | `0.1166` | `0.7417` | `0.0000` | `git=0.0, swe=0.0202, fp=0.1106, lme_abs=0.35, lme_ans=0.0481` |
| `arm1_prompt_text_rag` | `120/120` | `0.1129` | `0.1264` | `0.8583` | `0.0000` | `git=0.0667, swe=0.0855, fp=0.1471, lme_abs=0.70, lme_ans=0.0553` |
| **`arm2_chsp_full_state`** (`0` steps!) | **`120/120`** | **`0.1057`** | **`0.1336`** | **`0.8417`** | **`0.0000`** | `git=0.0222, swe=0.1019, fp=0.1442, lme_abs=0.70, lme_ans=0.0509, mal=0.0`; **10k boot vs RAG:** `Δsym=-0.0071 [-0.0422,+0.0237] p=0.7153` (parity), **`Δans=+0.0073 [-0.0023,+0.0178] p=0.1823` (above RAG!)**, `Δabs=-0.0167 [-0.0667,+0.0333] p=0.7468` (McNemar `p=0.7539`) |
| `arm2_chsp_full_state` (`S62` baseline) | `S62 (63)` | `0.0822` | `0.1058` | `0.7937` | `0.0000` | Vs `RAG 0.0921/0.1009/0.7937` (`swe=0.1019 > RAG 0.0855`) |
| `control_rec_reset` (23 Mamba-2 zeroed, 6 Attn intact) | `S62 (63)` | **`0.0515`** | `0.1055` | `0.8571` | n/a | **`-37.3%` `sym` vs full CHSP (`swe` drops `10×`: `0.1019 -> 0.0100`!)** |
| `control_kv_shuf` (6 Attn shuffled, 23 Mamba-2 intact) | `S62 (63)` | **`0.0612`** | `0.1025` | `0.7937` | n/a | **`-25.5%` `sym` vs full CHSP (`git 0.0222 -> 0.0`, `swe 0.1019 -> 0.0722`)** |
| `control_both_corrupted` | `S62 (63)` | **`0.0589`** | `0.0961` | `0.8413` | n/a | **`-28.3%` `sym` (`swe 0.1019 -> 0.0314`)** · confirms BOTH channels causally required! |

### Earlier Bolt Wu 2025 controls and external evaluations

| Model :: Arm (`n=500`, `470` non-abs / `30` `_abs`) | Overall Acc | Non-Abs Acc | `_abs` Recall | `_abs` Prec | `_abs` F1 | False-Abst (`n=470`) | `Δ` Overall vs `clean_rag::RAG` (`p` / McNemar `p`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`clean_rag::prompt_text_rag`** *(baseline)* | **43.20%** | **44.89%** | 16.67% | 55.56% | 0.2565 | 0.85% | baseline |
| `base_bolt::prompt_text_rag` | 41.40% | 38.94% | 80.00% | 13.56% | 0.2319 | 32.55% | `-1.80pp` (`p=0.4670` / `0.5006`) |
| **`clean_rag::mongrel_kv_l23q8_restq4`** | **40.60%** | **42.34%** | 13.33% | 40.00% | 0.2000 | 1.28% | **`-2.60pp` (`p=0.2064` / `0.2181`, PARITY!)** (`knowledge-update=52.56%` `#1`!) |
| `w19f::prompt_text_rag` | 38.20% | 37.23% | 53.33% | 21.33% | **0.3047** | 12.55% | `-5.00pp` (`p=0.0130` / `0.0165`) |
| **`w19f::mongrel_kv_l23q8_restq4`** | **37.20%** | **38.09%** | 23.33% | 22.58% | 0.2295 | 5.11% | `-6.00pp [-10.2,-2.0]` (`p=0.0020` / `0.0050`, `39/69`); **beats `w19f::RAG` (`37.23%`), `w16_ctrl::RAG` (`36.60%`), & `base_bolt::l23q8` (`33.62%`, `+4.47pp`) on non-abs** (`single-session-assistant=75.0%`, `knowledge-update=47.4%`) |
| `base_bolt::mongrel_kv_l23q8_restq4` | 36.60% | 33.62% | 83.33% | 12.14% | 0.2119 | 38.51% | `-6.60pp` (`p=0.0060` / `0.0072`) |
| `w16_ctrl::prompt_text_rag` | 35.40% | 36.60% | 16.67% | 14.71% | 0.1563 | 6.17% | `-7.80pp` (`p=0.0004` / `0.00035`) |

| Local `llama-server` Backend (`feat/mongrelkv-v2-sparse-kv`) | `4,120`-tok 3-Literal Recall (4 modes incl. `pos_offset=64`) | 8-Chunk `u_shape` Zero-`p10b` (`[mem:59520]` & `[mem:60504]`) | `mindfall_runtime --llama-server --bench-kv-turn` | Decode Throughput & Invariance |
|---|---|---|---|---|
| **RTX 5080 CUDA (`-ngl 99`, FA on `!v_trans`)** | **3/3 exact** (`handle`, alias, `pos_offset=64`, `inline_b64`) | **`4/4` + `4/4`** (`q_neutral_after == q_neutral` bit-exact) | **`16/16` recall** (`4×4`): `rag_cold` TTFT `359–370 ms` -> `kv_warm` **`106–143 ms`** (**`2.59×–3.39×` TTFT**, **`1.72×–1.91×` wall**) | **`141–145 tok/s`**, `mem_off` **BIT-EXACT**, HTTP `200/400/404/409` + owner `DELETE` -> `404` PASS |
| **RTX 5080 CUDA (`-ngl 99 -fa off`, `v_trans == true`)** | **3/3 exact** (all 4 modes incl. `pos_offset=64`) | **`4/4` + `4/4`** (`q_neutral_after == q_neutral` bit-exact) | *(transposed V-cache path verified)* | **`141 tok/s`**, `mem_off` **BIT-EXACT**, security PASS |
| **Pure CPU (`-ngl 0 -t 16`, Host KV)** | **3/3 exact** (all 4 modes incl. `pos_offset=64`) | **`4/4` + `4/4`** (bit-exact identical text to CUDA!) | **`4/4` recall** (`1×4`): `rag_cold` TTFT `1,634 ms` -> `kv_warm` **`385 ms`** (**`4.24×` TTFT**, **`1.54×` wall**) | `16.4–18.4 tok/s`, `mem_off` **BIT-EXACT**, security PASS |

#### External evaluations of earlier Bolt adapters

| Benchmark (`n=500` unless noted) | Model :: Arm | F1 | EM | Contains-Gold | False-Abstain | Avg Tok | Statistical Note / Paired Bootstrap |
|---|---|---:|---:|---:|---:|---:|---|
| **`HotpotQA (n=500)`** (G4, ALL 3 models DONE) | **`W20_CleanTextRAG_FromBase :: RAG`** | **0.3543** | **16.2%** | 67.6% | **0.4%** | 14.9 | Clean-from-base ceiling |
| `HotpotQA (n=500)` | `W19F :: prompt_text_rag` | 0.2997 | 9.2% | 59.0% | 1.6% | 19.1 | Same-adapter RAG |
| `HotpotQA (n=500)` | **`W19F :: mongrel_kv_l23q8_restq4`** | **0.2756** | **8.4%** | **56.8%** | **0.8%** | 21.9 | **4/4 parity vs own RAG** (`f1 p=0.0986, hit p=0.2762, em p=0.6421, fa p=0.2946`); **`+0.1140 F1 (p=0.0002)` vs Base Bolt RAG** (`0.1616 / 0.0% EM / 7.2% fa`); `-0.0787 (p=0.0002)` vs CleanRAG (`W16B` prose drift) |
| `HotpotQA (n=500)` | `W19F :: mem_off` / `Base Bolt :: RAG` | 0.0205 / 0.1616 | 0.0% / 0.0% | 7.8% / 78.4% | 94.8% / 7.2% | 14.7 / 29.8 | Zero-memory floor & untuned base |
| **`LongBench (n=500, 4×125)`** (`RTX PRO 6000`) | **`W20_CleanTextRAG_FromBase :: RAG`** | **0.2293** | **6.6%** | **37.6%** | 4.8% | 17.4 | Clean-from-base RAG |
| `LongBench (n=500)` | `W19F :: prompt_text_rag` | 0.1892 | 2.8% | 30.8% | 9.6% | 20.5 | `2wikimqa 0.1597, hotpotqa 0.2688, musique 0.0959, qasper 0.2324` |
| `LongBench (n=500)` | **`W19F :: mongrel_kv_l23q8_restq4`** | **0.1758** | **2.6%** | **28.2%** | **2.2%** | n/a | **4/4 parity vs own RAG** (`f1 p=0.1870, hit p=0.1112, em p=0.9107, fa 4.4× lower p=0.0002`); beats RAG on `qasper` (`0.2429 vs 0.2324`) & `2wikimqa` hit (`40.0% vs 39.2%`) |
| `LongBench (n=500)` (`RTX PRO 6000`) | `Base Bolt :: RAG` / `l23q8` / `mem_off` | `0.1242` / `0.1104` / `0.0349` | n/a | `36.6%` / `31.8%` | n/a | n/a | Untuned base baseline (`5,021 s`) confirming LoRA lift (`+0.0654–0.1051 F1`) |
| **`2WikiMultiHopQA (n=500)`** (`RTX PRO 6000`) | **`W20_CleanTextRAG_FromBase :: RAG`** | **0.1986** | **3.8%** | **61.8%** | **3.6%** | 20.0 | Clean-from-base RAG |
| `2WikiMultiHopQA (n=500)` | `W19F :: prompt_text_rag` | 0.1837 | 2.0% | 49.4% | 11.6% | 22.9 | Same-adapter RAG |
| `2WikiMultiHopQA (n=500)` | **`W19F :: mongrel_kv_l23q8_restq4`** | **0.1604** | **0.8%** | **45.8%** | **6.4%** | n/a | Beats RAG on `bridge_comparison` (`0.2101 vs 0.1851, hit 84.4% vs 81.7%`) & `comparison` hit (`84.3% vs 79.3%`); `fa` `1.8×` lower (`p=0.0018`); entire gap is 2-hop `compositional` (`0.0945 vs 0.1507`) |
| **`LoCoMo (n=500; 388 non-abs, 112 adv)`** (`RTX PRO 6000`) | **`W20_CleanTextRAG_FromBase :: RAG`** | **0.3248** | **10.82%** | **24.74%** | **1.55%** | **13.9** | `3×` shorter than `W19F` (`single_hop 0.4229, temporal 0.2679, multi_hop 0.1611, open_domain 0.1342`, `adv abs_rec 3.57%`) |
| `LoCoMo (n=500)` | `W19F :: prompt_text_rag` | 0.1832 | 3.35% | 20.36% | 9.28% | n/a | `adv abs_rec 18.75% (21/112), trap=25.0%` |
| `LoCoMo (n=500)` | **`W19F :: mongrel_kv_l23q8_restq4`** | **0.1684** | **4.38%** | **18.81%** | **2.84%** | n/a | **4/4 non-abs parity vs own RAG** (`f1 p=0.0762, em +1.03pp p=0.3314, hit p=0.3620, fa 3.3× lower p=0.0002`); beats RAG on `multi_hop` (`0.1261 vs 0.1203`) & `temporal` (`0.0992 vs 0.0945`); `adv abs_rec 2.68%` (motivating `W20_OMEGA` Post-`]` Brier) |
| `LoCoMo (n=500)` (`RTX PRO 6000`) | `Base Bolt :: RAG` / `l23q8` / `mem_off` | `0.1867` / `0.1620` / `0.0204` | n/a | `25.0%` / `20.9%` | n/a | n/a | Untuned base (`3,605 s`, `adv abs_rec 30.4% / 42.0%`) |
| **`0`-Overlap `locked_372` (`370/370` FINAL · 3×3 Matrix, `RTX PRO 6000`)** | **`W19F`** (`RAG` vs **`l23q8`** / `BF16`) | `sym 0.2754` vs **`0.3085 (+3.31pp)`** / `0.3041` | `ans 0.2693` vs **`0.2985 (+2.92pp)`** / `0.2932` | `abs 0.8324` vs **`0.9486 (+11.62pp)`** / `0.9514` | `inv=0.0` | n/a | Unseen 0-overlap expansion (`180` symbol-bearing rows; `mem_off 0.0076/0.0777/0.3243`) · `l23q8` decisively beats own RAG on all 3 metrics! |
| `0`-Overlap `locked_372` (`370/370` FINAL) | **`W20_CleanTextRAG_FromBase`** (`RAG` vs `BF16 MKV`) | `sym 0.3293` vs `0.2876` | `ans 0.3019` vs `0.2500` | `abs 0.9919` vs `0.9892` | `inv=0.0` | n/a | Strong clean-from-base ceiling (`mem_off 0.0237/0.0844/0.3757`) |
| `0`-Overlap `locked_372` (`370/370` FINAL) | **`Frozen Base Bolt`** (`RAG` vs `BF16` / `l23q8`) | `sym 0.1803` vs `0.1759` / `0.1689` | `ans 0.1861` vs `0.1409` / `0.1469` | `abs 0.5514` vs `0.5216` / `0.5432` | `inv=0.0` | n/a | Complete 3×3 matrix (`mem_off 0.0748/0.1067/0.8459`); proves **`1.83× sym`, `2.03× ans`, `+40.5pp abs`** LoRA lift on `0`-overlap `locked_372` |

### Prefix allocation, quantization and training stages

| Workload Phase | `tripi@d65c591` Eager (`RssAnon`) | `tripi@b0aa93d` Lazy WRR (`RssAnon`) | Real Anonymous RAM Saved |
|---|---:|---:|---:|
| `S0_idle_boot` | `1,648.53 MiB` | `1,648.76 MiB` | `+0.23 MiB` (identical baseline) |
| `S3` peak (`4×` concurrent ~900-tok burst) | `2,455.69 MiB` | **`1,944.79 MiB`** | **`-510.90 MiB`** (`-67.4%` burst delta) |
| `S4` post-burst idle (`1.5s` settle) | `2,455.69 MiB` | **`1,801.13 MiB`** | **`-654.56 MiB`** (`-143.66 MiB` immediately reclaimed) |
| `S5` peak (`4×` concurrent ~1,600-tok burst) | `2,758.86 MiB` | **`2,068.72 MiB`** | **`-690.14 MiB`** (`-65.0%` burst peak delta) |
| **`S6` post-big idle (`1.5s` settle)** | `2,758.86 MiB` | **`1,929.13 MiB`** | **`-829.73 MiB`** (`VmRSS` also `-212.45 MiB` lower!) |

| Head Dim (`L=4096`) | `F16` Baseline | `K8V4_HAD+sink16` | `HAD4+sink16` | `HAD3+sink16` |
|---|---:|---|---|---|
| **`D=128`** | `1,766.2 µs` (`2.00 MiB`) | **`334.9 µs`** (**`5.27×`**, `2.34×` mem, `cos=0.999954`) | **`354.7 µs`** (**`4.98×`**, `3.26×` mem, `cos=0.999909`) | **`498.5 µs`** (**`3.54×`**, `4.47×` mem, `cos=0.999675`) |
| **`D=256`** | `3,440.1 µs` (`4.00 MiB`) | **`603.9 µs`** (**`5.70×`**, `2.34×` mem, **`cos=0.999998`**) | **`639.8 µs`** (**`5.38×`**, `3.26×` mem, **`cos=0.999998`**) | **`906.9 µs`** (**`3.79×`**, `4.55×` mem, **`cos=0.999997`**) |

| Run / Stage (`l23q8_restq4`, 100% Pure Weights, ZERO `p10b`) | `gencap` | `Suite 1` | `S62` / `locked_120` (`u_shape`) | `HotpotQA-100` (`F1 / EM / hit / FA`) | `LME-100` (`F1 / hit / _abs_rec / FA`) | Key Diagnostic Finding |
|---|---:|---:|---|---|---|---|
| `#9` `V3_GlobalR64_240Step_Pad80` (Stage-1 `priv_kl=6.0`, `240` steps) | `36/40` | `0/50` | `S62 0.2104` | n/a | n/a | **Proved Stage-1 `priv_kl=6.0` caps `S62` (`0.21–0.28`) even at 240 steps** -> use `priv_kl=1.5` or `0.0` (PureCE)! |
| `#7` `V2_PrivKL6_DirectEOS` (`direct_eos=0.35` in Stage 1) | `35/40` | `0/50` | `S62 0.2639` (`ckpt10` `5e-6`) | `0.2715 / · / 63% / –` | `0.2600 / 34.74% / · / 0%` | **Stage-1 `direct_eos=0.35` drops `gencap 36->35/40`** -> keep `direct_eos=0.0` in Stage 1! |
| G4 `v2_dpo25_ckpt10` (100% Clean-From-Base + `9717f4e` DPO) | **`36/40`** | `0/50` | **`locked_120 0.2900/0.2751/0.9833`** (`git=0.5201, swe=0.1398`) | `0.3593 / 18% / 55% / 0%` | `0.3915 / 30.53% (> own RAG) / 20% / 0%` | `9717f4e` Long-Code DPO recovered `gencap 36/40` + `swe` `> Pre-DPO`, strong `git=0.5201` |
| G4 `lc30_ckpt20` (100% Clean-From-Base + `9717f4e` DPO) | **`36/40`** | `0/50` | **`locked_120 0.2939/0.2828/0.9833`** (`fp=0.3835, swe=0.1504`) | `0.4231 / 27% / · / –` | `0.4248 / · / · / 1.05%` | Complementary `fp`/`swe` specialist; `-0.035 sym` shy of CleanRAG `0.3289` |
| `#5` `OSCAR_GlobalR32` + `9717f4e` (`lr=1.5e-5, ref_kl=0.10, final25`) | **`36/40`** | `0/50` | `S62 0.1967 / 0.2468 / 0.9683` | **`0.4766 / 32% / 53% / 1%`** *(4/4 parity vs own DPO RAG!)* | **`0.4282 (> RAG 0.4066) / 28.42% (> RAG) / · / 0%`** | Proved global-only needs **`1.5e-5–2e-5`** LR (`5e-6` under-cooks `4×`), **AND exposed `contains-gold` drop (`65% -> 53%`)!** |
| `#8` `OSCAR_GlobalR64` + `9717f4e` (`lr=1.5e-5, ref_kl=0.10, final25`) | `35/40` | `0/50` | `S62 0.2234 / 0.2565 / 0.9683` | `0.4640 / 31% / 53% / 0%` | **`0.4326 (> RAG) / 28.42% (> RAG) / 60% (p=0.001!) / 1.05%`** | Beats own DPO RAG on ALL 4 `LME-100` metrics, `60%` `_abs` recall (`0.6667` `abs_f1`), same `53%` HP `contains-gold` ceiling |
| G4 `w19f_dpo25_ckpt20` (`W19F` + `9717f4e`, `ratio=0.40, 2e-5`) | `34/40` | `0/50` | `S62 git=0.5628, lme_ans=0.3465` (`fp5/swe` trimmed at 20s) | **`0.5181 / 40% EM`** *(NEW FLEET RECORD, `P(EM\|hit)=85.1%`, `1% FA`)* | **`0.4221 (+6pp > own RAG) / 25.26% / · / 3.16%`** | Shows brevity-only DPO ceiling at 20 steps; motivates **`3004e16` Factual-Repair + False-Abstain-Repair + RPO NLL**! |

</details>
