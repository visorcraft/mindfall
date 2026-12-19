# Mindfall

Native Rust persistent neural memory substrate, controlled retrieval benchmark harness, and offline GPU training suite for coupling LLMs directly with **MongrelDB** (`mongreldb-core 0.70.2`).

## Architecture & Language Boundary

- **100% Rust on MongrelDB (Zero Python / Zero PyO3):** All database schema management, bi-temporal writes/supersessions, `O(log N)` cutoff-aware BM25 sparse encoding, hybrid Dense + Sparse + Recency retrieval, `<mem_query>` / `<mem_write>` / `<mem_supersede>` / `<mem_noop/>` protocol parsing, and runtime execution (`mindfall_runtime` via `TriPiBackend` or feature-gated `llama-ffi`) link directly in-process against `mongreldb-core`.
- **Offline GPU Training Only (`train/`, `data_scripts/`):** Python (`PyTorch` / CUDA) is restricted strictly to offline dataset preparation, contrastive retriever training, Approach 1 LoRA SFT, Approach 2 mid-layer cross-attention fusion, and weight export (`safetensors` / `ONNX` / `GGUF`). Python never imports or connects to MongrelDB.

## Repository Layout

- `src/schema.rs` — 3-table bi-temporal memory schema (`memory_records`, `memory_audit`, `memory_stats`) + gated `memory_edges`.
- `src/store.rs` — `MindfallStore` batched ingest, atomic bi-temporal supersession, and serialized utility stats.
- `src/tokenizer.rs` — Code-aware tokenizer and `O(log N)` lazy-compiled `CutoffBm25Index`.
- `src/protocol.rs` — `<mem_query>` / `<mem_write>` / `<mem_supersede>` / `<mem_noop/>` parser and citation-tagged `<mem_result>` formatter.
- `src/retrieval.rs` — Authorized graph expansion (1-hop/PPR), RaBitQ prototype, and chronological episodic utility EMA.
- `src/runtime.rs`, `src/bin/mindfall_runtime.rs` — Native Rust memory-loop runtime supporting `TriPiBackend` (CLI + HTTP/1.1 with `--mmproj` and `--drafter --drafter-k 3`), `llama-ffi` (`llama.h`), and scripted testing.
- `src/bin/p1_ladder.rs` — Controlled `R0 -> R9` (+ `R7m` MinHash ablation) retrieval benchmark harness with paired bootstrap 95% CIs.
- `tests/` — 10-test P0 correctness suite (`p0_correctness.rs`), protocol, retrieval, and runtime tests (22 tests total).
- `train/` — Offline PyTorch trainers (`train_retriever_150m.py`, `train_approach1_lora.py`, `eval_approach1.py`, `approach2_cross_attn.py`, `memory_protocol.py`, `test_train_suite.py`).
- `data_scripts/` — Commercial-clean, anti-leakage dataset builders and bundle auditor.

## Verified Benchmarks

### Retrieval Ladder (`52,163` chunks, `538` queries, 6 domains, `candidate_k=50`)

| Run | P1 (`bge-small` 384d) nDCG@10 | P2c (`Mindfall-P2c-768d`) nDCG@10 | P2c Hit@10 | P2c Rec@10 | Stale@10 | P2c p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| **R2** (Exact Dense) | 0.441 | **0.500** (`+0.059`) | 0.747 | 0.551 | 0.000 | 2.65 / 3.86 |
| **R3** (Dense HNSW) | 0.415 | **0.467** (`+0.052`) | 0.706 | 0.515 | 0.000 | 1.95 / 64.80 |
| **R6** (Code-Aware Sparse) | 0.493 | 0.493 | 0.786 | 0.570 | 0.000 | 2.00 / 58.72 |
| **R7** (Dense + Sparse RRF) | 0.476 | **0.529** (`+0.053`) | 0.825 | 0.615 | 0.000 | 4.17 / 69.42 |
| **R1** (Normalized Hybrid + Recency) | 0.482 | **0.544** (`+0.062`) | **0.874** | **0.659** | 0.000 | 4.17 / 69.42 |

`Mindfall-P2c-768d` flips hybrid `R7` over code-aware BM25 `R6` by `+0.0363 [+0.0157, +0.0572]` nDCG@10 (1,000 paired bootstrap resamples) while cutting `R7` p95 latency in half (`138.94 -> 69.42 ms`).

### Approach 1 (`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` -> `Q4_K_M.gguf`)
- Language-only LoRA (`vision_tower`, `audio_tower`, `multi_modal_projector` 100% frozen; `enable_thinking=False`; `21,624` `<mem_result>` spans masked to `-100`).
- Closed-loop protocol eval (`n=120` each): `eval_dev_120` `<mem_query>` syntax `99.17%`, mode routing `99.17%`, temporal routing `100.00%`; `eval_locked_120_chat` `<mem_query>` syntax `94.17%`, mode routing `70.00%`, abstention `98.33%`.
- Live Orange Pi 6 Plus (`aarch64` + Zhouyi V3 NPU + Mali-G720) TriPi verification (`TNPU0004` + official NVIDIA `DFlash` `--drafter-k 3` + official `mmproj`): **`0` NPU fallbacks**, **`1.6667` toks/pass** (matching base `1.69`), live `<mem_query>` emission and accurate multimodal vision verified.

### Approach 2 (Mid-Layer Cross-Attention Fusion, Research Follow-On)
- Frozen `7.94B` `Nemotron-3.5-Bolt-E4B` decoder + `42.6M` trainable params at tap layers `14, 28` backed by `Mindfall-P2c-768d`, differentiable top-k query heads + zero-init gated cross-attention (`query_heads_delta_norm=13.71`, `cross_attn_delta_norm=128.29`, `gates={14: 0.0109, 28: 0.0170}`).

## Build & Verify

```bash
# Rust engine & runtime
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy --lib --features llama-ffi -- -D warnings
cargo test

# Offline PyTorch trainer tests
python3 -m py_compile train/*.py data_scripts/*.py
python3 -m unittest discover -s train -p 'test_*.py'
```

## Running with TriPi (`nemotron-bolt-e4b-accel-spec`)

```bash
cargo run --release --bin mindfall_runtime -- \
  --db /path/to/mindfall.db \
  --tripi-cli /path/to/tripi-cli \
  --model /path/to/mindfall-nemotron-bolt-e4b-Q4_K_M.gguf \
  --drafter /path/to/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf \
  --drafter-k 3 \
  --mmproj /path/to/Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf
```
