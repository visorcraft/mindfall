# Mindfall

Native Rust persistent neural memory substrate, controlled retrieval benchmark harness, and offline GPU training suite for coupling LLMs directly with **MongrelDB** (`mongreldb-core 0.70.3`).

## Key Capabilities

- **100% Rust on MongrelDB (Zero Python / Zero PyO3):** Schema, bi-temporal writes/supersessions, `O(log N)` cutoff-aware BM25 sparse encoding, hybrid Dense + Sparse + Recency retrieval, native `<mem_query>` / `<mem_write>` / `<mem_supersede>` / `<mem_noop/>` protocol execution, and runtime inference orchestration all link directly in-process against crates.io `mongreldb-core = "0.70.3"`.
- **Pure-Rust Neural Embedder (`src/embedder.rs`):** `CandleBertEmbeddingProvider` loads our fine-tuned `Mindfall-P2c-768d` (`model.safetensors` + `tokenizer.json`) statically via `candle-transformers` on both `x86_64` and `aarch64` (Orange Pi 6 Plus) with zero external shared libraries.
- **Incremental Git Repository Sync (`src/ingest.rs`):** `ingest_repo` and `sync_repo` chunk tracked files, skip unchanged chunks (zero re-embedding), atomically `<mem_supersede>` edited chunks, and retire deleted files with zero stale active hits.
- **Unified Runtime (`mindfall_runtime`):** Supports `--embedder-dir` (or `MINDFALL_EMBEDDER_DIR`, failing closed unless `--allow-hash-embedder` is explicitly passed), `--ingest-repo`, `--sync-repo`, `--exec-span`, interactive multi-turn `--repl`, OpenAI-compatible HTTP/1.1 `--serve` (returning clean `final_answer` by default, with `--show-trace` opt-in), `TriPiBackend` (`tripi-cli` & `tripi-server` `/v1/chat/completions` with `GET /v1/models` auto-discovery, `DFlash` `--drafter-k 3`, and `--mmproj`), and feature-gated `llama-ffi` (`llama.h`).
- **Offline GPU Training Suite (`train/`, `data_scripts/`):** Contrastive 768d retriever training (`train_retriever_150m.py`), Approach 1 language-only LoRA SFT + DPO alignment (`train_approach1_lora.py`, keeping vision/audio/mmproj 100% frozen), automatic GGUF 4D→2D squeezing for TriPi (`squeeze_gguf_2d.py`), grounded v2 dataset construction (`build_v2_grounded_datasets.py`), live-retriever closed-loop eval (`eval_approach1.py`), and Approach 2 mid-layer cross-attention fusion (`approach2_cross_attn.py`).

## Documentation

- [AGENTS.md](AGENTS.md) — Repository layout, invariants, and verification gates.
- [docs/architecture.md](docs/architecture.md) — End-to-end architecture, 3-table bi-temporal schema, Approach 1 & Approach 2 design, and v3 roadmap.
- [docs/protocol.md](docs/protocol.md) — Native `<mem_query>` / `<mem_result>` / `<mem_write>` / `<mem_supersede>` / `<mem_noop/>` protocol and `-100` SFT masking specification.
- [docs/benchmarks.md](docs/benchmarks.md) — Verified P0, P1 → P2c retrieval ladder, Approach 1 v1/v2, live Orange Pi 6 Plus TriPi hardware results, and Approach 2 comparisons.
- [docs/deployment-tripi.md](docs/deployment-tripi.md) — Packing `TNPU0004` and running `mindfall_runtime` + TriPi (`DFlash` + `mmproj`) natively on ARM64 / Zhouyi V3 NPU.

## Headline Verified Benchmarks

### Retrieval Ladder (`52,163` chunks, `538` queries, 6 domains, `candidate_k=50`)

| Run | P1 (`bge-small` 384d) nDCG@10 | P2c (`Mindfall-P2c-768d`) nDCG@10 | P2c Hit@10 | P2c Rec@10 | Stale@10 | P2c p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| **R2** (Exact Dense) | 0.441 | **0.500** (`+0.059`) | 0.747 | 0.551 | **0.000** | 2.65 / 3.86 |
| **R3** (Dense HNSW) | 0.415 | **0.467** (`+0.052`) | 0.706 | 0.515 | **0.000** | 1.95 / 64.80 |
| **R6** (Code-Aware Sparse) | 0.493 | 0.493 | 0.786 | 0.570 | **0.000** | 2.00 / 58.72 |
| **R7** (Dense + Sparse RRF) | 0.476 | **0.529** (`+0.053`) | 0.825 | 0.615 | **0.000** | 4.17 / 69.42 |
| **R1** (Normalized Hybrid + Recency) | 0.482 | **0.544** (`+0.062`) | **0.874** | **0.659** | **0.000** | 4.17 / 69.42 |

### Approach 1 v2 Clean (`NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` → `Q4_K_M-tripi2d.gguf`, Closed-Loop Eval)

| Metric | v1 (`locked_120_chat`) | **v2 Clean (`locked_120_chat`)** | **v2 Clean (`dev_120`)** |
|---|---:|---:|---:|
| **`<mem_query>` syntax validity** | 0.9417 | **0.9917** `[0.9750, 1.0000]` | **1.0000** |
| **Mode routing accuracy** | 0.7000 | **0.7833** `[0.7083, 0.8500]` | **1.0000** |
| **Citation grounding rate (chronological)** | 0.0000 | **0.9800** (`0.0200` hallucinated) | — |
| **Exact-symbol fidelity (answer-only)** | 0.0605 | **0.2408** (`4.0×` lift) | n/a |
| **Abstention accuracy** | 0.9833 | **0.9833** | **1.0000** |

### Live Edge Hardware (`agent-orange` Orange Pi 6 Plus ARM64 + Zhouyi V3 NPU)
- **v2 `TNPU0004` + Official `DFlash` (`--drafter-k 3`) + Official `mmproj`:** Auto-packed in `87.15 s` (`74.45 MiB`, `29` graphs, `2,476` steps); Protocol Test A **`pp=98.82 / dec=14.63 tok/s`** (`tau=1.32`, live `<mem_query>`), Vision Test B **`pp=91.33 / dec=19.60 tok/s`** (`tau=1.66`, accurate scene caption), concurrent `tripi-server` footprint **`Pss=5.08 GiB` / `Rss=5.09 GiB` / `Swap=0 kB`** (`22.1 GiB` RAM available of `31.3 GiB`).
- **Native Rust `mindfall_runtime 0.1.1` (ARM64 release binary, `mongreldb-core 0.70.3`):** Ingested `38` files (`550` chunks) from TriPi docs using pure-Rust `CandleBertEmbeddingProvider` (`Mindfall-P2c-768d`), persisted `<mem_write>` (`id=551`), retrieved `[mem:551]` rank `#1` (`score=0.0469`) across a fresh process restart, and verified live `tripi-server` (`17.68 s` load, `rss=3,771.9 MiB`) in both direct `--tripi-server` (`events=3`, HTTP 200) and OpenAI-compatible `--serve` proxy mode (`mindfall_memory_ops=2`, `10.93 s`, clean `final_answer`, real server `usage` `822 / 93` tokens) with zero Python.

## Weights & Release Assets

- **GitHub Releases (`v0.1.1+`):** Attach standalone `mindfall_runtime-linux-x86_64`, `mindfall_runtime-linux-aarch64`, `mindfall-p2c-768d.tar.gz` (`165 MB` compressed, `model.safetensors` SHA-256 `041b59016ae773f5c6d30d632a0ea182d5ba5b3d410c24eb27a3439ed416771a`), and `SHA256SUMS.txt`.
- **Approach 1 v2 Model GGUF:** `mindfall-v2-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf` (`5.30 GB`, SHA-256 `591ca8c0b57b976567bf8061167938c699b067ad3e54189f58cdd71f5f0891d7`), paired with NVIDIA's official companion files (`Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf` and `Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf`).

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
