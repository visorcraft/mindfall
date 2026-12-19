# Mindfall

Native Rust persistent neural memory substrate, controlled retrieval benchmark harness, and offline GPU training suite for coupling LLMs directly with **MongrelDB** (`mongreldb-core 0.70.3`).

## Key Capabilities

- **100% Rust on MongrelDB (Zero Python / Zero PyO3):** Schema, bi-temporal writes/supersessions, `O(log N)` cutoff-aware BM25 sparse encoding, hybrid Dense + Sparse + Recency retrieval, native `<mem_query>` / `<mem_write>` / `<mem_supersede>` / `<mem_noop/>` protocol execution, and runtime inference orchestration all link directly in-process against crates.io `mongreldb-core = "0.70.3"`.
- **Pure-Rust Neural Embedder (`src/embedder.rs`):** `CandleBertEmbeddingProvider` loads our fine-tuned `Mindfall-P2c-768d` (`model.safetensors` + `tokenizer.json`) statically via `candle-transformers` on both `x86_64` and `aarch64` (Orange Pi 6 Plus) with zero external shared libraries.
- **Incremental Git Repository Sync (`src/ingest.rs`):** `ingest_repo` and `sync_repo` chunk tracked files, skip unchanged chunks (zero re-embedding), atomically `<mem_supersede>` edited chunks, and retire deleted files with zero stale active hits.
- **Unified Runtime (`mindfall_runtime`):** Supports `--embedder-dir` (or `MINDFALL_EMBEDDER_DIR`, failing closed unless `--allow-hash-embedder` is explicitly passed), `--ingest-repo`, `--sync-repo`, `--exec-span`, interactive multi-turn `--repl`, OpenAI-compatible HTTP/1.1 `--serve` (returning clean `final_answer` by default, with `--show-trace` opt-in), `TriPiBackend` (`tripi-cli` & `tripi-server` `/v1/chat/completions` + Step 2+ Gemma4 inline `/v1/completions` continuation with `GET /v1/models` auto-discovery, stop-sequence tag recovery, KV prefix pinning, `DFlash` `--drafter-k 3`, and `--mmproj`), and feature-gated `llama-ffi` (`llama.h`). On `feat/v0.2-reranker-and-v3` (upcoming `v0.2.0`), adds opt-in pure-Rust Stage-2 reranking (`--reranker-dir` with Candle `ms-marco-MiniLM-L-6-v2` or lexical exact-symbol reranking), exact-symbol sidecar boosting (`<mem_query symbols="...">`), write-time deduplication, 2-hop `low_confidence` refinement hints, cooperative prefetch, and atomic idle episodic consolidation (`--consolidate`).
- **Offline GPU Training Suite (`train/`, `data_scripts/`):** Contrastive 768d retriever training (`train_retriever_150m.py`), Approach 1 language-only LoRA SFT + exact-copy symbol weighting (`--symbol-loss-weight`) + Frozen-SFT-Ref RPO ablation (`train_approach1_lora.py`, keeping vision/audio/mmproj 100% frozen), automatic GGUF 4D→2D squeezing for TriPi (`squeeze_gguf_2d.py`), grounded dataset builders (`build_v2_grounded_datasets.py` on `master`; `build_v3_approach1_datasets.py` and `build_v3_counterfactual_dataset.py` on `feat/v0.2-reranker-and-v3`), live-retriever closed-loop eval (`eval_approach1.py`), and Approach 2 mid-layer cross-attention fusion (`approach2_cross_attn.py` v1 → v4).

> **Branch Status:** Latest tagged production release on `master` is **`v0.1.1`** (Approach 1 v2 Clean + live ARM64 `tripi-server`/`--serve`). The `v0.2.0` pure-Rust retrieval stack, Approach 1 v3, Approach 2 v3, and Approach 2 v4 (currently training on Blackwell G4) live on `feat/v0.2-reranker-and-v3`.

## Documentation

- [AGENTS.md](AGENTS.md) — Repository layout, invariants, and verification gates.
- [docs/architecture.md](docs/architecture.md) — End-to-end architecture, 3-table bi-temporal schema, and Approach 1 v3 / Approach 2 v3–v4 design.
- [docs/protocol.md](docs/protocol.md) — Native `<mem_query>` / `<mem_result>` / `<mem_write>` / `<mem_supersede>` / `<mem_noop/>` protocol and `-100` SFT masking specification.
- [docs/benchmarks.md](docs/benchmarks.md) — Verified P0, P1 → P2c retrieval ladder, `v0.2.0` 63.5K retrieval benchmark, Approach 1 v1/v2/v3, live Orange Pi 6 Plus TriPi hardware results, and Approach 2 v1–v4 comparisons.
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

### Approach 2 (Mid-Layer Cross-Attention Fusion over Frozen `7.94B` Decoder)
- **v2 (Single 768d CLS vector, `top_k=8`):** Broke out of v1 bank collapse (`0.0542` live Recall@8 on 63.5K unseen chunks, `0.1207` F1 vs `0.1045` frozen base), but `learned` did not beat `shuffled` (`0.1266` F1).
- **v3 (Multi-Slot Compressed KV `S=16, d_kv=384`, `top_k=4`, `12,288 B/chunk`):** Achieved **`98.0%`** retrieval recall on unseen counterfactual overrides, **`100.0%`** zero-leakage on `retire_b`/`unauthorized`, and **`0.0854` Recall@4** on 63.5K locked chunks at stricter `top_k=4` (vs. v2's `0.0542` Recall@8 at `top_k=8`, `p50=1,732 ms`), though in Suite 2 `learned` (F1 `0.1315`, symbol `0.0408`) still trailed `shuffled` (F1 `0.1480`, symbol `0.0524`) and `oracle` override compliance remained `0.0000` under the narrow `2%`-open scalar gate (`|gate| ≈ 0.02`).
- **v4 (In Progress on Blackwell G4, `feat/v0.2-reranker-and-v3`):** Upgrades to layer-8 token-preserving slots (`S=16`), 3 taps (`14,26,38`), residual-RMS-matched per-channel zero-init gate `[d_model]` with `10×` gate LR (`max_diff = 0.00e+00` at step 0), `--answer-loss-weight 4.0`, and exact divergent-token counterfactual unlikelihood loss. At step `420 / 1,000`, per-channel gates have already opened to `|gate| ≈ 0.091 / 0.161 / 0.122` (`5×`–`8×` wider than v3).

### Live Edge Hardware (`agent-orange` Orange Pi 6 Plus ARM64 + Zhouyi V3 NPU)
- **v2 `TNPU0004` + Official `DFlash` (`--drafter-k 3`) + Official `mmproj`:** Auto-packed in `87.15 s` (`74.45 MiB`, `29` graphs, `2,476` steps); Protocol Test A **`pp=98.82 / dec=14.63 tok/s`** (`tau=1.32`, live `<mem_query>`), Vision Test B **`pp=91.33 / dec=19.60 tok/s`** (`tau=1.66`, accurate scene caption), concurrent `tripi-server` footprint **`Pss=5.08 GiB` / `Rss=5.09 GiB` / `Swap=0 kB`** (`22.1 GiB` RAM available of `31.3 GiB`).
- **Native Rust `mindfall_runtime 0.1.1` (ARM64 release binary, `mongreldb-core 0.70.3`):** Ingested `38` files (`550` chunks) from TriPi docs using pure-Rust `CandleBertEmbeddingProvider` (`Mindfall-P2c-768d`), persisted `<mem_write>` (`id=551`), retrieved `[mem:551]` rank `#1` (`score=0.0469`) across a fresh process restart, and verified live `tripi-server` (`17.68 s` load, `rss=3,771.9 MiB`) in both direct `--tripi-server` (`events=3`, HTTP 200) and OpenAI-compatible `--serve` proxy mode (`mindfall_memory_ops=2`, `10.93 s`, clean `final_answer`, real server `usage` `822 / 93` tokens) with zero Python.

## Weights & Release Assets

- **GitHub Releases (`v0.1.1+`):** Attach standalone `mindfall_runtime-linux-x86_64`, `mindfall_runtime-linux-aarch64`, `mindfall-p2c-768d.tar.gz` (`165 MB` compressed, `model.safetensors` SHA-256 `041b59016ae773f5c6d30d632a0ea182d5ba5b3d410c24eb27a3439ed416771a`), and `SHA256SUMS.txt`.
- **Approach 1 v2 Model GGUF (`v0.1.1`):** `mindfall-v2-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf` (`5.30 GB`, SHA-256 `591ca8c0b57b976567bf8061167938c699b067ad3e54189f58cdd71f5f0891d7`), paired with NVIDIA's official companion files (`Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf` and `Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf`).
- **Approach 1 v3 Model GGUF (upcoming `v0.2.0`):** `mindfall-v3-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf` (`5.30 GB`, `666/666` tensors auto-squeezed to 2D, SHA-256 `b37bd040effa8551cb23847b74415be6687a3ac7c304d5934c4418fc9fb1e284`), drop-in compatible with the same official `DFlash` and `mmproj` companions.
- **Opt-In Stage-2 Reranker (upcoming `v0.2.0`):** `cross-encoder/ms-marco-MiniLM-L-6-v2` (`87 MB`, Apache-2.0), loaded natively in Rust via Candle when `--reranker-dir` is passed.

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
