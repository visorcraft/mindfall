# Deploying Mindfall on Orange Pi 6 Plus (TriPi ARM64 + Zhouyi V3 NPU)

Mindfall's Approach 1 v2 (`v0.1.1`: `mindfall-v2-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf`) and Approach 1 v3 (`v0.2.0`: `mindfall-v3-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf`, `+54.6%` exact-symbol fidelity) weights and pure-Rust `CandleBertEmbeddingProvider` (`Mindfall-P2c-768d`) run natively on `aarch64` Linux (Orange Pi 6 Plus with CIX P1 Zhouyi V3 NPU + Mali-G720 GPU) with zero Python dependencies. Both v2 and v3 GGUFs use identical `tripi-pack-npu --mode gemma4-q4t --gsq-clip` packing (`68.14 s` for v3) and remain 100% drop-in compatible with NVIDIA's official `DFlash` drafter and `mmproj` vision projector.

---

## 1. Preparing the GGUF for TriPi (`squeeze_gguf_2d.py`)

`llama-quantize` pads tensor descriptors to 4D (e.g. `[2560, 10240, 1, 1]`), whereas `tripi-pack-npu` strictly expects squeezed 2D/1D descriptors (`[2560, 10240]`).

> **Pre-squeezed exports:** Mindfall's exported `*-tripi2d.gguf` artifacts (both Approach 1 v2 and v3) are **already pre-squeezed during export** and can be passed directly to `tripi-pack-npu` in Section 2. Only run `train/squeeze_gguf_2d.py` below if you are converting a freshly quantized raw `llama-quantize` GGUF yourself:

```bash
python3 train/squeeze_gguf_2d.py \
  mindfall-v2-nemotron-bolt-e4b-Q4_K_M.gguf \
  mindfall-v2-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf
```

This rewrites only the GGUF v3 header metadata while preserving every tensor payload byte-for-bit.

---

## 2. Packing `TNPU0004` on the Orange Pi 6 Plus

Using your TriPi build (`nemotron-bolt-e4b-accel-spec` profile):

```bash
# Pack Q4T NPU weights (~87s on Orange Pi 6 Plus)
/path/to/tripi/build/tripi-pack-npu \
  --mode gemma4-q4t --gsq-clip \
  -m /path/to/mindfall-v2-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf \
  -o /path/to/mindfall-v2-npu-q4t

# Build and validate TNPU0004 graph bundle (74.45 MiB, 29 graphs, 2,476 steps)
/path/to/tripi/build/tripi-build-tnpu \
  --mode gemma4 --split \
  --cache /path/to/mindfall-v2-npu-q4t
```

Place NVIDIA's official companion files alongside the model:
- `Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf` (703 MB, lossless DFlash speculative drafter)
- `Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf` (946 MB, vision/multimodal projector, `proj_dim=2560`)

---

## 3. Building `mindfall_runtime` Natively on ARM64

```bash
cargo build --release --bin mindfall_runtime
```

This produces a standalone ~17 MB static Rust binary linking `mongreldb-core 0.70.3`, `candle-transformers` (for `Mindfall-P2c-768d`), and `TriPiBackend` (no Python, no `libonnxruntime.so`).

---

## 4. Ingesting & Incrementally Syncing a Codebase

```bash
# Initial bulk ingest with Mindfall-P2c-768d (768d CLS + L2 norm)
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --ingest-repo /path/to/your/repo

# Incremental sync after commits/edits (unchanged chunks skipped; edits atomically superseded)
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --sync-repo /path/to/your/repo
```

---

## 5. Running Interactive REPL or OpenAI-Compatible HTTP Proxy

### Interactive Multi-Turn REPL (`--repl`)
```bash
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --tripi-cli /path/to/tripi/build/tripi-cli \
  --model /path/to/mindfall-v2-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf \
  --npu-cache /path/to/mindfall-v2-npu-q4t \
  --drafter /path/to/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf \
  --drafter-k 3 \
  --mmproj /path/to/Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf \
  --repl
```

> **Verified Live Memory Footprint (Orange Pi 6 Plus, 31.3 GiB RAM):** Concurrent `tripi-server` (`TNPU0004` + `DFlash k=3` + `mmproj`) + `mindfall_runtime` (`mongreldb-core 0.70.3` + `Mindfall-P2c-768d`): `tripi-server` **`Pss=5.08 GiB` / `Rss=5.09 GiB` / `Swap=0 kB`** (`22.1 GiB` RAM available), `14.63 tok/s` protocol decode (`pp=98.82 tok/s`), `19.60 tok/s` vision decode (`pp=91.33 tok/s`).

### OpenAI-Compatible HTTP Proxy (`--serve`) & `tripi-server` Integration
`TriPiBackend` defaults to `POST /v1/chat/completions` (`enable_thinking: false`, auto-discovering the served model ID from `GET /v1/models` when `--model` is omitted, and leveraging `tripi-server`'s split-prefix KV checkpointing across mid-stream `<mem_result>` injections). Pass `--tripi-endpoint completions` only if targeting a raw `/v1/completions` server.

```bash
# Start tripi-server on 127.0.0.1:8000 with --npu-cache, --drafter, and --mmproj, then:
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --tripi-server 127.0.0.1:8000 \
  --serve 127.0.0.1:8080
```

Endpoints exposed:
- `GET /health` & `GET /v1/models`
- `POST /v1/chat/completions` (intercepts `<mem_query>`, `<mem_write>`, `<mem_supersede>`, and `<mem_noop/>` transparently mid-stream against MongrelDB and returns clean `final_answer` by default; pass `--show-trace` or `MINDFALL_SHOW_TRACE=1` to include raw XML memory spans)

> **Fail-Closed Embedder Contract:** `mindfall_runtime` requires `--embedder-dir <DIR>` (or `MINDFALL_EMBEDDER_DIR` pointing at an extracted `mindfall-p2c-768d.tar.gz`) so databases are never silently created with incompatible 64d hash vectors. Pass `--allow-hash-embedder` only for offline/synthetic testing.

---

## 6. Opt-In Stage-2 Reranker, Compact Evidence & Idle Consolidation (`v0.2.0+`)

In `v0.2.0+`, `mindfall_runtime` provides opt-in pure-Rust flags (compiled with `+fp16` on ARM64, verified `8/8` `reranker_tests` in `0.18 s` and live `[mem:584]` rank `#1` `score=0.8587` on Orange Pi 6 Plus):

```bash
# Opt-in pure-Rust Candle Stage-2 cross-encoder (Apache-2.0 ms-marco-MiniLM-L-6-v2, 87 MB)
# Left off by default so ordinary queries keep Mindfall-P2c-768d hybrid recall & latency
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --reranker-dir /path/to/ms-marco-MiniLM-L-6-v2 \
  --compact-tokens 120 \
  --tripi-server 127.0.0.1:8000 \
  --serve 127.0.0.1:8080

# Single-transaction atomic idle episodic consolidation
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --consolidate
```
