# Deploying Mindfall on Orange Pi 6 Plus (TriPi ARM64 + Zhouyi V3 NPU)

Mindfall's Approach 1 weights (`mindfall-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf`) and pure-Rust `CandleBertEmbeddingProvider` (`Mindfall-P2c-768d`) run natively on `aarch64` Linux (Orange Pi 6 Plus with CIX P1 Zhouyi V3 NPU + Mali-G720 GPU) with zero Python dependencies.

---

## 1. Preparing the GGUF for TriPi (`squeeze_gguf_2d.py`)

`llama-quantize` pads tensor descriptors to 4D (e.g. `[2560, 10240, 1, 1]`), whereas `tripi-pack-npu` strictly expects squeezed 2D/1D descriptors (`[2560, 10240]`). Before packing for NPU, run:

```bash
python3 train/squeeze_gguf_2d.py \
  mindfall-nemotron-bolt-e4b-Q4_K_M.gguf \
  mindfall-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf
```

This rewrites only the GGUF v3 header metadata while preserving every tensor payload byte-for-bit.

---

## 2. Packing `TNPU0004` on the Orange Pi 6 Plus

Using your TriPi build (`nemotron-bolt-e4b-accel-spec` profile):

```bash
# Pack Q4T NPU weights (~99s on Orange Pi 6 Plus)
/path/to/tripi/build/tripi-pack-npu \
  --mode gemma4-q4t --gsq-clip \
  -m /path/to/mindfall-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf \
  -o /path/to/mindfall-npu-q4t

# Build and validate TNPU0004 graph bundle (74.45 MiB, 29 graphs, 2,476 steps)
/path/to/tripi/build/tripi-build-tnpu \
  --mode gemma4 --split \
  -d /path/to/mindfall-npu-q4t
```

Place NVIDIA's official companion files alongside the model:
- `Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf` (703 MB, lossless DFlash speculative drafter)
- `Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf` (946 MB, vision/multimodal projector, `proj_dim=2560`)

---

## 3. Building `mindfall_runtime` Natively on ARM64

```bash
cargo build --release --bin mindfall_runtime
```

This produces a standalone ~17 MB static Rust binary linking `mongreldb-core 0.70.2`, `candle-transformers` (for `Mindfall-P2c-768d`), and `TriPiBackend` (no Python, no `libonnxruntime.so`).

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
  --model /path/to/mindfall-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf \
  --npu-cache /path/to/mindfall-npu-q4t \
  --drafter /path/to/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf \
  --drafter-k 3 \
  --mmproj /path/to/Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf \
  --repl
```

> **Note on Memory Footprint:** Full concurrent process-tree PSS/RSS and swap measurements across `mindfall_runtime` + `Mindfall-P2c-768d` + `tripi-server`/`tripi-cli` (`TNPU0004` + DFlash + `mmproj`) are pending full-stack Approach 1 v2 verification on Orange Pi 6 Plus.

### OpenAI-Compatible HTTP Proxy (`--serve`)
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
- `POST /v1/chat/completions` (intercepts `<mem_query>`, `<mem_write>`, `<mem_supersede>`, and `<mem_noop/>` transparently mid-stream against MongrelDB)
