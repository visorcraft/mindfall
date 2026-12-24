# Deploying Mindfall on Orange Pi 6 Plus (TriPi ARM64 + Zhouyi V3 NPU)

Mindfall's Approach 1 v2 (`v0.1.1`: `mindfall-v2-nemotron-bolt-e4b-Q4_K_M.gguf`), v3 (`v0.2.0`: `mindfall-v3-nemotron-bolt-e4b-Q4_K_M.gguf`, `+54.6%` exact-symbol fidelity), and v4.1 (`v0.3.0`: `mindfall-nemotron-bolt-e4b-v41-Q4_K_M.gguf`) weights and pure-Rust `CandleBertEmbeddingProvider` (`Mindfall-P2c-768d`) run natively on `aarch64` Linux (Orange Pi 6 Plus with CIX P1 Zhouyi V3 NPU + Mali-G720 GPU) with zero Python dependencies. All exported GGUFs use identical `tripi-pack-npu --mode gemma4-q4t --gsq-clip` packing (`--global-win 8192` recommended for uncompacted code retrieval) and remain 100% drop-in compatible with NVIDIA's official `DFlash` drafter and `mmproj` vision projector on **TriPi `v1.11.3`** and **MongrelDB `0.70.4`**.

---

## 1. Preparing the GGUF for TriPi (`squeeze_gguf_2d.py`)

`llama-quantize` pads tensor descriptors to 4D (e.g. `[2560, 10240, 1, 1]`), whereas `tripi-pack-npu` strictly expects squeezed 2D/1D descriptors (`[2560, 10240]`).

> **Pre-squeezed exports:** Mindfall's exported `*.gguf` artifacts (both Approach 1 v2 and v3) are **already pre-squeezed during export** and can be passed directly to `tripi-pack-npu` in Section 2. Only run `train/squeeze_gguf_2d.py` below if you are converting a freshly quantized raw `llama-quantize` GGUF yourself:

```bash
python3 train/squeeze_gguf_2d.py \
  mindfall-v2-nemotron-bolt-e4b-Q4_K_M.gguf \
  mindfall-v2-nemotron-bolt-e4b-Q4_K_M.gguf
```

This rewrites only the GGUF v3 header metadata while preserving every tensor payload byte-for-bit.

---

## 2. Packing `TNPU0004` on the Orange Pi 6 Plus

Using your TriPi build (`nemotron-bolt-e4b-accel-spec` profile):

```bash
# Pack Q4T NPU weights (~87s on Orange Pi 6 Plus)
/path/to/tripi/build/tripi-pack-npu \
  --mode gemma4-q4t --gsq-clip \
  -m /path/to/mindfall-v2-nemotron-bolt-e4b-Q4_K_M.gguf \
  -o /path/to/mindfall-v2-npu-q4t

# Build and validate TNPU0004 graph bundle (74.45 MiB, 29 graphs, 2,476 steps)
# Pass --global-win 8192 (ring=8256 with 64 sinks) for uncompacted code retrieval
/path/to/tripi/build/tripi-build-tnpu \
  --mode gemma4 --split --global-win 8192 \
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

This produces a standalone ~18 MB static Rust binary linking `mongreldb-core 0.70.4`, `candle-transformers` (for `Mindfall-P2c-768d`), and `TriPiBackend` (no Python, no `libonnxruntime.so`). Compile with `RUSTFLAGS="-C target-feature=+fp16"` on ARM64 Orange Pi 6 Plus for optimal CPU embedder/reranker throughput.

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

# Optional declaration-aware structural chunking + memory_edges (P2.1)
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --sync-repo /path/to/your/repo \
  --structural
```

---

## 5. Running Interactive REPL or OpenAI-Compatible HTTP Proxy

### Interactive Multi-Turn REPL (`--repl`)
```bash
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --tripi-cli /path/to/tripi/build/tripi-cli \
  --model /path/to/mindfall-v2-nemotron-bolt-e4b-Q4_K_M.gguf \
  --npu-cache /path/to/mindfall-v2-npu-q4t \
  --drafter /path/to/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf \
  --drafter-k 3 \
  --mmproj /path/to/Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf \
  --repl
```

> **Verified Live Memory Footprint (Orange Pi 6 Plus, 31.3 GiB RAM):** Concurrent `tripi-server` (`TNPU0004` + `DFlash k=3` + `mmproj`) + `mindfall_runtime` (`mongreldb-core 0.70.3` + `Mindfall-P2c-768d`): `tripi-server` **`Pss=5.08 GiB` / `Rss=5.09 GiB` / `Swap=0 kB`** (`22.1 GiB` RAM available), `14.63 tok/s` protocol decode (`pp=98.82 tok/s`), `19.60 tok/s` vision decode (`pp=91.33 tok/s`).

### OpenAI-Compatible HTTP Proxy (`--serve`) & `tripi-server` Integration (`v1.11.3+`)
`TriPiBackend` defaults to `POST /v1/chat/completions` (`enable_thinking: false`), auto-discovers served model IDs and capabilities via `GET /v1/models` and `GET /health` (`effective_context_window`, `has_fused_topk`, `supports_assistant_prefill`), uses official `assistant_prefill` continuation on `/v1/chat/completions` (`WARM == COLD` exact parity; falls back to `/v1/completions` only on older servers), and resets per-turn prompt/continuation state cleanly via `set_chat_history` on warm multi-turn sessions.

> **Quantized embedding & `repeat_penalty` note:** `Q4_K_M` GGUFs quantize `token_embd.weight` as **`Q6_K` (`ggml_type = 14`)**, not `Q4_K`. TriPi `v1.11.3+` provides NEON direct GGUF fused FP32 logits & top-k for `Q8_0 (8)`, `Q4_K (12)`, and `Q6_K (14)` (`8.57 tok/s` at `rp=1.08`, **`12.2×`** faster than non-fused `0.7 tok/s`, and `23.33 tok/s` greedy DFlash). Penalized `M=4` DFlash verify stays opt-in (`TRIPI_G4_PEN_SPEC=1`) because `M=1` fused NEON `Q6_K` top-k is faster with lower TTFT and avoids FP16 near-tie drift.

```bash
# Start tripi-server v1.11.3 on 127.0.0.1:8000 with --npu-cache, --global-win 8192, --drafter, and --mmproj, then:
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --tripi-server 127.0.0.1:8000 \
  --context-window 8192 \
  --repeat-penalty 1.08 \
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

# Run health/isolation canary probes (P1.11; exits non-zero on failure or quarantine)
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --canary-file /path/to/canary_questions.json

# Verify hash-chained turn ledger integrity standalone (P1.3; handle-based check, no embedder required)
# Pass --ledger-hmac-key-env <VAR> with a 64-char hex 32-byte key to verify HMAC head anchors
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --verify-ledger

# Optional runtime safety, attribution, graph, and tool-evidence flags (v0.3.0+)
# On agent-orange, verify /home/thomas/tripi/build/tripi-server reports version >= 1.11.3
# (live-verified at 1.12.0), effective_context_window=8192, has_fused_topk=true, and
# supports_assistant_prefill=true via GET /health.
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --graph-expand \
  --guarded-supersede \
  --verify-answer \
  --ordinal-aliases \
  --record-utility \
  --tripi-server 127.0.0.1:8000 \
  --serve 127.0.0.1:8080

# Archive a tool invocation JSON with secret redaction across body + metadata (P2.13)
# Defaults missing/null trust_level to external_untrusted and inserts all chunks atomically.
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --archive-tool-json /path/to/tool_invocation.json
```

---

## 7. Approach 2 (`MongrelKV` v2) Edge Deployment (`tripi >= 91b7923`)

Deploying trained Approach 2 GGUFs (e.g., `mindfall-a2-champ-Q4_K_M.gguf`) with partial latent KV scopes such as `fa_5_11_17_23` **requires `tripi >= 91b7923` and a rebuilt `.tnpu` bundle** so the persistent `posb` buffer allocates `64` `int32` words (`kv_min_pos[32]` at words `[16..47]`) and `gattn_part_f16` masks out zero-filled non-injected local SWA rings instead of diluting softmax:

```bash
# Rebuild TNPU0004 with tripi >= 91b7923 (legacy 16-word .tnpu bundles fail closed for partial/offset MongrelKV)
/path/to/tripi/build/tripi-build-tnpu \
  --mode gemma4 --split --global-win 8192 \
  --cache /path/to/mindfall-a2-npu-q4t-w8192

# Serve with MongrelKV v2 + DFlash (pass --drafter to enable supports_literal_hints and >=21 tok/s decode)
/path/to/tripi/build/tripi-server \
  -m /path/to/mindfall-a2-champ-Q4_K_M.gguf \
  --npu-cache /path/to/mindfall-a2-npu-q4t-w8192 \
  --drafter /path/to/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf \
  --tmax 8192 --max-body-mb 64 --npu-force --eager-npu --threads 7
```

**Important runtime contracts:**
- **Keep query tokens strictly in `q_ids`:** Never include the question inside `doc_ids` for partial scopes (`fa_5_11_17_23`, `fa_plus_22`), because non-injected local SWA rings only attend to tokens at `[total_pos .. cur_pos]`.
- **Fail-closed legacy check:** Injecting a partial or nonzero-offset `MongrelKV` v2 page against a pre-`91b7923` 16-word `.tnpu` bundle returns an explicit error (`"requires rebuilt .tnpu bundle with per-layer kv_min_pos support"`).
- **Verified live Zhouyi V3 NPU baseline (`91b7923`, without `--drafter`):** `21/21` direct-C `128..4,096`-tok exact `[1,1,1]`, `65/65` HTTP E2E exact `[T,T,T]` (`inline 20/20`, `warm_handle 20/20`, `warm_hints 20/20`, `20/20` cross-tenant `HTTP 404`), and at `4,120` tok **`456.6 ms` TTFT (`66.5×` vs `30,380.6 ms` RAG) / `2,681.1 ms` wall (`12.23×` vs `32,777.9 ms` RAG)**. See [docs/benchmarks.md](benchmarks.md) §5.11 for full tables.
- **Live `tripi v1.16.1` (`MongrelKV` v2 `mixed_v2` + `--mongrelkv-auto-route` + `DFlash k=3`):** At `4,120` tok (`l23q8_restq4`), `kv_cold_strict` runs in `2,191.2 ms` (`15.00×` vs `rag_cold 32,877.4 ms`), `kv_warm_strict` in **`1,963.6 ms` (`16.74×` / `52.6×` TTFT)**, and `kv_warm_trusted` in **`1,948.5 ms` (`16.87×`, `reg = 180.50 ms`)**; `DFlash k=3` live probe hits `pp_tps = 74.82`, `decode_tps = 18.06`, `ttft_ms = 454.42`, `toks_per_pass = 1.625`.
- **`l5_11q8_l17_23q4` (`earlyq8`) `MongrelKV` v2 (`mixed_v2`) edge parity:** Supported identically to `l23q8_restq4` via `MongrelKV` v2 per-layer descriptors (`L5/L11 = int8_g32`, `L17/L23 = int4_g32`, `6,656.06 B/tok`). Live `4,120`-tok Zhouyi V3 NPU (`tripi v1.16.1`, `DFlash k=3`, `--mongrelkv-auto-route`) achieves **`2,161.5 ms` (`15.58×` warm wall / `53.74×` warm TTFT at `572.77 ms`)** with 100% byte-identical exact-answer parity vs `l23q8_restq4` (`2,148.6 ms`, `15.62×` warm wall / `53.32×` warm TTFT at `575.79 ms`); ARM64 `+fp16` `2,048`-tok decode+dequant runs in `6.877 ms` (`9.76 GB/s`, `9.141 ms` total).
- **Layer-23-Q8 `MongrelKV` v2 presets (`tripi v1.16.2` `b62d287`, `4,120` tok, `--max-body-mb 128 --mongrelkv-auto-route`, `b64=0.0 ms`, `ZERO_STRAY_PROCS`):** `l23q8_restq4` (`5,632.06 B/tok`, `23,203,956 B`, ARM64 `9.847 ms` total) with **`--pld --literal-hints`** hits **`1,937.82 ms` warm wall (`16.98×`) / `566.62 ms` TTFT (`0.9814`, `53.81×`) / `24.18 tok/s`** (`kv_warm_strict`: **`24.31 tok/s`**, `pld_acc=16`, `tok/pass=1.941`, clearing `greedy_tps >= 21.0`); `l5_23q8_l11_17q4` (`6,656.06 B/tok`, `27,422,836 B`, ARM64 `9.396 ms` total) hits **`1,898.18 ms` warm wall (`15.42×`) / `571.51 ms` TTFT (`0.9786`, `46.79×`) / `24.92 tok/s`**; `l17_23q8_l5_11q4` (`6,656.06 B/tok`, `27,422,836 B`, ARM64 `12.775 ms` total) hits **`1,867.13 ms` warm wall (`15.61×`) / `535.55 ms` TTFT (`0.9799`, `49.80×`) / `24.83 tok/s`**; `l5_11_23q8_l17q4` (`7,680.06 B/tok`, `31,641,716 B`, ARM64 `9.421 ms` total) hits **`1,890.84 ms` warm wall (`15.29×`) / `562.05 ms` TTFT (`0.9787`, `46.97×`) / `24.88 tok/s`**. All presets achieve 100% exact-answer parity across all 4 modes. See [docs/benchmarks.md](benchmarks.md) §5.22.
- **Production `mindfall_runtime` `MongrelKV` CLI flags (`--prompt`, `--repl`, `--serve`):**
  - `--kv-page <PAGE_FILE>`: stage a single `MongrelKV` v2 page file for automatic fail-closed `ExecutionRoute::LatentKvInjection` (mutually exclusive with `--kv-page-dir`).
  - `--kv-page-dir <DIR>`: attach a `MemoryPageStore` directory for automatic fail-closed `ExecutionRoute::LatentKvInjection`.
  - `--kv-max-decoded-bytes <N>`: override the `MongrelKvPageSession` decoded cache cap in bytes (e.g., to accommodate `4,120`-tok pages).
  - When no valid authorized `MongrelKV` v2 page is available or `/health` reports `supports_mongrel_kv_v2: false`, `MindfallRuntime::run_turn` falls back cleanly to `ExecutionRoute::ExplicitAuditPath`.
- **Live `v0.3.4` ARM64 All-3-Modes + Fail-Closed Zhouyi V3 NPU Smoke (`agent-orange`, `tripi v1.16.1`, `fa4_l5_11q8_l17_23q4.mongrelkv`, `27,422,836` B, `ZERO_STRAY_PROCS`):**

| Mode | Command / Endpoint | Route / Result | Verified Timings & Telemetry |
|---|---|---|---|
| `--prompt` | `--kv-page fa4_l5_11q8_l17_23q4.mongrelkv --kv-max-decoded-bytes 536870912` | `route=LatentKvInjection`, exact answer | `POST /v1/mongrelkv/pages 200` `123.769 ms`, `POST /v1/completions 200` `2,749.119 ms` |
| `--serve` | `POST /v1/chat/completions` (`127.0.0.1:18203`) | `mindfall_execution_route: "LatentKvInjection"`, `mongrel_kv_injected=true`, `used_resident_handle=true` | `dequant=59.71 ms`, `inject=66.72 ms`, `reg=125.32 ms`, `ttft=3,048.66 ms`, `decode_tps=14.34` |
| `--repl` | 1-turn pipe with `--kv-page` | Surfaced `port 9473, authorization token COBALT-XR7729` | `POST /v1/mongrelkv/pages 200` `140.630 ms`, `POST /v1/completions 200` `7,373.053 ms` |
| Negative | Missing file / invalid blob `--kv-page` | Fail-closed `rc=2` (`No such file or directory` / `MongrelKV magic mismatch (expected 4-byte magic)`) | Zero fallback to silent corruption |

- **Per-request `lora_scale` capability gating (`tripi >= 7ab0dab`, `v1.16.1`):** `TriPiBackend` discovers `supports_per_request_lora_scale`, `lora_memory_scale`, and `lora_plain_scale` from `GET /health` and (`with_lora_memory_scale` / `set_lora_memory_scale`) attaches `"lora_scale"` (finite `[0.0, 16.0]`) **only** when `supports_per_request_lora_scale == Some(true)` and memory context is active (`<mem_result>` injected or `MongrelKV` page attached). Gemma-4 `TNPU0003/TNPU0004` fused graphs do not support runtime `--lora` scaling and report `supports_per_request_lora_scale: false`, so `TriPiBackend` omits `"lora_scale"` fail-closed (never triggering HTTP `400`). See [docs/benchmarks.md](benchmarks.md) §5.17–§5.19.
