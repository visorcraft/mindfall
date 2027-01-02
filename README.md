# Mindfall™

Mindfall gives language models persistent, repository-scoped memory in MongrelDB™. The native Rust runtime indexes tracked code, retrieves authorized evidence, handles memory operations and verifies citations. Training and export run offline. You can also use the MCP tools without hosting a model.

## Shipped results and evaluation status

| Model | Frozen, no RAG | Frozen + Text RAG | Trained Text RAG | Compressed state | GenCap with state |
|---|---:|---:|---|---|---:|
| Bolt E4B | 4.20% | 44.80% | `v8/180` 56.20% (`s2v6cf/80` T 54.40%, `W20` 44.00%) | **MongrelKV™ v2 `s2v6cf/80` 48.40%** (`v8/180` FQ 55.60%) | 36/40 |
| Cascade 3-30B-A3B | 5.60% | 35.80% | `v9 / adapter_final` 48.60% | **CHSP 48.00%** (`phi-4` 57.60%) | 37/40 |
| Qwen4-35B-A3B | 5.80% | 56.80% | `v9c/25` 58.00% · `v8/140` 55.60% | **MHSP v2 `student_c2/35` 57.00%** (`phi-4` 62.80%) | 36/40 |

Percentages are clean anonymized (`s01, s02, ...` session IDs; `97.0%` = `456/470` answerable, `97.2%` = `486/500` overall packing recall) official LongMemEval-S Wu 2025 scores over 500 questions, cross-checked with a second `microsoft/phi-4` judge (Bolt `κ = 0.8092`, Qwen4 `C2/35` `κ = 0.842–0.856`, Cascade 3 `κ = 0.777`). See [docs/benchmarks.md](docs/benchmarks.md) for full `T/F/FQ/G/Q` tables, false abstentions, Locked-120, HotpotQA-500, and security checks.

- **Bolt** ships `s2_v8_180_s2v6cf / checkpoint-80` (`r=32/64`, `fa_5_11_17_23`, `l23q8_restq4`) at **48.40%** clean anonymized Wu25 (`49.79%` non-abs, `4.04%` FA; paired Text-RAG `54.40%`), passing 50/50 unseen OOD, 13/13 Suite 1, `64.4%` HotpotQA-500 containment (vs `64.0%` BF16 KV), and 0.3337 / 0.3144 / 0.9917 on Locked-120. Across full-layer vs sparse-global ablations (`v8/180`: `T 56.20% / F 56.60% / FQ 55.60% / G 47.60% / Q 47.20%`; Frozen Base: `T 44.80% / F 44.60% / G 40.40% / Q 40.80%`), `FQ` (all 24 layers quantized) tracks full BF16 within 1.0 pp.
- **Cascade** uses `stage1_text_teacher_v44bal7_v9 / adapter_final` directly with `chsp_k8v4_l5k4v8`, scoring **48.00%** clean anonymized Wu25 (`49.36%` non-abs, `2.55%` FA; `phi-4` `57.60%`) vs `48.60%` Text-RAG (`phi-4` `59.00%`) and +12.20 pp over Frozen Base Text-RAG (`35.80%`). HotpotQA-500 gold containment rose from `65.8%` to `66.8%` vs trained text.
- **Qwen4** ships `qwen4_stage2_mhsp_v2_student_c2 / checkpoint-35` (`mhsp_v2_k4v8_l35q8_rec8`) at **57.00%** clean anonymized Wu25 (`285/500`, `58.09%` non-abs, `2.77%` FA, `36/40` GenCap, `0.2754 / 0.2977 / 0.9833` Locked-120; `phi-4` `62.80%`), beating both its own paired Text-RAG arm (`56.20%`, `phi-4` `62.40%`) and full-40L BF16 MHSP (`56.80%`, `phi-4` `64.00%`) as well as Frozen Base Text-RAG (`56.80%`, `29.15%` FA) and Row-5 GGUF Stage-1 baseline `v8/140` (`55.60%`), alongside its direct Stage-1 parent `v9c/25` (`58.00%`). It passes unseen OOD 50/50 (0 leaks) and Suite 1 100% (0 leaks on `same_dist` + `ood_format`), reaches 73.60% HotpotQA-500 hit vs 72.40% RAG, drops `-80.97%` sym / `-52.47%` ans under Shuffled-V (`-77.27%` / `-55.83%` with GDN reset), and verifies live on CIX P1 (`tripi v2.1.0` Row 6: 1,222.24 ms warm = 63.07× cold RAG, `tg128` 13.76 tok/s, 71.80 MiB page) and `Q4_K_M-tripi2d` GGUF (`4/4` recall, `mem_off_eq: true`).

## Engines

| Model | State on `tripi v2.1.0` | Capture or registration |
|---|---|---|
| Bolt E4B | MongrelKV v2 | `POST /v1/mongrelkv/pages` registers an encoded page |
| Cascade 3-30B-A3B | CHSP v1/v2 | `POST /v1/hybridstate/cascade/capture` with `recurrent_quant` |
| Qwen4-35B-A3B | MHSP v1/v2 | `POST /v1/hybridstate/qwen4/capture` with `moe-q4m --split-e 112` at packing time |

TriPi also supports the E2 v2 prefix cache. The `llama.cpp` branch `feat/mongrelkv-v2-sparse-kv` supports Bolt MongrelKV v2 and hybrid sparse KV plus recurrent-state extraction and injection for CHSP (`nemotron_h_moe`) and MHSP v2 (`qwen4exp`). Stock `llama-server` supports the explicit text workflow below.

On Zhouyi V3 at 4,120 tokens, Bolt recalled 16/16 with zero fallbacks. `--pld` delivered 24.68 tok/s, 62.80× TTFT and 16.57× wall speedup. ARM64 NEON matched both NPU goldens bit-exactly and recalled 4/4 at 215.16× TTFT and 51.87× wall speedup. These speedups compare state reuse with text RAG on each backend.

## Documentation

- [Architecture](docs/architecture.md) covers storage, scope checks and state layout.
- [Protocol](docs/protocol.md) defines memory operations, citations and engine requests.
- [Deployment](docs/deployment-tripi.md) covers GGUF packing and ARM64 verification.
- [Benchmarks](docs/benchmarks.md) separates current results from historical experiments.
- [Roadmap](docs/roadmap.md) tracks shipped capabilities and remaining evaluation work.
- [Training playbook](docs/champion_training_playbook.md), [training data](docs/v44_training_data.md) and [gate guide](docs/gate_optimization_guide.md) cover reproducibility and checkpoint selection.
- [Quantized KL polish](docs/QUANTIZED_KL_POLISH.md) covers offline frozen-bitstream `int4_g32` Scale / RMSNorm KL-distillation polish and binary-safe GGUF/safetensors RMSNorm patching.

## Runtime

- **100% Rust on MongrelDB (Zero Python / Zero PyO3):** Schema, bi-temporal writes/supersessions, `O(log N)` cutoff-aware BM25 sparse encoding, hybrid Dense + Sparse + Recency retrieval, native `<mem_query>` / `<mem_write>` / `<mem_supersede>` / `<mem_retire>` / `<mem_noop/>` protocol execution, and runtime inference orchestration all link directly in-process against `mongreldb-core` `0.72.2`.
- **O(1) Page Catalog v2, Append-Only WAL & Hybrid State Safety (`src/memory_page.rs`, `src/async_page_compile.rs`, `src/runtime.rs`):** `PrefixKvCacheIndex` uses an O(1) page store catalog v2, hot-key candidate cursors, off-lock persistence, restart hydration, idle-grace/min-hits gating, and an append-only XXH3-checksummed delta WAL with bounded near-cap compaction. Default MongrelKV caps are `1 GiB` blob / `4 GiB` decoded (with fail-closed env overrides); hybrid packing removes the hardcoded `limit: 15` ceiling across ranks 14-17, enforces geometry-aware `256 MiB` decoded expanded FP32 caps end-to-end across discovery, capture, restore, and async publish, and supports `qwen35` / `MiniCPM-V-4.7-1B` MHSP with warm resident hybrid leases and manifest-digest lease keys.
- **MHSP v3 Multimodal Memory & TriPi Runtime Hardening (`src/qwen4_state_page.rs`, `src/memory_page.rs`, `src/multimodal_evidence.rs`, `src/runtime.rs`):** Additive MHSP v3 pages (`version=3`, `272 B` header carrying `mrope_delta`, `mrope_sec`, `mm_flags`, `next_image_idx`, and `media_digest`) with direct native v1/v2/v3 upload, zero-allocation payload validation, tenant-isolated LRU resident lease eviction and renewal, atomic `multimodal_evidence` supersession, Arm E catalog binding and suffix-only restore (mirroring the capture system prompt), and BPE token-bounded TriPi char-stream draining with RAII turn-budget guards.
- **Opt-In In-Engine BM25 (`--enable-bm25`, default off):** On MongrelDB 0.71.0, newly created stores maintain a dedicated `memories.bm25_text` column with an `IndexKind::Bm25` index (`idx_mem_bm25`, preserving `FmIndex` on `content` and `Sparse` on `sparse_terms`), and the Rust API exposes `MindfallSearch::bm25_query` + `RetrieverWeights::bm25` (with automatic legacy-store fallback when `has_bm25_index()` is `false`). Live runtime, protocol, and explore retrieval (`RuntimeConfig::use_bm25`, `ProtocolContext::use_bm25`, `ExploreRequest::use_bm25`, `EvidenceCompileRequest::use_bm25`) default to **`false`** to preserve the calibrated 50/50 Dense + Sparse RRF balance and avoid legacy-vs-fresh store ranking drift until calibrated on `mindfall_bench_retrieval` / `p1_ladder`; pass `--enable-bm25` to `mindfall_runtime` (or set `use_bm25: true`) to opt in.
- **Pure-Rust Neural Embedder (`src/embedder.rs`):** `CandleBertEmbeddingProvider` loads our fine-tuned `Mindfall-P2c-768d` (`model.safetensors` + `tokenizer.json`) statically via `candle-transformers` on both `x86_64` and `aarch64` (Orange Pi 6 Plus) with zero external shared libraries.
- **Incremental Git Repository Sync (`src/ingest.rs`, `src/watch.rs`) & Zero-Dep GGUF Contract Verification (`src/gguf_contract.rs`):** `ingest_repo` and `sync_repo` chunk tracked files, skip unchanged chunks (zero re-embedding), atomically `<mem_supersede>` edited chunks, retire deleted files with zero stale active hits, enforce a fail-closed secret-path denylist (`.env*`, private keys, credentials, `.git/`, `.mindfall/`, traversal) + component-wise symlink-escape guard + sanitized `git ls-files` + pre-chunk secret redaction, while `verify_mindfall_gguf_contract()` validates stamped `mindfall.*` GGUF v2/v3 metadata and canonical tensor-payload SHA-256 bit-for-bit against `train/pack_mindfall_gguf.py`.

`mindfall_runtime` connects the model to the store. Loading a GGUF alone leaves memory operations unanswered. For an explicit text loop use a protocol-trained model. For compressed recall provide authorized pages matching the loaded model and tokenizer.

## Getting Started

In shell examples, set `LOOPBACK` to your numeric IPv4 loopback address. Replace example paths with your local artifacts.

### Shared Prerequisites

1. **`mindfall_runtime` binary** · grab a prebuilt binary from GitHub Releases or build from source (`cargo build --release --bin mindfall_runtime`; on ARM64 Orange Pi 6 Plus compile with `RUSTFLAGS="-C target-feature=+fp16"`).
2. **`Mindfall-P2c-768d` embedder** · download `mindfall-p2c-768d.tar.gz` from GitHub Releases and unpack it to `./models/mindfall-p2c-768d/`. *(For quick offline smoke tests only, pass `--allow-hash-embedder` · non-semantic.)*
3. **2D-squeezed GGUF** · `llama-quantize` pads tensor descriptors with trailing `1`s (e.g. `[2560, 10240, 1, 1]`). Mindfall's exported GGUFs are already pre-squeezed via `train/squeeze_gguf_2d.py` (trimming only trailing `1`s in the header while keeping tensor payloads bit-identical), so one file works across CPU, CUDA, Metal, Vulkan, ROCm, and CIX P1 `tripi-pack-npu`.

---

### Getting Started: Approach 2 GGUF (`MongrelKV` with `tripi-server` on CIX P1 / Zhouyi V3 NPU)

#### Step 1 · Verify the Stamped GGUF Contract (Standalone, No DB Needed)

```bash
./target/release/mindfall_runtime \
  --verify-gguf /path/to/mindfall-bolt-s2v6cf-ckpt80-Q4_K_M.gguf
```

Validates stamped `mindfall.*` GGUF v2/v3 metadata and canonical tensor-payload SHA-256 bit-for-bit before loading the model.

#### Step 2 · Index Your Repo into MongrelDB

```bash
./target/release/mindfall_runtime \
  --db ./mindfall.db \
  --embedder-dir ./models/mindfall-p2c-768d \
  --sync-repo /path/to/your/repo \
  --structural
```

Re-running `--sync-repo` skips unchanged chunks (zero re-embedding), bi-temporally supersedes edited chunks, and retires deleted files. Add `--pages-dir ./kv_pages` when re-syncing to automatically invalidate persisted `PrefixKvCacheIndex` entries for mutated memory IDs, or pass `--watch-repo /path/to/your/repo` in Step 4 to keep the DB synchronized live during `--repl`, `--serve`, or `--mcp` (`--watch-interval-ms`, default `500` ms).

#### Step 3 · Pack `TNPU0004` & Start `tripi-server` (CIX P1 / Zhouyi V3 NPU)

TriPi's `gemma4` (`Nemotron-3.5-Bolt-E4B`) engine requires a Zhouyi V3 NPU lease and a packed `TNPU0004` `--npu-cache` bundle. First pack the bundle via `tripi-pack-npu --mode gemma4-q4t --gsq-clip` + `tripi-build-tnpu --mode gemma4 --split --global-win 8192` (see [docs/deployment-tripi.md](docs/deployment-tripi.md) sections 2 and 7), then start `tripi-server` (add `--drafter` + `--drafter-k 3` and `--mmproj` when NVIDIA's official Bolt companion GGUFs are present):

```bash
tripi-server \
  -m /path/to/mindfall-bolt-s2v6cf-ckpt80-Q4_K_M.gguf \
  --npu-cache /path/to/mindfall-bolt-s2v6cf-ckpt80-npu-q4t-w8192 \
  --host ${LOOPBACK:?} \
  --port 8000 \
  --tmax 8192 \
  --max-body-mb 128 \
  --npu-force \
  --eager-npu \
  --threads 7 \
  --mongrelkv-auto-route \
  --pld \
  --drafter /path/to/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf \
  --drafter-k 3 \
  --mmproj /path/to/Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf
```

#### Step 4 · Run `mindfall_runtime` Against `tripi-server`

Use an existing published page store. Repository ingestion indexes text and embeddings. It does not by itself create the matching model's KV pages.


```bash
./target/release/mindfall_runtime \
  --db ./mindfall.db \
  --embedder-dir ./models/mindfall-p2c-768d \
  --tripi-server ${LOOPBACK:?}:8000 \
  --kv-page-dir ./kv_pages \
  --pack-order u_shape \
  --context-window 8192 \
  --verify-answer \
  --watch-repo /path/to/your/repo \
  --repl
```

- `--kv-attn-sculpt` defaults to **`off`** (zero attention-bias hooks and zero query router).
- `--enable-bm25` defaults to **`off`** (`use_bm25: false`), keeping live retrieval on the calibrated Dense + Sparse RRF path; pass `--enable-bm25` to opt in to MongrelDB 0.71.0 in-engine BM25 fusion across runtime turns, `--explore`, `--compile-evidence`, `--exec-span`, `--batch-exec-jsonl`, and `--canary`. Optional tuning flags `--bm25-weight`, `--sparse-weight`, `--bm25-lexical-gate`, `--source-first-pack`, and `--source-first-budget` are also opt-in (defaulting to the baseline path when omitted).
- Standalone `--batch-exec-jsonl` opens existing stores strictly read-only (`MindfallStore::open_existing_read_only`) with snapshot-pinned queries and no on-disk DB mutations.
- Swap `--repl` for `--prompt "Where is trust-ring enforcement implemented? Cite [mem:<id>]."` (one-shot; add `--show-trace` to inspect XML spans) or `--serve ${LOOPBACK:?}:8090` (OpenAI-compatible HTTP proxy, read-only by default; add `--allow-writes --strict-write-intent` to allow writes, and `--api-key <SECRET>` or `MINDFALL_API_KEY` on non-loopback binds).
- Pass `--kv-expected-model-fp`, `--kv-expected-tokenizer-fp`, and `--strict-kv-fingerprints` to require explicit fingerprint pinning on `--kv-page-dir` pages. *(Raw standalone `--kv-page` files without a published sibling `<page_ref>.manifest.json` always fail closed in production turns and are isolated to `--bench-kv-turn`, where `--kv-chunk-spans` / `--kv-chunk-spans-file` can be supplied; published manifest spans cannot be overridden by `--kv-chunk-spans`.)*

### Quick Start: Using Mindfall GGUFs with Stock `llama.cpp` (`llama-server`)

Use the protocol-trained Bolt v4.1 model for this example. Stock `llama-server` with `gemma4` support handles text generation while Mindfall manages retrieval.

#### Step 1 · Index Your Repo into MongrelDB (No LLM Needed)

```bash
./target/release/mindfall_runtime \
  --db ./mindfall.db \
  --embedder-dir ./models/mindfall-p2c-768d \
  --sync-repo /path/to/your/repo \
  --structural
```

#### Step 2 · Start Stock `llama-server` (`llama.cpp`)

```bash
llama-server \
  -m /path/to/mindfall-nemotron-bolt-e4b-v41-Q4_K_M.gguf \
  --host ${LOOPBACK:?} \
  --port 8080 \
  -c 8192 \
  -ngl 99
```

Use `-ngl 0` for CPU-only, or `-ngl 99` for CUDA / Metal / Vulkan / ROCm GPU offload.

#### Step 3 · Run `mindfall_runtime` Pointed at `llama-server`

`--llama-server <HOST:PORT>` auto-discovers `n_ctx` (plus optional `supports_mongrel_kv_*` capabilities) via `GET /props` and the model ID via `GET /v1/models`, sending clean OpenAI-compatible payloads with `cache_prompt: true` (zero TriPi-only fields) against stock `llama-server` while automatically enabling `MongrelKV` v2 page caching (`--kv-page-dir`, `--bench-kv-turn`) when connected to our `MongrelKV`-capable `llama.cpp` fork ([visorcraft/llama.cpp](https://github.com/visorcraft/llama.cpp), branch `feat/mongrelkv-v2-sparse-kv`: `git clone -b feat/mongrelkv-v2-sparse-kv https://github.com/visorcraft/llama.cpp`).

**A. One-shot prompt (`--prompt`)** · add `--show-trace` to inspect the raw `<mem_query>` / `<mem_result>` XML spans:

```bash
./target/release/mindfall_runtime \
  --db ./mindfall.db \
  --embedder-dir ./models/mindfall-p2c-768d \
  --llama-server ${LOOPBACK:?}:8080 \
  --context-window 8192 \
  --verify-answer \
  --prompt "Where is trust-ring enforcement implemented? Cite [mem:<id>]."
```

**B. Interactive multi-turn terminal chat (`--repl`):**

```bash
./target/release/mindfall_runtime \
  --db ./mindfall.db \
  --embedder-dir ./models/mindfall-p2c-768d \
  --llama-server ${LOOPBACK:?}:8080 \
  --context-window 8192 \
  --verify-answer \
  --repl
```

**C. OpenAI-compatible HTTP proxy (`--serve`)** · read-only by default; add `--allow-writes --strict-write-intent` only if you want the model to persist new memories, and `--api-key <SECRET>` (or `MINDFALL_API_KEY`) whenever binding a non-loopback address:

```bash
./target/release/mindfall_runtime \
  --db ./mindfall.db \
  --embedder-dir ./models/mindfall-p2c-768d \
  --llama-server ${LOOPBACK:?}:8080 \
  --context-window 8192 \
  --verify-answer \
  --serve ${LOOPBACK:?}:8090
```

Send any standard OpenAI chat request to `mindfall_runtime` on port `8090` (not directly to `llama-server` on `8080`):

```bash
curl -s http://${LOOPBACK:?}:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "mindfall",
    "messages": [{"role": "user", "content": "What port does our API listen on? Cite [mem:<id>]."}]
  }'
```

**D. MCP server for IDEs / coding agents (`--mcp`)** · exposes `mindfall_explore`, `mindfall_get` (`<mem_load>` exact/active-head retrieval), `mindfall_list_repos`, `mindfall_query`, and `mindfall_write` (behind `--allow-writes`) over stdio JSON-RPC 2.0 directly against MongrelDB (no LLM server needed; add `--watch-repo /path/to/your/repo` for live repo sync):

```bash
./target/release/mindfall_runtime \
  --db ./mindfall.db \
  --embedder-dir ./models/mindfall-p2c-768d \
  --watch-repo /path/to/your/repo \
  --mcp
```

### Alternative Backends

- **In-process `llama.cpp` C FFI (`--features llama-ffi`, single process):** When compiled against `llama.h`/`libllama`, you can skip `llama-server` and run:
  ```bash
  cargo run --release --features llama-ffi --bin mindfall_runtime -- \
    --db ./mindfall.db \
    --embedder-dir ./models/mindfall-p2c-768d \
    --model /path/to/mindfall-nemotron-bolt-e4b-v41-Q4_K_M.gguf \
    --n-ctx 8192 \
    --n-gpu-layers 99 \
    --repl
  ```
  *For most users, running stock `llama-server` + `--llama-server` is simpler to set up and upgrade.*

- **`tripi-cli` (CIX P1 / Zhouyi V3 NPU subprocess mode with `--npu-cache`, `DFlash` + `mmproj`):**
  ```bash
  ./target/release/mindfall_runtime \
    --db ./mindfall.db \
    --embedder-dir ./models/mindfall-p2c-768d \
    --tripi-cli /path/to/tripi-cli \
    --model /path/to/mindfall-nemotron-bolt-e4b-v41-Q4_K_M.gguf \
    --npu-cache /path/to/mindfall-v41-npu-q4t-w8192 \
    --drafter /path/to/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf \
    --drafter-k 3 \
    --mmproj /path/to/Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf \
    --repl
  ```
  *For Approach 2 `MongrelKV` v2 acceleration and warm resident page caching on CIX P1 / Zhouyi V3 NPU, prefer `tripi-server` + `--tripi-server` above (see [docs/deployment-tripi.md](docs/deployment-tripi.md)).*

### Frozen-Bitstream Scale / RMSNorm KL Polish (`train/polish_quantized_kl.py`)

For 4-bit quantized checkpoints (`Q4_K_M`, `IQ4_XS`, `int4_g32`, `MLX-4bit`, and 4-bit MoE/MTP models), `train/polish_quantized_kl.py` recovers BF16 teacher logit fidelity offline without mutating a single bit of the packed quantized weights (enforced via pre/post `bitstream_sha256`). Verified on 42-layer **Bolt-E4B** (`int4_g32`, `1.986 GB` packed bitstream 100% bit-identical, single 16 GB GPU):

- **`rmsnorm_only` (`1.07 MiB` FP16, `0.022%` of Q4 model):** cuts held-out full-vocab KL **`-53.91%`** (`0.49085 → 0.22622`), lifts Top-1 agreement **`+5.93 pp`** (`81.17% → 87.10%`), and patches drop-in via `apply-rmsnorm` into any GGUF (`Q4_K_M`, `IQ4_XS`, etc.) or `.safetensors` file with zero runtime latency cost and zero engine changes.
- **`scale_plus_rmsnorm` (`30.67 MiB` FP16, `0.635%` of Q4 model):** cuts held-out KL **`-60.63%`** (`0.49085 → 0.19325`), lifts Top-1 **`+6.92 pp`** (`81.17% → 88.09%`), generalizes OOD to unseen English Markdown prose (**`-49.78%` KL**, **`+7.14 pp` Top-1**), and preserves `8/8` verbatim needles (consumed by `FrozenInt4Linear` / `verify --model` or external scale-aware `int4_g32` / MLX loaders).

```bash
# 1. Polish offline on strictly disjoint calibration / evaluation splits
python3 train/polish_quantized_kl.py polish \
  --model nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 \
  --mode rmsnorm_only \
  --calib-dir /path/to/calib_corpus \
  --eval-dir /path/to/disjoint_eval_corpus \
  --output-dir ./out/bolt_rmsnorm_polish

# 2. Binary-safely patch GGUF RMSNorm tensors (quantized Q4 blocks stay 100% bit-identical)
python3 train/polish_quantized_kl.py apply-rmsnorm \
  --overlay ./out/bolt_rmsnorm_polish/overlay.safetensors \
  --src ./models/mindfall-bolt-Q4_K_M.gguf \
  --dst ./models/mindfall-bolt-Q4_K_M-polished.gguf

# 3. Verify report + overlay SHA-256 and bitstream immutability
python3 train/polish_quantized_kl.py verify \
  --report ./out/bolt_rmsnorm_polish/polish_report.json
```

See [docs/QUANTIZED_KL_POLISH.md](docs/QUANTIZED_KL_POLISH.md) for full benchmark tables, calibration hygiene, and guidance on when to use (4-bit / MoE / MTP) versus skip (near-lossless FP8 checkpoints).

### Build & Verify from Source

```bash
# Build & verify Rust crate
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo clippy --lib --features llama-ffi -- -D warnings
cargo test

# Offline trainer unit tests
python3 -m py_compile train/*.py data_scripts/*.py
python3 -m unittest discover -s train -p 'test_*.py'
```

## License & Trademarks

- **Source code:** Licensed under the **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE)).
- **Model weights:** Bolt E4B and Cascade 3 model weights/adapters are released under **OpenMDW-1.1** ([`LICENSE-OPENMDW-1.1.txt`](LICENSE-OPENMDW-1.1.txt)) to align with NVIDIA's OpenMDW-1.1 bases (`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` and `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`); Qwen4 model weights/adapters are released under **Apache-2.0** ([`LICENSE-APACHE`](LICENSE-APACHE)) to align with `Qwen/Qwen4-35B-A3B`.
- **Trademarks:** **Mindfall™**, **MongrelKV™**, and **MongrelDB™** are trademarks of VisorCraft. Neither Apache-2.0 nor OpenMDW-1.1 grants trademark rights; see [`TRADEMARKS.md`](TRADEMARKS.md) for permitted uses and guidelines.
