# Deploying Mindfall™ on ARM64

Use `tripi v2.1.0` for the Zhouyi V3 (Sky1) examples. The Bolt release artifact is `mindfall-bolt-s2v6cf-ckpt80-Q4_K_M.gguf`. Set `LOOPBACK` to your numeric IPv4 loopback address and substitute the paths for your system. Rust handles database access. Only offline conversion needs Python.

## 1. Verify the Bolt export

Run `mindfall_runtime --verify-gguf mindfall-bolt-s2v6cf-ckpt80-Q4_K_M.gguf` before packing. The verified export is 5.33 GB with 1,411 unchanged multimodal tensors. Check for `mongrel_kv_v2`, `fa_5_11_17_23` and `l23q8_restq4`. For fresh `llama-quantize` output, remove padded trailing dimensions before packing. Keep the original quantized file and verify the final stamped artifact.

```bash
python3 train/squeeze_gguf_2d.py raw-Q4_K_M.gguf squeezed-Q4_K_M.gguf
```

## 2. Packing `TNPU0004` on the Orange Pi 6 Plus

Use a new cache directory for this model. Rebuild legacy bundles without per-layer `kv_min_pos` support before using partial or nonzero-offset pages.

```bash
/path/to/tripi/build/tripi-pack-npu \
  --mode gemma4-q4t --gsq-clip \
  -m /path/to/mindfall-bolt-s2v6cf-ckpt80-Q4_K_M.gguf \
  -o /path/to/mindfall-bolt-s2v6cf-ckpt80-npu-q4t-w8192

# Pass --global-win 8192 (ring=8256 with 64 sinks) for uncompacted code retrieval
/path/to/tripi/build/tripi-build-tnpu \
  --mode gemma4 --split --global-win 8192 \
  --cache /path/to/mindfall-bolt-s2v6cf-ckpt80-npu-q4t-w8192
```

Place NVIDIA's official companion files alongside the model:
- `Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf` (703 MB, lossless DFlash speculative drafter)
- `Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf` (946 MB, vision/multimodal projector, `proj_dim=2560`)

---

## 3. Building `mindfall_runtime` Natively on ARM64

```bash
cargo build --release --bin mindfall_runtime
```
Build with `RUSTFLAGS="-C target-feature=+fp16"` on supported ARM64 CPUs.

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
  --model /path/to/mindfall-bolt-s2v6cf-ckpt80-Q4_K_M.gguf \
  --npu-cache /path/to/mindfall-bolt-s2v6cf-ckpt80-npu-q4t-w8192 \
  --drafter /path/to/Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf \
  --drafter-k 3 \
  --mmproj /path/to/Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf \
  --repl
```

### OpenAI-compatible HTTP proxy

`TriPiBackend` defaults to `POST /v1/chat/completions` (`enable_thinking: false`), auto-discovers served model IDs and capabilities via `GET /v1/models` and `GET /health` (`effective_context_window`, `has_fused_topk`, `supports_assistant_prefill`), uses official `assistant_prefill` continuation on `/v1/chat/completions` (`WARM == COLD` exact parity; falls back to `/v1/completions` only on older servers), and resets per-turn prompt/continuation state cleanly via `set_chat_history` on warm multi-turn sessions.
```bash
# Start the engine using the README example before launching the proxy.
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --tripi-server ${LOOPBACK:?}:8000 \
  --context-window 8192 \
  --serve ${LOOPBACK:?}:8080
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
  --tripi-server ${LOOPBACK:?}:8000 \
  --serve ${LOOPBACK:?}:8080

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
# Check the context window and assistant prefill support via GET /health.
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --graph-expand \
  --guarded-supersede \
  --verify-answer \
  --ordinal-aliases \
  --record-utility \
  --tripi-server ${LOOPBACK:?}:8000 \
  --serve ${LOOPBACK:?}:8080

# Archive a tool invocation JSON with secret redaction across body + metadata (P2.13)
# Defaults missing/null trust_level to external_untrusted and inserts all chunks atomically.
./target/release/mindfall_runtime \
  --db /path/to/mindfall.db \
  --embedder-dir /path/to/p2_retriever/final \
  --archive-tool-json /path/to/tool_invocation.json
```

---

## 7. Compressed state

| Model | State on `tripi v2.1.0` | Capture or registration |
|---|---|---|
| Bolt E4B | MongrelKV v2 | `POST /v1/mongrelkv/pages` registers an encoded page |
| Cascade 3-30B-A3B | CHSP v1/v2 | `POST /v1/hybridstate/cascade/capture` with `recurrent_quant` |
| Qwen4-35B-A3B | MHSP v1/v2 | `POST /v1/hybridstate/qwen4/capture` with `moe-q4m --split-e 112` at packing time |

Start the packed Bolt server using the [runtime examples](../README.md). Set `--global-win 8192` at build time and `--tmax 8192` at serve time. Check `GET /health` for `supports_mongrel_kv_v2`. Use `--kv-page-dir` for a published store or `--kv-page` for a single page with its sibling manifest. Bind the page to the correct model, tokenizer and authorized scope. Keep question tokens in `q_ids` and out of `doc_ids`.

Inspect `mindfall_execution_route` and injection telemetry. If no authorized page is available or the engine lacks support, check for `ExplicitAuditPath` before interpreting timing results. A malformed file is an error. For E2 v2 prefix cache tests, measure a cold registration separately from a warm hit and check that a different tenant cannot reuse the handle.

For Cascade use `chsp_k8v4_l5k4v8` and record `recurrent_quant` with the captured state. For Qwen4 use the `moe-q4m` packer with `--split-e 112` and capture MHSP v2 with the [QSA and GDN layout](architecture.md). Restore attention and recurrent state together. The Bolt `gemma4` build commands apply only to Bolt.

## 8. Verify the backend

- On `TNPU0004` with `w8192`, the [checkpoint-80 tests](benchmarks.md) recorded 16/16 recalls at 4,120 tokens with zero fallbacks. Check `mem_off` separately. The `--pld` run used 23.20 MB and delivered 24.68 tok/s, 62.80× TTFT and 16.57× wall speedup.
- On CIX P1 (`tripi v2.1.0` Row 6), Qwen4 Champion `qwen4_stage2_mhsp_v2_student_c2 / checkpoint-35` (`Q4_K_M-tripi2d` GGUF, `4/4` recall, `mem_off_eq: true`) delivered 1,222.24 ms warm TTFT (63.07× faster than cold RAG), `tg128` 13.76 tok/s, and a 71.80 MiB MHSP v2 page.
- For ARM64 NEON use `llama.cpp` branch `feat/mongrelkv-v2-sparse-kv`. Check `GET /props` before enabling pages. Bolt passed NPU parity 2/2 (`max_abs_diff = 0`) and `mindfall_runtime --bench-kv-turn` recall 4/4. The branch also supports hybrid sparse-KV and recurrent-state extraction and injection for CHSP (`nemotron_h_moe`) and MHSP v2 (`qwen4exp`). Validate each family with its own fixtures.
