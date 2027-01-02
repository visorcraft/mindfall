# Mindfall™ architecture

## 1. System Overview

Mindfall couples a local multimodal LLM directly to an in-process **MongrelDB™** (`mongreldb-core 0.72.2`) bi-temporal memory engine with a strict language boundary:

- **Shipped runtime & database path (100% Rust + C/C++ via TriPi / `llama.cpp`):** Zero Python, zero PyO3. All schema management, bi-temporal supersession, hybrid retrieval, embedding inference (`CandleBertEmbeddingProvider`), repo sync (`ingest_repo`/`sync_repo`), and mid-stream token interception run natively in Rust.
- **Offline GPU training & export (`train/`, `data_scripts/`):** Python (`PyTorch` / CUDA) operates strictly offline on flat JSONL/JSONL.GZ/f32/safetensors/GGUF/ONNX files and never imports or connects to MongrelDB.

```text
  User / Agent Input (CLI, --repl, OpenAI HTTP --serve, Image, Audio)
                                │
                                ▼
  Co-Trained LLM via TriPi (TNPU0004 + DFlash k=3 + mmproj) / llama-ffi
  (nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 -> Q4_K_M.gguf)
    - Emits native mid-stream memory spans:
      <mem_query mode="hybrid|exact|as_of" ...>
      <mem_write ...> / <mem_supersede id="..."/> / <mem_noop/>
        │                                          ▲
        │ (1) Intercept span                       │ (3) Inject <mem_result>
        ▼                                          │     with [mem:<id>]
  ┌───────────────────────────────────────────┐    │
  │ In-Process MongrelDB 0.72.2 (100% Rust)   │    │
  │ + CandleBertEmbeddingProvider (768d CLS)  │────┘
  │                                           │
  │ • Write/Sync: chunk + hash → atomic       │
  │   bi-temporal publish & supersession      │
  │ • Read: fail-closed single-table must     │
  │   → Dense HNSW + Code-Aware Sparse RRF    │
  │   → Normalized Hybrid + Recency           │
  └───────────────────────────────────────────┘
```

---

## 2. Bi-temporal storage

Because `mongreldb-core`'s `SearchRequest` filters a single table, all hard retrieval eligibility columns live on `memories`, while high-frequency mutable stats live separately on `memory_stats` so ordinary reads never rewrite or re-embed `memories`.

### 2.1 `memories`
| Column | `TypeId` | Index | Purpose |
|---|---|---|---|
| `id` | `Int64` | Implicit PK | Monotonic memory record ID |
| `tenant_id` | `Int64` | `Bitmap` | Hard tenant isolation boundary |
| `repo_id` | `Int64` | `Bitmap` | Hard repository isolation boundary |
| `state` | `Bytes` | `Bitmap` | `active` / `superseded` / `expired` |
| `memory_kind` | `Bytes` | `Bitmap` | Canonical kinds: `code`, `symbol`, `diff`, `theorem`, `adr`, `bug`, `test`, `note`, `summary` (`src/protocol.rs` accepts any non-empty ASCII `[A-Za-z0-9_-]+` token; `sync_repo` retires deleted heads without writing tombstone rows) |
| `origin_lineage_id` | `Int64` | None | Stable lineage across bi-temporal revisions |
| `symbol_path` | `Bytes` | `FmIndex` (+ optional `Bitmap`) | File path / chunk / scoped symbol identifier |
| `content` | `Bytes` | `FmIndex` | Verbatim chunk or memory text |
| `dense_vec` | `Embedding { dim: D }` | `Ann` (Dense HNSW or BinarySign) | L2-normalized dense vector (`768d` for `Mindfall-P2c-768d`) |
| `sparse_terms` | `Bytes` | `Sparse` | Non-empty finite bincode `Vec<(u32, f32)>` |
| `shingles` | `Bytes` | `MinHash` | Write-time deduplication shingles |
| `valid_from_ts` | `TimestampNanos` | `LearnedRange` | Inclusive validity start (`i64` nanoseconds) |
| `valid_to_ts` | `TimestampNanos` | `LearnedRange` | Validity end (`i64::MAX` open-end sentinel for active rows) |
| `ingested_at` | `TimestampNanos` | None | Ingestion wall/logical timestamp (nanoseconds) |
| `superseded_by` | `Int64` (nullable) | None | Forward link to superseding memory ID |
| `trust_ring` | `Int64` (nullable) | None | Optional trust-ring classification |
| `bm25_text` | `Bytes` (nullable) | `Bm25` | Dedicated text column for opt-in MongrelDB 0.71.0 in-engine BM25 fusion (`--enable-bm25`, default off) |

### 2.2 `memory_stats` & `recall_telemetry`
- **`memory_stats`:** `memory_id` (PK), `access_count`, `last_accessed_at`, `episodic_utility` (`Float64`), `feedback_count`. Updated with serialized transactions without touching `memories` (verified zero re-embeds in P0 test #6).
- **`recall_telemetry`:** Stores experiment provenance, candidate IDs, ranks, and latency breakdowns strictly separate from evaluator-owned gold labels.
- **`memory_edges` (gated P2):** Created on demand via `MindfallStore::enable_edges_table()` for authorized 1-hop and bounded PPR graph expansion (`src/retrieval.rs`).

### 2.3 Scope and transactional records

`repos` maps repositories to their identifiers. Graph traversal checks the repository of each edge and both endpoints at the authorized snapshot. Active results must match the tenant, repository and active state. Historical reads use inclusive `valid_from_ts <= ts <= valid_to_ts` in nanoseconds. High-frequency utility updates stay in `memory_stats`.

Mutations enqueue ledger receipts in `turn_ledger_outbox` and cache invalidations in `kv_invalidation_outbox` transactionally. A cached prefix must still match scope and provenance at reuse. An invalidated page cannot authorize itself through a resident handle.

## 3. Evidence and model state

The diagram above shows explicit retrieval. The runtime inserts bounded, attributed evidence into the [control stream](protocol.md). For compressed recall the engine prefills the document prefix during capture and later restores authorized state before processing the question. This removes document tokens from the generation prompt. Initial capture, storage and transfer still cost time and memory.

### Page formats

MongrelKV™ v1 uses one quantization type per page. MongrelKV v2 uses the 20-byte header with `version=2` and `quant_id=0xFF` and a 24-byte descriptor per layer. The manifest identifies `mixed_v2`. Each descriptor selects BF16 (1), `int8_g32` (2) or `int4_g32` (3). Zero is invalid and reserved fields must be zero. The decoder dispatches by version. GGUF weight quantization and cached-state quantization are independent.

- **Bolt E4B** owns KV at layers 0 through 23. Later layers share donor state. `fa_5_11_17_23` stores the four full-attention owners. `l23q8_restq4` keeps layer 23 at Q8 and the other three at Q4. Keys and values are distinct. Sliding attention uses absolute positions and a 512-token window. Keep question tokens separate from the restored prefix.
- **Cascade 3-30B-A3B** combines six attention layers with 23 Mamba-2 layers. CHSP carries attention KV and recurrent state. `chsp_k8v4_l5k4v8` uses K8/V4 with K4/V8 on attention slot 5. Recurrent precision is a separate choice.
- **Qwen4-35B-A3B** uses ten QSA layers (`3, 7, 11, 15, 19, 23, 27, 31, 35, 39`), 30 GDN recurrent layers and PLE. `mhsp_v2_k4v8_l35q8_rec8` uses K4/V8 except K8/V8 on layer 35 and `int8_g32` recurrent state. Restore both components at the same prefix boundary. MHSP v3 extends the 228-byte v1/v2 header with a 44-byte multimodal extension block (272 bytes total) carrying MRoPE position metadata, multimodal flags, next image index, and media digest while keeping v1/v2 pages backward-compatible.

### Engine support

| Model | State on `tripi v2.1.0` | Capture or registration |
|---|---|---|
| Bolt E4B | MongrelKV v2 | `POST /v1/mongrelkv/pages` registers an encoded page |
| Cascade 3-30B-A3B | CHSP v1/v2 | `POST /v1/hybridstate/cascade/capture` with `recurrent_quant` |
| Qwen4-35B-A3B | MHSP v1/v2 | `POST /v1/hybridstate/qwen4/capture` with `moe-q4m --split-e 112` at packing time |

TriPi's E2 v2 prefix cache supports prefix reuse. The `llama.cpp` branch `feat/mongrelkv-v2-sparse-kv` supports MongrelKV v2 and sparse-KV plus recurrent-state extraction and injection for CHSP (`nemotron_h_moe`) and MHSP v2 (`qwen4exp`). The [bit-exact NPU comparison](benchmarks.md) covers Bolt on ARM64 NEON.

## 4. Commercial-Clean Data & Anti-Leakage Controls

- Strictly commercial-clean training sources only (MIT, Apache-2.0, BSD, CC-BY-4.0, MPL-2.0, OpenMDW-1.1); NC and ShareAlike archives are quarantined and never mixed into training.
- LongMemEval `has_answer` labels stripped before indexing (`0` across all `138,737` bundle rows); all `400` locked test IDs excluded `0/400` from train/dev and isolated `400/400` in `p2_locked_eval_v1`.
- SWE datasets grouped and deduplicated by `instance_id` across train/dev/eval (`0` overlap).
- Chronological git replay indexes parent checkouts only with cutoff-only IDF (`CutoffBm25Index`) and hides future supersessions.
