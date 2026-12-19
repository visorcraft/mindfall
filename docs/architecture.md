# Mindfall Architecture & Implementation Plan

## 1. System Overview

Mindfall couples a local multimodal LLM directly to an in-process **MongrelDB** (`mongreldb-core 0.70.2`) bi-temporal memory engine with a strict language boundary:

- **Shipped runtime & database path (100% Rust + C/C++ via TriPi / `llama.cpp`):** Zero Python, zero PyO3. All schema management, bi-temporal supersession, hybrid retrieval, embedding inference (`CandleBertEmbeddingProvider`), repo sync (`ingest_repo`/`sync_repo`), and mid-stream token interception run natively in Rust.
- **Offline GPU training & export (`train/`, `data_scripts/`):** Python (`PyTorch` / CUDA) operates strictly offline on flat JSONL/JSONL.GZ/f32/safetensors/GGUF/ONNX files and never imports or connects to MongrelDB.

```text
  User / Agent Input (CLI, --repl, OpenAI HTTP --serve, Image, Audio)
                                │
                                ▼
  Co-Trained LLM via TriPi (TNPU0004 + DFlash k=3 + mmproj) / llama-ffi
  (nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 -> Q4_K_M-tripi2d.gguf)
    - Emits native mid-stream memory spans:
      <mem_query mode="hybrid|exact|as_of" ...>
      <mem_write ...> / <mem_supersede id="..."/> / <mem_noop/>
        │                                          ▲
        │ (1) Intercept span                       │ (3) Inject <mem_result>
        ▼                                          │     with [mem:<id>]
  ┌───────────────────────────────────────────┐    │
  │ In-Process MongrelDB 0.70.2 (100% Rust)   │    │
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

## 2. Bi-Temporal 3-Table Schema (`src/schema.rs`)

Because `mongreldb-core`'s `SearchRequest` filters a single table, all hard retrieval eligibility columns live on `memories`, while high-frequency mutable stats live separately on `memory_stats` so ordinary reads never rewrite or re-embed `memories`.

### 2.1 `memories`
| Column | `TypeId` | Index | Purpose |
|---|---|---|---|
| `id` | `Int64` | Implicit PK | Monotonic memory record ID |
| `tenant_id` | `Int64` | `Bitmap` | Hard tenant isolation boundary |
| `repo_id` | `Int64` | `Bitmap` | Hard repository isolation boundary |
| `state` | `Bytes` | `Bitmap` | `active` / `superseded` / `expired` |
| `memory_kind` | `Bytes` | `Bitmap` | `code`, `symbol`, `diff`, `adr`, `bug`, `note`, `summary`, `tombstone` |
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

### 2.2 `memory_stats` & `recall_telemetry`
- **`memory_stats`:** `memory_id` (PK), `access_count`, `last_accessed_at`, `episodic_utility` (`Float64`), `feedback_count`. Updated with serialized transactions without touching `memories` (verified zero re-embeds in P0 test #6).
- **`recall_telemetry`:** Stores experiment provenance, candidate IDs, ranks, and latency breakdowns strictly separate from evaluator-owned gold labels.
- **`memory_edges` (gated P2):** Created on demand via `MindfallStore::enable_edges_table()` for authorized 1-hop and bounded PPR graph expansion (`src/retrieval.rs`).

---

## 3. Two-Stage Coupling Roadmap

### 3.1 Approach 1 — Native Memory-Loop Co-Trained LLM (Production Primary)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` (`Gemma4ForConditionalGeneration`, 8B total / 4B effective, 64K context, `OpenMDW-1.1` commercial-clean, `enable_thinking=False`).
- **Multimodal preservation:** LoRA targets language-model projection layers only; `vision_tower`, `audio_tower`, and `multi_modal_projector` stay 100% frozen so merged GGUFs remain drop-in compatible with NVIDIA's official `Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf` and `Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf`.
- **v1 -> v2 progression:**
  - **v1 (1-epoch `r=16` PoC):** Validated protocol syntax (`94–99%`), mode routing (`99%` dev / `70%` locked), and live ARM64/NPU TriPi `TNPU0004` + `DFlash` + `mmproj` compatibility (`0` NPU fallbacks, `1.6667` toks/pass).
  - **v2 (Codex-audited 1-epoch `r=32` SFT + 100-step DPO):** Trains on `14,776` grounded trajectories with 2 shuffled hard distractors inside every `<mem_result>` (all masked to `-100`), 3× upsampled `<mem_supersede>`, zero fabricated `[mem:<id>]` citations (enforced by fail-closed `audit_v2_artifacts`), DPO preference alignment with identical `<mem_result>` evidence (`disable_adapter()` reference), automatic 4D→2D GGUF squeezing (`train/squeeze_gguf_2d.py`), and live `Mindfall-P2c-768d` closed-loop evaluation.

### 3.2 Approach 2 — Mid-Layer Cross-Attention Fusion (Research Follow-On)
- **Architecture (`train/approach2_cross_attn.py`):** Grafts learned `MidLayerQueryHead` (`d_model -> 768`) and `ZeroInitMemoryCrossAttention` (`tanh(gate)` initialized to exact `0.0` for step-0 identity preservation, with a dedicated cross-attention softmax separate from self-attention so updated external facts are not drowned out by parametric priors) onto a 100% frozen `7.94B` `Nemotron-3.5-Bolt-E4B` decoder at tap layers `14, 28` (`42.6M` trainable params), querying a flat `f32` `Mindfall-P2c-768d` memory bank via differentiable top-k `log_softmax` attention bias.
- **v2 upgrades:**
  - Prompt-only causal retrieval (`query_mask` preventing answer leakage during training and prefill-only KV-cache retrieval reuse during `generate()`).
  - `9,234` clean XML-free `(question -> answer)` pairs with explicit symmetric InfoNCE contrastive supervision (`--aux-query-loss-weight 0.5`) and positive-excluded negatives.
  - **Two-phase retrieval curriculum** (`--phase1-warmup-steps 100`: Phase-1 gold-slot inclusion alongside hard distractors while the query head aligns, followed by Phase-2 100% free live retrieval matching inference) and **retrieval-layer cross-attention supervision** (`--aux-attn-loss-weight 0.25`: supervises `q_proj`/`k_proj` toward the gold slot from step 1 even while `tanh(gate) == 0.0`).
  - Mandatory `disabled` / `shuffled` / `learned` ablations against the full `63,508`-chunk locked eval bank.
- **v3 frontier roadmap ("bounded per-query memory attention over an expandable persistent corpus"):**
  1. Store **multi-slot compressed KV tensors** (`[K=8 chunks × 16 slots = 128 memory tokens]`) alongside each 768d search key (`~24.58–49.15 GB / million chunks` in FP16 across 2 tap layers) so mid-layer cross-attention attends over an expandable persistent corpus at fixed per-query attention cost, paired with an exact-text code-symbol fallback for verbatim identifiers.
  2. Add a native C++/NPU mid-layer cross-attention hook in TriPi calling `mongreldb-ffi`, enabling a hybrid Approach 1 + 2 runtime (fixed-cost ambient reads + auditable `<mem_write>` / `<mem_supersede>` mutations).
- **2025–2026 architecture context:** Mindfall Approach 2 sits alongside dedicated cross-attention / KV-injection systems (such as TokenMem's separate cross-attention softmax and two-phase curriculum for counterfactual compliance, SR-KI's retrieval-layer attention supervision and structured KV encoding, M+'s co-trained latent memory pool, and DB-backed KV stores) while differentiating by coupling learned mid-layer cross-attention directly to a live, bi-temporal, RLS-scoped Rust database (`mongreldb-core`), a hybrid code-aware retriever (`Mindfall-P2c-768d`), and a frozen multimodal + DFlash edge backbone.

---

## 4. Commercial-Clean Data & Anti-Leakage Controls

- Strictly commercial-clean training sources only (MIT, Apache-2.0, BSD, CC-BY-4.0, MPL-2.0, OpenMDW-1.1); NC and ShareAlike archives are quarantined and never mixed into training.
- LongMemEval `has_answer` labels stripped before indexing (`0` across all `138,737` bundle rows); all `400` locked test IDs excluded `0/400` from train/dev and isolated `400/400` in `p2_locked_eval_v1`.
- SWE datasets grouped and deduplicated by `instance_id` across train/dev/eval (`0` overlap).
- Chronological git replay indexes parent checkouts only with cutoff-only IDF (`CutoffBm25Index`) and hides future supersessions.
