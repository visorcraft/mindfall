# Mindfall Architecture & Implementation Plan

## 1. System Overview

Mindfall couples a local multimodal LLM directly to an in-process **MongrelDB** (`mongreldb-core 0.70.3`) bi-temporal memory engine with a strict language boundary:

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
  │ In-Process MongrelDB 0.70.3 (100% Rust)   │    │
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

### 2.2 `memory_stats` & `recall_telemetry`
- **`memory_stats`:** `memory_id` (PK), `access_count`, `last_accessed_at`, `episodic_utility` (`Float64`), `feedback_count`. Updated with serialized transactions without touching `memories` (verified zero re-embeds in P0 test #6).
- **`recall_telemetry`:** Stores experiment provenance, candidate IDs, ranks, and latency breakdowns strictly separate from evaluator-owned gold labels.
- **`memory_edges` (gated P2):** Created on demand via `MindfallStore::enable_edges_table()` for authorized 1-hop and bounded PPR graph expansion (`src/retrieval.rs`).

---

## 3. Two-Stage Coupling Roadmap

### 3.1 Approach 1 — Native Memory-Loop Co-Trained LLM (Production Primary)
- **Backbone:** `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` (`Gemma4ForConditionalGeneration`, 8B total / 4B effective, 64K context, `OpenMDW-1.1` commercial-clean, `enable_thinking=False`).
- **Multimodal preservation:** LoRA targets language-model projection layers only; `vision_tower`, `audio_tower`, and `multi_modal_projector` stay 100% frozen so merged GGUFs remain drop-in compatible with NVIDIA's official `Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf` and `Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf`.
- **v1 -> v2 -> v3 progression:**
  - **v1 (1-epoch `r=16` PoC):** Validated protocol syntax (`94–99%`), mode routing (`99%` dev / `70%` locked), and live ARM64/NPU TriPi `TNPU0004` + `DFlash` + `mmproj` compatibility (`0` NPU fallbacks, `1.6667` toks/pass).
  - **v2 Clean (`v0.1.0` / `v0.1.1`, Codex-audited 1-epoch `r=32` SFT):** Trains on `14,776` grounded trajectories with 2 shuffled hard distractors inside every `<mem_result>` (all masked to `-100`), 3× upsampled `<mem_supersede>`, zero fabricated or premature `[mem:<id>]` citations (enforced by chronological `audit_v2_artifacts`), automatic 4D→2D GGUF squeezing (`train/squeeze_gguf_2d.py`), and live `Mindfall-P2c-768d` closed-loop evaluation (`99.17%` syntax, `98.00%` grounded citations, `70.08%` recall, `0.2408` answer-only exact-symbol fidelity — `4.0×` over v1). Post-SFT DPO (`100` steps) using `disable_adapter()` pushed the preference margin to `30.13` and collapsed `<mem_query>` syntax (`dev_120` micro syntax `0.0435`), so clean pre-DPO `adapter_sft` shipped as Approach 1 v2 (`v0.1.0` / `v0.1.1`).
  - **v3 (`feat/v0.2-reranker-and-v3`, Exact-Copy Weighted SFT `--symbol-loss-weight 2.5` + Frozen-SFT-Ref RPO Ablation):** Trains on `14,774` audited trajectories (`461` SFT steps, `26,392` `<mem_result>` spans / `10,444,481` tokens masked strictly to `-100`) up-weighting exact identifier/path/date/number tokens `2.5×`. Winner `adapter_sft` lifts answer-only exact-symbol fidelity to **`0.3723`** (**`+54.6%`** over v2 Clean, **`6.15×`** over v1), Answer Token F1 to **`0.2246`** (**`+13.1%`** over v2), and unseen mode routing to **`0.8583`** (`+7.50 pts`), while keeping `96.52%` live citation grounding and `1.0000` `dev_120` control scores (`mindfall-v3-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf`, `666/666` 2D-squeezed tensors). The companion `120`-step Frozen-SFT-Ref RPO ablation (`rpo_alpha=0.1`) eliminated v2 DPO syntax collapse (`0.9885` vs `0.0435`), but offline static-ID pairs drifted live citation grounding (`0.1290`), confirming `adapter_sft` as the selected v3 checkpoint (on `feat/v0.2-reranker-and-v3`, upcoming `v0.2.0`).
- **`v0.2.0` Pure-Rust Retrieval & Memory-Hygiene Pipeline (`feat/v0.2-reranker-and-v3`):**
  - **Opt-in Stage-2 reranker & exact-symbol sidecar (`src/reranker.rs`, `src/store.rs`):** Pure-Rust Candle `ms-marco-MiniLM-L-6-v2` (`87 MB`, Apache-2.0) and `LexicalSymbolReranker` + `find_by_symbol_path`, kept opt-in by default (`--reranker-dir` or explicit `<mem_query symbols="...">`) per the 63.5K retrieval benchmark (`c398d3e`) so ordinary queries retain `Mindfall-P2c-768d` hybrid recall (`0.5917` Hit@10, `p50=109.8 ms`).
  - **Point-lookup fast path (`MindfallStore::get_memories`):** Switches from range scan to per-ID point lookups when scattered ID spans exceed `8×` requested count (`~10×` faster on 63.5K rows).
  - **Write-time dedup, atomic consolidation & 2-hop refinement:** `insert_memory_dedup` prevents near-duplicate stacking on `<mem_write>`, single-txn `consolidate_episodes` (`--consolidate`) compacts episodic entries atomically, cooperative `AtomicBool` prefetch reloads/revalidates IDs from store, and `<mem_result low_confidence="true" hint="refine query with exact symbols">` signals a 2-hop exact-symbol query when budget allows.

### 3.2 Approach 2 — Mid-Layer Cross-Attention Fusion (Research Follow-On)
- **Architecture (`train/approach2_cross_attn.py`):** Grafts learned `MidLayerQueryHead` (`d_model -> 768`) and `ZeroInitMemoryCrossAttention` (`tanh(gate)` initialized to exact `0.0` for step-0 identity preservation, with a dedicated cross-attention softmax separate from self-attention so updated external facts are not drowned out by parametric priors) onto a 100% frozen `7.94B` `Nemotron-3.5-Bolt-E4B` decoder at tap layers `14, 28` (`42.6M` trainable params), querying a flat `f32` `Mindfall-P2c-768d` memory bank via differentiable top-k `log_softmax` attention bias.
- **v2 upgrades:**
  - Prompt-only causal retrieval (`query_mask` verified via exact token-prefix equality, preventing answer leakage during training and reusing prefill-only KV-cache retrievals during `generate()`).
  - `9,234` clean XML-free `(question -> answer)` pairs with explicit query-to-key InfoNCE contrastive supervision (`--aux-query-loss-weight 0.5`), deduplicated in-batch positives, and `active_mask`-scoped negatives.
  - **Two-phase retrieval curriculum** (`--phase1-warmup-steps 100`: Phase-1 eligible gold-slot inclusion alongside hard distractors while the query head aligns, followed by Phase-2 100% free live retrieval matching inference) and **shifted per-position retrieval-layer cross-attention supervision** (`--aux-attn-loss-weight 0.25`: supervises `q_proj`/`k_proj` at causal prediction positions `labels[:, 1:] != -100` from step 1 even while `tanh(gate) == 0.0`).
  - Mandatory `disabled` / `shuffled` / `learned` ablations against the full `63,508`-chunk locked eval bank with shared answer-only exact-boundary scoring.
- **v2 verified results & diagnosis:** Broke out of v1's `0.0000` bank collapse (`learned` recall@8 = `0.0542` over `63,508` unseen chunks vs. `0.0000` for `disabled`/`shuffled`, answer-only F1 `0.1207` vs. `0.1045` `disabled`), but did not yet beat `shuffled` (`0.1266` F1 / `0.0517` symbol fidelity), demonstrating that a single pooled 768d CLS vector lacks the token-level bandwidth required for verbatim code symbols and fact overrides.
- **v3 architecture & verified results (Multi-Slot Compressed KV + Paired Counterfactual Override Compliance):**
  1. **Multi-slot compressed latent bank (`S = 16` slots/chunk, `d_kv = 384` FP16 bottleneck):** Extracts `S` contiguous span-pooled hidden states per chunk from the frozen decoder's layer 14 (`[N, 16, 2560]` bf16), projects through a trainable shared `LatentSlotCompressor` (`2560 -> 384`) + per-slot positional embeddings, and broadcasts chunk-level retrieval `log_softmax` bias across each chunk's `S` slots (with chunk-level `logsumexp` cross-attention supervision). Verified FP16 storage budget: `12,288 B/chunk` (`11.444 GiB` per 1M chunks).
  2. **Paired 7-condition counterfactual override compliance gate (`build_v3_counterfactual_dataset.py`):** Achieved **`98.0%`** retrieval recall on unseen counterfactual overrides (`override_b`), **`100.0%`** zero-leakage on `retire_b`/`unauthorized`, and a **`+58%`** relative recall lift on unseen `locked_120_chat` (`0.0542 -> 0.0854`, `p50=1,732 ms`). However, `oracle` override compliance remained `0.0000` because a `2%`-open scalar gate (`|gate| ≈ 0.02`) over layer-14 mean-pooled slots cannot overpower frozen parametric priors with verbatim novel tokens.
- **v4 architecture (In Progress on Blackwell G4, `feat/v0.2-reranker-and-v3` — Targeting the Counterfactual Override Barrier):**
  1. **Layer-8 token-preserving slots (`--slot-encoder-layer 8`, `S=16`, `d_kv=384`):** Shallower frozen representations preserve stronger verbatim token/lexical detail.
  2. **3 mid-to-late tap layers (`--tap-layers 14,26,38`):** Adds a late tap (`38`) close to the LM head so injected overrides directly steer output logits.
  3. **Residual-RMS-matched per-channel zero-init gate (`--per-channel-gate --rms-match-residual`, `[d_model]`):** Matches cross-attention output RMS to the residual stream before per-channel `tanh(gate)` (exact step-0 identity `max_diff = 0.00e+00`), trained with a dedicated **`10×` gate LR / `weight_decay=0.0`** optimizer group (`--gate-lr-mult 10.0`) and persisted in safetensors metadata.
  4. **Answer-weighted CE + exact divergent-token counterfactual unlikelihood (`--answer-loss-weight 4.0`, `--cf-unlikelihood-weight 1.0`):** Up-weights answer tokens `4×` and suppresses stale parametric tokens at the exact counterfactual divergence position (`find_counterfactual_divergence_position`). At step `420 / 1,000` on Blackwell G4, gates have already opened to `|gate| ≈ 0.091 / 0.161 / 0.122` (`5×`–`8×` wider than v3).
- **Snapshot-consistent native coupling (TriPi + `mongreldb-ffi`):** Use a single authorized read snapshot per generation segment, cache retrieved tensors by scope/snapshot/layer/revision (invalidating on mutation), keep authorization and transaction execution strictly in Rust, and commit speculative-decode mutations only after target-model acceptance.

```text
Frozen Decoder (Nemotron-3.5-Bolt-E4B + DFlash + mmproj)
    ├── Tap 14 -> scoped snapshot retrieval -> RMS-matched per-channel memory cross-attention
    ├── Tap 26 -> scoped snapshot retrieval -> RMS-matched per-channel memory cross-attention
    ├── Tap 38 -> scoped snapshot retrieval -> RMS-matched per-channel memory cross-attention
    └── Generated <mem_write> / <mem_supersede> -> Rust ProtocolExecutor -> MongrelDB
```

---

## 4. Commercial-Clean Data & Anti-Leakage Controls

- Strictly commercial-clean training sources only (MIT, Apache-2.0, BSD, CC-BY-4.0, MPL-2.0, OpenMDW-1.1); NC and ShareAlike archives are quarantined and never mixed into training.
- LongMemEval `has_answer` labels stripped before indexing (`0` across all `138,737` bundle rows); all `400` locked test IDs excluded `0/400` from train/dev and isolated `400/400` in `p2_locked_eval_v1`.
- SWE datasets grouped and deduplicated by `instance_id` across train/dev/eval (`0` overlap).
- Chronological git replay indexes parent checkouts only with cutoff-only IDF (`CutoffBm25Index`) and hides future supersessions.
