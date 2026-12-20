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
  - **v3 (`v0.2.0`, Exact-Copy Weighted SFT `--symbol-loss-weight 2.5` + Frozen-SFT-Ref RPO Ablation):** Trains on `14,774` audited trajectories (`461` SFT steps, `26,392` `<mem_result>` spans / `10,444,481` tokens masked strictly to `-100`) up-weighting exact identifier/path/date/number tokens `2.5×`. Winner `adapter_sft` lifts answer-only exact-symbol fidelity to **`0.3723`** (**`+54.6%`** over v2 Clean, **`6.15×`** over v1), Answer Token F1 to **`0.2246`** (**`+13.1%`** over v2), and unseen mode routing to **`0.8583`** (`+7.50 pts`), while keeping `96.52%` live citation grounding and `1.0000` `dev_120` control scores (`mindfall-v3-nemotron-bolt-e4b-Q4_K_M-tripi2d.gguf`, `666/666` 2D-squeezed tensors, live ARM64 `TNPU0004` + `tripi-server 1.7.3` verified). The companion `120`-step Frozen-SFT-Ref RPO ablation (`rpo_alpha=0.1`) eliminated v2 DPO syntax collapse (`0.9885` vs `0.0435`), but offline static-ID pairs drifted live citation grounding (`0.1290`), confirming `adapter_sft` as the selected v3 checkpoint.
- **`v0.2.0` Pure-Rust Retrieval, Fast Fresh Reads & Memory-Hygiene Pipeline:**
  - **Fast authorized fresh reads (`src/store.rs`):** `search_with_records` projects all `MemoryRecord` fields directly on the same principal-scoped search snapshot (zero extra DB round-trips for primary hits, fail-closed `MemoryRecord::from_cells`), and `get_memories_by_row_ids` uses `O(log N)` `get_for_current_principal` lookups.
  - **Opt-in Stage-2 reranker & prefetch invariance (`src/reranker.rs`, `src/protocol.rs`, `src/runtime.rs`):** Pure-Rust Candle `ms-marco-MiniLM-L-6-v2` (`87 MB`, Apache-2.0) and `LexicalSymbolReranker` + `find_by_symbol_path`, strictly opt-in (`reranker.is_some() || !q.symbols.is_empty()` — never triggered by prefetch alone), keeping ordinary queries on the fast `Mindfall-P2c-768d` hybrid path.
  - **Source-attributed `--parent-window`, opt-in `--compact-tokens`, dedup & consolidation:** Adjacent `#chunk(K-1)`/`#chunk(K+1)` neighbors carry their own `[mem:<neighbor_id> kind="context" ... parent_of="<hit_id>"]` tags with prefix filtering and boundary-only overlap dedup; opt-in `EvidenceFormat::MatchCentered` keeps `Full` as default; `insert_memory_dedup` prevents near-duplicate stacking; single-txn `consolidate_episodes` (`--consolidate`) compacts episodes atomically.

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
- **v4 architecture & verified results (Completed & Codex-Audited — Layer-8 Slots, 3 Taps `14,26,38`, Residual-RMS Per-Channel Gate, Counterfactual Unlikelihood):**
  1. **Layer-8 token-preserving slots (`S=16`, `d_kv=384`) + 3 taps (`14,26,38`) + residual-RMS-matched per-channel zero-init gate `[d_model]` (`10×` gate LR, `max_diff = 0.00e+00`, `59.2M` trainable params, final gates `{14: 0.121, 26: 0.206, 38: 0.139}`):** Lifted Suite 1 `historical_a` compliance `3.6×` (`0.07 -> 0.25`) with `0.00` leakage across all `200` retired/unauthorized cases and achieved the first-ever monotonic Suite 2 F1 ordering (`disabled 0.1045 < shuffled 0.1324 < learned 0.1423 < oracle 0.1486`; union recall `0.1167` across 3 taps × top-4 = `7–12` IDs).
  2. **Honest Research Gate:** `override_b`/`oracle` verbatim compliance stayed `0.0000` and exact-symbol fidelity (`0.0295` learned / `0.0472` oracle) remained far below Approach 1 v3 (`0.3723`). Per Codex audit (`PASS WITH NOTES` research milestone / `FAIL` as Approach 1 replacement), Approach 1 remains the production exact-recall workhorse and Approach 2 stays on the gated research track (see [docs/roadmap.md](roadmap.md)).
- **Snapshot-consistent native coupling (TriPi + `mongreldb-ffi`):** Use a single authorized read snapshot per generation segment, cache retrieved tensors by scope/snapshot/layer/revision (invalidating on mutation), keep authorization and transaction execution strictly in Rust, and commit speculative-decode mutations only after target-model acceptance.
- **v5 Probes / Micro-Trials & v6 / v6.1 RoPE Literal Channel (`feat/v0.3-approach1-v4`):**
  - Approach 2 v5 probes proved unpooled layer-8 token states retain **`94%`** exact synthetic literal identity while v4's `LatentSlotCompressor` wipes out `100%` (`P2=0.00`). Additive cross-attention (`Trial 3`) stayed `0/100` on `override_b`, whereas a supervised span reader (`Trial 2`) broke off zero (`0.39`).
  - **Approach 2 v6/v6.1 (`train/approach2_v6_literal_channel.py`)** pairs unpooled layer-8 query + doc states with whitespace-normalized, header-excluded lexical/cosine alignment features, 1D RoPE doc self-attention, 3-layer bidirectional `Doc <-> Query` cross-attention, and a unified joint biaffine span-or-null head (`[B, 1 + L * max_span_len]`), decoding via either lossless sparse vocab-space pointer-generator (`Variant A`) or atomic authorized span emission (`Variant B`). v6.1 adds exact-string literal scoring (`score_v6_literal_prediction`), forged `[meta`/`[req` header neutralization with exact char-span shifting, family-stratified 4-way forged-header variation + authorized forged-header positive controls, 24 disjoint train-only wording templates (10/24 `{val}`-left), full-probe doc+query non-truncation guards, `check_v6_pass_gates`-aligned DEV calibration, and exact 50/50 stratified augmented training.
- **Approach 1 v4 / v4.1 & Online Live-Retriever RPO (`feat/v0.3-approach1-v4`):**
  - Eliminates memorized dataset aliases, distills `<mem_query>` bodies (`<= 28` words), rewrites lazy pointer answers into verbatim symbol-rich excerpts, adds `as_of` temporal & 2-hop `low_confidence` examples, and pairs language-only SFT with length-normalized Online Live-Retriever RPO (`train/run_online_rpo.py`, `--strict-numeric-repo`) enforcing standalone ASCII numeric-repo grounding and opaque complete/truncated `<mem_result>` handling.
  - Runtime hardening (`--serve` read-only default unless `--allow-writes`, fail-closed `<mem_retire>` behind `--allow-retire` with cap `2`/turn, Bearer auth on non-loopback `--serve`, server-owned system prompt, opaque complete/unclosed `<mem_result>` skipping, and multi-turn `[turn_provenance ...]` trailers) is verified across **`61/61` Rust** and **`63/63` Python** tests.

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
