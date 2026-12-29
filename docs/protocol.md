# Mindfall Native Memory-Control Protocol

Mindfall couples the language model to MongrelDB through six structured XML-style control spans emitted directly inside the model's token stream and parsed fail-closed by `src/protocol.rs` and `train/memory_protocol.py`.

---

## 1. Control Spans

### 1.1 `<mem_query>` (Model → Engine)
Triggers an authorized, single-table MongrelDB `SearchRequest`.

```xml
<mem_query mode="hybrid" repo="1" prefix="src/store.rs" limit="5">
How does MindfallStore handle bi-temporal supersession?
</mem_query>
```

| Attribute | Required | Allowed Values | Behavior |
|---|---|---|---|
| `mode` | Python: **Yes** / Rust: No (defaults to `hybrid`) | `hybrid`, `exact`, `as_of` | `hybrid`: Dense HNSW + code-aware BM25 RRF; `exact`: symbol/substring + BM25; `as_of`: bi-temporal point-in-time range filter |
| `repo` | No | Integer `repo_id` or registered alias | Defaults to `ProtocolContext.default_repo_id`; empty `repo=""` and unknown aliases fail closed |
| `as_of` | Required when `mode="as_of"` | `i64` nanoseconds (`TimestampNanos`) | Filters `valid_from_ts <= as_of AND valid_to_ts >= as_of` (out-of-range `i64` values rejected) |
| `prefix` | No | UTF-8 symbol/path prefix | Applied as hard filter on `symbol_path` |
| `symbols` (`v0.2.0+`) | No | Non-empty comma-separated exact identifiers | Triggers exact-symbol sidecar boost and opt-in Stage-2 reranking (`src/reranker.rs`); empty values (including `","`) fail closed |
| `limit` | No | Positive integer `1..=50` (out-of-range values rejected fail-closed) | Number of `<mem_result>` records returned |

Malformed attributes, duplicate keys, unknown attributes, empty query bodies, or unclosed `<mem_query>` tags are rejected fail-closed (`MindfallError::Protocol`). Python additionally enforces strict explicit `mode` on `<mem_query>`, matching Rust's tag-boundary checks, `i64` bounds, `1..=50` limit cap, XML entity unescaping, and rejection of self-closing `<mem_supersede/>`.

### 1.2 `<mem_result>` (Engine → Model)
Injected into the active generation stream / KV cache immediately after a `<mem_query>`, `<mem_write>`, or `<mem_supersede>` closes.

```xml
<mem_result op="query" mode="hybrid" count="2">
[mem:1042 kind="code" symbol="src/store.rs#chunk4" repo="1" valid_from="1797669839473370347" score="0.0312"]
file: src/store.rs (lines 420-455)
pub fn supersede_memory(&self, old_id: i64, replacement: &MemoryInput, now_ns: i64) -> Result<()> { ... }
[/mem:1042]
</mem_result>
```

**2-Hop Low-Confidence Refinement Signal (`v0.2.0+`):**
When remaining memory-op budget permits (`remaining_memory_ops >= 1`) and a query returns zero hits, low Stage-2 confidence, or misses explicitly requested `symbols="..."`, the engine emits `low_confidence="true" hint="refine query with exact symbols"` on `<mem_result op="query" ...>` so the model can issue one targeted refinement hop.

**Source-Attributed `--parent-window` & Opt-In `--compact-tokens` (`v0.2.0+`):**
When `--parent-window` is enabled, adjacent `#chunk(K-1)`/`#chunk(K+1)` neighbors within the same `(tenant_id, repo_id, as_of_ts, prefix)` scope are boundary-deduplicated and emitted as separate `[mem:<neighbor_id> kind="context" symbol="..." repo="..." parent_of="<hit_id>"]...[/mem:<neighbor_id>]` blocks so citations never credit the wrong chunk. When `--compact-tokens <N>` is passed, hit bodies use deterministic match-centered excerpts preserving `file:` headers and complete identifiers (`Full` remains default).

**Evidence-Body Sanitization & Opaque `<mem_result>` Handling:**
`sanitize_evidence_body` neutralizes reserved `<mem_*>` / `</mem_*>` tags and `[mem:` / `[/mem:` / `[turn_provenance` headers inside untrusted memory bodies before injection. Complete, self-closing, and truncated/unclosed `<mem_result` blocks are treated as opaque during control-span extraction, citation extraction, and abstention detection in both Rust (`src/protocol.rs`, `src/runtime.rs`) and Python (`train/memory_protocol.py::mask_mem_result_spans_preserve_offsets`) so smuggled control tags or fabricated results cannot execute or earn grounding credit.

**Mandatory SFT Masking Contract (`-100`):**
During Approach 1 SFT (`train/memory_protocol.py::mask_labels_for_char_spans`), **every token overlapping any `<mem_result>...</mem_result>` span** · including paired blocks, self-closing `<mem_result .../>`, and truncated trailing `<mem_result...` · is masked to `ignore_index = -100`. The LLM is never trained to predict or memorize raw database payloads.

### 1.3 `<mem_write>` (Model → Engine)
Persists a new durable memory atomically into `memories` + `memory_stats`.

```xml
<mem_write kind="adr" symbol="docs/adr/0012-hybrid-rerank.md">
ExactVector rerank scales cosine scores by 1 / (constant + 1.0) so sparse-only rows survive fusion.
</mem_write>
```

- Required attribute: `kind` · canonical kinds are `code`, `symbol`, `diff`, `theorem`, `adr`, `bug`, `test`, `note`, `summary` (`src/protocol.rs` accepts any non-empty ASCII `[A-Za-z0-9_-]+` string).
- Optional attributes: `symbol`, `repo`, `lineage`.
- Empty bodies are rejected fail-closed.
- **Write-time deduplication & idle consolidation (`v0.2.0+`):** When `dedup_on_write` is enabled, `MindfallStore::insert_memory_dedup` checks active memories before inserting and returns `<mem_result op="write" status="dedup" ...>` referencing the existing memory ID (`dedup_of`) instead of stacking exact duplicates. Offline/idle `mindfall_runtime --consolidate` runs single-transaction atomic episodic consolidation (`MindfallStore::consolidate_episodes`).

### 1.4 `<mem_supersede>` (Model → Engine)
Atomically retires an outdated memory (`state = "superseded"`, `valid_to_ts = now_ns`, `superseded_by = new_id`) and inserts the updated replacement preserving `origin_lineage_id`.

```xml
<mem_supersede id="1042" symbol="src/store.rs#chunk4">
Updated supersede_memory to validate tenant ownership before retiring old_id.
</mem_supersede>
```

- Required attribute: `id` (target `i64` memory ID).
- Authorization invariant: `ProtocolExecutor` verifies the target memory belongs to the caller's `tenant_id` (and principal RLS policy) before allowing supersession; cross-tenant supersession fails closed with `MindfallError::Authorization`.

### 1.5 `<mem_retire>` (Model → Engine, Fail-Closed)
Retires an obsolete active memory (`state="superseded"`, `valid_to_ts = now_ns`, `superseded_by = None`) without creating a replacement.

```xml
<mem_retire id="1042" reason="user requested deletion"/>
```

- Required attributes/body: positive integer `id` and non-empty `reason` (explicit empty `reason=""` fails closed). Supports both self-closing `<mem_retire .../>` and paired `<mem_retire id="...">reason</mem_retire>`.
- **Fail-closed defaults:** Disabled unless explicitly enabled (`--allow-retire`, which in `--serve` also requires `--allow-writes`), enforced directly inside `ProtocolExecutor::execute`, cross-tenant/unauthorized-repo fail-closed, and capped at `2` retirements per turn (`max_retires_per_turn`).

### 1.6 `<mem_noop/>` (Model → Engine)
Explicit no-op signal emitted when no durable memory write or supersession is warranted (or when sensitive/ephemeral information must not be persisted).

### 1.7 Multi-Turn Provenance Trailer (`[turn_provenance ...]`)
In interactive `--repl` and `run_multi_turn_session`, prior assistant turns append a compact grounded trailer (`[turn_provenance written=... superseded=... retired=... cited=...]`, capped at 16 entries with **mutations budgeted before citations** and deduplicated writes excluded) rather than replaying bloated raw `<mem_result>` XML across turns.

---

## 2. Citation Grounding Contract

Grounded answers reference injected `<mem_result>` entries using `[mem:<id>]` (also parsed: `[id=<id>]` and `<cite id="<id>"/>`).

- **Grounded citation:** Cited `<id>` appeared inside a `<mem_result>` block injected earlier in the same turn.
- **Hallucinated citation:** Cited `<id>` did not appear in any injected `<mem_result>` block.
- **Stale hit rate:** Fraction of active-mode retrieved records whose `state != "active"` (enforced `0.0000` by hard `BitmapEq` filtering in `mongreldb-core`).

## 3. State transport

The XML-style spans above belong to model output. State operations use engine APIs outside the token stream. A model response cannot grant access to a page or choose a tenant.

| Model | State on `tripi v2.1.0` | Capture or registration |
|---|---|---|
| Bolt E4B | MongrelKV (MKKV) v2 | `POST /v1/mongrelkv/pages` registers an encoded page |
| Cascade 3-30B-A3B | CHSP v1/v2 | `POST /v1/hybridstate/cascade/capture` with `recurrent_quant` |
| Qwen4-35B-A3B | MHSP v1/v2 | `POST /v1/hybridstate/qwen4/capture` with `moe-q4m --split-e 112` at packing time |

With `tripi v2.1.0`, discover capabilities through `GET /health` and model identity through `GET /v1/models`. For Bolt, verify the page and its manifest, register the authorized page and use the resident handle for generation. Check the returned execution route. `ExplicitAuditPath` means the request used explicit evidence. `LatentKvInjection` identifies state injection. A successful chat response alone does not establish a cache hit.

Hybrid capture saves the attention and recurrent state of the same document prefix. Select the model-specific capture endpoint and a compatible state version. For Cascade, `recurrent_quant` selects recurrent precision independently of attention K/V precision. Qwen4 packing flags belong to the packer. Send the question once, after the restored prefix. Recheck authorization and prefix identity on E2 v2 cache reuse.

The `llama.cpp` branch `feat/mongrelkv-v2-sparse-kv` provides Bolt MKKV v2 (bit-exact on two ARM64/NPU goldens) and hybrid sparse-KV and recurrent-state extraction and injection for CHSP (`nemotron_h_moe`) and MHSP v2 (`qwen4exp`). The HTTP routes above belong to TriPi. See [state layouts](architecture.md) and [deployment checks](deployment-tripi.md).
