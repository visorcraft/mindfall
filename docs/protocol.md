# Mindfall Native Memory-Control Protocol

Mindfall couples the language model to MongrelDB through five structured XML-style control spans emitted directly inside the model's token stream and parsed fail-closed by `src/protocol.rs` and `train/memory_protocol.py`.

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
| `mode` | **Yes** | `hybrid`, `exact`, `as_of` | `hybrid`: Dense HNSW + code-aware BM25 RRF; `exact`: symbol/substring + BM25; `as_of`: bi-temporal point-in-time range filter |
| `repo` | No | Integer `repo_id` or registered alias | Defaults to `ProtocolContext.default_repo_id`; unknown aliases fail closed in strict mode |
| `as_of` | Required when `mode="as_of"` | `i64` nanoseconds (`TimestampNanos`) | Filters `valid_from_ts <= as_of AND valid_to_ts >= as_of` |
| `prefix` | No | UTF-8 symbol/path prefix | Applied as hard filter on `symbol_path` |
| `symbols` (`v0.2.0+`) | No | Non-empty comma-separated exact identifiers | Triggers exact-symbol sidecar boost and opt-in Stage-2 reranking (`src/reranker.rs`); empty values fail closed |
| `limit` | No | Positive integer `1..=64` (out-of-range values rejected fail-closed) | Number of `<mem_result>` records returned |

Malformed attributes, duplicate keys, unknown attributes, missing `mode`, empty query bodies, or unclosed `<mem_query>` tags are rejected fail-closed (`MindfallError::Protocol`).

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

**Mandatory SFT Masking Contract (`-100`):**
During Approach 1 SFT (`train/memory_protocol.py::mask_labels_for_char_spans`), **every token overlapping any `<mem_result>...</mem_result>` span** — including paired blocks, self-closing `<mem_result .../>`, and truncated trailing `<mem_result...` — is masked to `ignore_index = -100`. The LLM is never trained to predict or memorize raw database payloads.

### 1.3 `<mem_write>` (Model → Engine)
Persists a new durable memory atomically into `memories` + `memory_stats`.

```xml
<mem_write kind="adr" symbol="docs/adr/0012-hybrid-rerank.md">
ExactVector rerank scales cosine scores by 1 / (constant + 1.0) so sparse-only rows survive fusion.
</mem_write>
```

- Required attribute: `kind` — canonical kinds are `code`, `symbol`, `diff`, `theorem`, `adr`, `bug`, `test`, `note`, `summary` (`src/protocol.rs` accepts any non-empty ASCII `[A-Za-z0-9_-]+` string).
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

### 1.5 `<mem_noop/>` (Model → Engine)
Explicit no-op signal emitted when no durable memory write or supersession is warranted (or when sensitive/ephemeral information must not be persisted).

---

## 2. Citation Grounding Contract

Grounded answers reference injected `<mem_result>` entries using `[mem:<id>]` (also parsed: `[id=<id>]` and `<cite id="<id>"/>`).

- **Grounded citation:** Cited `<id>` appeared inside a `<mem_result>` block injected earlier in the same turn.
- **Hallucinated citation:** Cited `<id>` did not appear in any injected `<mem_result>` block.
- **Stale hit rate:** Fraction of active-mode retrieved records whose `state != "active"` (enforced `0.0000` by hard `BitmapEq` filtering in `mongreldb-core`).
