# Frozen-Bitstream Scale / RMSNorm KL-Distillation Polish

`train/polish_quantized_kl.py` is an offline GPU post-quantization recovery tool that sharpens 4-bit quantized checkpoints against their BF16 teacher **without changing a single bit of the quantized weight bitstream**.

Instead of re-quantizing or modifying packed 4-bit integer codes, the tool freezes every quantized linear weight matrix (verified bit-for-bit via SHA-256 before and after optimization) and minimizes exact full-vocabulary forward KL divergence `KL(p_T || p_S)` by updating only:

- **`rmsnorm_only` (~1.07 MiB FP16 on 4B models):** RMSNorm weights (and architecture-specific `layer_scalar` weights where present). Patches directly into any GGUF (`Q4_K_M`, `IQ4_XS`, `Q4_0`, etc.) or `.safetensors` checkpoint via `apply-rmsnorm` with **zero runtime latency overhead** and **zero inference engine changes**.
- **`scale_plus_rmsnorm` (~30.67 MiB FP16 on 4B models):** Per-superblock scale multipliers (`--scale-block-size 256` by default) plus RMSNorm weights. Loaded by `int4_g32` (`FrozenInt4Linear` / `verify --model`) or external scale-aware `int4_g32` / `.safetensors` / MLX-4bit scale loaders (not raw GGUF `Q4_K_M` block layouts).

All training, patching, and verification run offline from MongrelDB and the Rust runtime on flat checkpoint/dataset files (`.safetensors`, `.pt`, `.gguf`, `.jsonl`, `.jsonl.gz`). Pass `--local-files-only` with a local model snapshot directory for strictly air-gapped execution without Hugging Face downloads.

---

## Architecture and Data Flow

Because the frozen tied `lm_head` never changes during polish, pre-computing the BF16 teacher's pre-`lm_head` hidden states (`h_normed`) in a single pass allows **exact full-vocabulary (`V = 262,144`) forward KL distillation** on a single 16 GB GPU (chunked in 64-token blocks; `3.84 GB` static / `9.69 GB` peak VRAM on Bolt-E4B).

```mermaid
flowchart LR
    T["BF16 Teacher (frozen)"] -->|"1-pass pre-lm_head hiddens (h_normed)"| Cache["Cached Teacher Hiddens (CPU RAM)"]
    T -->|"Canonical int4_g32 pack"| Q["Frozen uint8 Bitstream + FP16 Base Scales"]
    Q -->|"SHA-256 Before"| H1["Bitstream Digest Lock"]
    Cache --> KL["Exact Chunked Full-Vocab KL(p_T || p_S)"]
    Q -->|"On-the-fly XOR-0x88 unpack"| KL
    KL -->|"AdamW (only RMSNorm / super-block scales)"| Ov["FP16 Overlay (.safetensors / .pt)"]
    Q -->|"SHA-256 After == Before (fail-closed)"| H2["Bit-Identity Proof"]
    Ov -->|"apply-rmsnorm (GGUF F32/F16/BF16 or safetensors)"| Out["Polished Drop-In Checkpoint (0 runtime cost)"]
```

Key invariants enforced fail-closed by `train/polish_quantized_kl.py`:

1. **Frozen Bitstream & Base-Scale Immutability:** `compute_int4_bitstream_sha256` hashes every packed `uint8` weight tensor (both 2D `FrozenInt4Linear` and stacked 3D MoE `FrozenInt4Expert3D`) and `compute_base_scale_sha256` hashes every frozen FP16 base-scale tensor before and after optimization; any 1-bit change aborts before saving artifacts.
2. **Exact Analytical Backward & Stacked 3D MoE Experts:** `_FrozenInt4LinearFn` and `_FrozenInt4DequantFn` (`FrozenInt4Expert3D`) unpack packed `int4_g32` codes on the fly via zero-borrow `w ^ 0x88` in both forward and backward passes without materializing persistent unpacked weights. For stacked 3D MoE expert tensors `[E, O, I]` (e.g. Gemma-4-26B-A4B and Qwen4-35B-A3B `experts.gate_up_proj` / `experts.down_proj`), indexing `experts.gate_up_proj[idx]` dequantizes only the active expert slice(s), while MoE routers (`*.router*`, `*.mlp.gate`, `*.shared_expert_gate`) and multimodal towers (`vision_tower`, `audio_tower`, `multi_modal_projector`, `visual`, `model.visual`, etc.) are strictly excluded from quantization and overlay updates.
3. **Strict Anti-Leakage Split Enforcement:** Calibration and held-out evaluation inputs fail closed on any canonical file path overlap, whitespace-normalized document SHA-256 collision, or tokenized sequence SHA-256 collision.
4. **Binary-Safe `apply-rmsnorm` Patching (Dense, MoE, & Qwen4 GDN/QSA):** Patches only uncompressed floating-point (`F32` / `F16` / `BF16`) RMSNorm / layer-scalar tensors — including Qwen4 multi-stream hyper-connection norms (`hc_attn_norm`, `hc_ffn_norm`, `output_hc_norm`, `nextn_hc_head.hc_norm`), GDN `ssm_norm`, QSA `attn_{q,k}_norm`, `indexer.{q,k}_norm`, and PLE `ple.norm_{key,query,conv}` — refuses overwriting existing `--dst` unless `--force` (or `--in-place`) is specified, blocks `--report-out` path collisions, writes atomically to a sibling temp file, re-parses the written file, and verifies **both** every non-RMSNorm / quantized / router tensor's SHA-256 and every patched RMSNorm payload's SHA-256 before replacing the destination.

---

## Verified Benchmark Results (`NVIDIA-Nemotron-3.5-Bolt-E4B`)

Measured in the offline Bolt-E4B verification campaign on `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16` (42 Transformer layers, 343 linear projections, `3,972,792,320` linear weights, `V = 262,144`) quantized to canonical symmetric `int4_g32` (`1.986 GB` packed `uint8` codes + `248.3 MB` frozen FP16 base scales = `2,131.17 MiB` linear payload; full Q4 GGUF reference `4,830 MiB`) on a single **NVIDIA GeForce RTX 5080 Laptop GPU (16 GB, `sm_120`)**.

- **Calibration (`200 × 256` inputs = `200 × 255 = 51,000` next-token prediction targets):** 85 Rust files from `mongreldb-core` + `mongreldb-cluster`.
- **Held-Out Eval (`48 × 256` inputs = `48 × 255 = 12,240` prediction targets):** 73 completely disjoint Rust files from `mindfall/src` + `mongreldb-query` (`zero_overlap_verified = true`).
- **OOD Eval (`32 × 256` inputs = `32 × 255 = 8,160` prediction targets):** Unseen English Markdown technical prose (zero Markdown in calibration).
- **Exact Recall Probe:** 8 verbatim needle-in-code prompts (`enable_thinking=False`, greedy, run via the standalone campaign harness).

### Held-Out Disjoint Rust Evaluation (`12,240` tokens)

| Arm | Trainable Params | FP16 Overlay Size | % of Q4 Model / Linear Payload | Steps / RTX 5080 Wall | Full-Vocab `KL(p_T \|\| p_S)` | KL Reduction | Top-1 Agreement | Needles | Bitstream SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **BF16 Teacher** | — | — | — | `18.9 s` pre-pass | `0.00000` | — | `100.00%` | `8/8` | — |
| **BEFORE (`int4_g32`)** | `0` | `0.00 MiB` | `0.00%` / `0.00%` | — | `0.49085` | baseline | `81.17%` | `8/8` | `4a17b020eeb4e7d3...` |
| **`rmsnorm_only`** | `560,128` | **`1.07 MiB`** | `0.022%` / `0.050%` | `150` / `453.5 s` | **`0.22622`** | **`-53.91%`** | **`87.10%` (`+5.93 pp`)** | **`8/8`** | `4a17b020eeb4e7d3...` (identical) |
| **`sb256_scale_plus_rmsnorm`** | `16,078,848` | **`30.67 MiB`** (`30.88 MiB` file) | **`0.635%`** / `1.439%` | `200` / `742.4 s` | **`0.19325`** | **`-60.63%`** | **`88.09%` (`+6.92 pp`)** | **`8/8`** | `4a17b020eeb4e7d3...` (identical) |

*Learned `scale_mult` distribution (`sb256_scale_plus_rmsnorm`): `min = 0.9275`, `max = 1.0711`, `mean = 0.99994`, `std = 0.01276`, `mean(|Δ|) = 0.01016` (~1% super-block scale adjustment).*

### FP16 Serialization Round-Trip & Out-of-Domain Generalization

Reloading the serialized `30.88 MiB` FP16 overlay (`621` tensors) onto a freshly quantized `int4_g32` model confirmed zero FP16 round-trip degradation and strong out-of-domain transfer to English Markdown prose never seen during Rust calibration:

| Eval Split | State | Full-Vocab `KL(p_T \|\| p_S)` | KL Reduction | Top-1 Agreement | Teacher / Student Entropy `H(p)` |
|---|---|---:|---:|---:|---:|
| **Held-Out Rust (`48 × 256`)** | BEFORE `int4_g32` | `0.50776` | baseline | `80.40%` | `0.4497` / `0.5770` |
| | **AFTER FP16 Overlay** | **`0.19956`** | **`-60.70%`** | **`87.18%` (`+6.78 pp`)** | `0.4497` / `0.5974` |
| **OOD English Markdown (`32 × 256`)** | BEFORE `int4_g32` | `0.59810` | baseline | `72.70%` | `0.8243` / `1.0031` |
| | **AFTER FP16 Overlay** | **`0.30039`** | **`-49.78%`** | **`79.84%` (`+7.14 pp`)** | `0.8243` / `1.0556` |

> **Metric note:** On raw unformatted documents, RLHF-post-trained chat models exhibit sharp predictive entropy (`H(p_T) = 0.45–0.82` nats vs raw document cross-entropy `2.96–4.30` nats), so mode-covering forward KL can reduce raw student NLL below the teacher (`dNLL < 0`). Strictly non-negative full-vocab `KL(p_T || p_S)` (zero if and only if `p_S == p_T`) and Top-1 teacher agreement are therefore the authoritative quantization recovery metrics.

---

## Step-by-Step Usage Guide

### 1. Train an Offline KL-Polish Overlay (`polish`)

**RMSNorm-only (`~1 MiB` FP16 overlay — drop-in compatible with any GGUF quant):**

```bash
python3 train/polish_quantized_kl.py polish \
  --model nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 \
  --mode rmsnorm_only \
  --calib-dir /path/to/calib_corpus \
  --eval-dir /path/to/disjoint_eval_corpus \
  --steps 150 \
  --lr 8e-4 \
  --seq-len 256 \
  --group-size 32 \
  --dtype bf16 \
  --save-format safetensors \
  --output-dir ./out/bolt_rmsnorm_polish
```

**Super-block scale + RMSNorm (`~31 MiB` FP16 overlay for `FrozenInt4Linear` / external `int4_g32` or MLX scale loaders):**

```bash
python3 train/polish_quantized_kl.py polish \
  --model /path/to/local/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 \
  --local-files-only \
  --mode scale_plus_rmsnorm \
  --scale-block-size 256 \
  --calib-jsonl ./data/calib_clean.jsonl.gz \
  --eval-jsonl ./data/eval_disjoint.jsonl.gz \
  --steps 200 \
  --lr 1.5e-3 \
  --lr-norms 5e-4 \
  --seq-len 256 \
  --group-size 32 \
  --dtype bf16 \
  --save-format safetensors \
  --output-dir ./out/bolt_sb256_polish
```

Outputs written atomically to `--output-dir`:
- `overlay.safetensors` (or `overlay.pt`) containing FP16 polished weights + embedded bitstream/base-scale metadata.
- `polish_report.json` with `kl_before`, `kl_after`, `kl_reduction_pct`, `top1_before`, `top1_after`, `bitstream_sha256`, `bitstream_immutable`, `base_scale_sha256`, `base_scale_immutable`, per-layer `layer_scale_block_sizes`, `overlay_bytes`, `overlay_sha256`, `param_count`, and per-tensor specs.

### 2. Apply an RMSNorm Overlay to GGUF or Safetensors (`apply-rmsnorm`)

**Patch a quantized GGUF directly (pure Python, zero `torch` required for `.safetensors` overlays, zero re-quantization):**

```bash
python3 train/polish_quantized_kl.py apply-rmsnorm \
  --overlay ./out/bolt_rmsnorm_polish/overlay.safetensors \
  --src ./models/mindfall-bolt-Q4_K_M.gguf \
  --dst ./models/mindfall-bolt-Q4_K_M-kl-polished.gguf
```

**Patch a `.safetensors` checkpoint directly (zero `torch` required for `.safetensors` overlays):**

```bash
python3 train/polish_quantized_kl.py apply-rmsnorm \
  --overlay ./out/bolt_rmsnorm_polish/overlay.safetensors \
  --src ./models/quantized_int4/model.safetensors \
  --dst ./models/quantized_int4/model_polished.safetensors
```

Notes on format compatibility and safety:
- **`rmsnorm_only` overlays work drop-in across every GGUF quantization (`Q4_K_M`, `IQ4_XS`, `Q4_0`, `Q3_K_M`, etc.)** because GGUF stores RMSNorm weights uncompressed (`F32` / `F16` / `BF16`). `apply-rmsnorm` automatically maps standard HuggingFace layer names (`model.layers.<i>.*`, `model.norm.weight`, Gemma4 `layer_scalar` / `per_layer_projection_norm`, and Qwen4 GDN/QSA `attn_hyper_connection.hc_norm`, `mlp_hyper_connection.hc_norm`, `hyper_connection_mixer.hc_norm`, `nextn_hc_head.hc_norm`, `linear_attn.norm`, `indexer.{q,k}_layernorm`, and `ple.norm_{key,query,conv}`) to GGUF tensor names (`blk.<i>.*`, `output_norm.weight`, `blk.<i>.layer_output_scale[.weight]`, `blk.<i>.hc_{attn,ffn}_norm.weight`, `output_hc_norm.weight`, `blk.<i>.nextn.hc_head_norm.weight`, `blk.<i>.ssm_norm.weight`, `blk.<i>.indexer.{q,k}_norm.weight`, `blk.<i>.ple_norm_{key,query,conv}.weight`, etc.), or accepts an explicit `--name-map map.json` (which still enforces RMSNorm/layer-scalar-only targets and rejects routers, multimodal tensors, scales, and biases).
- **`scale_plus_rmsnorm` overlays (`*.scale_mult`)** cover both 2D `FrozenInt4Linear` layers and stacked 3D MoE expert tensors (`FrozenInt4Expert3D`, excluding routers) and are consumed by `FrozenInt4Linear` / `FrozenInt4Expert3D` / `verify --model` or external scale-aware `int4_g32` / `.safetensors` / MLX-4bit scale loaders — `polish_quantized_kl.py` does not rewrite raw GGUF `Q4_K_M` super-block encodings or emit MLX checkpoints directly. `apply-rmsnorm` refuses overlays containing `*.scale_mult` by default unless `--ignore-scale-mult` is explicitly passed to apply only the RMSNorm subset.
- **Overwrite & collision protection:** `apply-rmsnorm` refuses overwriting an existing `--dst` unless `--force` is passed (or `--in-place` for atomic same-file replacement) and refuses `--report-out` paths colliding with `--src`, `--dst`, `--overlay`, `--name-map`, or `--norm-weight-offsets`.
- **Mindfall GGUF contract re-stamping:** If `--src` already carries a `mindfall.canonical_tensor_sha256` stamp from `train/pack_mindfall_gguf.py`, the patch summary sets `"requires_restamp": true`. Re-stamp the patched GGUF before running `mindfall_runtime --verify-gguf`, for example:
  `python3 train/pack_mindfall_gguf.py stamp ./models/mindfall-bolt-Q4_K_M-kl-polished.gguf ./models/mindfall-bolt-Q4_K_M-kl-polished-stamped.gguf --mode mongrel_kv_v2`
- **Zero-offset vs `+1.0` RMSNorm convention:** Overlays store raw HuggingFace weights directly from the polished checkpoint. Standard direct-multiplicative GGUFs (Gemma 4 Bolt-E4B / 26B-A4B, Llama, Mistral, Qwen2, Qwen3) default to `0.0` offset. Mixed zero-centered GGUF architectures (`qwen4exp`, `qwen3next`, `qwen35`, `qwen35moe`, `clef2` — where `llama.cpp` converts zero-centered `1 + w` RMSNorms/HC/PLE/indexer norms with `+1.0` while keeping `blk.*.ssm_norm.weight` and `layer_output_scale` direct `w`) are detected automatically from `general.architecture`: omitting `--norm-weight-offset` automatically applies `+1.0` to zero-centered norms and `0.0` to `ssm_norm`/`layer_output_scale` (recorded in `norm_weight_offsets_applied`), while passing an explicit uniform `--norm-weight-offset` on those architectures, omitting `general.architecture` on a GGUF containing mixed-arch norm signatures, or passing a cross-convention `--name-map` (mapping a direct-multiplicative key to a zero-centered target or vice versa) fails closed unless explicit per-key `--norm-weight-offsets map.json` covers the tensors. Legacy Gemma 1/2/3 GGUFs using uniform `1 + w` conversion can pass `--norm-weight-offset 1.0`, and custom mixed-convention architectures can pass `--norm-weight-offsets map.json` (layer-scalar tensors remain exempt from the global offset).

### 3. Verify Overlay & Report Integrity (`verify`)

**Offline integrity verification (zero `torch` required for `.safetensors` overlays; `.pt` overlays require `torch`):**

```bash
python3 train/polish_quantized_kl.py verify \
  --report ./out/bolt_rmsnorm_polish/polish_report.json
```

**Optional live PyTorch held-out KL verification against the base model:**

```bash
python3 train/polish_quantized_kl.py verify \
  --report ./out/bolt_sb256_polish/polish_report.json \
  --model nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 \
  --eval-dir /path/to/disjoint_eval_corpus \
  --dtype bf16
```

---

## Calibration Data Hygiene

Follow Mindfall's commercial-clean and anti-leakage standards (see [v44_training_data.md](v44_training_data.md)):

- Use **commercial-clean** calibration corpora only (permissive code/docs/text; never mix `CC-BY-NC` or `CC-BY-SA` data into commercial release overlays).
- Keep calibration inputs **strictly disjoint** from all held-out evaluation splits and benchmark sets (`LongMemEval-S`, `Locked-120`, `HotpotQA-500`, `Suite 1`, `GenCap`).
- Prefer **domain-diverse calibration** (e.g., mixed code + technical prose / chat transcripts) when polishing general-purpose release checkpoints; even Rust-only calibration transferred `-49.78%` KL / `+7.14 pp` Top-1 to unseen English Markdown prose, and mixing 150–200 diverse sequences avoids overfitting small parameter budgets.
- `train/polish_quantized_kl.py` enforces three automatic fail-closed overlap checks (canonical file paths, normalized document SHA-256, and tokenized chunk SHA-256) before running optimization.

---

## When to Use vs When NOT to Use

| Target Checkpoint / Regime | Recommendation | Rationale |
|---|---|---|
| **4-bit quantized checkpoints (`Q4_K_M`, `IQ4_XS`, `int4_g32`, `MLX-4bit`)** | **High value — USE** | 4-bit quantization introduces `~0.4–0.6` nats of full-vocab KL drift; `rmsnorm_only` (`~1 MiB`) recovers `~54%` KL and `scale_plus_rmsnorm` (`~31 MiB`) recovers `~61%` KL with zero inference speed penalty. |
| **4-bit MoE experts & MTP / speculative draft preservation** | **High value — USE** | 4-bit MoE router/expert mismatch and multi-token prediction (MTP) draft-head acceptance drops are sensitive to logit calibration; frozen-bitstream KL polish restores teacher logit alignment (`+6–7 pp` Top-1 agreement) while keeping quantized expert blocks untouched. |
| **2-bit / 3-bit GGUF checkpoints (`Q2_K`, `Q3_K_M`, `IQ3_XXS`)** | **Compatible for `rmsnorm_only`** | `apply-rmsnorm` patches uncompressed `F32`/`F16`/`BF16` RMSNorm weights without touching sub-4-bit quantized blocks, though KL recovery should be verified on a held-out split (`polish` currently quantizes its training student to `int4_g32`, not Q2/Q3). |
| **FP8 checkpoints (e.g., `Qwen4-35B-A3B-FP8`)** | **Minimal gain — DO NOT USE** | FP8 (`E4M3`) is already near-lossless relative to BF16 (`KL` drift is tiny), so post-quantization RMSNorm/scale polish offers negligible headroom and is not worth the extra calibration step. |
| **Unquantized BF16 / FP16 checkpoints** | **DO NOT USE** | Teacher and student are already identical (`KL = 0.0`). |
