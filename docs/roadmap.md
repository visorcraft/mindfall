# Mindfall roadmap

## Delivered through 2026-12-29

The [benchmarks](benchmarks.md) identify the evaluated adapters, baselines and exact test conditions. An engine feature can ship before a model completes qualification.

| Area | Delivered | Remaining evaluation |
|---|---|---|
| Native runtime | Rust ingestion, bi-temporal retrieval, scoped graph exploration, MCP, explicit citation checks and page-backed recall | Preserve snapshot, invalidation and tenant isolation checks as state formats evolve. |
| Bolt E4B | `s2_v8_180_s2v6cf / checkpoint-80` at 49.80% Wu25 and certified companion 40 at 49.00%. The step-80 GGUF passed Zhouyi V3 and ARM64 NEON verification. | Investigate the 4.60-point gap to the `v8/180` text teacher while preserving low false abstention and exact recall. |
| Cascade 3-30B-A3B | `v9 / adapter_final` scored 48.80% with zero-shot CHSP and 48.60% with text. | Track answerable accuracy independently of abstentions. Measure hybrid edge parity separately from Bolt. |
| Qwen4-35B-A3B | MHSP v2 supports mixed QSA precision and quantized GDN state. Provisional champion `student_v3/20` reached **57.20%** (37/40) against frozen Text RAG (56.80%) and trained `v8/140` (54.40%); `student_v3/30` scored 56.60% (37/40) and `student_v3/10` scored 56.00% (36/40). | Complete HotpotQA-500, remaining `student_v4`/`v9` comparisons, security, OOD and hardware qualification before final promotion. |

## Qwen4 evaluation queue

- Training completed for `student_v3` and `student_v4`. All three `student_v3` checkpoints have full Wu25 results (step 20 **57.20%** provisional champion, step 30 56.60%, step 10 56.00%); HotpotQA-500 is running on step 20 while `student_v4` completes Locked-120 and Wu25.
- `student_v4_from_base` completed 40 steps. Step 10 reached 37/40 GenCap but only 0.5917 Locked-120 abstention accuracy; step 40 scored 34/40 GenCap-192 and is running Locked-120.
- Stage 1 `v9a` and `v9b` are running. The first tests evidence discrimination and the second emphasizes multi-session and temporal reasoning. `v9c` completed 40 steps (GenCap: step 15 36/40, step 25 38/40, step 40 36/40) and is running dual-arm Locked-120 and Wu25.

## Release checks

Use the [training playbook](champion_training_playbook.md) to reproduce the candidate and the [gate guide](gate_optimization_guide.md) to compare it on identical evidence. Verify state format, scope, cold and warm recall, and memory-off behavior on the target engine. The [deployment guide](deployment-tripi.md) covers TriPi and the state-enabled `llama.cpp` branch.
