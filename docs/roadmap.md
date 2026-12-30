# Mindfall™ roadmap

## Delivered through 2026-12-29

The [benchmarks](benchmarks.md) identify the evaluated adapters, baselines and exact test conditions. An engine feature can ship before a model completes qualification.

| Area | Delivered | Remaining evaluation |
|---|---|---|
| Native runtime | Rust ingestion, bi-temporal retrieval, scoped graph exploration, MCP, explicit citation checks and page-backed recall | Preserve snapshot, invalidation and tenant isolation checks as state formats evolve. |
| Bolt E4B | `s2_v8_180_s2v6cf / checkpoint-80` at **48.40%** clean anonymized Wu25 (`54.40%` paired Text-RAG; `W20` `44.00%`; `v8/180` `T 56.20% / F 56.60% / FQ 55.60% / G 47.60% / Q 47.20%`; Frozen Base `T 44.80% / F 44.60% / G 40.40% / Q 40.80%`, `phi-4` `κ = 0.8092`). The step-80 GGUF passed Zhouyi V3 and ARM64 NEON verification. | Close the sparse-global vs full-layer quantized (`FQ`) gap while preserving low false abstention and 23.20 MB edge page size. |
| Cascade 3-30B-A3B | `v9 / adapter_final` scored **48.00%** clean anonymized Wu25 (`phi-4` `57.60%`) with zero-shot CHSP vs `48.60%` (`phi-4` `59.00%`) with text (`κ = 0.777`) and `35.80%` Frozen Base Text-RAG; HotpotQA-500 `66.8%` > `65.8%` text. | Measure hybrid edge parity on target hardware separately from Bolt. |
| Qwen4-35B-A3B | MHSP v2 champion `qwen4_stage2_mhsp_v2_student_c2 / checkpoint-35` reached **57.00%** clean anonymized Wu25 (`285/500`, `58.09%` non-abs, `2.77%` FA, `36/40` GenCap; `phi-4` `62.80%`, `κ = 0.842–0.856`), beating paired Text-RAG (`56.20%`, `phi-4` `62.40%`), full-40L BF16 MHSP (`56.80%`, `phi-4` `64.00%`), Frozen Base Text-RAG (`56.80%`), and `v8/140` (`55.60%`) alongside direct parent `v9c/25` (`58.00%`); passed unseen OOD 50/50, Suite 1 100% (0 leaks), HotpotQA-500 (`73.60%` > `72.40%` RAG), Shuffled-V ablation, `Q4_K_M-tripi2d` GGUF (`4/4` recall), and CIX P1 `tripi v2.1.0` Row 6 (`1,222.24 ms` warm = `63.07×` cold RAG, `13.76 tok/s`, `71.80 MiB` page). | Complete any follow-on multi-turn / long-horizon benchmarks. |

## Qwen4 qualification summary

- Final Champion **`qwen4_stage2_mhsp_v2_student_c2 / checkpoint-35`** is fully qualified on clean anonymized LongMemEval-S (`57.00%` Wu25 / `62.80%` `phi-4`, beating paired Text-RAG `56.20%` / `62.40%` and full-40L BF16 `56.80%`), GenCap (`36/40`), Locked-120 (`0.2754 / 0.2977 / 0.9833`), HotpotQA-500 (`73.60%` vs `72.40%` RAG), unseen OOD (`50/50`, `0` leaks), Suite 1 (`100%`, `0` leaks on `same_dist` + `ood_format`), Shuffled-V (`-80.97%` sym / `-52.47%` ans; `-77.27%` / `-55.83%` with GDN reset), `Q4_K_M-tripi2d` GGUF (`4/4` recall, `mem_off_eq: true`), and CIX P1 `tripi v2.1.0` (`1,222.24 ms` warm = `63.07×` cold RAG, `13.76 tok/s`, `71.80 MiB`).
- Stage-1 Text-RAG baselines under clean anonymized IDs: `v9c/25` (`58.00%` Wu25, `38/40` GenCap — `C2/35`'s direct Stage-1 parent) and `v8/140` (`55.60%` Wu25, `37/40` GenCap — Row-5 GGUF baseline).

## Release checks

Use the [training playbook](champion_training_playbook.md) to reproduce the candidate and the [gate guide](gate_optimization_guide.md) to compare it on identical evidence. Verify state format, scope, cold and warm recall, and memory-off behavior on the target engine. The [deployment guide](deployment-tripi.md) covers TriPi and the state-enabled `llama.cpp` branch.
