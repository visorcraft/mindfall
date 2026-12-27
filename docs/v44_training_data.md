# Approach 2 v44 training data

Run `python3 train/build_v44_clean_training_data.py` in the offline training environment with Torch, Transformers and the local Bolt tokenizer at `/work/mindfall_backups/adapters/b7_assertive_ckpt5`. Run `python3 -m unittest train/test_v44_training_data.py` afterward to check the saved files. The build reads v4.3 and the original conflict slice and writes only under `/work/mindfall_backups/data/v44_clean/`.

Use `p4_approach1_sft_v44_docs_train.jsonl.gz` as the main SFT input. It already includes every row in `v44_multisession_personal_sft.jsonl`. Use `multidoc_conflict_sft_v2.jsonl` separately as extra SFT. The main file uses the trainer's standalone `question`, `doc_txt`, `answer`, `source` format.

The build discards clipped distractors and rebuilds closed memory blocks from complete cited evidence. All archived SWE prompts hit the upstream 1,000-character issue cap. The retained patches teach extraction of added lines, and complete Cargo manifests teach version lookup. These tasks have narrower coverage than issue resolution. The manifest separates overlapping diagnostic flags from exclusive removals. Length and lexical checks are heuristics.

The personal slice contains 600 examples per answerable category plus 40 pairs where a requested attribute is withheld in the second example. The first example of each pair is included in the 600 aggregation examples. The post-hoc audit checks questions, question-answer pairs and normalized word eight-grams against LongMemEval-S and Locked-120. It joins the locked retrieval records to the corresponding chat labels by query ID and checks domains. An archived match is excluded. A synthetic match stops the build.

The manifest records counts, conflict corrections by one-based line, source attribution, SHA-256 digests and per-file loader checks. The checks use the eval packer with a 2,048-token document limit, require nonempty memory and retained citations, and include EOS in the 1,024-token QA budget.

## Balanced v4

Run `/tmp/ven44/bin/python train/build_v44_balanced_v4_dataset.py` from the Mindfall root. The builder reads all 6,012 pinned v3 examples, the v4.3 training archive and local evaluation manifests. It writes only under `/work/mindfall_backups/data/v44_balanced_v4/`. The W21 tokenizer has the same tokenizer JSON digest as the v3 Bolt tokenizer.

The main archive retains 5,853 v3 rows. The build excludes 108 Python targets that fail parsing or loader checks and 51 legacy rows with archive diagnostics or mutation language. It rewords 40 stock refusals shared with Suite 1 and preserves their abstention labels. The 1,600 new examples use commit metadata, Rust source and complete statements from patch excerpts. They teach extraction and change identification. The selection caps each path at 12 examples and each literal answer at six across the additions.

The audit compares normalized question and answer text and individual evidence bodies against Locked-120 labels and retrieval hits, LongMemEval-S sessions, HotpotQA-500 chunks and both Suite 1 splits with their evaluation bank. Provenance and PII checks use source filters and text patterns. The manifest records hashes and token maxima. The trainer uses raw paired tokens for the 288 OOD twin pairs (576 rows), and the evaluation packer for the main and conflict files. Use the conflict file separately with upsampling set to two.

For the end-to-end two-stage recipe, forensic audit, and iteration workflow using these datasets across Bolt E4B, Cascade 3, and Qwen4, see [champion_training_playbook.md](champion_training_playbook.md).
