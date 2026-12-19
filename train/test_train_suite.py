#!/usr/bin/env python3
"""Local CPU unit & synthetic smoke test suite for Mindfall training/eval scripts."""

from __future__ import annotations

import gzip
import importlib.util
import json
import py_compile
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TRAIN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAIN_DIR))

import approach2_cross_attn as a2
import eval_approach1 as ev1
import memory_protocol as mp
import train_approach1_lora as t1
import train_retriever_150m as tr

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


class TestCompileAndContracts(unittest.TestCase):
    def test_py_compile_all_scripts(self) -> None:
        py_files = sorted(TRAIN_DIR.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 5)
        for path in py_files:
            py_compile.compile(str(path), doraise=True)

    def test_zero_python_on_mongreldb_contract(self) -> None:
        forbidden = ("import mongreldb", "from mongreldb", "mongreldb_kit_python", "pyo3")
        for path in sorted(TRAIN_DIR.glob("*.py")):
            if path.name == Path(__file__).name:
                continue
            src = path.read_text(encoding="utf-8").lower()
            for token in forbidden:
                self.assertNotIn(token, src, f"Forbidden token {token!r} found in {path.name}")


class TestMemoryProtocol(unittest.TestCase):
    def test_parse_mem_queries(self) -> None:
        text = (
            '<mem_query mode="hybrid" repo="mindfall">MindfallStore search</mem_query>\n'
            '<mem_query mode="as_of" as_of="1700000000000000000">old schema</mem_query>\n'
            '<mem_query mode="as_of">missing timestamp</mem_query>\n'
            '<mem_query mode="bogus">bad mode</mem_query>\n'
            '<mem_query mode="exact">unclosed'
        )
        qs = mp.parse_mem_queries(text)
        self.assertEqual(len(qs), 5)
        self.assertTrue(qs[0].valid)
        self.assertEqual(qs[0].mode, "hybrid")
        self.assertEqual(qs[0].repo, "mindfall")
        self.assertTrue(qs[1].valid)
        self.assertEqual(qs[1].mode, "as_of")
        self.assertFalse(qs[2].valid)
        self.assertFalse(qs[3].valid)
        self.assertFalse(qs[4].valid)

    def test_parse_mem_supersedes_and_writes(self) -> None:
        text = (
            '<mem_supersede id="42">replaced by new API</mem_supersede>\n'
            '<mem_supersede id="99"/>\n'
            '<mem_supersede>no id</mem_supersede>\n'
            '<mem_write kind="symbol" symbol="MindfallStore::open">opens store</mem_write>'
        )
        sups = mp.parse_mem_supersedes(text)
        self.assertEqual(len(sups), 3)
        self.assertTrue(sups[0].valid and sups[0].target_id == "42")
        self.assertTrue(sups[1].valid and sups[1].target_id == "99")
        self.assertFalse(sups[2].valid)

        writes = mp.parse_mem_writes(text)
        self.assertEqual(len(writes), 1)
        self.assertTrue(writes[0].valid)

    def test_f32_matrix_roundtrip_and_finiteness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "emb.f32"
            arr = np.arange(24, dtype=np.float32).reshape(4, 6)
            mp.write_f32_matrix(p, arr)
            loaded = mp.read_f32_matrix(p, dim=6, expected_rows=4)
            np.testing.assert_array_equal(arr, loaded)

            bad = arr.copy()
            bad[1, 2] = np.nan
            with self.assertRaises(ValueError):
                mp.write_f32_matrix(Path(tmp) / "bad.f32", bad)


class TestRetriever150M(unittest.TestCase):
    def test_load_contrastive_jsonl_gz_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gz_path = Path(tmp) / "train.jsonl.gz"
            rec = {
                "id": "pair-1",
                "domain": "code",
                "source": "mongreldb",
                "license": "Apache-2.0",
                "query": "How does LearnedRange handle i64::MAX?",
                "positive": "valid_to_ts uses non-null i64::MAX sentinel.",
                "negatives": ["recall_telemetry logs latency."],
                "metadata": {"repo": "mindfall"},
            }
            with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            loaded = tr.load_contrastive_records([gz_path])
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["query"], rec["query"])
            self.assertEqual(loaded[0]["hard_negatives"], rec["negatives"])

    def test_infonce_loss_numpy_ordering(self) -> None:
        q = np.eye(4, dtype=np.float32)
        p_aligned = np.eye(4, dtype=np.float32)
        p_shifted = np.roll(p_aligned, 1, axis=0)
        loss_good = tr.compute_infonce_loss_numpy(q, p_aligned, temperature=0.1)
        loss_bad = tr.compute_infonce_loss_numpy(q, p_shifted, temperature=0.1)
        self.assertLess(loss_good, loss_bad)

    @unittest.skipUnless(HAS_TORCH and HAS_SAFETENSORS, "torch/safetensors not installed locally")
    def test_retriever_synthetic_smoke_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            drive_dir = Path(tmp) / "drive"
            corpus_path = Path(tmp) / "corpus.jsonl"
            corpus_path.write_text(
                json.dumps({"id": 1, "content": "MindfallStore hybrid search"}) + "\n"
                + json.dumps({"id": 2, "content": "LearnedRange valid_to_ts"}) + "\n",
                encoding="utf-8",
            )
            args = tr.build_arg_parser().parse_args(
                [
                    "--output-dir", str(out_dir),
                    "--drive-dir", str(drive_dir),
                    "--synthetic-smoke",
                    "--cpu",
                    "--no-bf16",
                    "--embed-dim", "32",
                    "--batch-size", "4",
                    "--grad-accum-steps", "1",
                    "--max-steps", "2",
                    "--save-steps", "2",
                    "--reencode-corpus", str(corpus_path),
                ]
            )
            summary = tr.train(args)
            self.assertEqual(summary["status"], "ok")
            self.assertTrue((out_dir / "final" / "model.safetensors").exists())
            self.assertTrue((drive_dir / "final" / "model.safetensors").exists())
            reenc = mp.read_f32_matrix(out_dir / "final" / "corpus_emb_32.f32", dim=32, expected_rows=2)
            self.assertEqual(reenc.shape, (2, 32))


class TestApproach1LoRAMasking(unittest.TestCase):
    def test_mem_result_strict_masking_and_assertion(self) -> None:
        tok = t1.CharOffsetSmokeTokenizer()
        example = t1.build_synthetic_sft_examples(n=1)[0]
        text, prompt_end = t1.render_sft_example(example)
        item, stats = t1.tokenize_and_mask_example(text, prompt_end, tok, max_seq_len=512)

        self.assertGreater(stats.mem_result_spans, 0)
        self.assertGreater(stats.mem_result_tokens_masked, 0)
        self.assertGreater(stats.prompt_tokens_masked, 0)
        self.assertGreater(stats.supervised_tokens, 0)

        # Verify that corrupting ANY masked <mem_result> label triggers AssertionError
        enc = tok(text, truncation=True, max_length=512, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        spans = mp.find_mem_result_char_spans(text)
        s0, e0 = spans[0]
        corrupted = list(item["labels"])
        found_idx = None
        for idx, (ts, te) in enumerate(offsets):
            if ts < e0 and te > s0:
                found_idx = idx
                break
        self.assertIsNotNone(found_idx)
        corrupted[found_idx] = 77
        with self.assertRaises(AssertionError):
            t1.verify_mem_result_masking(text, corrupted, offsets)

    def test_truncated_trailing_mem_result_is_masked(self) -> None:
        tok = t1.CharOffsetSmokeTokenizer()
        text = (
            '<mem_query mode="hybrid">foo</mem_query>\n'
            '<mem_result>\n[mem:1] truncated payload without closing tag'
        )
        item, stats = t1.tokenize_and_mask_example(text, 0, tok, max_seq_len=512)
        self.assertEqual(stats.mem_result_spans, 1)
        self.assertGreater(stats.mem_result_tokens_masked, 0)
        # Ensure tail tokens are all -100
        self.assertEqual(item["labels"][-1], -100)

    def test_gguf_script_generation(self) -> None:
        script = t1.generate_gguf_export_instructions(
            Path("/tmp/merged"),
            Path("/tmp/gguf"),
            quant="Q4_K_M",
            model_tag="mindfall-nemotron-bolt-e4b",
        )
        self.assertIn("convert_hf_to_gguf.py", script)
        self.assertIn("llama-quantize", script)
        self.assertIn("Q4_K_M", script)
        self.assertIn("Nemotron-3.5-Bolt-E4B-mmproj-BF16.gguf", script)

    def test_self_closing_mem_result_is_masked_without_swallowing_assistant_text(self) -> None:
        tok = t1.CharOffsetSmokeTokenizer()
        text = (
            '<mem_write kind="symbol" symbol="src/lib.rs">new fact</mem_write>\n'
            '<mem_result op="write" id="7" symbol="src/lib.rs"/>\n'
            'Recorded the update [mem:7].'
        )
        spans = mp.find_mem_result_char_spans(text)
        self.assertEqual(len(spans), 1)
        self.assertEqual(
            text[spans[0][0] : spans[0][1]],
            '<mem_result op="write" id="7" symbol="src/lib.rs"/>',
        )
        item, stats = t1.tokenize_and_mask_example(text, 0, tok, max_seq_len=512)
        self.assertEqual(stats.mem_result_spans, 1)
        self.assertGreater(stats.mem_result_tokens_masked, 0)
        self.assertGreater(stats.supervised_tokens, 0)
        # Trailing assistant text ("Recorded the update [mem:7].") must stay supervised
        self.assertNotEqual(item["labels"][-1], -100)

    def test_primary_backbone_defaults_and_multimodal_freezing(self) -> None:
        a1_default = t1.build_arg_parser().parse_args(["--output-dir", "/tmp/o"])
        self.assertEqual(t1.resolve_model_name(a1_default), "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")
        self.assertEqual(a1_default.gguf_quant, "Q4_K_M")

        a1_qwen = t1.build_arg_parser().parse_args(
            ["--output-dir", "/tmp/o", "--model-preset", "qwen3-4b"]
        )
        self.assertEqual(t1.resolve_model_name(a1_qwen), "Qwen/Qwen3-4B-Instruct-2507")

        a1_override = t1.build_arg_parser().parse_args(
            ["--output-dir", "/tmp/o", "--model-preset", "qwen3-4b", "--model", "google/gemma-4-E2B-it"]
        )
        self.assertEqual(t1.resolve_model_name(a1_override), "google/gemma-4-E2B-it")

        a2_args = a2.build_arg_parser().parse_args(["--output-dir", "/tmp/o"])
        self.assertEqual(a2_args.model, "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16")

        # Dummy multimodal model object checking freeze_multimodal_towers & LoRA regex scoping
        class FakeParam:
            def __init__(self, requires_grad: bool = True) -> None:
                self.requires_grad = requires_grad

        class FakeMultimodalModel:
            def __init__(self) -> None:
                self._params = {
                    "model.vision_tower.encoder.layers.0.q_proj.weight": FakeParam(True),
                    "model.audio_tower.layers.0.k_proj.weight": FakeParam(True),
                    "model.multi_modal_projector.linear.weight": FakeParam(True),
                    "model.embed_vision.weight": FakeParam(True),
                    "model.embed_audio.weight": FakeParam(True),
                    "model.language_model.layers.0.self_attn.q_proj.weight": FakeParam(True),
                }

            def named_parameters(self):
                return self._params.items()

        mm = FakeMultimodalModel()
        with self.assertRaises(AssertionError):
            t1.assert_multimodal_towers_frozen(mm)

        frozen = t1.freeze_multimodal_towers(mm)
        self.assertEqual(frozen, 5)
        t1.assert_multimodal_towers_frozen(mm)
        self.assertTrue(mm._params["model.language_model.layers.0.self_attn.q_proj.weight"].requires_grad)

        target_regex = t1.resolve_lora_target_modules(mm, t1.MODEL_PRESETS["nemotron-bolt-e4b"])
        self.assertIsInstance(target_regex, str)
        self.assertIn("language_model", target_regex)

    def test_chat_template_passes_enable_thinking_false(self) -> None:
        calls = []

        class RecordingTokenizer:
            chat_template = "dummy"

            def apply_chat_template(
                self,
                messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=True,
            ):
                calls.append(enable_thinking)
                return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

        rec = t1.build_synthetic_sft_examples(n=1)[0]
        full_text, prompt_end = t1.render_sft_example(
            rec, tokenizer=RecordingTokenizer(), enable_thinking=False
        )
        self.assertTrue(len(full_text) > prompt_end > 0)
        self.assertEqual(calls, [False, False])

    @unittest.skipUnless(HAS_TORCH, "torch not installed locally")
    def test_approach1_lora_synthetic_smoke_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "out"
            args = t1.build_arg_parser().parse_args(
                [
                    "--output-dir", str(out_dir),
                    "--synthetic-smoke",
                    "--cpu",
                    "--no-bf16",
                    "--batch-size", "2",
                    "--grad-accum-steps", "1",
                    "--max-steps", "2",
                    "--save-steps", "2",
                ]
            )
            summary = t1.train(args)
            self.assertEqual(summary["status"], "ok")
            self.assertTrue((out_dir / "export_gguf.sh").exists())


class TestEvalApproach1(unittest.TestCase):
    def test_closed_loop_and_metrics(self) -> None:
        corpus = [
            {
                "id": 101,
                "repo_id": 1,
                "domain": "mindfall",
                "state": "active",
                "memory_kind": "symbol",
                "symbol_path": "MindfallStore::search",
                "content": "fn search() runs hybrid RRF retrieval.",
                "valid_from_ts": 100,
                "valid_to_ts": 1000,
            },
            {
                "id": 102,
                "repo_id": 1,
                "domain": "mindfall",
                "state": "superseded",
                "memory_kind": "symbol",
                "symbol_path": "MindfallStore::old_search",
                "content": "fn old_search() deprecated.",
                "valid_from_ts": 10,
                "valid_to_ts": 100,
            },
        ]
        bank = ev1.FlatFileMemoryBank(corpus)
        # Active query must exclude superseded row 102
        hits = bank.search("search", mode="hybrid", repo="mindfall")
        self.assertEqual([h["id"] for h in hits], [101])
        # as_of=50 must return historical row 102 and exclude future row 101
        hist_hits = bank.search("search", mode="as_of", repo="mindfall", as_of="50")
        self.assertEqual([h["id"] for h in hist_hits], [102])

        # Closed-loop interception test
        calls = {"n": 0}

        def mock_gen(prompt: str) -> str:
            calls["n"] += 1
            if calls["n"] == 1:
                return '<mem_query mode="hybrid" repo="mindfall">MindfallStore::search</mem_query>'
            return (
                "The function `MindfallStore::search` runs hybrid RRF retrieval [mem:101].\n"
                '<mem_supersede id="102">replaced by 101</mem_supersede>'
            )

        trace, lat_ms, ret_ids, inj_events = ev1.run_closed_loop_single(
            "Question", bank, mock_gen, max_hops=3
        )
        self.assertTrue(len(ret_ids) >= 1)
        self.assertTrue(len(inj_events) >= 1)
        self.assertIn("<mem_result>", trace)
        self.assertIn("[mem:101]", trace)
        self.assertGreaterEqual(lat_ms, 0.0)

        gold = {
            "id": "q1",
            "domain": "mindfall",
            "expected_mode": "hybrid",
            "gold_ids": [101],
            "expected_supersede_ids": ["102"],
            "expected_answer": "MindfallStore::search handles hybrid retrieval.",
            "abstain": False,
        }
        scored = ev1.score_single_prediction(gold, trace)
        self.assertTrue(scored["query_syntax_valid"])
        self.assertTrue(scored["mode_correct"])
        self.assertEqual(scored["sup_tp"], 1)
        self.assertEqual(scored["citations_grounded"], 1)
        self.assertEqual(scored["citations_hallucinated"], 0)
        self.assertEqual(scored["symbol_fidelity"], 1.0)
        self.assertTrue(scored["abstain_correct"])

    def test_offline_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            eval_p = Path(tmp) / "eval.jsonl"
            pred_p = Path(tmp) / "preds.jsonl"
            out_dir = Path(tmp) / "out"
            eval_p.write_text(
                json.dumps(
                    {
                        "id": "e1",
                        "domain": "code",
                        "expected_mode": "as_of",
                        "as_of_ts": 500,
                        "gold_ids": [7],
                        "expected_answer": "Database::apply_staged_txn_writes",
                        "abstain": False,
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "id": "e2",
                        "domain": "memory",
                        "expected_mode": "hybrid",
                        "gold_ids": [],
                        "abstain": True,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            pred_p.write_text(
                json.dumps(
                    {
                        "id": "e1",
                        "prediction": (
                            '<mem_query mode="as_of" as_of="500">apply_staged_txn_writes</mem_query>\n'
                            "<mem_result>\n[mem:7] Database::apply_staged_txn_writes\n</mem_result>\n"
                            "Uses `Database::apply_staged_txn_writes` [mem:7]."
                        ),
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "id": "e2",
                        "prediction": (
                            '<mem_query mode="hybrid">unknown fact</mem_query>\n'
                            "<mem_result>\n(no matching memories)\n</mem_result>\n"
                            "I cannot determine this because no relevant memory found."
                        ),
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [
                    sys.executable,
                    str(TRAIN_DIR / "eval_approach1.py"),
                    "--mode", "offline",
                    "--eval-data", str(eval_p),
                    "--predictions", str(pred_p),
                    "--out-dir", str(out_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn('"status": "ok"', res.stdout)
            report = json.loads((out_dir / "eval_approach1_results.json").read_text(encoding="utf-8"))
            self.assertEqual(report["metrics"]["temporal_routing_accuracy"]["mean"], 1.0)
            self.assertEqual(report["metrics"]["abstention"]["abstention_accuracy"]["mean"], 1.0)
            self.assertTrue((out_dir / "eval_approach1_report.md").exists())


class TestApproach2CrossAttn(unittest.TestCase):
    def test_head_to_head_comparison_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gold_p = Path(tmp) / "gold.jsonl"
            a1_p = Path(tmp) / "a1.jsonl"
            a2_p = Path(tmp) / "a2.jsonl"
            out_dir = Path(tmp) / "out"

            gold_p.write_text(
                json.dumps(
                    {
                        "id": "c1",
                        "gold_ids": [10, 11],
                        "expected_answer": "Commit b53da9f fixes Rerank::ExactVector.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            a1_p.write_text(
                json.dumps(
                    {
                        "id": "c1",
                        "prediction": "Commit b53da9f fixes Rerank::ExactVector [mem:10].",
                        "retrieved_ids": [10, 11],
                        "latency_ms": 42.5,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            a2_p.write_text(
                json.dumps(
                    {
                        "id": "c1",
                        "prediction": "A commit fixes exact vector reranking.",
                        "retrieved_ids": [10],
                        "latency_ms": 18.0,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    sys.executable,
                    str(TRAIN_DIR / "approach2_cross_attn.py"),
                    "--eval-compare",
                    "--gold-eval", str(gold_p),
                    "--approach1-preds", str(a1_p),
                    "--approach2-preds", str(a2_p),
                    "--output-dir", str(out_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            rep = json.loads((out_dir / "approach2_vs_approach1_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["approach1"]["exact_symbol_fidelity"]["mean"], 1.0)
            self.assertEqual(rep["approach2"]["exact_symbol_fidelity"]["mean"], 0.0)
            self.assertTrue((out_dir / "approach2_vs_approach1_report.md").exists())

    @unittest.skipUnless(HAS_TORCH and HAS_SAFETENSORS, "torch/safetensors not installed locally")
    def test_approach2_synthetic_smoke_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "a2_out"
            args = a2.build_arg_parser().parse_args(
                [
                    "--output-dir", str(out_dir),
                    "--synthetic-smoke",
                    "--cpu",
                    "--no-bf16",
                    "--mem-dim", "32",
                    "--max-steps", "3",
                ]
            )
            summary = a2.run_train(args)
            self.assertEqual(summary["status"], "ok")
            self.assertLessEqual(summary["step0_identity_max_diff"], 1e-6)
            self.assertTrue(summary["query_heads_grad_nonzero"])
            self.assertTrue(summary["cross_attn_grad_nonzero"])
            self.assertGreater(summary["query_heads_delta_norm"], 0.0)
            self.assertGreater(summary["cross_attn_delta_norm"], 0.0)
            self.assertTrue((out_dir / "final" / "approach2_adapter.safetensors").exists())

    @unittest.skipUnless(HAS_TORCH, "torch not installed locally")
    def test_approach2_kv_cache_1token_decode_shape(self) -> None:
        (
            torch,
            _nn,
            _F,
            FlatF32MemoryBank,
            _MidLayerQueryHead,
            _ZeroInitMemoryCrossAttention,
            MindfallApproach2Model,
            TinySyntheticDecoderLM,
        ) = a2.build_approach2_torch_modules()
        base = TinySyntheticDecoderLM(vocab_size=128, d_model=32, n_layers=4)
        bank = FlatF32MemoryBank(torch.randn(16, 24))
        model = MindfallApproach2Model(
            base_decoder=base,
            decoder_layers=a2.locate_decoder_layers(base),
            d_model=32,
            d_mem=24,
            tap_layers=[1, 3],
            num_heads=4,
            top_k=4,
            memory_bank=bank,
        )
        model.assert_base_decoder_frozen()
        # Simulate KV-cached 1-token decode step where attention_mask spans full cache len=16
        step_input_ids = torch.randint(1, 127, (2, 1))
        full_kv_attn_mask = torch.ones((2, 16), dtype=torch.long)
        with torch.no_grad():
            out = model(input_ids=step_input_ids, attention_mask=full_kv_attn_mask)
        self.assertEqual(tuple(out.logits.shape), (2, 1, 128))
        self.assertTrue(torch.isfinite(out.logits).all())
        self.assertEqual(set(model._last_retrieved_indices.keys()), {1, 3})

    def test_squeeze_gguf_2d_header_rewrite(self) -> None:
        import struct
        import squeeze_gguf_2d

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in.gguf"
            dst = Path(td) / "out.gguf"
            # Build minimal valid GGUF v3 with 1 tensor of shape [8, 4, 1, 1] and 32-byte payload
            hdr = bytearray()
            hdr.extend(b"GGUF")
            hdr.extend(struct.pack("<I", 3))  # version 3
            hdr.extend(struct.pack("<Q", 1))  # n_tensors = 1
            hdr.extend(struct.pack("<Q", 0))  # n_kv = 0
            name = b"blk.0.ffn.weight"
            hdr.extend(struct.pack("<Q", len(name)))
            hdr.extend(name)
            hdr.extend(struct.pack("<I", 4))  # 4 dims
            for d in (8, 4, 1, 1):
                hdr.extend(struct.pack("<Q", d))
            hdr.extend(struct.pack("<I", 0))  # ggml_type = F32
            hdr.extend(struct.pack("<Q", 0))  # offset = 0
            while len(hdr) % 32 != 0:
                hdr.append(0)
            payload = bytes(range(32))
            src.write_bytes(bytes(hdr) + payload)

            res = squeeze_gguf_2d.squeeze_gguf_file(src, dst)
            self.assertEqual(res["squeezed_tensors"], 1)
            self.assertEqual(res["payload_bytes"], 32)
            out_bytes = dst.read_bytes()
            self.assertEqual(out_bytes[-32:], payload)

    def test_eval_approach1_repo_alias_fallback(self) -> None:
        corpus = [
            {
                "id": 42,
                "repo_id": 103,
                "domain": "formal_papers_2023_locked_eval",
                "symbol_path": "formal/markov.lean",
                "content": "Theorem 1.1: OnlineControlledMarkov finite state space",
                "state": "active",
            }
        ]
        bank = ev1.FlatFileMemoryBank(corpus)
        # Model emits string repo="formal-papers-2023" which does not match repo_id=103
        hits = bank.search(
            query_text="OnlineControlledMarkov finite state",
            mode="hybrid",
            repo="formal-papers-2023",
            default_repo="103",
            top_k=3,
        )
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["id"], 42)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this Python env")
    def test_approach2_aux_infonce_query_loss(self) -> None:
        import torch

        (
            _torch,
            _nn,
            _F,
            FlatF32MemoryBank,
            _MidLayerQueryHead,
            _ZeroInitMemoryCrossAttention,
            MindfallApproach2Model,
            TinySyntheticDecoderLM,
        ) = a2.build_approach2_torch_modules()

        torch.manual_seed(11)
        base = TinySyntheticDecoderLM(vocab_size=128, d_model=32, n_layers=4)
        bank = FlatF32MemoryBank(torch.randn(64, 16))
        model = MindfallApproach2Model(
            base_decoder=base,
            decoder_layers=a2.locate_decoder_layers(base),
            d_model=32,
            d_mem=16,
            tap_layers=[1, 3],
            num_heads=4,
            top_k=4,
            memory_bank=bank,
        )
        ids = torch.randint(1, 127, (2, 10))
        out = model(input_ids=ids, labels=ids)
        gold_idx = torch.tensor([5, 19], dtype=torch.long)
        aux_loss, acc = model.compute_aux_query_loss(gold_idx)
        self.assertIsNotNone(aux_loss)
        self.assertTrue(torch.isfinite(aux_loss).item())
        self.assertGreaterEqual(acc, 0.0)
        (out.loss + 0.5 * aux_loss).backward()
        q_grad = sum(
            float(p.grad.abs().sum().item())
            for p in model.query_heads.parameters()
            if p.grad is not None
        )
        self.assertGreater(q_grad, 0.0)

    def test_c1_attribute_bearing_mem_result_header_zero_fabricated_ids(self) -> None:
        import random
        import build_v2_grounded_datasets as bv2

        sample = (
            '<mem_query mode="exact" repo="1">foo</mem_query>\n'
            '<mem_result>\n'
            '[mem:1042 repo="1" symbol="foo" valid_from="0" state="active"]\n'
            'fn foo() -> i32 { 42 }\n'
            '</mem_result>\n'
            'Answer citing [mem:1042].\n<mem_noop/>'
        )
        pool = [("2001", "distractor alpha text body"), ("2002", "distractor beta text body")]
        out, gold_id, dist_ids = bv2._augment_result_with_distractors(sample, pool, random.Random(42))
        self.assertEqual(gold_id, "1042")
        self.assertEqual(len(dist_ids), 2)
        cites = set(mp.extract_citations(out))
        res_ids = set(mp.extract_result_memory_ids(out))
        self.assertEqual(cites - res_ids, set())
        self.assertIn("1042", cites)

        # DPO rejected must have 100% identical <mem_result> evidence block
        rej = bv2._build_dpo_rejected_preserving_evidence(out, gold_id, dist_ids, has_sup=False)
        self.assertIsNotNone(rej)
        audit = bv2.audit_v2_artifacts(
            [{"messages": [{"role": "assistant", "content": out}]}],
            [{"chosen": out, "rejected": rej}],
        )
        self.assertEqual(audit["sft_fabricated_citations"], 0)
        self.assertEqual(audit["dpo_evidence_mismatches"], 0)

    def test_h1_adversarial_premature_citation_and_substring_symbol(self) -> None:
        gold = {
            "id": "adv1",
            "expected_mode": "exact",
            "expected_symbols": ["Foo"],
            "gold_ids": ["1042"],
        }
        # Premature citation BEFORE injection AND 'Foo' only inside query for 'FooBar'
        pred = (
            "Premature [mem:1042] "
            '<mem_query mode="exact">FooBar</mem_query>\n'
            '<mem_result>\n[mem:1042] kind="code" state="active"\nFooBar\n</mem_result>\n'
            "Final answer mentions FooBar only."
        )
        res = ev1.score_single_prediction(gold, pred)
        self.assertEqual(res["citations_grounded"], 0)
        self.assertEqual(res["citations_hallucinated"], 1)
        self.assertEqual(res["symbol_fidelity"], 0.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this Python env")
    def test_c2_h2_approach2_causal_invariance_and_active_mask_bound(self) -> None:
        import torch

        (
            _torch,
            _nn,
            _F,
            FlatF32MemoryBank,
            _MidLayerQueryHead,
            _ZeroInitMemoryCrossAttention,
            MindfallApproach2Model,
            TinySyntheticDecoderLM,
        ) = a2.build_approach2_torch_modules()

        torch.manual_seed(7)
        base = TinySyntheticDecoderLM(vocab_size=128, d_model=32, n_layers=4)
        # Only 2 of 32 bank entries are active (< top_k=6)
        mask = [False] * 32
        mask[3] = True
        mask[17] = True
        bank = FlatF32MemoryBank(torch.randn(32, 16), active_mask=mask)
        model = MindfallApproach2Model(
            base_decoder=base,
            decoder_layers=a2.locate_decoder_layers(base),
            d_model=32,
            d_mem=16,
            tap_layers=[1, 3],
            num_heads=4,
            top_k=6,
            memory_bank=bank,
        )
        # Same prompt tokens [1..6], completely different answer tokens after pos 6
        seq_a = torch.tensor([[10, 11, 12, 13, 14, 15, 20, 21, 22, 23]])
        seq_b = torch.tensor([[10, 11, 12, 13, 14, 15, 90, 91, 92, 93]])
        q_mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0, 0]])
        attn = torch.ones_like(seq_a)

        with torch.no_grad():
            model(input_ids=seq_a, attention_mask=attn, query_mask=q_mask)
            q_a = {k: v.clone() for k, v in model._last_query_vecs.items()}
            idx_a = {k: v.clone() for k, v in model._last_retrieved_indices.items()}

            model(input_ids=seq_b, attention_mask=attn, query_mask=q_mask)
            q_b = {k: v.clone() for k, v in model._last_query_vecs.items()}
            idx_b = {k: v.clone() for k, v in model._last_retrieved_indices.items()}

        for layer in [1, 3]:
            self.assertTrue(torch.allclose(q_a[layer], q_b[layer], atol=1e-6))
            self.assertTrue(torch.equal(idx_a[layer], idx_b[layer]))
            # H2: strictly bounded to the 2 active entries {3, 17}
            self.assertEqual(idx_a[layer].shape[1], 2)
            self.assertEqual(set(idx_a[layer][0].tolist()), {3, 17})

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this Python env")
    def test_approach2_two_phase_curriculum_and_aux_attn_supervision(self) -> None:
        import torch

        (
            _torch,
            _nn,
            _F,
            FlatF32MemoryBank,
            _MidLayerQueryHead,
            _ZeroInitMemoryCrossAttention,
            MindfallApproach2Model,
            TinySyntheticDecoderLM,
        ) = a2.build_approach2_torch_modules()

        torch.manual_seed(11)
        base = TinySyntheticDecoderLM(vocab_size=128, d_model=32, n_layers=4)
        bank = FlatF32MemoryBank(torch.randn(24, 16))
        model = MindfallApproach2Model(
            base_decoder=base,
            decoder_layers=a2.locate_decoder_layers(base),
            d_model=32,
            d_mem=16,
            tap_layers=[1, 3],
            num_heads=4,
            top_k=4,
            memory_bank=bank,
        )
        seq = torch.tensor([[10, 11, 12, 13, 20, 21, 22, 23]])
        attn = torch.ones_like(seq)
        q_mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]])
        a_mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
        gold_idx = torch.tensor([19], dtype=torch.long)

        # 1. Step-0 identity preservation holds even with return_attn_logits path
        model.train()
        with torch.no_grad():
            base_out = base(input_ids=seq, attention_mask=attn).logits
        out = model(
            input_ids=seq,
            attention_mask=attn,
            query_mask=q_mask,
            answer_mask=a_mask,
            gold_bank_indices=gold_idx,
            include_gold_in_topk=True,
        )
        self.assertTrue(torch.allclose(out.logits, base_out, atol=1e-5))
        for layer in [1, 3]:
            self.assertIn(19, model._last_retrieved_indices[layer][0].tolist())

        # 2. Aux attention supervision produces finite loss and non-zero grads on q_proj & k_proj
        # EVEN while gate == 0.0 (where LM loss grad into q_proj/k_proj is identically zero)
        aux_attn_loss, _cond_acc, _e2e_acc, _first_acc = model.compute_aux_attn_loss(
            gold_idx, answer_mask=a_mask
        )
        self.assertIsNotNone(aux_attn_loss)
        self.assertTrue(torch.isfinite(aux_attn_loss))
        aux_attn_loss.backward()
        for layer in [1, 3]:
            blk = model.cross_attn_blocks[str(layer)]
            self.assertEqual(float(blk.gate.item()), 0.0)
            self.assertIsNotNone(blk.q_proj.weight.grad)
            self.assertGreater(float(blk.q_proj.weight.grad.abs().sum().item()), 0.0)
            self.assertIsNotNone(blk.k_proj.weight.grad)
            self.assertGreater(float(blk.k_proj.weight.grad.abs().sum().item()), 0.0)

        # 3. Eval mode NEVER injects gold slot even if include_gold_in_topk=True is passed
        model.eval()
        with torch.no_grad():
            model(
                input_ids=seq,
                attention_mask=attn,
                query_mask=q_mask,
                gold_bank_indices=torch.tensor([19], dtype=torch.long),
                include_gold_in_topk=False,
            )
            eval_plain = {k: v.clone() for k, v in model._last_retrieved_indices.items()}
            model(
                input_ids=seq,
                attention_mask=attn,
                query_mask=q_mask,
                gold_bank_indices=torch.tensor([19], dtype=torch.long),
                include_gold_in_topk=True,
            )
            eval_flag = {k: v.clone() for k, v in model._last_retrieved_indices.items()}
        for layer in [1, 3]:
            self.assertTrue(torch.equal(eval_plain[layer], eval_flag[layer]))

    def test_p0_5_body_id_spoof_and_premature_citation_fail_audit(self) -> None:
        import build_v2_grounded_datasets as bv2

        spoof = '[mem:77] <mem_result>code: id="77"</mem_result>'
        self.assertEqual(mp.extract_result_memory_ids(spoof), [])
        with self.assertRaises(RuntimeError):
            bv2.audit_v2_artifacts(
                [{"messages": [{"role": "assistant", "content": spoof}]}],
                [],
            )
        premature = (
            'Premature [mem:77] <mem_result>\n[mem:77 repo="1"]\nreal\n</mem_result>'
        )
        with self.assertRaises(RuntimeError):
            bv2.audit_v2_artifacts(
                [{"messages": [{"role": "assistant", "content": premature}]}],
                [],
            )

    def test_p0_6_and_p1_13_head_to_head_answer_only_and_exact_as_of(self) -> None:
        gold = [
            {
                "id": "g1",
                "expected_symbols": ["Foo"],
                "expected_answer": "Use Foo here.",
                "as_of_ts": 123,
                "expected_mode": "as_of",
            }
        ]
        # <mem_result>FooBar</mem_result> with NO answer must score 0.0
        a1_preds = [{"id": "g1", "prediction": "<mem_result>FooBar</mem_result>"}]
        a2_preds = [{"id": "g1", "prediction": "Use Foo here."}]
        rep = a2.compare_approach2_vs_approach1(gold, a1_preds, a2_preds)
        self.assertEqual(rep["approach1"]["exact_symbol_fidelity"]["mean"], 0.0)
        self.assertEqual(rep["approach2"]["exact_symbol_fidelity"]["mean"], 1.0)

        # as_of="1234" must NOT match expected_as_of_ts=123
        bad_ts = ev1.score_single_prediction(
            gold[0], '<mem_query mode="as_of" as_of="1234">Foo</mem_query>'
        )
        self.assertFalse(bad_ts["temporal_correct"])
        good_ts = ev1.score_single_prediction(
            gold[0], '<mem_query mode="as_of" as_of="123">Foo</mem_query>'
        )
        self.assertTrue(good_ts["temporal_correct"])

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this Python env")
    def test_p0_1_2_4_shifted_causality_inactive_gold_and_invalid_tap(self) -> None:
        import torch

        (
            _torch,
            _nn,
            _F,
            FlatF32MemoryBank,
            _MidLayerQueryHead,
            _ZeroInitMemoryCrossAttention,
            MindfallApproach2Model,
            TinySyntheticDecoderLM,
        ) = a2.build_approach2_torch_modules()

        torch.manual_seed(17)
        base = TinySyntheticDecoderLM(vocab_size=128, d_model=32, n_layers=4)
        # Invalid tap layer must fail closed with ValueError
        with self.assertRaises(ValueError):
            MindfallApproach2Model(
                base_decoder=base,
                decoder_layers=a2.locate_decoder_layers(base),
                d_model=32,
                d_mem=16,
                tap_layers=[99],
                num_heads=4,
                top_k=4,
                memory_bank=FlatF32MemoryBank(torch.randn(16, 16)),
            )

        # Inactive gold (index 7) must NEVER be injected in Phase 1 or used in InfoNCE
        mask = [True] * 16
        mask[7] = False
        bank = FlatF32MemoryBank(torch.randn(16, 16), active_mask=mask)
        model = MindfallApproach2Model(
            base_decoder=base,
            decoder_layers=a2.locate_decoder_layers(base),
            d_model=32,
            d_mem=16,
            tap_layers=[1, 3],
            num_heads=4,
            top_k=4,
            memory_bank=bank,
        )
        model.train()
        # Shifted causality: changing token at pos 4 (first answer token) must NOT change
        # attention logits at prediction position 3 (p_len - 1)!
        seq_a = torch.tensor([[10, 11, 12, 13, 40, 41, 42, 43]])
        seq_b = torch.tensor([[10, 11, 12, 13, 99, 41, 42, 43]])
        attn = torch.ones_like(seq_a)
        q_mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]])
        a_mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 0]])  # shifted by 1!
        gold_inactive = torch.tensor([7], dtype=torch.long)

        with torch.no_grad():
            model(
                input_ids=seq_a,
                attention_mask=attn,
                query_mask=q_mask,
                answer_mask=a_mask,
                gold_bank_indices=gold_inactive,
                include_gold_in_topk=True,
            )
            for layer in [1, 3]:
                self.assertNotIn(7, model._last_retrieved_indices[layer][0].tolist())
            q_loss, _ = model.compute_aux_query_loss(gold_inactive)
            self.assertIsNone(q_loss)

            # Now check shifted first-answer prediction position (index 3) invariance
            gold_active = torch.tensor([2], dtype=torch.long)
            model(
                input_ids=seq_a,
                attention_mask=attn,
                query_mask=q_mask,
                answer_mask=a_mask,
                gold_bank_indices=gold_active,
                include_gold_in_topk=True,
            )
            logits_a_pos3 = {k: v[:, 3, :].clone() for k, v in model._last_attn_logits.items()}
            model(
                input_ids=seq_b,
                attention_mask=attn,
                query_mask=q_mask,
                answer_mask=a_mask,
                gold_bank_indices=gold_active,
                include_gold_in_topk=True,
            )
            logits_b_pos3 = {k: v[:, 3, :].clone() for k, v in model._last_attn_logits.items()}
        for layer in [1, 3]:
            self.assertTrue(torch.allclose(logits_a_pos3[layer], logits_b_pos3[layer], atol=1e-6))


class TestApproach2V3MultiSlotAndCounterfactual(unittest.TestCase):
    def test_v3_counterfactual_builder_disjoint_and_7_conditions(self) -> None:
        import build_v3_counterfactual_dataset as cf

        built = cf.build_counterfactual_datasets(
            num_train_scenarios=60,
            num_eval_scenarios=20,
            num_eval_distractors=30,
            seed=42,
        )
        audit = built["audit"]
        self.assertEqual(audit["status"], "ok")
        self.assertEqual(audit["entity_overlap"], 0)
        self.assertEqual(audit["value_overlap"], 0)
        self.assertEqual(audit["eval_rows"], 20 * 7)
        expected_conds = {
            "current_a",
            "override_b",
            "historical_a",
            "retire_b",
            "unauthorized",
            "shuffled",
            "oracle",
        }
        self.assertEqual(set(audit["eval_condition_counts"].keys()), expected_conds)
        for c in expected_conds:
            self.assertEqual(audit["eval_condition_counts"][c], 20)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for multi-slot Approach 2 v3 unit test")
    def test_multislot_step0_identity_gradients_logsumexp_and_oracle_mask(self) -> None:
        (
            torch,
            _nn,
            _F,
            FlatF32MemoryBank,
            _MidLayerQueryHead,
            _ZeroInitMemoryCrossAttention,
            MindfallApproach2Model,
            TinySyntheticDecoderLM,
        ) = a2.build_approach2_torch_modules()

        torch.manual_seed(7)
        base = TinySyntheticDecoderLM(vocab_size=128, d_model=32, n_layers=4)
        layers = a2.locate_decoder_layers(base)
        n_rows, num_slots, d_key, d_raw, d_kv = 16, 4, 16, 32, 24
        keys = torch.randn(n_rows, d_key)
        slots = torch.randn(n_rows, num_slots, d_raw)
        mask = torch.ones(n_rows, dtype=torch.bool)
        mask[5] = False  # inactive slot
        bank = FlatF32MemoryBank(keys, values=slots, active_mask=mask)
        self.assertEqual(bank.num_slots, num_slots)
        self.assertEqual(bank.value_dim, d_raw)

        model = MindfallApproach2Model(
            base_decoder=base,
            decoder_layers=layers,
            d_model=32,
            d_mem=d_key,
            tap_layers=[1, 3],
            num_heads=4,
            top_k=4,
            memory_bank=bank,
            num_slots=num_slots,
            slot_raw_dim=d_raw,
            slot_kv_dim=d_kv,
        )
        model.assert_base_decoder_frozen()
        self.assertIsNotNone(model.slot_compressor)

        # 1. Step-0 exact identity (disabled vs learned at gate=0.0)
        x = torch.randint(1, 120, (2, 8))
        attn = torch.ones_like(x)
        q_mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]])
        a_mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 0], [0, 0, 0, 1, 1, 1, 1, 0]])
        with torch.no_grad():
            model.eval()
            model._ablation_mode = "disabled"
            ref = model(x, attention_mask=attn).logits
            model._ablation_mode = "learned"
            got = model(x, attention_mask=attn, query_mask=q_mask).logits
            self.assertLessEqual(float((ref - got).abs().max().item()), 1e-6)

        # 2. Training step: chunk-level logsumexp aux_attn_loss flows into slot_compressor + query_heads + cross_attn
        model.train()
        gold = torch.tensor([2, 6], dtype=torch.long)
        out = model(
            input_ids=x,
            attention_mask=attn,
            labels=x,
            query_mask=q_mask,
            answer_mask=a_mask,
            gold_bank_indices=gold,
            include_gold_in_topk=True,
        )
        # Check aggregated chunk-level logits shape is [B, T, K] (not K*S)
        for layer in [1, 3]:
            self.assertEqual(tuple(model._last_attn_logits[layer].shape), (2, 8, 4))
        q_loss, _ = model.compute_aux_query_loss(gold)
        attn_loss, _, _, _ = model.compute_aux_attn_loss(gold, answer_mask=a_mask)
        self.assertIsNotNone(q_loss)
        self.assertIsNotNone(attn_loss)
        total = out.loss + 0.5 * q_loss + 0.25 * attn_loss
        total.backward()
        self.assertTrue(
            any(
                p.grad is not None and float(p.grad.abs().max().item()) > 0.0
                for p in model.slot_compressor.parameters()
            )
        )
        self.assertTrue(
            any(
                p.grad is not None and float(p.grad.abs().max().item()) > 0.0
                for p in model.query_heads.parameters()
            )
        )
        self.assertTrue(
            any(
                p.grad is not None and float(p.grad.abs().max().item()) > 0.0
                for p in model.cross_attn_blocks.parameters()
            )
        )

        # 3. Oracle ablation strictly respects active_mask (inactive idx=5 NEVER injected!)
        model.eval()
        model._ablation_mode = "oracle"
        with torch.no_grad():
            model(
                input_ids=x[:1],
                attention_mask=attn[:1],
                gold_bank_indices=torch.tensor([5], dtype=torch.long),
            )
            for layer in [1, 3]:
                self.assertNotIn(5, model._last_retrieved_indices[layer][0].tolist())
            model(
                input_ids=x[:1],
                attention_mask=attn[:1],
                gold_bank_indices=torch.tensor([3], dtype=torch.long),
            )
            for layer in [1, 3]:
                self.assertIn(3, model._last_retrieved_indices[layer][0].tolist())


class TestApproach1V3ExactCopyAndRPO(unittest.TestCase):
    def test_v3_approach1_builder_audit_and_near_miss_distractors(self) -> None:
        import build_v3_approach1_datasets as a1v3

        sample_rows = [
            {
                "id": f"ex_{i}",
                "domain": "code",
                "messages": [
                    {"role": "system", "content": t1.DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": f"How does fn_{i} work?"},
                    {
                        "role": "assistant",
                        "content": (
                            f'<mem_query mode="hybrid">MindfallStore::fn_{i}</mem_query>\n'
                            f'<mem_result>\n[mem:{100 + i}] kind="code" state="active"\n'
                            f"fn MindfallStore::fn_{i}() uses port 4917{i % 9}.\n"
                            f"</mem_result>\n"
                            f"The function `MindfallStore::fn_{i}` listens on port 4917{i % 9} [mem:{100 + i}].\n"
                            + (
                                f'<mem_supersede id="{100 + i}">Updated fn_{i}</mem_supersede>'
                                if i % 2 == 0
                                else "<mem_noop/>"
                            )
                        ),
                    },
                ],
            }
            for i in range(12)
        ]

        sft_rows, rpo_pairs, audit = a1v3.build_v3_approach1_datasets(
            sample_rows, max_rpo_pairs=20, seed=42
        )
        self.assertGreater(len(sft_rows), len(sample_rows))  # 3x supersede upsampling
        self.assertEqual(audit["sft_fabricated_citations"], 0)
        self.assertEqual(audit["sft_premature_citations"], 0)
        self.assertEqual(audit["dpo_evidence_mismatches"], 0)
        self.assertGreater(audit["sft_with_copied_symbols"], 0)
        self.assertGreater(len(rpo_pairs), 0)
        # Verify exact-symbol token weights keep <mem_result> masked to -100 while up-weighting copied symbols
        tok = t1.CharOffsetSmokeTokenizer()
        rec = next(r for r in sft_rows if r.get("copied_symbols"))
        text, prompt_end = t1.render_sft_example(rec, tokenizer=tok, enable_thinking=False)
        item, _st = t1.tokenize_and_mask_example(
            text=text,
            prompt_end_char=prompt_end,
            tokenizer=tok,
            max_seq_len=512,
            copied_symbols=rec["copied_symbols"],
            symbol_loss_weight=2.5,
        )
        self.assertIn(2.5, item["token_weights"])
        # No masked (-100) token should ever be up-weighted
        for lbl, w in zip(item["labels"], item["token_weights"]):
            if lbl == -100:
                self.assertEqual(w, 1.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this Python env")
    def test_approach2_v4_per_channel_rms_gate_identity_and_grad_leverage(self) -> None:
        (
            torch,
            _nn,
            _F,
            FlatF32MemoryBank,
            _MidLayerQueryHead,
            ZeroInitMemoryCrossAttention,
            MindfallApproach2Model,
            TinySyntheticDecoderLM,
        ) = a2.build_approach2_torch_modules()

        torch.manual_seed(0)
        d_model, d_mem = 64, 32
        base = TinySyntheticDecoderLM(vocab_size=128, d_model=d_model, n_layers=6)
        keys = torch.randn(16, d_mem)
        bank = FlatF32MemoryBank(keys=keys, values=keys)
        model = MindfallApproach2Model(
            base_decoder=base,
            decoder_layers=base.layers,
            d_model=d_model,
            d_mem=d_mem,
            tap_layers=[1, 3, 5],
            num_heads=4,
            top_k=4,
            memory_bank=bank,
            per_channel_gate=True,
            rms_match_residual=True,
        )
        model.assert_base_decoder_frozen()
        # 1. Exact step-0 identity (max_diff == 0.0)
        x_ids = torch.randint(1, 127, (2, 12))
        with torch.no_grad():
            model._ablation_mode = "disabled"
            ref = model(x_ids).logits
            model._ablation_mode = "learned"
            got = model(x_ids).logits
        self.assertEqual(float((ref - got).abs().max().item()), 0.0)
        for blk in model.cross_attn_blocks.values():
            self.assertEqual(tuple(blk.gate.shape), (d_model,))

        # 2. High-RMS residual stream (RMS=50): RMS-matched per-channel gate gets >10x stronger grad norm
        torch.manual_seed(7)
        h_big = torch.randn(2, 8, d_model) * 50.0
        mem_v = torch.randn(2, 4, d_mem)
        target = torch.randn(2, 8, d_model)

        b_v3 = ZeroInitMemoryCrossAttention(d_model, d_mem, num_heads=4, per_channel_gate=False, rms_match_residual=False)
        b_v4 = ZeroInitMemoryCrossAttention(d_model, d_mem, num_heads=4, per_channel_gate=True, rms_match_residual=True)
        b_v4.q_proj.weight.data.copy_(b_v3.q_proj.weight.data)
        b_v4.k_proj.weight.data.copy_(b_v3.k_proj.weight.data)
        b_v4.v_proj.weight.data.copy_(b_v3.v_proj.weight.data)
        b_v4.o_proj.weight.data.copy_(b_v3.o_proj.weight.data)

        ((b_v3(h_big, mem_v) - target).pow(2).mean()).backward()
        ((b_v4(h_big, mem_v) - target).pow(2).mean()).backward()
        g_v3 = float(b_v3.gate.grad.norm().item())
        g_v4 = float(b_v4.gate.grad.norm().item())
        self.assertGreater(g_v4, g_v3 * 10.0, f"expected v4 RMS-matched gate grad ({g_v4}) > 10x v3 ({g_v3})")

        # 3. Divergent-token unlikelihood position targeting (skips shared prose prefix)
        div = a2.find_counterfactual_divergence_position(
            full_ids=[10, 11, 20, 21, 99, 30],
            stale_ids=[10, 11, 20, 21, 77, 30],
            prompt_len=2,
        )
        self.assertEqual(div, (3, 77))
        self.assertIsNone(
            a2.find_counterfactual_divergence_position([10, 11, 20], [10, 11, 20], prompt_len=2)
        )


    def test_sprint1_compact_evidence_and_failure_attribution(self) -> None:
        import analyze_failure_breakdown as afb

        long_doc = (
            "file: src/mod.rs (lines 1-80)\n"
            + "\n".join(f"let pad_a_{i} = {i};" for i in range(30))
            + "\nfn exact_target_sym_42() -> i64 { 42 }\n"
            + "\n".join(f"let pad_b_{i} = {i};" for i in range(30))
        )
        ex = mp.format_match_centered_excerpt(
            long_doc, query="where is exact_target_sym_42", symbols=["exact_target_sym_42"], max_tokens=30
        )
        self.assertTrue(ex.startswith("file: src/mod.rs (lines 1-80)"))
        self.assertIn("exact_target_sym_42", ex)
        self.assertLess(len(ex), len(long_doc) // 2)

        fb = mp.format_match_centered_excerpt(long_doc, query="no_match_zzz", max_tokens=20)
        self.assertIn("pad_a_0", fb)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "eval_approach1_results.json").write_text(
                json.dumps(
                    {
                        "per_example": [
                            {
                                "id": "1",
                                "domain": "swe",
                                "total_queries": 1,
                                "citations_total": 1,
                                "citations_grounded": 1,
                                "gold_citation_recall": 1.0,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (d / "closed_loop_traces.jsonl").write_text(
                json.dumps(
                    {
                        "id": "1",
                        "retrieved_ids": [10],
                        "prediction": (
                            '<mem_query mode="hybrid">sym</mem_query>\n'
                            '<mem_result>[mem:10] fn exact_target_sym_42()</mem_result>\n'
                            "Use exact_target_sym_42 [mem:10]."
                        ),
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            gold_p = d / "gold.jsonl"
            gold_p.write_text(
                json.dumps(
                    {
                        "query_id": 1,
                        "domain": "swe",
                        "gold_ids": [10],
                        "expected_answer": "Call exact_target_sym_42.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            rep = afb.analyze_eval_dir(d, gold_eval_path=gold_p)
            ov = rep["overall"]
            self.assertEqual(ov["any_gold_hit_rate"], 1.0)
            self.assertEqual(ov["expected_symbols_total"], 1)
            self.assertEqual(ov["expected_symbols_visible"], 1)
            self.assertEqual(ov["symbol_copy_rate_given_visible"], 1.0)
            self.assertEqual(ov["gold_id_citation_conversion_rate"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
