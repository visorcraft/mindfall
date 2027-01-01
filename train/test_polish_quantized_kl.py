#!/usr/bin/env python3
"""Unit and synthetic PyTorch tests for `train/polish_quantized_kl.py`.

Runs completely without `torch` on standard system Python (`numpy` + stdlib), and
automatically runs live PyTorch autograd + synthetic Transformer KL-distillation tests
when `torch` is available.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

TRAIN_DIR = Path(__file__).resolve().parent
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

import polish_quantized_kl as pq

HAS_TORCH = pq.HAS_TORCH
HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


def _build_synthetic_gguf(
    path: Path,
    tensors: Sequence[Tuple[str, Sequence[int], int, bytes]],
    *,
    kv_entries: Sequence[Tuple[str, int, object]] = (),
    alignment: int = 32,
    version: int = 3,
) -> Path:
    """Write a spec-compliant GGUF v2/v3 file with arbitrary float and quantized tensors."""
    kv_list = list(kv_entries)
    if not any(k == "general.alignment" for k, _, _ in kv_list):
        kv_list.insert(0, ("general.alignment", pq.GGUF_TYPE_UINT32, int(alignment)))

    header = bytearray()
    header.extend(pq.GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", version, len(tensors), len(kv_list)))

    for key, vtype, val in kv_list:
        kb = key.encode("utf-8")
        header.extend(struct.pack("<Q", len(kb)))
        header.extend(kb)
        header.extend(struct.pack("<I", vtype))
        if vtype == pq.GGUF_TYPE_UINT32:
            header.extend(struct.pack("<I", int(val)))
        elif vtype == pq.GGUF_TYPE_STRING:
            vb = str(val).encode("utf-8")
            header.extend(struct.pack("<Q", len(vb)))
            header.extend(vb)
        elif vtype == pq.GGUF_TYPE_BOOL:
            header.extend(struct.pack("<?", bool(val)))
        elif vtype == pq.GGUF_TYPE_ARRAY:
            elem_type, elems = val
            header.extend(struct.pack("<IQ", int(elem_type), len(elems)))
            for elem in elems:
                if elem_type == pq.GGUF_TYPE_STRING:
                    eb = str(elem).encode("utf-8")
                    header.extend(struct.pack("<Q", len(eb)))
                    header.extend(eb)
                elif elem_type == pq.GGUF_TYPE_UINT32:
                    header.extend(struct.pack("<I", int(elem)))
                else:
                    raise ValueError(f"Helper unsupported array elem_type {elem_type}")
        else:
            raise ValueError(f"Helper unsupported vtype {vtype}")

    data_buf = bytearray()
    for name, dims, ggml_type, payload in tensors:
        rem = len(data_buf) % alignment
        if rem != 0:
            data_buf.extend(b"\x00" * (alignment - rem))
        rel_offset = len(data_buf)
        nb = name.encode("utf-8")
        header.extend(struct.pack("<Q", len(nb)))
        header.extend(nb)
        header.extend(struct.pack("<I", len(dims)))
        for d in dims:
            header.extend(struct.pack("<Q", int(d)))
        header.extend(struct.pack("<I", int(ggml_type)))
        header.extend(struct.pack("<Q", rel_offset))
        data_buf.extend(payload)

    rem_h = len(header) % alignment
    if rem_h != 0:
        header.extend(b"\x00" * (alignment - rem_h))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(header) + bytes(data_buf))
    return path


class TestCliParsing(unittest.TestCase):
    def test_parse_polish_explicit_and_default_mode(self) -> None:
        args_explicit = pq.parse_args(
            [
                "polish",
                "--model",
                "org/model",
                "--mode",
                "rmsnorm_only",
                "--calib-dir",
                "/tmp/calib",
                "--eval-dir",
                "/tmp/eval",
                "--steps",
                "50",
                "--lr",
                "8e-4",
                "--seq-len",
                "128",
                "--group-size",
                "32",
                "--scale-block-size",
                "256",
                "--dtype",
                "bf16",
                "--seed",
                "7",
                "--save-format",
                "safetensors",
                "--output-dir",
                "/tmp/out",
            ]
        )
        self.assertEqual(args_explicit.cmd, "polish")
        self.assertEqual(args_explicit.mode, "rmsnorm_only")
        self.assertEqual(args_explicit.steps, 50)
        self.assertEqual(args_explicit.scale_block_size, 256)
        self.assertEqual(args_explicit.save_format, "safetensors")

        # Default mode: direct flags without explicit "polish" subcommand
        args_default = pq.parse_args(
            [
                "--model",
                "org/model",
                "--mode",
                "scale_plus_rmsnorm",
                "--calib-jsonl",
                "/tmp/c.jsonl",
                "--eval-jsonl",
                "/tmp/e.jsonl",
                "--output-dir",
                "/tmp/out",
            ]
        )
        self.assertEqual(args_default.cmd, "polish")
        self.assertEqual(args_default.mode, "scale_plus_rmsnorm")

    def test_parse_apply_rmsnorm_and_verify(self) -> None:
        pa = pq.parse_args(
            [
                "apply-rmsnorm",
                "--overlay",
                "/tmp/ov.safetensors",
                "--src",
                "/tmp/in.gguf",
                "--dst",
                "/tmp/out.gguf",
                "--format",
                "gguf",
                "--norm-weight-offset",
                "0.0",
            ]
        )
        self.assertEqual(pa.cmd, "apply-rmsnorm")
        self.assertEqual(pa.format, "gguf")
        self.assertFalse(pa.in_place)

        pv = pq.parse_args(
            [
                "verify",
                "--report",
                "/tmp/polish_report.json",
                "--expected-bitstream-sha256",
                "a" * 64,
            ]
        )
        self.assertEqual(pv.cmd, "verify")
        self.assertEqual(pv.expected_bitstream_sha256, "a" * 64)

    def test_allow_abbrev_disabled_and_mistyped_subcommand(self) -> None:
        with self.assertRaises(SystemExit) as cm:
            pq.parse_args(["verify", "--rep", "/tmp/polish_report.json"])
        self.assertNotEqual(cm.exception.code, 0)

        with self.assertRaises(SystemExit) as cm2:
            pq.parse_args(["plosh", "--model", "org/model"])
        self.assertNotEqual(cm2.exception.code, 0)

    def test_cli_help_subcommands_run_without_torch(self) -> None:
        script = str(TRAIN_DIR / "polish_quantized_kl.py")
        # Explicitly block torch/transformers/safetensors imports even when running inside a torch venv
        blocker_code = (
            "import builtins, importlib.util, sys, runpy\n"
            "_BLOCKED = {'torch', 'transformers', 'safetensors'}\n"
            "_orig_import = builtins.__import__\n"
            "def _blocked_import(name, *args, **kwargs):\n"
            "    if name.split('.')[0] in _BLOCKED:\n"
            "        raise ModuleNotFoundError(f'Blocked optional dep: {name}')\n"
            "    return _orig_import(name, *args, **kwargs)\n"
            "_orig_find_spec = importlib.util.find_spec\n"
            "def _blocked_find_spec(name, package=None):\n"
            "    if name.split('.')[0] in _BLOCKED:\n"
            "        return None\n"
            "    return _orig_find_spec(name, package)\n"
            "builtins.__import__ = _blocked_import\n"
            "importlib.util.find_spec = _blocked_find_spec\n"
            "sys.argv = sys.argv[1:]\n"
            "runpy.run_path(sys.argv[0], run_name='__main__')\n"
        )
        for sub_args in (["--help"], ["polish", "--help"], ["apply-rmsnorm", "--help"], ["verify", "--help"]):
            res = subprocess.run(
                [sys.executable, "-c", blocker_code, script, *sub_args],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=f"Help failed for {sub_args}: {res.stderr}")
            self.assertIn("usage:", res.stdout.lower())


class TestAntiLeakageGuard(unittest.TestCase):
    def test_disjoint_jsonl_and_dirs_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c_dir = root / "calib"
            e_dir = root / "eval"
            c_dir.mkdir()
            e_dir.mkdir()
            (c_dir / "a.rs").write_text("pub fn alpha() -> u64 { 1234567890 }\n" * 10, encoding="utf-8")
            (e_dir / "b.rs").write_text("pub fn beta() -> u64 { 9876543210 }\n" * 10, encoding="utf-8")

            c_gz = root / "calib.jsonl.gz"
            with gzip.open(c_gz, "wt", encoding="utf-8") as fh:
                fh.write(json.dumps({"text": "unique calibration prose record " * 6}) + "\n")
            e_jsonl = root / "eval.jsonl"
            e_jsonl.write_text(
                json.dumps({"messages": [{"role": "user", "content": "disjoint eval message " * 6}]}) + "\n",
                encoding="utf-8",
            )

            cf, cd = pq.collect_source_documents(jsonl_paths=[c_gz], dir_paths=[c_dir])
            ef, ed = pq.collect_source_documents(jsonl_paths=[e_jsonl], dir_paths=[e_dir])
            meta = pq.assert_disjoint_corpora(
                cf, ef, cd, ed, calib_seqs=[[1, 2, 3, 4]], eval_seqs=[[1, 5, 6, 7]]
            )
            self.assertTrue(meta["zero_overlap_verified"])
            self.assertEqual(meta["calib_files_scanned"], 2)
            self.assertEqual(meta["eval_files_scanned"], 2)

    def test_rejects_same_file_and_nested_dir_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared.jsonl"
            shared.write_text(json.dumps({"text": "overlapping sample content " * 5}) + "\n", encoding="utf-8")
            cf, cd = pq.collect_source_documents(jsonl_paths=[shared])
            ef, ed = pq.collect_source_documents(jsonl_paths=[shared])
            with self.assertRaisesRegex(ValueError, "file overlap"):
                pq.assert_disjoint_corpora(cf, ef, cd, ed)

            # Nested directory overlap
            sub = root / "sub"
            sub.mkdir()
            (sub / "code.rs").write_text("fn nested_fn() -> i32 { 42 }\n" * 6, encoding="utf-8")
            cf2, cd2 = pq.collect_source_documents(dir_paths=[root])
            ef2, ed2 = pq.collect_source_documents(dir_paths=[sub])
            with self.assertRaisesRegex(ValueError, "file overlap"):
                pq.assert_disjoint_corpora(cf2, ef2, cd2, ed2)

    def test_rejects_duplicate_content_and_duplicate_token_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f1 = root / "c.jsonl"
            f2 = root / "e.jsonl"
            f1.write_text(json.dumps({"text": "exact   same   content   across   files " * 4}) + "\n", encoding="utf-8")
            f2.write_text(json.dumps({"text": "exact same content across files " * 4}) + "\n", encoding="utf-8")
            cf, cd = pq.collect_source_documents(jsonl_paths=[f1])
            ef, ed = pq.collect_source_documents(jsonl_paths=[f2])
            with self.assertRaisesRegex(ValueError, "duplicate document content"):
                pq.assert_disjoint_corpora(cf, ef, cd, ed)

            # Distinct files & distinct full docs, but identical tokenized chunk
            f3 = root / "e2.jsonl"
            f3.write_text(json.dumps({"text": "completely different eval doc " * 5}) + "\n", encoding="utf-8")
            ef3, ed3 = pq.collect_source_documents(jsonl_paths=[f3])
            with self.assertRaisesRegex(ValueError, "tokenized chunk overlap"):
                pq.assert_disjoint_corpora(
                    cf, ef3, cd, ed3, calib_seqs=[[1, 10, 20, 30]], eval_seqs=[[1, 10, 20, 30]]
                )


class TestInt4BitstreamAndFloatCodec(unittest.TestCase):
    def test_pack_unpack_int4_g32_and_bitstream_sha256(self) -> None:
        rng = np.random.default_rng(1234)
        w = rng.normal(0.0, 0.25, size=(16, 64)).astype(np.float32)
        w[3, :] = 0.0  # exercise zero-amax group handling

        q_packed, scales = pq.pack_weight_int4_g32_numpy(w, group_size=32)
        self.assertEqual(q_packed.dtype, np.uint8)
        self.assertEqual(q_packed.shape, (16, 32))
        self.assertEqual(scales.dtype, np.float16)
        self.assertEqual(scales.shape, (16, 2))

        w_hat = pq.unpack_weight_int4_g32_numpy(q_packed, scales, group_size=32)
        self.assertEqual(w_hat.shape, w.shape)
        self.assertTrue(np.allclose(w_hat[3, :], 0.0))
        # Relative quantization error for 4-bit symmetric g32 should be well bounded
        rel_err = np.linalg.norm(w - w_hat) / np.linalg.norm(w)
        self.assertLess(rel_err, 0.15)

        # Canonical bitstream SHA-256 is deterministic across dict ordering
        q2, _ = pq.pack_weight_int4_g32_numpy(w * 0.5, group_size=32)
        sha_a = pq.compute_int4_bitstream_sha256({"layer.0.q": q_packed, "layer.0.k": q2})
        sha_b = pq.compute_int4_bitstream_sha256({"layer.0.k": q2, "layer.0.q": q_packed})
        self.assertEqual(sha_a, sha_b)
        pq.assert_bitstream_immutable(sha_a, sha_b)

        # Single-bit flip in packed uint8 MUST change bitstream SHA-256 & fail assertion
        q_mut = q_packed.copy()
        q_mut[0, 0] ^= np.uint8(0x01)
        sha_mut = pq.compute_int4_bitstream_sha256({"layer.0.q": q_mut, "layer.0.k": q2})
        self.assertNotEqual(sha_a, sha_mut)
        with self.assertRaisesRegex(RuntimeError, "bitstream mutated"):
            pq.assert_bitstream_immutable(sha_a, sha_mut)

        # Base-scale SHA-256 detects 1-bit FP16 scale mutation
        bs_a = pq.compute_base_scale_sha256({"layer.0.q": scales})
        bs_b = pq.compute_base_scale_sha256({"layer.0.q": scales.copy()})
        self.assertEqual(bs_a, bs_b)
        pq.assert_base_scale_immutable(bs_a, bs_b)
        sc_mut = scales.copy()
        sc_mut.view(np.uint16)[0, 0] ^= np.uint16(0x0001)
        bs_mut = pq.compute_base_scale_sha256({"layer.0.q": sc_mut})
        self.assertNotEqual(bs_a, bs_mut)
        with self.assertRaisesRegex(RuntimeError, "base scales mutated"):
            pq.assert_base_scale_immutable(bs_a, bs_mut)

    def test_int4_exhaustive_nibbles_zero_matrix_and_scale_boundaries(self) -> None:
        # Exhaustive signed nibble round-trip across all 16 values [-8..7] with exact scale=1.0
        nibble_row = np.tile(np.arange(-8, 8, dtype=np.float32), 2).reshape(1, 32)
        qp, sc = pq.pack_weight_int4_g32_numpy(nibble_row, group_size=32)
        # Verify exact XOR-0x88 decode on every single two's-complement nibble [-8..7]
        raw_q = np.arange(-8, 8, dtype=np.int8).reshape(1, 16)
        raw_q32 = np.concatenate([raw_q, raw_q], axis=1)
        lo = raw_q32[:, 0::2].astype(np.uint8) & np.uint8(0x0F)
        hi = (raw_q32[:, 1::2].astype(np.uint8) & np.uint8(0x0F)) << np.uint8(4)
        exact_packed = lo | hi
        exact_scale = np.ones((1, 1), dtype=np.float16)
        decoded = pq.unpack_weight_int4_g32_numpy(exact_packed, exact_scale, group_size=32)
        np.testing.assert_array_equal(decoded, raw_q32.astype(np.float32))
        self.assertEqual(qp.shape, (1, 16))
        self.assertEqual(sc.shape, (1, 1))

        # All-zero matrix and subnormal/tiny FP16 underflow group stay finite and zero
        zero_mat = np.zeros((4, 32), dtype=np.float32)
        qp_z, sc_z = pq.pack_weight_int4_g32_numpy(zero_mat, group_size=32)
        np.testing.assert_array_equal(pq.unpack_weight_int4_g32_numpy(qp_z, sc_z, group_size=32), zero_mat)

        tiny_mat = np.full((2, 32), 1e-12, dtype=np.float32)
        qp_t, sc_t = pq.pack_weight_int4_g32_numpy(tiny_mat, group_size=32)
        self.assertTrue(np.all(np.isfinite(pq.unpack_weight_int4_g32_numpy(qp_t, sc_t, group_size=32))))

        # FP16 base scale overflow fails closed (amax / 7 > 65504)
        huge_mat = np.full((2, 32), 1e6, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "overflowed FP16"):
            pq.pack_weight_int4_g32_numpy(huge_mat, group_size=32)

    def test_pack_unpack_int4_g32_3d_parity_and_bitstream_sha256(self) -> None:
        rng = np.random.default_rng(777)
        w3d = rng.normal(0.0, 0.3, size=(4, 8, 64)).astype(np.float32)
        w3d[2, :, :] = 0.0  # all-zero expert slice

        qp3, sc3 = pq.pack_weight_int4_g32_3d_numpy(w3d, group_size=32)
        self.assertEqual(qp3.dtype, np.uint8)
        self.assertEqual(qp3.shape, (4, 8, 32))
        self.assertEqual(sc3.dtype, np.float16)
        self.assertEqual(sc3.shape, (4, 8, 2))

        # Bit-exact parity against stacking per-expert 2D int4_g32 packs
        q_stack = []
        s_stack = []
        for e in range(4):
            qe, se = pq.pack_weight_int4_g32_numpy(w3d[e], group_size=32)
            q_stack.append(qe)
            s_stack.append(se)
        np.testing.assert_array_equal(qp3, np.stack(q_stack, axis=0))
        np.testing.assert_array_equal(sc3, np.stack(s_stack, axis=0))

        w3_hat = pq.unpack_weight_int4_g32_3d_numpy(qp3, sc3, group_size=32)
        self.assertEqual(w3_hat.shape, w3d.shape)
        self.assertTrue(np.allclose(w3_hat[2], 0.0))
        for e in range(4):
            w2_hat = pq.unpack_weight_int4_g32_numpy(q_stack[e], s_stack[e], group_size=32)
            np.testing.assert_array_equal(w3_hat[e], w2_hat)

        # Bitstream and base-scale SHA-256 cover 3D expert tensors and catch 1-bit flips
        sha_a = pq.compute_int4_bitstream_sha256({"model.layers.0.experts.gate_up_proj": qp3})
        qp3_mut = qp3.copy()
        qp3_mut[3, 7, 31] ^= np.uint8(0x80)
        sha_mut = pq.compute_int4_bitstream_sha256({"model.layers.0.experts.gate_up_proj": qp3_mut})
        self.assertNotEqual(sha_a, sha_mut)
        with self.assertRaisesRegex(RuntimeError, "bitstream mutated"):
            pq.assert_bitstream_immutable(sha_a, sha_mut)

        bs_a = pq.compute_base_scale_sha256({"model.layers.0.experts.gate_up_proj": sc3})
        sc3_mut = sc3.copy()
        sc3_mut.view(np.uint16)[1, 0, 0] ^= np.uint16(1)
        bs_mut = pq.compute_base_scale_sha256({"model.layers.0.experts.gate_up_proj": sc3_mut})
        self.assertNotEqual(bs_a, bs_mut)

        # Fail-closed validation on bad shapes / non-finite values / FP16 overflow
        with self.assertRaisesRegex(ValueError, "Expected 3D"):
            pq.pack_weight_int4_g32_3d_numpy(np.zeros((8, 64), dtype=np.float32), group_size=32)
        with self.assertRaisesRegex(ValueError, "positive dimensions"):
            pq.pack_weight_int4_g32_3d_numpy(np.zeros((0, 8, 64), dtype=np.float32), group_size=32)
        with self.assertRaisesRegex(ValueError, "not divisible"):
            pq.pack_weight_int4_g32_3d_numpy(np.zeros((2, 8, 48), dtype=np.float32), group_size=32)
        w_nan = w3d.copy()
        w_nan[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            pq.pack_weight_int4_g32_3d_numpy(w_nan, group_size=32)

    def test_moe_router_and_3d_expert_key_classifiers(self) -> None:
        # Routers must ALWAYS be excluded from quantization
        for router_key in (
            "model.layers.0.router",
            "model.layers.0.router.proj",
            "model.layers.0.router.proj.weight",
            "model.layers.0.mlp.router_proj",
            "model.layers.0.mlp.router_gate",
            "model.layers.0.mlp.router_linear",
            "model.layers.0.moe_router",
            "model.layers.0.mlp.gate",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.shared_expert_gate",
            "model.layers.0.mlp.shared_expert_gate.weight",
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_gate_inp_shexp.weight",
        ):
            self.assertTrue(pq.is_moe_router_key(router_key), msg=f"Expected router: {router_key}")
            self.assertFalse(pq.is_moe_expert_3d_param_key(router_key))
            self.assertFalse(pq.is_rmsnorm_or_scalar_key(router_key))

        # SwiGLU/GeGLU gate projections and stacked expert tensors must NOT be classified as routers
        for non_router in (
            "model.layers.0.mlp.gate_proj",
            "model.layers.0.mlp.shared_expert.gate_proj",
            "model.layers.0.mlp.experts.gate_up_proj",
            "model.layers.0.mlp.experts.down_proj",
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_gate_up_exps.weight",
            "model.layers.0.self_attn.q_proj",
        ):
            self.assertFalse(pq.is_moe_router_key(non_router), msg=f"Unexpected router: {non_router}")

        # 3D expert tensor classifier accepts stacked expert projections and rejects conv/HC/multimodal
        for exp_key in (
            "model.layers.0.experts.gate_up_proj",
            "model.layers.0.experts.down_proj",
            "model.layers.0.mlp.experts.gate_up_proj",
            "model.layers.0.mlp.experts.w1",
            "model.language_model.layers.5.experts.down_proj",
        ):
            self.assertTrue(pq.is_moe_expert_3d_param_key(exp_key), msg=f"Expected 3D expert: {exp_key}")

        for non_exp_key in (
            "model.layers.0.router.per_expert_scale",
            "model.layers.0.linear_attn.conv1d.weight",
            "model.layers.0.attn_hyper_connection.hc_res",
            "model.vision_tower.experts.gate_up_proj",
            "lm_head.weight",
            "model.layers.0.mlp.experts.bias",
        ):
            self.assertFalse(pq.is_moe_expert_3d_param_key(non_exp_key), msg=f"Unexpected 3D expert: {non_exp_key}")

    def test_bf16_round_to_nearest_even_and_non_finite_rejection(self) -> None:
        # Exact tie-to-even check: 1.0 + 2^-8 (midpoint between 1.0 [even LSB 0] and 1.0 + 2^-7) -> rounds to 1.0
        # 1.0 + 3*2^-8 (midpoint between 1.0 + 2^-7 [odd LSB 1] and 1.0 + 2^-6) -> rounds up to 1.0 + 2^-6
        vals = np.array([1.0 + 2.0**-8, 1.0 + 3.0 * 2.0**-8, -3.5, 0.0], dtype=np.float32)
        u16 = pq.f32_to_bf16_u16(vals)
        dec = pq.bf16_u16_to_f32(u16)
        self.assertEqual(dec[0], 1.0)
        self.assertEqual(dec[1], 1.0 + 2.0**-6)
        self.assertEqual(dec[2], -3.5)
        self.assertEqual(dec[3], 0.0)

        with self.assertRaises(ValueError):
            pq.f32_to_bf16_u16(np.array([float("nan")], dtype=np.float32))
        with self.assertRaises(ValueError):
            pq.encode_float_bytes(np.array([1e5], dtype=np.float32), "F16")


class TestSafetensorsAndGgufPatching(unittest.TestCase):
    def test_safetensors_rmsnorm_patch_preserves_quantized_weights_bit_identically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "model.safetensors"
            dst = root / "model_patched.safetensors"
            ov_path = root / "overlay.safetensors"

            q_bytes = bytes(range(256)) * 2  # 512 bytes packed U8 weight
            scale_bytes = np.linspace(0.01, 0.2, 16, dtype="<f2").tobytes()
            norm_f32_old = np.ones(8, dtype=np.float32)
            norm_f16_old = np.ones(8, dtype=np.float32)
            norm_bf16_old = np.ones(8, dtype=np.float32)
            scalar_old = np.array([1.0], dtype=np.float32)

            pq.save_safetensors_raw(
                src,
                {
                    "model.layers.0.self_attn.q_proj.q_packed": ("U8", [16, 32], q_bytes),
                    "model.layers.0.self_attn.q_proj.base_scale": ("F16", [16, 1], scale_bytes),
                    "model.layers.0.input_layernorm.weight": ("F32", [8], pq.encode_float_bytes(norm_f32_old, "F32")),
                    "model.layers.0.post_attention_layernorm.weight": ("F16", [8], pq.encode_float_bytes(norm_f16_old, "F16")),
                    "model.norm.weight": ("BF16", [8], pq.encode_float_bytes(norm_bf16_old, "BF16")),
                    "model.layers.0.layer_scalar": ("F32", [1], pq.encode_float_bytes(scalar_old, "F32")),
                },
                metadata={"format": "pt"},
            )

            norm_f32_new = np.linspace(0.9, 1.1, 8, dtype=np.float32)
            norm_f16_new = np.linspace(1.05, 1.25, 8, dtype=np.float32)
            norm_bf16_new = np.linspace(0.75, 1.5, 8, dtype=np.float32)
            scalar_new = np.array([0.97], dtype=np.float32)

            pq.save_safetensors_float_dict(
                ov_path,
                {
                    "model.layers.0.input_layernorm.weight": norm_f32_new,
                    "model.layers.0.post_attention_layernorm.weight": norm_f16_new,
                    "model.norm.weight": norm_bf16_new,
                    "model.layers.0.layer_scalar": scalar_new,
                },
                dtype_name="F16",
            )

            res = pq.apply_rmsnorm_overlay(ov_path, src, dst)
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["format"], "safetensors")
            self.assertEqual(res["patched_count"], 4)
            self.assertEqual(res["unchanged_tensors_verified"], 2)
            self.assertTrue(res["non_rmsnorm_bit_identical"])

            # Verify quantized bytes untouched and RMSNorm tensors updated in original target dtypes
            tmeta, meta, dstart, _ = pq.read_safetensors_header(dst)
            self.assertEqual(meta.get("format"), "pt")
            with open(dst, "rb") as fh:
                s, e = tmeta["model.layers.0.self_attn.q_proj.q_packed"]["data_offsets"]
                fh.seek(dstart + s)
                self.assertEqual(fh.read(e - s), q_bytes)

                s, e = tmeta["model.norm.weight"]["data_offsets"]
                fh.seek(dstart + s)
                got_bf16 = pq.decode_float_bytes(fh.read(e - s), "BF16", [8])
                np.testing.assert_allclose(got_bf16, norm_bf16_new, rtol=1e-2, atol=1e-2)

    def test_safetensors_patch_fail_closed_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "model.safetensors"
            dst = root / "out.safetensors"
            pq.save_safetensors_raw(
                src,
                {
                    "model.layers.0.input_layernorm.weight": ("F32", [8], pq.encode_float_bytes(np.ones(8), "F32")),
                    "model.layers.0.mlp.gate_proj.weight": ("U8", [8, 8], bytes(64)),
                },
            )

            # 1. Scale_mult rejected unless --ignore-scale-mult
            ov_scale = root / "ov_scale.safetensors"
            pq.save_safetensors_float_dict(
                ov_scale,
                {
                    "model.layers.0.input_layernorm.weight": np.ones(8, dtype=np.float32) * 1.1,
                    "model.layers.0.mlp.gate_proj.scale_mult": np.ones((8, 1), dtype=np.float32),
                },
                dtype_name="F16",
            )
            with self.assertRaisesRegex(ValueError, "scale_mult"):
                pq.apply_rmsnorm_overlay(ov_scale, src, dst)
            self.assertFalse(dst.exists())

            # Opting into --ignore-scale-mult patches ONLY the RMSNorm subset cleanly
            ok = pq.apply_rmsnorm_overlay(ov_scale, src, dst, ignore_scale_mult=True)
            self.assertEqual(ok["patched_count"], 1)

            # 2. Shape mismatch rejected
            ov_bad_shape = root / "ov_shape.safetensors"
            pq.save_safetensors_float_dict(
                ov_bad_shape, {"model.layers.0.input_layernorm.weight": np.ones(4, dtype=np.float32)}, dtype_name="F16"
            )
            with self.assertRaisesRegex(ValueError, "Shape/numel mismatch"):
                pq.apply_rmsnorm_overlay(ov_bad_shape, src, root / "dst2.safetensors")

            # 3. Missing tensor rejected
            ov_missing = root / "ov_missing.safetensors"
            pq.save_safetensors_float_dict(
                ov_missing, {"model.layers.9.input_layernorm.weight": np.ones(8, dtype=np.float32)}, dtype_name="F16"
            )
            with self.assertRaisesRegex(ValueError, "missing"):
                pq.apply_rmsnorm_overlay(ov_missing, src, root / "dst3.safetensors")

            # 4. Non-float / quantized tensor target rejected even with explicit --name-map
            nmap = root / "nmap.json"
            nmap.write_text(
                json.dumps({"model.layers.0.input_layernorm.weight": "model.layers.0.mlp.gate_proj.weight"}),
                encoding="utf-8",
            )
            ov_valid = root / "ov_valid.safetensors"
            pq.save_safetensors_float_dict(
                ov_valid, {"model.layers.0.input_layernorm.weight": np.ones(8, dtype=np.float32)}, dtype_name="F16"
            )
            with self.assertRaisesRegex(ValueError, "non-float dtype"):
                pq.apply_rmsnorm_overlay(ov_valid, src, root / "dst4.safetensors", name_map_path=nmap)

    def test_gguf_rmsnorm_patch_preserves_q4_tensors_bit_identically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "bolt_q4.gguf"
            dst = root / "bolt_q4_polished.gguf"
            ov_path = root / "rmsnorm_overlay.safetensors"

            q4k_payload = (hashlib.sha512(b"q4k_block_payload").digest() * 5)[:288]  # 2 x 144 B Q4_K blocks ([256, 2])
            iq4xs_payload = (hashlib.sha512(b"iq4xs_block_payload").digest() * 5)[:272]  # 2 x 136 B IQ4_XS blocks ([256, 2])
            old_attn_norm = pq.encode_float_bytes(np.ones(8, dtype=np.float32), "F32")
            old_post_attn = pq.encode_float_bytes(np.ones(8, dtype=np.float32), "F16")
            old_ffn_norm = pq.encode_float_bytes(np.ones(8, dtype=np.float32), "BF16")
            old_out_norm = pq.encode_float_bytes(np.ones(8, dtype=np.float32), "F32")
            old_layer_scale = pq.encode_float_bytes(np.array([1.0], dtype=np.float32), "F32")

            _build_synthetic_gguf(
                src,
                [
                    ("blk.0.attn_q.weight", [256, 2], 12, q4k_payload),  # GGML_TYPE_Q4_K = 12 (288 B)
                    ("blk.0.attn_norm.weight", [8], pq.GGML_TYPE_F32, old_attn_norm),
                    ("blk.0.post_attention_norm.weight", [8], pq.GGML_TYPE_F16, old_post_attn),
                    ("blk.0.ffn_norm.weight", [8], pq.GGML_TYPE_BF16, old_ffn_norm),
                    ("blk.0.ffn_gate.weight", [256, 2], 23, iq4xs_payload),  # GGML_TYPE_IQ4_XS = 23 (272 B)
                    ("blk.0.layer_output_scale", [1], pq.GGML_TYPE_F32, old_layer_scale),
                    ("output_norm.weight", [8], pq.GGML_TYPE_F32, old_out_norm),
                ],
                kv_entries=[
                    ("general.architecture", pq.GGUF_TYPE_STRING, "gemma4"),
                    ("mindfall.canonical_tensor_sha256", pq.GGUF_TYPE_STRING, "0" * 64),
                ],
            )

            new_attn_norm = np.linspace(0.85, 1.15, 8, dtype=np.float32)
            new_post_attn = np.linspace(0.95, 1.25, 8, dtype=np.float32)
            new_ffn_norm = np.linspace(0.75, 1.35, 8, dtype=np.float32)
            new_out_norm = np.linspace(1.1, 1.8, 8, dtype=np.float32)
            new_layer_scale = np.array([0.92], dtype=np.float32)

            # Use HuggingFace parameter names (exact output format of `polish`)
            pq.save_safetensors_float_dict(
                ov_path,
                {
                    "model.layers.0.input_layernorm.weight": new_attn_norm,
                    "model.layers.0.post_attention_layernorm.weight": new_post_attn,
                    "model.layers.0.pre_feedforward_layernorm.weight": new_ffn_norm,
                    "model.layers.0.layer_scalar": new_layer_scale,
                    "model.norm.weight": new_out_norm,
                },
                dtype_name="F16",
            )

            parsed_before = pq.parse_gguf_tensors(src)
            with open(src, "rb") as fh:
                q4k_sha_before = pq._hash_file_slice(
                    fh,
                    parsed_before["tensors"]["blk.0.attn_q.weight"]["abs_start"],
                    parsed_before["tensors"]["blk.0.attn_q.weight"]["slot_bytes"],
                )
                iq4xs_sha_before = pq._hash_file_slice(
                    fh,
                    parsed_before["tensors"]["blk.0.ffn_gate.weight"]["abs_start"],
                    parsed_before["tensors"]["blk.0.ffn_gate.weight"]["slot_bytes"],
                )

            res = pq.apply_rmsnorm_overlay(ov_path, src, dst)
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["format"], "gguf")
            self.assertEqual(res["patched_count"], 5)
            self.assertEqual(res["unchanged_tensors_verified"], 2)
            self.assertTrue(res["non_rmsnorm_bit_identical"])
            self.assertTrue(res["header_bit_identical"])
            self.assertTrue(res["requires_restamp"])
            self.assertEqual(dst.stat().st_size, src.stat().st_size)

            parsed_after = pq.parse_gguf_tensors(dst)
            with open(dst, "rb") as fh:
                # Quantized tensors MUST be 100% bit-identical
                self.assertEqual(
                    pq._hash_file_slice(
                        fh,
                        parsed_after["tensors"]["blk.0.attn_q.weight"]["abs_start"],
                        parsed_after["tensors"]["blk.0.attn_q.weight"]["slot_bytes"],
                    ),
                    q4k_sha_before,
                )
                self.assertEqual(
                    pq._hash_file_slice(
                        fh,
                        parsed_after["tensors"]["blk.0.ffn_gate.weight"]["abs_start"],
                        parsed_after["tensors"]["blk.0.ffn_gate.weight"]["slot_bytes"],
                    ),
                    iq4xs_sha_before,
                )

                # Patched F32 / F16 / BF16 RMSNorm payloads updated cleanly
                t_attn = parsed_after["tensors"]["blk.0.attn_norm.weight"]
                fh.seek(t_attn["abs_start"])
                got_attn = pq.decode_float_bytes(fh.read(8 * 4), "F32", [8])
                np.testing.assert_allclose(got_attn, new_attn_norm, rtol=1e-3, atol=1e-3)

                t_ffn = parsed_after["tensors"]["blk.0.ffn_norm.weight"]
                fh.seek(t_ffn["abs_start"])
                got_ffn = pq.decode_float_bytes(fh.read(8 * 2), "BF16", [8])
                np.testing.assert_allclose(got_ffn, new_ffn_norm, rtol=1e-2, atol=1e-2)

                t_post = parsed_after["tensors"]["blk.0.post_attention_norm.weight"]
                fh.seek(t_post["abs_start"])
                got_post = pq.decode_float_bytes(fh.read(8 * 2), "F16", [8])
                np.testing.assert_allclose(got_post, new_post_attn, rtol=1e-3, atol=1e-3)

    def test_gguf_llama_mapping_and_fail_closed_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "llama_q4.gguf"
            _build_synthetic_gguf(
                src,
                [
                    ("blk.0.attn_q.weight", [256, 1], 12, b"\x55" * 144),
                    ("blk.0.attn_norm.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ("blk.0.ffn_norm.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                ],
                kv_entries=[("general.architecture", pq.GGUF_TYPE_STRING, "llama")],
            )
            ov = root / "llama_ov.safetensors"
            pq.save_safetensors_float_dict(
                ov,
                {
                    "model.layers.0.input_layernorm.weight": np.ones(8, dtype=np.float32) * 1.1,
                    "model.layers.0.post_attention_layernorm.weight": np.ones(8, dtype=np.float32) * 0.9,
                },
                dtype_name="F16",
            )
            dst = root / "llama_out.gguf"
            res = pq.apply_rmsnorm_overlay(ov, src, dst)
            self.assertEqual(res["patched_tensors"], ["blk.0.attn_norm.weight", "blk.0.ffn_norm.weight"])
            self.assertFalse(res["requires_restamp"])

            # Fail closed when attempting to target a Q4_K weight via custom name map
            nmap = root / "bad_map.json"
            nmap.write_text(
                json.dumps({"model.layers.0.input_layernorm.weight": "blk.0.attn_q.weight"}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "non-float ggml_type"):
                pq.apply_rmsnorm_overlay(
                    ov, src, root / "bad.gguf", name_map_path=nmap, allow_partial=True
                )

            # Fail closed on shape mismatch
            ov_bad = root / "bad_shape.safetensors"
            pq.save_safetensors_float_dict(
                ov_bad, {"model.layers.0.input_layernorm.weight": np.ones(16, dtype=np.float32)}, dtype_name="F16"
            )
            with self.assertRaisesRegex(ValueError, "Shape/numel mismatch"):
                pq.apply_rmsnorm_overlay(ov_bad, src, root / "bad2.gguf")

    def test_layer_output_scale_weight_offset_exemption_and_malformed_gguf_and_force_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Non-norm key with "norm" substring is rejected by tightened classifier
            self.assertFalse(pq.is_rmsnorm_or_scalar_key("model.layers.0.attn_norm_proj.weight"))
            self.assertTrue(pq.is_layer_scalar_key("blk.0.layer_output_scale.weight"))
            self.assertTrue(pq.is_rmsnorm_or_scalar_key("blk.0.layer_output_scale.weight"))

            # 2. GGUF with `blk.0.layer_output_scale.weight` + nonzero --norm-weight-offset + alignment padding check
            gguf_src = root / "gemma4_scale_w.gguf"
            _build_synthetic_gguf(
                gguf_src,
                [
                    ("blk.0.attn_q.weight", [256, 1], 12, b"\xaa" * 144),
                    ("blk.0.attn_norm.weight", [4], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(4), "F32")),
                    ("blk.0.layer_output_scale.weight", [1], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(1), "F32")),
                ],
                alignment=32,
            )
            ov = root / "gemma4_ov.safetensors"
            pq.save_safetensors_float_dict(
                ov,
                {
                    "model.layers.0.input_layernorm.weight": np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32),
                    "model.layers.0.layer_scalar": np.array([0.75], dtype=np.float32),
                },
                dtype_name="F32",
            )
            gguf_dst = root / "gemma4_out.gguf"
            res = pq.apply_rmsnorm_overlay(ov, gguf_src, gguf_dst, norm_weight_offset=1.0)
            self.assertTrue(res["patched_payloads_verified"])
            self.assertEqual(res["patched_tensors"], ["blk.0.attn_norm.weight", "blk.0.layer_output_scale.weight"])

            parsed = pq.parse_gguf_tensors(gguf_dst)
            with open(gguf_dst, "rb") as fh:
                t_norm = parsed["tensors"]["blk.0.attn_norm.weight"]
                fh.seek(t_norm["abs_start"])
                np.testing.assert_allclose(
                    pq.decode_float_bytes(fh.read(16), "F32", [4]),
                    np.array([1.5, 2.0, 2.5, 3.0], dtype=np.float32),
                )
                # Alignment padding (16 trailing zero bytes to 32-byte alignment) must remain zero
                self.assertEqual(fh.read(16), b"\x00" * 16)
                t_sc = parsed["tensors"]["blk.0.layer_output_scale.weight"]
                fh.seek(t_sc["abs_start"])
                # Scalar weight MUST NOT receive +1.0 offset
                np.testing.assert_allclose(
                    pq.decode_float_bytes(fh.read(4), "F32", [1]),
                    np.array([0.75], dtype=np.float32),
                )

            # 3. Existing --dst refuses overwrite without --force, succeeds with --force
            with self.assertRaises(FileExistsError):
                pq.apply_rmsnorm_overlay(ov, gguf_src, gguf_dst)
            res_force = pq.apply_rmsnorm_overlay(ov, gguf_src, gguf_dst, force=True)
            self.assertEqual(res_force["status"], "ok")

            # 4. Safetensors `layer_output_scale` + custom-mapped scalar (`custom_scalar`) in BOTH formats
            #    remain exempt from --norm-weight-offset!
            st_src = root / "st_scale.safetensors"
            st_dst = root / "st_scale_out.safetensors"
            pq.save_safetensors_raw(
                st_src,
                {
                    "model.layers.0.input_layernorm.weight": ("F32", [4], pq.encode_float_bytes(np.ones(4), "F32")),
                    "model.layers.0.layer_output_scale": ("F32", [1], pq.encode_float_bytes(np.ones(1), "F32")),
                    "custom.layer_scalar": ("F32", [1], pq.encode_float_bytes(np.ones(1), "F32")),
                },
            )
            ov_st = root / "ov_st.safetensors"
            pq.save_safetensors_float_dict(
                ov_st,
                {
                    "model.layers.0.input_layernorm.weight": np.array([0.5, 1.0, 1.5, 2.0], dtype=np.float32),
                    "model.layers.0.layer_output_scale": np.array([0.75], dtype=np.float32),
                    "model.layers.0.layer_scalar": np.array([0.75], dtype=np.float32),
                },
                dtype_name="F32",
            )
            custom_map = root / "custom_scalar_map.json"
            custom_map.write_text(
                json.dumps({"model.layers.0.layer_scalar": "custom.layer_scalar"}), encoding="utf-8"
            )
            res_st = pq.apply_rmsnorm_overlay(
                ov_st, st_src, st_dst, name_map_path=custom_map, norm_weight_offset=1.0
            )
            self.assertTrue(res_st["patched_payloads_verified"])
            tmeta, _, dstart, _ = pq.read_safetensors_header(st_dst)
            with open(st_dst, "rb") as fh:
                for skey in ("model.layers.0.layer_output_scale", "custom.layer_scalar"):
                    s, e = tmeta[skey]["data_offsets"]
                    fh.seek(dstart + s)
                    np.testing.assert_allclose(pq.decode_float_bytes(fh.read(e - s), "F32", [1]), [0.75])

            gguf_custom = root / "gguf_custom_scalar.gguf"
            gguf_custom_dst = root / "gguf_custom_scalar_out.gguf"
            _build_synthetic_gguf(
                gguf_custom,
                [
                    ("blk.0.attn_norm.weight", [4], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(4), "F32")),
                    ("custom.layer_scalar", [1], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(1), "F32")),
                    ("blk.0.attn_q.bias", [1], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(1), "F32")),
                ],
            )
            res_gc = pq.apply_rmsnorm_overlay(
                ov, gguf_custom, gguf_custom_dst, name_map_path=custom_map, norm_weight_offset=1.0
            )
            self.assertTrue(res_gc["patched_payloads_verified"])
            parsed_gc = pq.parse_gguf_tensors(gguf_custom_dst)
            with open(gguf_custom_dst, "rb") as fh:
                t_cs = parsed_gc["tensors"]["custom.layer_scalar"]
                fh.seek(t_cs["abs_start"])
                np.testing.assert_allclose(pq.decode_float_bytes(fh.read(4), "F32", [1]), [0.75])

            # P0-03 regression: GGUF `--name-map` to a non-norm bias tensor MUST fail closed!
            bad_bias_map = root / "bad_bias_map.json"
            bad_bias_map.write_text(
                json.dumps({"model.layers.0.layer_scalar": "blk.0.attn_q.bias"}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "not an RMSNorm/layer-scalar"):
                pq.apply_rmsnorm_overlay(ov, gguf_custom, root / "bad_bias.gguf", name_map_path=bad_bias_map)

            # 5. Malformed GGUFs: truncated header, duplicate offsets, out-of-bounds offset
            trunc = root / "trunc.gguf"
            trunc.write_bytes(pq.GGUF_MAGIC + struct.pack("<IQQ", 3, 1, 0) + struct.pack("<Q", 100))
            with self.assertRaisesRegex(ValueError, "Truncated GGUF"):
                pq.parse_gguf_tensors(trunc)

            dup_off = root / "dup_off.gguf"
            hdr = bytearray(pq.GGUF_MAGIC + struct.pack("<IQQ", 3, 2, 0))
            for tname in ("blk.0.attn_norm.weight", "output_norm.weight"):
                nb = tname.encode("utf-8")
                hdr.extend(struct.pack("<Q", len(nb)) + nb + struct.pack("<IQIQ", 1, 4, pq.GGML_TYPE_F32, 0))
            while len(hdr) % 32 != 0:
                hdr.append(0)
            dup_off.write_bytes(bytes(hdr) + b"\x00" * 64)
            with self.assertRaisesRegex(ValueError, "Overlapping or duplicate GGUF tensor offsets"):
                pq.parse_gguf_tensors(dup_off)

            oob = root / "oob.gguf"
            hdr2 = bytearray(pq.GGUF_MAGIC + struct.pack("<IQQ", 3, 1, 0))
            nb = b"output_norm.weight"
            hdr2.extend(struct.pack("<Q", len(nb)) + nb + struct.pack("<IQIQ", 1, 4, pq.GGML_TYPE_F32, 4096))
            while len(hdr2) % 32 != 0:
                hdr2.append(0)
            oob.write_bytes(bytes(hdr2) + b"\x00" * 32)
            with self.assertRaisesRegex(ValueError, "exceeds file size"):
                pq.parse_gguf_tensors(oob)

    def test_qwen4_gdn_qsa_hc_indexer_gguf_rmsnorm_patch_and_per_key_offsets(self) -> None:
        script = str(TRAIN_DIR / "polish_quantized_kl.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "qwen4_35b_synth_q4.gguf"
            dst = root / "qwen4_35b_synth_q4_polished.gguf"
            ov = root / "qwen4_rmsnorm_ov.safetensors"
            offsets_json = root / "qwen4_offsets.json"

            q4_exps = (hashlib.sha512(b"qwen4_moe_exps_3d_q4k").digest() * 5)[:288]  # Q4_K [256, 1, 2] = 288 B
            q4_ssm = (hashlib.sha512(b"qwen4_gdn_ssm_in_q4k").digest() * 3)[:144]   # Q4_K [256, 1] = 144 B
            router_f32 = pq.encode_float_bytes(np.linspace(-0.2, 0.2, 32, dtype=np.float32), "F32")

            _build_synthetic_gguf(
                src,
                [
                    ("blk.0.ffn_gate_up_exps.weight", [256, 1, 2], 12, q4_exps),
                    ("blk.0.ffn_gate_inp.weight", [8, 4], pq.GGML_TYPE_F32, router_f32),
                    ("blk.0.ssm_in.weight", [256, 1], 12, q4_ssm),
                    ("blk.0.hc_attn_norm.weight", [12], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(12), "F32")),
                    ("blk.0.hc_ffn_norm.weight", [6, 2], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(12), "F32")),
                    ("blk.0.ssm_norm.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ("blk.1.attn_q_norm.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ("blk.1.attn_k_norm.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ("blk.1.indexer.q_norm.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ("blk.1.indexer.k_norm.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ("output_hc_norm.weight", [12], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(12), "F32")),
                    ("ple.norm_key.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ("ple.norm_query.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ("ple.norm_conv.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ("nextn_hc_head.hc_norm.weight", [6, 2], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(12), "F32")),
                ],
                kv_entries=[("general.architecture", pq.GGUF_TYPE_STRING, "qwen4")],
            )

            # HF Qwen4 overlay: non-square 2D [2, 6] HC norms (testing both 1D [12] and GGML 2D [6, 2]!)
            # plus 1D GDN/QSA/Indexer and per-layer `model.layers.1.ple.norm_*` keys!
            hc_attn_new = np.linspace(0.5, 1.25, 12, dtype=np.float32).reshape(2, 6)
            hc_ffn_new = np.linspace(0.4, 1.15, 12, dtype=np.float32).reshape(2, 6)
            out_hc_new = np.linspace(2.0, 4.0, 12, dtype=np.float32).reshape(2, 6)
            nextn_hc_new = np.linspace(0.8, 1.4, 12, dtype=np.float32).reshape(2, 6)
            ssm_new = np.linspace(0.85, 1.15, 8, dtype=np.float32)
            q_new = np.linspace(1.0, 1.5, 8, dtype=np.float32)
            k_new = np.linspace(0.9, 1.4, 8, dtype=np.float32)
            idx_q_new = np.linspace(0.7, 1.2, 8, dtype=np.float32)
            idx_k_new = np.linspace(0.6, 1.1, 8, dtype=np.float32)
            ple_k_new = np.linspace(0.95, 1.05, 8, dtype=np.float32)
            ple_q_new = np.linspace(1.05, 1.15, 8, dtype=np.float32)
            ple_c_new = np.linspace(0.9, 1.0, 8, dtype=np.float32)

            pq.save_safetensors_float_dict(
                ov,
                {
                    "model.layers.0.attn_hyper_connection.hc_norm.weight": hc_attn_new,
                    "model.layers.0.mlp_hyper_connection.hc_norm.weight": hc_ffn_new,
                    "model.layers.0.linear_attn.norm.weight": ssm_new,
                    "model.layers.1.self_attn.q_norm.weight": q_new,
                    "model.layers.1.self_attn.k_norm.weight": k_new,
                    "model.layers.1.self_attn.indexer.q_layernorm.weight": idx_q_new,
                    "model.layers.1.self_attn.indexer.k_layernorm.weight": idx_k_new,
                    "model.hyper_connection_mixer.hc_norm.weight": out_hc_new,
                    "model.layers.1.ple.norm_key.weight": ple_k_new,
                    "model.layers.1.ple.norm_query.weight": ple_q_new,
                    "model.layers.1.ple.norm_conv.weight": ple_c_new,
                    "nextn_hc_head.hc_norm.weight": nextn_hc_new,
                },
                dtype_name="F32",
            )

            # Per-key offset overrides: apply +1.0 to blk.0.hc_attn_norm and output_hc_norm, keep ssm_norm at 0.0
            offsets_json.write_text(
                json.dumps(
                    {
                        "model.layers.0.attn_hyper_connection.hc_norm.weight": 1.0,
                        "output_hc_norm.weight": 1.0,
                    }
                ),
                encoding="utf-8",
            )

            # --report-out collision with --norm-weight-offsets must fail closed
            col = subprocess.run(
                [
                    sys.executable,
                    script,
                    "apply-rmsnorm",
                    "--overlay",
                    str(ov),
                    "--src",
                    str(src),
                    "--dst",
                    str(dst),
                    "--norm-weight-offsets",
                    str(offsets_json),
                    "--report-out",
                    str(offsets_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(col.returncode, 1)
            self.assertIn("collides", col.stderr)
            self.assertFalse(dst.exists())

            res = pq.apply_rmsnorm_overlay(
                ov, src, dst, norm_weight_offsets_path=offsets_json
            )
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["patched_count"], 12)
            self.assertEqual(res["unchanged_tensors_verified"], 3)
            self.assertTrue(res["non_rmsnorm_bit_identical"])
            self.assertTrue(res["patched_payloads_verified"])
            self.assertEqual(
                res["norm_weight_offsets_applied"],
                {"blk.0.hc_attn_norm.weight": 1.0, "output_hc_norm.weight": 1.0},
            )

            parsed_before = pq.parse_gguf_tensors(src)
            parsed_after = pq.parse_gguf_tensors(dst)
            with open(src, "rb") as f_src, open(dst, "rb") as f_dst:
                # Quantized MoE 3D experts, MoE router, and GDN SSM weights MUST be 100% bit-identical
                for untouched in (
                    "blk.0.ffn_gate_up_exps.weight",
                    "blk.0.ffn_gate_inp.weight",
                    "blk.0.ssm_in.weight",
                ):
                    tb = parsed_before["tensors"][untouched]
                    ta = parsed_after["tensors"][untouched]
                    self.assertEqual(
                        pq._hash_file_slice(f_src, tb["abs_start"], tb["slot_bytes"]),
                        pq._hash_file_slice(f_dst, ta["abs_start"], ta["slot_bytes"]),
                    )

                # Verify exact patched payloads (including +1.0 per-key offsets and 0.0 ssm_norm)
                t_hc = parsed_after["tensors"]["blk.0.hc_attn_norm.weight"]
                f_dst.seek(t_hc["abs_start"])
                np.testing.assert_allclose(
                    pq.decode_float_bytes(f_dst.read(12 * 4), "F32", [12]),
                    hc_attn_new.reshape(-1) + 1.0,
                )
                t_ohc = parsed_after["tensors"]["output_hc_norm.weight"]
                f_dst.seek(t_ohc["abs_start"])
                np.testing.assert_allclose(
                    pq.decode_float_bytes(f_dst.read(12 * 4), "F32", [12]),
                    out_hc_new.reshape(-1) + 1.0,
                )
                t_ssm = parsed_after["tensors"]["blk.0.ssm_norm.weight"]
                f_dst.seek(t_ssm["abs_start"])
                np.testing.assert_allclose(
                    pq.decode_float_bytes(f_dst.read(8 * 4), "F32", [8]),
                    ssm_new,
                )

            # P0-01 regression: mapping 2D [4, 8] HC overlay onto F32 router [8, 4] via --name-map MUST fail closed!
            ov_hc_router = root / "ov_hc_router.safetensors"
            pq.save_safetensors_float_dict(
                ov_hc_router,
                {"model.layers.0.attn_hyper_connection.hc_norm.weight": np.ones((4, 8), dtype=np.float32)},
                dtype_name="F32",
            )
            nmap_hc_router = root / "nmap_hc_router.json"
            nmap_hc_router.write_text(
                json.dumps({"model.layers.0.attn_hyper_connection.hc_norm.weight": "blk.0.ffn_gate_inp.weight"}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "MoE router tensor"):
                pq.apply_rmsnorm_overlay(ov_hc_router, src, root / "bad_hc_r.gguf", name_map_path=nmap_hc_router)

            # Also verify P0-01 on safetensors (router & multimodal target rejected even under --name-map)
            st_r = root / "st_router.safetensors"
            pq.save_safetensors_raw(
                st_r,
                {
                    "model.layers.0.mlp.gate.weight": ("F32", [4, 8], pq.encode_float_bytes(np.ones((4, 8)), "F32")),
                    "vision_tower.norm.weight": ("F32", [8], pq.encode_float_bytes(np.ones(8), "F32")),
                    "model.layers.0.attn_hyper_connection.hc_norm.weight": ("F32", [2, 6], pq.encode_float_bytes(np.ones((2, 6)), "F32")),
                },
            )
            nmap_st_r = root / "nmap_st_r.json"
            nmap_st_r.write_text(
                json.dumps({"model.layers.0.attn_hyper_connection.hc_norm.weight": "model.layers.0.mlp.gate.weight"}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "MoE router tensor"):
                pq.apply_rmsnorm_overlay(ov_hc_router, st_r, root / "bad_st_r.safetensors", name_map_path=nmap_st_r)

            ov_mm = root / "ov_mm.safetensors"
            pq.save_safetensors_float_dict(ov_mm, {"model.norm.weight": np.ones(8, dtype=np.float32)}, dtype_name="F32")
            nmap_mm = root / "nmap_mm.json"
            nmap_mm.write_text(json.dumps({"model.norm.weight": "vision_tower.norm.weight"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "multimodal tensor"):
                pq.apply_rmsnorm_overlay(ov_mm, st_r, root / "bad_mm.safetensors", name_map_path=nmap_mm)

            # P0-02 regression: non-square 2D HC norm orientation validation (safetensors & GGUF)
            ov_hc26 = root / "ov_hc26.safetensors"
            pq.save_safetensors_float_dict(
                ov_hc26,
                {"model.layers.0.attn_hyper_connection.hc_norm.weight": hc_attn_new},
                dtype_name="F32",
            )
            # Safetensors exact [2, 6] succeeds and records applied offsets
            ok_st26 = pq.apply_rmsnorm_overlay(ov_hc26, st_r, root / "ok_st26.safetensors", norm_weight_offset=0.5)
            self.assertEqual(ok_st26["patched_count"], 1)
            self.assertEqual(
                ok_st26["norm_weight_offsets_applied"],
                {"model.layers.0.attn_hyper_connection.hc_norm.weight": 0.5},
            )
            # Safetensors wrong 2D shapes ([6, 2] transposed, [3, 4] reshaped) fail closed
            for bad_shape in ([6, 2], [3, 4]):
                st_bad = root / f"st_bad_{bad_shape[0]}x{bad_shape[1]}.safetensors"
                pq.save_safetensors_raw(
                    st_bad,
                    {
                        "model.layers.0.attn_hyper_connection.hc_norm.weight": (
                            "F32", bad_shape, pq.encode_float_bytes(np.ones(bad_shape), "F32")
                        )
                    },
                )
                with self.assertRaisesRegex(ValueError, "2D hyper-connection norm shape mismatch"):
                    pq.apply_rmsnorm_overlay(ov_hc26, st_bad, root / "out_bad_st.safetensors")

            # GGUF wrong 2D shapes ([2, 6] unreversed, [4, 3] reshaped) fail closed
            for bad_dims in ([2, 6], [4, 3]):
                gg_bad = root / f"gg_bad_{bad_dims[0]}x{bad_dims[1]}.gguf"
                _build_synthetic_gguf(
                    gg_bad,
                    [("blk.0.hc_attn_norm.weight", bad_dims, pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(12), "F32"))],
                )
                with self.assertRaisesRegex(ValueError, "2D hyper-connection norm shape mismatch"):
                    pq.apply_rmsnorm_overlay(ov_hc26, gg_bad, root / "out_bad_gg.gguf")

            # P0-04 regression: GGUF with Q4_K [256] (144 B at offset 0) overlapping norm at offset 128 MUST fail closed!
            gg_ovl = root / "overlap_q4k.gguf"
            hdr_ov = bytearray(pq.GGUF_MAGIC + struct.pack("<IQQ", 3, 2, 1))
            k_al = b"general.alignment"
            hdr_ov.extend(struct.pack("<Q", len(k_al)) + k_al + struct.pack("<II", pq.GGUF_TYPE_UINT32, 32))
            t1_n = b"blk.0.attn_q.weight"
            hdr_ov.extend(struct.pack("<Q", len(t1_n)) + t1_n + struct.pack("<IQIQ", 1, 256, 12, 0))
            t2_n = b"output_norm.weight"
            hdr_ov.extend(struct.pack("<Q", len(t2_n)) + t2_n + struct.pack("<IQIQ", 1, 8, pq.GGML_TYPE_F32, 128))
            while len(hdr_ov) % 32 != 0:
                hdr_ov.append(0)
            gg_ovl.write_bytes(bytes(hdr_ov) + b"\x00" * 256)
            with self.assertRaisesRegex(ValueError, "exceeds available slot"):
                pq.parse_gguf_tensors(gg_ovl)

            # Fail closed: 2D non-HC norm is still rejected
            ov_bad2d = root / "bad2d.safetensors"
            pq.save_safetensors_float_dict(
                ov_bad2d, {"model.layers.0.linear_attn.norm.weight": np.ones((2, 4), dtype=np.float32)}, dtype_name="F32"
            )
            with self.assertRaisesRegex(ValueError, "must be <= 1D"):
                pq.apply_rmsnorm_overlay(ov_bad2d, src, root / "bad2d_out.gguf")

            # P1-08 regression: duplicate JSON keys & JSON `null` fail closed for --norm-weight-offsets & --name-map
            dup_off = root / "dup_off.json"
            dup_off.write_text('{"output_hc_norm.weight": 1.0, "output_hc_norm.weight": 0.0}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                pq.apply_rmsnorm_overlay(ov, src, root / "bad_dup_off.gguf", norm_weight_offsets_path=dup_off)

            null_off = root / "null_off.json"
            null_off.write_text("null", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must be an object"):
                pq.apply_rmsnorm_overlay(ov, src, root / "bad_null_off.gguf", norm_weight_offsets_path=null_off)

            dup_nm = root / "dup_nm.json"
            dup_nm.write_text('{"a": "b", "a": "c"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                pq.apply_rmsnorm_overlay(ov, src, root / "bad_dup_nm.gguf", name_map_path=dup_nm)

            # Fail closed: unknown typo key or conflicting overlay/target keys in --norm-weight-offsets
            bad_off_typo = root / "bad_off_typo.json"
            bad_off_typo.write_text(json.dumps({"blk.0.hc_atn_norm.weight": 1.0}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "did not match any patched tensor"):
                pq.apply_rmsnorm_overlay(ov, src, root / "bad_typo.gguf", norm_weight_offsets_path=bad_off_typo)

            bad_off_conflict = root / "bad_off_conflict.json"
            bad_off_conflict.write_text(
                json.dumps(
                    {
                        "model.layers.0.attn_hyper_connection.hc_norm.weight": 1.0,
                        "blk.0.hc_attn_norm.weight": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Conflicting --norm-weight-offsets"):
                pq.apply_rmsnorm_overlay(ov, src, root / "bad_conf.gguf", norm_weight_offsets_path=bad_off_conflict)

            # ---- v3 regressions (#3400): P0-01, P0-02, P0-03, P0-04, P1-06, P1-07, P1-08, P2-03, P2-04 ----
            # 1. P0-01, P1-06, P1-07: Real `qwen4exp` GGUF auto-offset (+1.0 zero-centered norms, 0.0 ssm_norm),
            # real `blk.1.ple_norm_{key,query,conv}.weight` & `blk.40.nextn.hc_head_norm.weight` mapping, and
            # fail-closed rejection of explicit uniform `--norm-weight-offset` on mixed arch!
            q4exp_src = root / "qwen4exp_real_names.gguf"
            q4exp_dst = root / "qwen4exp_real_names_patched.gguf"
            _build_synthetic_gguf(
                q4exp_src,
                [
                    ("blk.0.ffn_gate_up_exps.weight", [64, 1, 2], 40, b"\x55" * 72),   # NVFP4 (40): 2 blocks * 36B
                    ("blk.0.fp8_aux.weight", [16], 43, b"\x22" * 16),                  # F8_E4M3 (43)
                    ("blk.0.hc_attn_norm.weight", [6, 2], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(12), "F32")),
                    ("blk.0.ssm_norm.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ("blk.1.ple_norm_key.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ("blk.1.ple_norm_query.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ("blk.1.ple_norm_conv.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ("blk.40.nextn.hc_head_norm.weight", [6, 2], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(12), "F32")),
                    ("output_hc_norm.weight", [1, 8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ("output_norm.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                ],
                kv_entries=[("general.architecture", pq.GGUF_TYPE_STRING, "qwen4exp")],
            )
            hc_singleton = np.linspace(0.05, 0.25, 8, dtype=np.float32).reshape(8, 1)  # P1-08: [8, 1] -> GGUF [1, 8]!
            ov_q4exp = root / "ov_q4exp.safetensors"
            pq.save_safetensors_float_dict(
                ov_q4exp,
                {
                    "model.layers.0.attn_hyper_connection.hc_norm.weight": hc_attn_new,
                    "model.layers.0.linear_attn.norm.weight": ssm_new,
                    "model.layers.1.ple.norm_key.weight": ple_k_new,
                    "model.layers.1.ple.norm_query.weight": ple_q_new,
                    "model.layers.1.ple.norm_conv.weight": ple_c_new,
                    "model.layers.40.nextn_hc_head.hc_norm.weight": nextn_hc_new,
                    "model.hyper_connection_mixer.hc_norm.weight": hc_singleton,
                    "model.norm.weight": q_new,
                },
                dtype_name="F32",
            )
            # Explicit uniform offset on `qwen4exp` without covering per-key offsets MUST fail closed
            with self.assertRaisesRegex(ValueError, "mixed RMSNorm conventions"):
                pq.apply_rmsnorm_overlay(ov_q4exp, q4exp_src, root / "bad_unif0.gguf", norm_weight_offset=0.0)
            with self.assertRaisesRegex(ValueError, "mixed RMSNorm conventions"):
                pq.apply_rmsnorm_overlay(ov_q4exp, q4exp_src, root / "bad_unif1.gguf", norm_weight_offset=1.0)

            # Auto mode (default `norm_weight_offset=None`) applies +1.0 to zero-centered norms & 0.0 to ssm_norm!
            res_q4exp = pq.apply_rmsnorm_overlay(ov_q4exp, q4exp_src, q4exp_dst)
            self.assertEqual(res_q4exp["status"], "ok")
            self.assertEqual(res_q4exp["gguf_architecture"], "qwen4exp")
            self.assertTrue(res_q4exp["architecture_auto_offset_applied"])
            self.assertEqual(res_q4exp["patched_count"], 8)
            self.assertEqual(res_q4exp["unchanged_tensors_verified"], 2)
            self.assertEqual(res_q4exp["norm_weight_offsets_applied"]["blk.0.ssm_norm.weight"], 0.0)
            self.assertEqual(res_q4exp["norm_weight_offsets_applied"]["blk.0.hc_attn_norm.weight"], 1.0)
            self.assertEqual(res_q4exp["norm_weight_offsets_applied"]["blk.1.ple_norm_key.weight"], 1.0)
            self.assertEqual(res_q4exp["norm_weight_offsets_applied"]["blk.40.nextn.hc_head_norm.weight"], 1.0)
            self.assertEqual(res_q4exp["norm_weight_offsets_applied"]["output_hc_norm.weight"], 1.0)
            self.assertEqual(res_q4exp["norm_weight_offsets_applied"]["output_norm.weight"], 1.0)
            p_q4exp = pq.parse_gguf_tensors(q4exp_dst)
            with open(q4exp_dst, "rb") as fh_q4:
                fh_q4.seek(p_q4exp["tensors"]["blk.0.ssm_norm.weight"]["abs_start"])
                np.testing.assert_allclose(pq.decode_float_bytes(fh_q4.read(8 * 4), "F32", [8]), ssm_new)
                fh_q4.seek(p_q4exp["tensors"]["blk.1.ple_norm_key.weight"]["abs_start"])
                np.testing.assert_allclose(pq.decode_float_bytes(fh_q4.read(8 * 4), "F32", [8]), ple_k_new + 1.0)
                fh_q4.seek(p_q4exp["tensors"]["blk.40.nextn.hc_head_norm.weight"]["abs_start"])
                np.testing.assert_allclose(
                    pq.decode_float_bytes(fh_q4.read(12 * 4), "F32", [12]), nextn_hc_new.reshape(-1) + 1.0
                )
                fh_q4.seek(p_q4exp["tensors"]["output_hc_norm.weight"]["abs_start"])
                np.testing.assert_allclose(
                    pq.decode_float_bytes(fh_q4.read(8 * 4), "F32", [8]), hc_singleton.reshape(-1) + 1.0
                )

            # 2. P0-02 & P2-03: Unknown GGML type fails closed AND zero-valued dims fail closed!
            gg_unk = root / "unknown_type.gguf"
            _build_synthetic_gguf(gg_unk, [("blk.0.weird.weight", [32], 999, b"\x00" * 64)])
            with self.assertRaisesRegex(ValueError, "unknown/unsupported ggml_type=999"):
                pq.parse_gguf_tensors(gg_unk)

            gg_zero = root / "zero_dim.gguf"
            _build_synthetic_gguf(gg_zero, [("blk.0.zero.weight", [256, 0], 12, b"")])
            with self.assertRaisesRegex(ValueError, "zero-valued dimension"):
                pq.parse_gguf_tensors(gg_zero)

            # 3. P0-03 & P0-04: `--name-map` rejects frozen scales (`base_scale_f16`), biases, and gate descendants!
            st_meta = root / "st_scale_bias.safetensors"
            pq.save_safetensors_raw(
                st_meta,
                {
                    "model.layers.0.self_attn.q_proj.base_scale_f16": ("F16", [8], pq.encode_float_bytes(np.ones(8), "F16")),
                    "model.layers.0.self_attn.q_proj.bias": ("F32", [8], pq.encode_float_bytes(np.ones(8), "F32")),
                    "model.layers.0.input_layernorm.weight": ("F32", [8, 1], pq.encode_float_bytes(np.ones((8, 1)), "F32")),
                    "model.layers.0.attn_hyper_connection.hc_norm.weight": ("F32", [2, 6, 1], pq.encode_float_bytes(np.ones((2, 6, 1)), "F32")),
                },
            )
            ov_8 = root / "ov_8.safetensors"
            pq.save_safetensors_float_dict(ov_8, {"model.norm.weight": np.ones(8, dtype=np.float32)}, dtype_name="F32")
            for bad_tgt in ("model.layers.0.self_attn.q_proj.base_scale_f16", "model.layers.0.self_attn.q_proj.bias"):
                nm_bad = root / f"nm_{bad_tgt.split('.')[-1]}.json"
                nm_bad.write_text(json.dumps({"model.norm.weight": bad_tgt}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "not an RMSNorm/layer-scalar"):
                    pq.apply_rmsnorm_overlay(ov_8, st_meta, root / "bad_sb.safetensors", name_map_path=nm_bad)

            # P0-04: gate descendants & compound router names are MoE routers; SwiGLU gate_proj & attn.gate are NOT
            for rkey in (
                "model.layers.0.mlp.gate.e_score_correction_bias",
                "model.layers.0.mlp.gate.norm.weight",
                "model.layers.0.mlp.shared_expert_gate.norm.weight",
                "model.layers.0.mlp.moe_router_proj.weight",
                "model.layers.0.block_sparse_moe.gate.weight",
            ):
                self.assertTrue(pq.is_moe_router_key(rkey), f"Expected router key: {rkey}")
                self.assertFalse(pq.is_rmsnorm_or_scalar_key(rkey), f"Router child must not be RMSNorm: {rkey}")
            for non_rkey in (
                "model.layers.0.mlp.gate_proj.weight",
                "model.layers.0.mlp.experts.gate_up_proj",
                "blk.0.ffn_gate_exps.weight",
                "model.layers.0.self_attn.gate.weight",
                "model.layers.0.linear_attn.gate.weight",
            ):
                self.assertFalse(pq.is_moe_router_key(non_rkey), f"Non-router falsely flagged: {non_rkey}")

            # ---- v4 regressions (#3425): P0-02, P0-03, P1-05, P1-07, P2-03, P2-04 ----
            # P0-02: Qwen4-VL `visual.` / `model.visual.` multimodal prefixes excluded (segment-safe)
            self.assertTrue(pq.is_excluded_multimodal_key("model.visual.blocks.0.norm.weight"))
            self.assertTrue(pq.is_excluded_multimodal_key("visual.merger.ln_q.weight"))
            self.assertFalse(pq.is_rmsnorm_or_scalar_key("model.visual.blocks.0.norm.weight"))
            self.assertFalse(pq.is_excluded_multimodal_key("visualize.norm.weight"))

            # P0-03: Cross-convention --name-map under mixed-arch auto-offset fails closed
            nm_cross = root / "nm_cross_conv.json"
            nm_cross.write_text(
                json.dumps({"model.layers.0.linear_attn.norm.weight": "output_norm.weight"}),
                encoding="utf-8",
            )
            ov_cross = root / "ov_cross.safetensors"
            pq.save_safetensors_float_dict(
                ov_cross, {"model.layers.0.linear_attn.norm.weight": ssm_new}, dtype_name="F32"
            )
            with self.assertRaisesRegex(ValueError, "Cross-convention mapping"):
                pq.apply_rmsnorm_overlay(ov_cross, q4exp_src, root / "bad_cross.gguf", name_map_path=nm_cross)

            # P1-05 & P1-07: duplicate GGUF KV keys rejected, n_dims > 4 rejected, and missing
            # `general.architecture` on mixed-arch GGUF fails closed without explicit offsets!
            gg_dup_kv = root / "dup_kv.gguf"
            _build_synthetic_gguf(
                gg_dup_kv,
                [("output_norm.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32"))],
                kv_entries=[
                    ("general.architecture", pq.GGUF_TYPE_STRING, "llama"),
                    ("general.architecture", pq.GGUF_TYPE_STRING, "qwen4exp"),
                ],
            )
            with self.assertRaisesRegex(ValueError, "Duplicate GGUF metadata KV key"):
                pq.parse_gguf_tensors(gg_dup_kv)

            gg_rank5 = root / "rank5.gguf"
            _build_synthetic_gguf(
                gg_rank5,
                [("blk.0.rank5.weight", [2, 2, 2, 2, 2], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(32), "F32"))],
            )
            with self.assertRaisesRegex(ValueError, "unsupported rank n_dims=5"):
                pq.parse_gguf_tensors(gg_rank5)

            gg_no_arch = root / "qwen4_no_arch.gguf"
            _build_synthetic_gguf(
                gg_no_arch,
                [
                    ("blk.0.ssm_norm.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ("output_norm.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                ],
            )
            ov_no_arch = root / "ov_no_arch.safetensors"
            pq.save_safetensors_float_dict(ov_no_arch, {"model.norm.weight": q_new}, dtype_name="F32")
            with self.assertRaisesRegex(ValueError, "missing `general.architecture`"):
                pq.apply_rmsnorm_overlay(ov_no_arch, gg_no_arch, root / "bad_no_arch.gguf")

            # v5 P1-01 regression: PLE / NextN alias signatures (`ple.norm_key`, `nextn_hc_head.hc_norm`)
            # ALSO fail closed when `general.architecture` is absent without explicit offsets!
            for sig_tname in ("blk.0.ple.norm_key.weight", "blk.0.nextn_hc_head.hc_norm.weight"):
                gg_alias = root / f"no_arch_{sig_tname.replace('.', '_')}.gguf"
                _build_synthetic_gguf(
                    gg_alias,
                    [
                        (sig_tname, [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                        ("output_norm.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                    ],
                )
                with self.assertRaisesRegex(ValueError, "missing `general.architecture`"):
                    pq.apply_rmsnorm_overlay(ov_no_arch, gg_alias, root / "bad_alias_no_arch.gguf")

            # v5 P2-01 regression: array-typed `general.architecture` (decodes to None in kv_map) fails closed!
            gg_arr_arch = root / "arr_arch.gguf"
            _build_synthetic_gguf(
                gg_arr_arch,
                [("output_norm.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32"))],
                kv_entries=[
                    ("general.architecture", pq.GGUF_TYPE_ARRAY, (pq.GGUF_TYPE_STRING, ["qwen4exp"])),
                ],
            )
            with self.assertRaisesRegex(ValueError, "non-string general.architecture"):
                pq.apply_rmsnorm_overlay(ov_no_arch, gg_arr_arch, root / "bad_arr_arch.gguf")

            # P2-03: architecture_auto_offset_applied is False when all tensors are explicitly overridden
            all_off = root / "all_off.json"
            all_off.write_text(json.dumps({"output_norm.weight": 1.0}), encoding="utf-8")
            ov_only_out = root / "ov_only_out.safetensors"
            pq.save_safetensors_float_dict(ov_only_out, {"model.norm.weight": q_new}, dtype_name="F32")
            res_exp_ov = pq.apply_rmsnorm_overlay(
                ov_only_out, q4exp_src, root / "q4exp_explicit_all.gguf", norm_weight_offsets_path=all_off
            )
            self.assertFalse(res_exp_ov["architecture_auto_offset_applied"])
            self.assertEqual(res_exp_ov["norm_weight_offsets_applied"], {"output_norm.weight": 1.0})

            # P2-04: patch_safetensors_rmsnorm records explicit 0.0 per-key override in norm_weight_offsets_applied
            st_off0 = root / "st_off0.json"
            st_off0.write_text(
                json.dumps({"model.layers.0.attn_hyper_connection.hc_norm.weight": 0.0}), encoding="utf-8"
            )
            res_st0 = pq.apply_rmsnorm_overlay(
                ov_hc26, st_r, root / "ok_st26_off0.safetensors", norm_weight_offsets_path=st_off0
            )
            self.assertEqual(
                res_st0["norm_weight_offsets_applied"],
                {"model.layers.0.attn_hyper_connection.hc_norm.weight": 0.0},
            )

            # 4. P1-08: Strict physical rank checks (no trailing-1 squeezing, no 2D HC -> non-HC 1D flatten)
            nm_81 = root / "nm_81.json"
            nm_81.write_text(json.dumps({"model.norm.weight": "model.layers.0.input_layernorm.weight"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exceeding max ndim 1|Physical shape mismatch"):
                pq.apply_rmsnorm_overlay(ov_8, st_meta, root / "bad_81.safetensors", name_map_path=nm_81)
            with self.assertRaisesRegex(ValueError, "exceeding max ndim 2"):
                pq.apply_rmsnorm_overlay(ov_hc26, st_meta, root / "bad_261.safetensors")

            gg_12_nonhc = root / "gg_12_nonhc.gguf"
            _build_synthetic_gguf(
                gg_12_nonhc,
                [("output_norm.weight", [12], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(12), "F32"))],
            )
            nm_flat = root / "nm_flat.json"
            nm_flat.write_text(
                json.dumps({"model.layers.0.attn_hyper_connection.hc_norm.weight": "output_norm.weight"}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "non-HC GGUF tensor"):
                pq.apply_rmsnorm_overlay(ov_hc26, gg_12_nonhc, root / "bad_flat.gguf", name_map_path=nm_flat)

            # 5. P2-04: 0D scalar BF16 round-trip preserves exact `()` shape
            s0 = np.array(1.25, dtype=np.float32)
            bf0 = pq.f32_to_bf16_u16(s0)
            self.assertEqual(bf0.shape, ())
            rt0 = pq.bf16_u16_to_f32(bf0)
            self.assertEqual(rt0.shape, ())
            self.assertAlmostEqual(float(rt0), 1.25, places=3)
            dec0 = pq.decode_float_bytes(pq.encode_float_bytes(s0, "BF16"), "BF16", ())
            self.assertEqual(dec0.shape, ())
            self.assertAlmostEqual(float(dec0), 1.25, places=3)


class TestVerifyArtifactsRoundTrip(unittest.TestCase):
    def _write_valid_bundle(
        self,
        root: Path,
        *,
        mode: str = "rmsnorm_only",
        tensors: Dict[str, np.ndarray] | None = None,
        metadata_override: Dict[str, str] | None = None,
        overlay_path_field: str = "overlay.safetensors",
    ) -> Tuple[Path, Path, str, str]:
        ov_path = root / "overlay.safetensors"
        report_path = root / "polish_report.json"
        bitstream_sha = hashlib.sha256(b"frozen-bitstream-bytes").hexdigest()
        base_scale_sha = hashlib.sha256(b"frozen-base-scale-bytes").hexdigest()
        if tensors is None:
            tensors = {"model.norm.weight": np.linspace(0.9, 1.1, 16, dtype=np.float32)}
        param_count = sum(int(a.size) for a in tensors.values())
        meta = (
            {
                "format_version": pq.OVERLAY_FORMAT_VERSION,
                "schema_version": pq.SCHEMA_VERSION,
                "mode": mode,
                "bitstream_sha256": bitstream_sha,
                "base_scale_sha256": base_scale_sha,
                "group_size": "32",
                "scale_block_size": "256",
                "overlay_dtype": "F16",
                "param_count": str(param_count),
            }
            if metadata_override is None
            else metadata_override
        )
        pq.save_safetensors_float_dict(ov_path, tensors, dtype_name="F16", metadata=meta)
        ov_sha = pq.compute_file_sha256(ov_path)
        report = {
            "schema_version": pq.SCHEMA_VERSION,
            "model": "synthetic-test",
            "mode": mode,
            "group_size": 32,
            "scale_block_size": 256,
            "overlay_dtype": "F16",
            "bitstream_sha256_before": bitstream_sha,
            "bitstream_sha256_after": bitstream_sha,
            "bitstream_sha256": bitstream_sha,
            "bitstream_immutable": True,
            "base_scale_sha256_before": base_scale_sha,
            "base_scale_sha256_after": base_scale_sha,
            "base_scale_sha256": base_scale_sha,
            "base_scale_immutable": True,
            "kl_before": 0.50,
            "kl_after": 0.20,
            "kl_reduction_pct": 60.0,
            "top1_before": 80.0,
            "top1_after": 88.5,
            "param_count": param_count,
            "overlay_bytes": ov_path.stat().st_size,
            "overlay_path": overlay_path_field,
            "overlay_sha256": ov_sha,
            "tensor_specs": {k: {"dtype": "F16", "shape": list(v.shape)} for k, v in tensors.items()},
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report_path, ov_path, bitstream_sha, base_scale_sha

    def test_verify_report_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report_path, ov_path, bitstream_sha, _ = self._write_valid_bundle(root)

            ok = pq.verify_polish_artifacts(report_path, expected_bitstream_sha256=bitstream_sha)
            self.assertEqual(ok["status"], "ok")
            self.assertEqual(ok["param_count"], 16)
            self.assertAlmostEqual(ok["kl_reduction_pct"], 60.0)
            self.assertTrue(ok["base_scale_immutable"])

            # Wrong expected bitstream SHA fails closed
            with self.assertRaisesRegex(ValueError, "bitstream_sha256 mismatch"):
                pq.verify_polish_artifacts(report_path, expected_bitstream_sha256="f" * 64)

            # Single-byte tamper in overlay fails closed
            raw = bytearray(ov_path.read_bytes())
            raw[-1] ^= 0x01
            ov_path.write_bytes(bytes(raw))
            with self.assertRaisesRegex(ValueError, "Overlay SHA-256 mismatch"):
                pq.verify_polish_artifacts(report_path)

        # Structural & metadata negative checks
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Arbitrary non-norm tensor (`lm_head.weight`) rejected
            r1, _, _, _ = self._write_valid_bundle(
                root / "bad_key",
                mode="rmsnorm_only",
                tensors={"lm_head.weight": np.ones(16, dtype=np.float32)},
            )
            with self.assertRaisesRegex(ValueError, "disallowed tensor key"):
                pq.verify_polish_artifacts(r1)

            # 2. scale_plus_rmsnorm missing *.scale_mult rejected
            r2, _, _, _ = self._write_valid_bundle(
                root / "no_scale",
                mode="scale_plus_rmsnorm",
                tensors={"model.norm.weight": np.ones(16, dtype=np.float32)},
            )
            with self.assertRaisesRegex(ValueError, "at least one \\*\\.scale_mult"):
                pq.verify_polish_artifacts(r2)

            # 3. Missing required overlay metadata rejected
            r3, _, _, _ = self._write_valid_bundle(root / "no_meta", metadata_override={})
            with self.assertRaisesRegex(ValueError, "missing required metadata key"):
                pq.verify_polish_artifacts(r3)

            # 4. Path traversal in report["overlay_path"] rejected
            (root / "escape.safetensors").write_bytes(b"placeholder")
            r4, _, _, _ = self._write_valid_bundle(
                root / "trav", overlay_path_field="../escape.safetensors"
            )
            with self.assertRaisesRegex(ValueError, "escapes report directory"):
                pq.verify_polish_artifacts(r4)

            # 5. Missing overlay_dtype in report + metadata rejected unconditionally
            r5, _, _, _ = self._write_valid_bundle(root / "no_dtype")
            rep5 = json.loads(r5.read_text(encoding="utf-8"))
            del rep5["overlay_dtype"]
            r5.write_text(json.dumps(rep5, indent=2), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overlay_dtype"):
                pq.verify_polish_artifacts(r5)

            # 6. P0-01 & P0-02 regression: router/multimodal `.scale_mult` rejected in verify_polish_artifacts!
            for bad_sk in ("model.layers.0.mlp.gate.scale_mult", "model.visual.blocks.0.proj.scale_mult"):
                r6, _, _, _ = self._write_valid_bundle(
                    root / ("bad_" + bad_sk.replace(".", "_")),
                    mode="scale_plus_rmsnorm",
                    tensors={
                        "model.norm.weight": np.ones(16, dtype=np.float32),
                        bad_sk: np.ones((4, 1), dtype=np.float32),
                    },
                )
                with self.assertRaisesRegex(ValueError, "excluded router/multimodal"):
                    pq.verify_polish_artifacts(r6)

    def test_cli_apply_in_place_report_out_collision_and_overlapping_safetensors(self) -> None:
        script = str(TRAIN_DIR / "polish_quantized_kl.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gguf = root / "in_place.gguf"
            _build_synthetic_gguf(
                gguf,
                [
                    ("blk.0.attn_q.weight", [256, 1], 12, b"\x33" * 144),
                    ("output_norm.weight", [8], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(8), "F32")),
                ],
            )
            orig_bytes = gguf.read_bytes()
            ov = root / "ov.safetensors"
            pq.save_safetensors_float_dict(
                ov, {"model.norm.weight": np.ones(8, dtype=np.float32) * 1.25}, dtype_name="F16"
            )
            rep_out = root / "patch_report.json"

            # P0 regression: --report-out colliding with --src, --dst, --overlay, or hard link fails closed!
            hardlink_src = root / "hardlink_src.gguf"
            os.link(gguf, hardlink_src)
            for bad_rep in (gguf, hardlink_src, ov, root / "out_collide.gguf"):
                dst_arg = root / "out_collide.gguf"
                res_col = subprocess.run(
                    [
                        sys.executable,
                        script,
                        "apply-rmsnorm",
                        "--overlay",
                        str(ov),
                        "--src",
                        str(gguf),
                        "--dst",
                        str(dst_arg),
                        "--report-out",
                        str(bad_rep),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(res_col.returncode, 1)
                self.assertIn("collides", res_col.stderr)
            self.assertEqual(gguf.read_bytes(), orig_bytes)
            self.assertFalse((root / "out_collide.gguf").exists())

            # Refuses src == dst without --in-place
            fail_same = subprocess.run(
                [sys.executable, script, "apply-rmsnorm", "--overlay", str(ov), "--src", str(gguf), "--dst", str(gguf)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(fail_same.returncode, 1)

            # Succeeds with --in-place and writes patch report atomically
            ok_ip = subprocess.run(
                [
                    sys.executable,
                    script,
                    "apply-rmsnorm",
                    "--overlay",
                    str(ov),
                    "--src",
                    str(gguf),
                    "--in-place",
                    "--report-out",
                    str(rep_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_ip.returncode, 0, msg=ok_ip.stderr)
            parsed_rep = json.loads(rep_out.read_text(encoding="utf-8"))
            self.assertTrue(parsed_rep["non_rmsnorm_bit_identical"])
            self.assertTrue(parsed_rep["patched_payloads_verified"])
            self.assertEqual(parsed_rep["patched_tensors"], ["output_norm.weight"])

            # Overlapping safetensors data_offsets fails closed
            bad_st = root / "overlap.safetensors"
            hdr = json.dumps(
                {
                    "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                    "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
                }
            ).encode("utf-8")
            bad_st.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 12)
            with self.assertRaisesRegex(ValueError, "Overlapping safetensors data_offsets"):
                pq.read_safetensors_header(bad_st)

            # Duplicate GGUF target mapping fails closed
            ov_dup = root / "dup.safetensors"
            pq.save_safetensors_float_dict(
                ov_dup,
                {
                    "model.norm.weight": np.ones(8, dtype=np.float32),
                    "output_norm.weight": np.ones(8, dtype=np.float32),
                },
                dtype_name="F16",
            )
            with self.assertRaisesRegex(ValueError, "Duplicate target mapping"):
                pq.apply_rmsnorm_overlay(ov_dup, gguf, root / "dup_out.gguf")


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestLivePyTorchKlPolish(unittest.TestCase):
    def _make_tiny_transformer(self, seed: int = 42, use_bias: bool = False):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class TinyRMSNorm(nn.Module):
            def __init__(self, dim: int, eps: float = 1e-6):
                super().__init__()
                self.eps = eps
                self.weight = nn.Parameter(torch.ones(dim))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                var = x.float().pow(2).mean(dim=-1, keepdim=True)
                normed = x.float() * torch.rsqrt(var + self.eps)
                return (normed * self.weight.float()).to(x.dtype)

        class TinyBlock(nn.Module):
            def __init__(self, dim: int, hidden: int, bias: bool):
                super().__init__()
                self.input_layernorm = TinyRMSNorm(dim)
                self.self_attn = nn.Module()
                self.self_attn.q_proj = nn.Linear(dim, dim, bias=bias)
                self.self_attn.k_proj = nn.Linear(dim, dim, bias=bias)
                self.self_attn.v_proj = nn.Linear(dim, dim, bias=bias)
                self.self_attn.o_proj = nn.Linear(dim, dim, bias=bias)
                self.post_attention_layernorm = TinyRMSNorm(dim)
                self.mlp = nn.Module()
                self.mlp.gate_proj = nn.Linear(dim, hidden, bias=bias)
                self.mlp.up_proj = nn.Linear(dim, hidden, bias=bias)
                self.mlp.down_proj = nn.Linear(hidden, dim, bias=bias)
                self.layer_scalar = nn.Parameter(torch.ones(1))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.input_layernorm(x)
                q = self.self_attn.q_proj(h)
                k = self.self_attn.k_proj(h)
                v = self.self_attn.v_proj(h)
                attn = F.scaled_dot_product_attention(
                    q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), is_causal=True
                ).squeeze(1)
                x = x + self.self_attn.o_proj(attn)
                h2 = self.post_attention_layernorm(x)
                mlp_out = self.mlp.down_proj(F.silu(self.mlp.gate_proj(h2)) * self.mlp.up_proj(h2))
                return (x + mlp_out) * self.layer_scalar.to(x.dtype)

        class TinyBackbone(nn.Module):
            def __init__(self, vocab: int, dim: int, hidden: int, n_layers: int, bias: bool):
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab, dim)
                self.layers = nn.ModuleList([TinyBlock(dim, hidden, bias) for _ in range(n_layers)])
                self.norm = TinyRMSNorm(dim)

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
                h = self.embed_tokens(input_ids)
                for layer in self.layers:
                    h = layer(h)
                h = self.norm(h)
                return type("Out", (), {"last_hidden_state": h})()

        class TinyCausalLM(nn.Module):
            def __init__(self, vocab: int = 64, dim: int = 64, hidden: int = 128, n_layers: int = 2, bias: bool = False):
                super().__init__()
                self.config = type("Cfg", (), {"final_logit_softcapping": 30.0})()
                self.model = TinyBackbone(vocab, dim, hidden, n_layers, bias)
                self.lm_head = nn.Linear(dim, vocab, bias=False)
                self.lm_head.weight = self.model.embed_tokens.weight

        torch.manual_seed(seed)
        model = TinyCausalLM(vocab=64, dim=64, hidden=128, n_layers=2, bias=use_bias)
        # Amplify weights slightly so 4-bit quantization produces clear, measurable KL
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith(".weight") and p.ndim == 2 and "embed_tokens" not in name:
                    p.mul_(2.0)
                    # Add a mild outlier channel to exercise group-32 quantization error
                    p[:, 0].mul_(4.0)
        return model

    def test_numpy_torch_int4_and_bf16_bit_parity_and_autograd(self) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        tp = pq._build_torch_primitives()
        torch.manual_seed(11)
        w = torch.randn(16, 64, dtype=torch.float32)

        qp_t, sc_t = tp["pack_weight_int4_g32_torch"](w, group_size=32)
        qp_n, sc_n = pq.pack_weight_int4_g32_numpy(w.numpy(), group_size=32)
        np.testing.assert_array_equal(qp_t.numpy(), qp_n)
        np.testing.assert_array_equal(sc_t.numpy(), sc_n)

        w0_t = tp["unpack_weight_base_torch"](qp_t, sc_t, 32, torch.float32).numpy()
        w0_n = pq.unpack_weight_int4_g32_numpy(qp_n, sc_n, group_size=32)
        self.assertEqual(float(np.max(np.abs(w0_t - w0_n))), 0.0)

        # Bit-exact BF16 parity against PyTorch bfloat16
        bf16_t_u16 = w.to(torch.bfloat16).view(torch.uint16).numpy()
        bf16_n_u16 = pq.f32_to_bf16_u16(w.numpy())
        np.testing.assert_array_equal(bf16_t_u16, bf16_n_u16)

        # Analytical gradient check (both FP32 and BF16, both bias=False and bias=True)
        for compute_dt, tol_y, tol_x, tol_s in (
            (torch.float32, 1e-5, 1e-4, 1e-4),
            (torch.bfloat16, 1e-2, 2e-2, 5e-2),
        ):
            for use_bias in (False, True):
                lin = nn.Linear(64, 16, bias=use_bias).to(compute_dt)
                mod = tp["FrozenInt4Linear"](
                    lin, group_size=32, scale_block_size=32, train_scales=True, compute_dtype=compute_dt
                )
                x1 = torch.randn(2, 5, 64, dtype=compute_dt, requires_grad=True)
                y1 = mod(x1)
                y1.float().pow(2).mean().backward()

                x2 = x1.detach().clone().requires_grad_(True)
                sm2 = mod.scale_mult.detach().clone().requires_grad_(True)
                w0 = tp["unpack_weight_base_torch"](mod.q_packed, mod.base_scale_f16, 32, compute_dt)
                w_eff = (w0.view(16, 2, 32) * sm2.to(compute_dt).unsqueeze(-1)).view(16, 64)
                y2 = F.linear(x2, w_eff, mod.bias)
                y2.float().pow(2).mean().backward()

                self.assertLess((y1.float() - y2.float()).abs().max().item(), tol_y)
                self.assertLess((x1.grad.float() - x2.grad.float()).abs().max().item(), tol_x)
                self.assertLess((mod.scale_mult.grad.float() - sm2.grad.float()).abs().max().item(), tol_s)

        # CpuOffloadEmbedding._apply keeps `orig` pinned on CPU across parent `.to(...)`
        class _ParentWithPle(nn.Module):
            def __init__(self):
                super().__init__()
                self.ple = tp["CpuOffloadEmbedding"](nn.Embedding(16, 8))
                self.proj = nn.Linear(8, 8)

        parent = _ParentWithPle()
        parent.to(dtype=torch.bfloat16)
        self.assertEqual(parent.ple.orig.weight.device.type, "cpu")
        self.assertEqual(parent.ple.orig.weight.dtype, torch.float32)
        if torch.cuda.is_available():
            parent.to(device="cuda", dtype=torch.bfloat16)
            self.assertEqual(parent.ple.orig.weight.device.type, "cpu")
            self.assertEqual(parent.proj.weight.device.type, "cuda")

        # Per-layer scale_block_size fallback is recorded & non-multiple scale_block_size rejected
        m_fb = self._make_tiny_transformer(seed=5)
        with self.assertRaisesRegex(ValueError, "exact multiple of group_size"):
            tp["quantize_model_linears_in_place"](m_fb, group_size=32, scale_block_size=48)
        qmeta = tp["quantize_model_linears_in_place"](m_fb, group_size=32, scale_block_size=256)
        self.assertGreater(qmeta["scale_block_size_fallbacks"], 0)
        self.assertEqual(qmeta["layer_scale_block_sizes"]["model.layers.0.self_attn.q_proj"], 64)
        self.assertEqual(qmeta["layer_scale_block_sizes"]["model.layers.0.mlp.down_proj"], 128)

    def test_synthetic_transformer_rmsnorm_and_scale_polish_reduce_kl_with_immutable_bitstream(self) -> None:
        tp = pq._build_torch_primitives()
        # Generate strictly disjoint calib (48 seqs) and eval (16 seqs) from the same
        # structured token stream so held-out KL tests true generalization, not memorization.
        rng = np.random.default_rng(2027)
        seen_seqs: set[Tuple[int, ...]] = set()

        def _sample_seqs(count: int, length: int = 24) -> List[List[int]]:
            out: List[List[int]] = []
            while len(out) < count:
                tok = int(rng.integers(0, 16))
                seq = [tok]
                for _ in range(length - 1):
                    # Structured transition with local regularity + small noise
                    tok = int((tok * 3 + 5 + int(rng.integers(0, 4))) % 64)
                    seq.append(tok)
                key = tuple(seq)
                if key not in seen_seqs:
                    seen_seqs.add(key)
                    out.append(seq)
            return out

        calib_seqs = _sample_seqs(48, length=24)
        eval_seqs = _sample_seqs(16, length=24)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Arm 1: rmsnorm_only (fp32 -> safetensors)
            m_norm = self._make_tiny_transformer(seed=42, use_bias=False)
            out_norm = root / "arm_rmsnorm"
            rep_norm = tp["polish_quantized_model"](
                m_norm,
                calib_seqs,
                eval_seqs,
                mode="rmsnorm_only",
                group_size=32,
                scale_block_size=64,
                steps=25,
                grad_accum=4,
                lr=3e-3,
                dtype="fp32",
                overlay_dtype="fp16",
                device="cpu",
                seed=7,
                chunk_tokens=16,
                eval_every=25,
                output_dir=out_norm,
                save_format="safetensors",
                model_label="tiny-transformer-test",
            )
            self.assertTrue(rep_norm["bitstream_immutable"])
            self.assertEqual(rep_norm["bitstream_sha256_before"], rep_norm["bitstream_sha256_after"])
            self.assertTrue(rep_norm["base_scale_immutable"])
            self.assertEqual(rep_norm["base_scale_sha256_before"], rep_norm["base_scale_sha256_after"])
            # Programmatic call without CLI corpus_meta does not overclaim file-level verification
            self.assertEqual(rep_norm["corpus_meta"]["split_verification"], "token_chunk_only")
            self.assertTrue(rep_norm["corpus_meta"]["token_chunk_disjoint"])
            self.assertNotIn("zero_overlap_verified", rep_norm["corpus_meta"])
            # On-disk polish_report.json matches returned report_path field
            disk_rep = json.loads((out_norm / "polish_report.json").read_text(encoding="utf-8"))
            self.assertEqual(disk_rep["report_path"], "polish_report.json")
            self.assertEqual(rep_norm["scale_param_count"], 0)
            self.assertGreater(rep_norm["norm_param_count"], 0)
            self.assertLess(rep_norm["kl_after"], rep_norm["kl_before"])
            self.assertGreater(rep_norm["kl_reduction_pct"], 5.0)

            ver_norm = pq.verify_polish_artifacts(
                out_norm / "polish_report.json",
                expected_bitstream_sha256=rep_norm["bitstream_sha256"],
            )
            self.assertEqual(ver_norm["status"], "ok")

            if HAS_SAFETENSORS:
                import safetensors  # type: ignore

                with safetensors.safe_open(str(out_norm / "overlay.safetensors"), framework="pt") as sf:
                    self.assertEqual(set(sf.keys()), set(rep_norm["tensor_specs"].keys()))
                    self.assertEqual(sf.metadata().get("bitstream_sha256"), rep_norm["bitstream_sha256"])

            # Arm 2: scale_plus_rmsnorm (bf16 compute dtype + bias=True + pt save format!)
            m_scale = self._make_tiny_transformer(seed=42, use_bias=True)
            out_scale = root / "arm_scale"
            rep_scale = tp["polish_quantized_model"](
                m_scale,
                calib_seqs,
                eval_seqs,
                mode="scale_plus_rmsnorm",
                group_size=32,
                scale_block_size=64,
                steps=30,
                grad_accum=4,
                lr=5e-3,
                lr_norms=3e-3,
                dtype="bf16",
                overlay_dtype="fp16",
                device="cpu",
                seed=7,
                chunk_tokens=16,
                eval_every=30,
                output_dir=out_scale,
                save_format="pt",
                model_label="tiny-transformer-biased-bf16",
            )
            self.assertTrue(rep_scale["bitstream_immutable"])
            self.assertEqual(rep_scale["bitstream_sha256_before"], rep_scale["bitstream_sha256_after"])
            self.assertGreater(rep_scale["scale_param_count"], 0)
            self.assertLess(rep_scale["kl_after"], rep_scale["kl_before"])
            self.assertGreater(rep_scale["kl_reduction_pct"], 10.0)

            ver_scale = pq.verify_polish_artifacts(
                out_scale / "polish_report.json",
                expected_bitstream_sha256=rep_scale["bitstream_sha256"],
            )
            self.assertEqual(ver_scale["status"], "ok")

            # End-to-end: apply rmsnorm_only overlay produced by PyTorch polish onto a synthetic GGUF!
            gguf_src = root / "tiny_q4.gguf"
            gguf_dst = root / "tiny_q4_polished.gguf"
            _build_synthetic_gguf(
                gguf_src,
                [
                    ("blk.0.attn_q.weight", [256, 2], 12, b"\xab" * 288),
                    ("blk.0.attn_norm.weight", [64], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(64), "F32")),
                    ("blk.0.ffn_norm.weight", [64], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(64), "F32")),
                    ("blk.0.layer_output_scale", [1], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(1), "F32")),
                    ("blk.1.attn_norm.weight", [64], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(64), "F32")),
                    ("blk.1.ffn_norm.weight", [64], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(64), "F32")),
                    ("blk.1.layer_output_scale", [1], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(1), "F32")),
                    ("output_norm.weight", [64], pq.GGML_TYPE_F32, pq.encode_float_bytes(np.ones(64), "F32")),
                ],
            )
            patch_res = pq.apply_rmsnorm_overlay(out_norm / "overlay.safetensors", gguf_src, gguf_dst)
            self.assertEqual(patch_res["status"], "ok")
            self.assertEqual(patch_res["patched_count"], 7)
            self.assertTrue(patch_res["non_rmsnorm_bit_identical"])

    def test_frozen_int4_expert_3d_parity_indexing_gradcheck_and_torch_function(self) -> None:
        import torch
        import torch.nn.functional as F

        tp = pq._build_torch_primitives()
        torch.manual_seed(31)
        w3d = torch.randn(4, 12, 64, dtype=torch.float32)
        w3d[1].zero_()

        # Torch vs NumPy 3D packing parity
        qp_t, sc_t = tp["pack_weight_int4_g32_3d_torch"](w3d, group_size=32, expert_chunk=2)
        qp_n, sc_n = pq.pack_weight_int4_g32_3d_numpy(w3d.numpy(), group_size=32)
        np.testing.assert_array_equal(qp_t.numpy(), qp_n)
        np.testing.assert_array_equal(sc_t.numpy(), sc_n)

        # Exact torch.autograd.gradcheck in float64 on _FrozenInt4DequantFn (2D single expert & 3D batch)
        sm64 = torch.ones(4, 12, 2, dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda s: tp["_FrozenInt4DequantFn"].apply(s, qp_t, sc_t, 32, 32, torch.float64),
                (sm64,),
                eps=1e-6,
                atol=1e-5,
            )
        )
        sm64_single = torch.ones(12, 2, dtype=torch.float64, requires_grad=True)
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda s: tp["_FrozenInt4DequantFn"].apply(s, qp_t[2], sc_t[2], 32, 32, torch.float64),
                (sm64_single,),
                eps=1e-6,
                atol=1e-5,
            )
        )

        # FrozenInt4Expert3D metadata, lazy indexing forms, __torch_function__, and gradient parity
        for compute_dt, tol_y, tol_g in ((torch.float32, 1e-5, 1e-4), (torch.bfloat16, 2e-2, 5e-2)):
            mod = tp["FrozenInt4Expert3D"](
                w3d.to(compute_dt), group_size=32, scale_block_size=32, train_scales=True, compute_dtype=compute_dt
            )
            self.assertEqual(tuple(mod.shape), (4, 12, 64))
            self.assertEqual(mod.ndim, 3)
            self.assertEqual(mod.dim(), 3)
            self.assertEqual(mod.size(1), 12)
            self.assertEqual(len(mod), 4)
            self.assertEqual(mod.numel(), 4 * 12 * 64)
            self.assertEqual(mod.dtype, compute_dt)
            self.assertTrue(mod.requires_grad)
            self.assertFalse(mod.q_packed.requires_grad)
            self.assertFalse(mod.base_scale_f16.requires_grad)
            self.assertEqual(tuple(mod.detach().shape), (4, 12, 64))
            self.assertEqual(tuple(mod.contiguous().shape), (4, 12, 64))
            self.assertEqual(tuple(mod.mT.shape), (4, 64, 12))

            # P1-09 regression: unpack_weight_base_nd_torch rejects broadcastable/malformed base_scale_f16 & bad dtype
            with self.assertRaisesRegex(ValueError, "shape mismatch"):
                tp["unpack_weight_base_nd_torch"](mod.q_packed, mod.base_scale_f16[:1], 32, compute_dt)
            with self.assertRaisesRegex(ValueError, "uint8"):
                tp["unpack_weight_base_nd_torch"](mod.q_packed.to(torch.int16), mod.base_scale_f16, 32, compute_dt)

            # Reference full dequantized weights with separate scale_mult parameter
            sm_ref = mod.scale_mult.detach().clone().requires_grad_(True)
            w0_ref = tp["unpack_weight_base_nd_torch"](mod.q_packed, mod.base_scale_f16, 32, compute_dt)
            w_ref = (w0_ref.view(4, 12, 2, 32) * sm_ref.to(compute_dt).unsqueeze(-1)).view(4, 12, 64)

            # P1-04 regression: assert lazy indexing & torch.index_select NEVER call dequantize_full()!
            orig_deq_full = mod.dequantize_full
            full_calls = [0]

            def _counting_full():
                full_calls[0] += 1
                return orig_deq_full()

            mod.dequantize_full = _counting_full

            # 1. Single expert int index + F.linear (Gemma-4 / Qwen4 hot path)
            x = torch.randn(3, 64, dtype=compute_dt)
            y_mod = F.linear(x, mod[2]) + F.linear(x, mod[-1])
            y_ref = F.linear(x, w_ref[2]) + F.linear(x, w_ref[-1])
            self.assertLess((y_mod.float() - y_ref.float()).abs().max().item(), tol_y)

            # 2. Duplicate 1D index tensor + slice + tuple slice + bool mask + advanced tuple + torch.index_select
            dup_ids = torch.tensor([2, 0, 2], dtype=torch.long)
            y_dup = (
                mod[dup_ids].mean()
                + mod[dup_ids, :6].mean()
                + mod[0:2, :6].mean()
                + mod[torch.tensor([True, False, True, False])].mean()
                + torch.index_select(mod, 0, dup_ids).mean()
            )
            y_dup_ref = (
                w_ref[dup_ids].mean()
                + w_ref[dup_ids, :6].mean()
                + w_ref[0:2, :6].mean()
                + w_ref[torch.tensor([True, False, True, False])].mean()
                + torch.index_select(w_ref, 0, dup_ids).mean()
            )
            self.assertLess((y_dup.float() - y_dup_ref.float()).abs().max().item(), tol_y * 8)

            e_ids = torch.tensor([0, 2, 2])
            r_ids = torch.tensor([1, 4, 7])
            self.assertEqual(tuple(mod[e_ids, r_ids].shape), (3, 64))
            self.assertLess((mod[e_ids, r_ids].float() - w_ref[e_ids, r_ids].float()).abs().max().item(), tol_y)

            # P1-01, P1-04, P2-01 regressions: slice + advanced rest, keyword-only index_select, and empty list `mod[[]]`!
            row_ids = torch.tensor([1, 3], dtype=torch.long)
            col_ids = torch.tensor([0, 5, 9], dtype=torch.long)
            for got, exp in (
                (mod[:, row_ids], w_ref[:, row_ids]),
                (mod[:2, row_ids], w_ref[:2, row_ids]),
                (mod[:2, :, col_ids], w_ref[:2, :, col_ids]),
                (torch.index_select(input=mod, dim=0, index=dup_ids), torch.index_select(input=w_ref, dim=0, index=dup_ids)),
                (mod[[]], w_ref[[]]),
            ):
                self.assertEqual(tuple(got.shape), tuple(exp.shape))
                if got.numel() > 0:
                    self.assertLess((got.float() - exp.float()).abs().max().item(), tol_y)
            self.assertEqual(full_calls[0], 0, "Lazy indexing & index_select must never materialize all experts!")

            # P1-03 regressions: float/int8/int16 indices rejected, index_select rejects negative, bool & uint8!
            with self.assertRaises(IndexError):
                _ = mod[torch.tensor([0.9, 2.8])]
            with self.assertRaises(IndexError):
                _ = mod[torch.tensor(0.5)]
            with self.assertRaises(IndexError):
                _ = mod[torch.tensor([0, 2], dtype=torch.int8)]
            with self.assertRaises(IndexError):
                _ = mod[torch.tensor([0, 2], dtype=torch.int16)]
            with self.assertRaises(IndexError):
                _ = torch.index_select(mod, 0, torch.tensor([-1, 0]))
            with self.assertRaises(RuntimeError):
                _ = torch.index_select(mod, 0, torch.tensor([True, False, True, False]))
            with self.assertRaises(RuntimeError):
                _ = torch.index_select(mod, 0, torch.tensor([1, 0, 1, 0], dtype=torch.uint8))

            # P1-01, P1-02, P1-03 regressions: uint8 legacy bool mask, 0D bool tuple index, nested tuple `mod[((0, 2),)]`!
            u8_mask = torch.tensor([1, 0, 1, 0], dtype=torch.uint8)
            self.assertEqual(tuple(mod[u8_mask].shape), (2, 12, 64))
            self.assertLess((mod[u8_mask].float() - w_ref[u8_mask.to(torch.bool)].float()).abs().max().item(), tol_y)
            self.assertEqual(tuple(mod[((0, 2),)].shape), (2, 12, 64))
            self.assertLess((mod[((0, 2),)].float() - w_ref[[0, 2]].float()).abs().max().item(), tol_y)
            self.assertEqual(tuple(mod[(0, 2), :6].shape), (2, 6, 64))
            self.assertEqual(full_calls[0], 0, "Lazy uint8 mask & nested tuple must never materialize all experts!")

            # P1-02 regression: multidimensional bool masks (2D & 3D) AND 0D bool tuple `mod[torch.tensor(True), :]`
            mod.dequantize_full = orig_deq_full
            self.assertEqual(tuple(mod[torch.tensor(True), :].shape), tuple(w_ref[torch.tensor(True), :].shape))
            self.assertLess((mod[torch.tensor(True), :].float() - w_ref[torch.tensor(True), :].float()).abs().max().item(), tol_y)
            mask_3d = torch.zeros(4, 12, 64, dtype=torch.bool)
            mask_3d[1, 2, 3] = True
            mask_3d[3, 5, 10] = True
            mask_2d = torch.zeros(4, 12, dtype=torch.bool)
            mask_2d[0, 1] = True
            mask_2d[2, 7] = True
            self.assertLess((mod[mask_3d].float() - w_ref[mask_3d].float()).abs().max().item(), tol_y)
            self.assertLess((mod[mask_2d].float() - w_ref[mask_2d].float()).abs().max().item(), tol_y)

            # 3. Direct __torch_function__ dispatch (P2-01): torch.transpose(mod, ...) & torch.bmm(xb, mod)
            xb = torch.randn(4, 2, 64, dtype=compute_dt)
            yb_mod = torch.bmm(xb, torch.transpose(mod, 1, 2))
            yb_ref = torch.bmm(xb, torch.transpose(w_ref, 1, 2))
            self.assertLess((yb_mod.float() - yb_ref.float()).abs().max().item(), tol_y * 10)
            xc = torch.randn(4, 2, 12, dtype=compute_dt)
            yc_mod = torch.bmm(xc, mod)
            yc_ref = torch.bmm(xc, w_ref)
            self.assertLess((yc_mod.float() - yc_ref.float()).abs().max().item(), tol_y * 10)

            # 4. Exact gradient parity through duplicate indices + F.linear + index_select + bmm
            (y_mod.float().pow(2).mean() + y_dup.float() + yb_mod.float().mean() + yc_mod.float().mean()).backward()
            (y_ref.float().pow(2).mean() + y_dup_ref.float() + yb_ref.float().mean() + yc_ref.float().mean()).backward()
            if compute_dt == torch.float32:
                self.assertLess((mod.scale_mult.grad.float() - sm_ref.grad.float()).abs().max().item(), tol_g)
            else:
                torch.testing.assert_close(
                    mod.scale_mult.grad.float(), sm_ref.grad.float(), rtol=3e-2, atol=2e-2
                )

            # P1-02 regression: `.to(dtype=...)` / `.bfloat16()` / `.float()` updates compute_dtype WITHOUT
            # mutating `q_packed` (uint8), `base_scale_f16` (fp16), or `scale_mult` (fp32)!
            bs_before = mod.base_scale_f16.clone()
            mod.to(dtype=torch.bfloat16)
            self.assertEqual(mod.dtype, torch.bfloat16)
            self.assertEqual(mod.q_packed.dtype, torch.uint8)
            self.assertEqual(mod.base_scale_f16.dtype, torch.float16)
            self.assertEqual(mod.scale_mult.dtype, torch.float32)
            self.assertTrue(torch.equal(mod.base_scale_f16, bs_before))
            mod.to(device="cpu", dtype=torch.float32)
            self.assertEqual(mod.dtype, torch.float32)
            self.assertEqual(mod.base_scale_f16.dtype, torch.float16)

            # P1-05 regression: non-dtype `_apply` transforms (`share_memory()`) delegate to `super()._apply`!
            mod.share_memory()
            self.assertTrue(mod.q_packed.is_shared())
            self.assertTrue(mod.base_scale_f16.is_shared())
            self.assertTrue(mod.scale_mult.is_shared())

            lin_sm = tp["FrozenInt4Linear"](torch.nn.Linear(64, 16, bias=True), group_size=32, scale_block_size=32)
            lin_sm.share_memory()
            self.assertTrue(lin_sm.q_packed.is_shared())
            self.assertTrue(lin_sm.base_scale_f16.is_shared())
            self.assertTrue(lin_sm.scale_mult.is_shared())
            # P2-02 regression: dtype-casting `.bfloat16()` on FrozenInt4Linear also converts `bias`!
            lin_sm.bfloat16()
            self.assertEqual(lin_sm.bias.dtype, torch.bfloat16)
            self.assertEqual(lin_sm.q_packed.dtype, torch.uint8)
            self.assertEqual(lin_sm.base_scale_f16.dtype, torch.float16)
            self.assertEqual(lin_sm.scale_mult.dtype, torch.float32)

        # P1-05 & P1-06 regressions: shared PLE embedding NOT offloaded, unshared offloaded with `.weight`,
        # and `_wrap_fp32_norm_modules` respects signature parameter order even with reordered kwargs!
        import torch.nn as nn

        class _SharedPleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(16, 8)
                self.embed_tokens_per_layer = nn.Embedding(16, 8)
                self.embed_tokens_per_layer.weight = self.embed_tokens.weight  # tied!
                self.layers = nn.ModuleList([nn.Module()])
                self.layers[0].ple = nn.Module()
                self.layers[0].ple.ple_embedding = nn.Embedding(16, 8)  # unshared!

        sp = _SharedPleModel()
        off = tp["_offload_large_ple_embeddings"](sp, "cuda")
        self.assertNotIn("embed_tokens_per_layer", off)
        self.assertIn("layers.0.ple.ple_embedding", off)
        self.assertIsNotNone(sp.layers[0].ple.ple_embedding.weight)

        class _GatedNormOrder(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(8, dtype=torch.float32))

            def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
                return x * self.weight * gate

        gmod = nn.Module()
        gmod.norm = _GatedNormOrder()
        patched = tp["_wrap_fp32_norm_modules"](gmod, {"norm.weight"})
        try:
            out_kw = gmod.norm(gate=torch.ones(2, 8, dtype=torch.float32), x=torch.ones(2, 8, dtype=torch.bfloat16))
            self.assertEqual(out_kw.dtype, torch.bfloat16)
        finally:
            for m, fn in patched:
                m.forward = fn

        # v5 P2-02 regression: non-variadic `forward(self, hidden_states, x)` invoked as `norm(h_bf16, x=aux_fp32)`
        # MUST bind via signature first so `hidden_states` (BF16) beats kwarg `x` (FP32)!
        class _TwoPreferredNorm(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(8, dtype=torch.float32))

            def forward(self, hidden_states: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
                return hidden_states * self.weight + 0.0 * x

        tpmod = nn.Module()
        tpmod.norm = _TwoPreferredNorm()
        patched_tp = tp["_wrap_fp32_norm_modules"](tpmod, {"norm.weight"})
        try:
            out_tp = tpmod.norm(
                torch.ones(2, 8, dtype=torch.bfloat16),
                x=torch.ones(2, 8, dtype=torch.float32),
            )
            self.assertEqual(out_tp.dtype, torch.bfloat16)
        finally:
            for m, fn in patched_tp:
                m.forward = fn

        # P2-02 regression: variadic `forward(*args, **kwargs)` & tuple output cast back to primary input dtype
        class _VariadicTupleNorm(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(8, dtype=torch.float32))

            def forward(self, *args, **kwargs):
                x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                y = x * self.weight
                return (y, y.clone())

        vmod = nn.Module()
        vmod.norm = _VariadicTupleNorm()
        patched_v = tp["_wrap_fp32_norm_modules"](vmod, {"norm.weight"})
        try:
            out_t = vmod.norm(
                aux=torch.ones(2, 8, dtype=torch.float32),
                hidden_states=torch.ones(2, 8, dtype=torch.bfloat16),
            )
            self.assertIsInstance(out_t, tuple)
            self.assertEqual(out_t[0].dtype, torch.bfloat16)
            self.assertEqual(out_t[1].dtype, torch.bfloat16)
            # P2-01 regression: positional aux_fp32 before preferred kwarg `hidden_states=bf16` still restores BF16!
            out_t2 = vmod.norm(
                torch.ones(2, 8, dtype=torch.float32),
                hidden_states=torch.ones(2, 8, dtype=torch.bfloat16),
            )
            self.assertEqual(out_t2[0].dtype, torch.bfloat16)
        finally:
            for m, fn in patched_v:
                m.forward = fn

        # P1-06 regression: collect_rmsnorm_param_names never collects names rejected by is_rmsnorm_or_scalar_key
        class _CustomRMSNorm(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(8))

        cmod = nn.Module()
        cmod.custom_rms = _CustomRMSNorm()
        cmod.input_layernorm = _CustomRMSNorm()
        collected = tp["collect_rmsnorm_param_names"](cmod)
        self.assertIn("input_layernorm.weight", collected)
        self.assertNotIn("custom_rms.weight", collected)

    def test_synthetic_3d_moe_transformer_polish_excludes_routers_and_preserves_bitstream(self) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        tp = pq._build_torch_primitives()

        class TinyRMSNorm(nn.Module):
            def __init__(self, dim: int, eps: float = 1e-6):
                super().__init__()
                self.eps = eps
                self.weight = nn.Parameter(torch.ones(dim))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                var = x.float().pow(2).mean(dim=-1, keepdim=True)
                return (x.float() * torch.rsqrt(var + self.eps) * self.weight.float()).to(x.dtype)

        class TinyRMSNormGated(nn.Module):
            """2-arg gated RMSNorm matching Qwen4 GDN `linear_attn.norm(x, gate)`."""

            def __init__(self, dim: int, eps: float = 1e-6):
                super().__init__()
                self.eps = eps
                self.weight = nn.Parameter(torch.ones(dim))

            def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
                var = x.float().pow(2).mean(dim=-1, keepdim=True)
                normed = x.float() * torch.rsqrt(var + self.eps) * self.weight.float()
                return (normed * F.silu(gate.float())).to(x.dtype)

        class Tiny3DMoEExperts(nn.Module):
            def __init__(self, n_experts: int, dim: int, inter: int):
                super().__init__()
                self.gate_up_proj = nn.Parameter(torch.randn(n_experts, 2 * inter, dim) * 0.25)
                self.down_proj = nn.Parameter(torch.randn(n_experts, dim, inter) * 0.25)

            def forward(self, x: torch.Tensor, top_k_idx: torch.Tensor, top_k_w: torch.Tensor) -> torch.Tensor:
                # x: [B, T, D], top_k_idx: [B, T, K], top_k_w: [B, T, K]
                flat_x = x.reshape(-1, x.shape[-1])
                flat_idx = top_k_idx.reshape(-1, top_k_idx.shape[-1])
                flat_w = top_k_w.reshape(-1, top_k_w.shape[-1])
                out = torch.zeros_like(flat_x)
                for e in range(len(self.gate_up_proj)):
                    mask = flat_idx == e
                    if not mask.any():
                        continue
                    tok_pos, k_pos = torch.where(mask)
                    gu = F.linear(flat_x[tok_pos], self.gate_up_proj[e])
                    g, u = gu.chunk(2, dim=-1)
                    e_out = F.linear(F.silu(g) * u, self.down_proj[e])
                    out.index_add_(0, tok_pos, (e_out * flat_w[tok_pos, k_pos].unsqueeze(-1)).to(out.dtype))
                return out.view_as(x)

        class Tiny3DMoEBlock(nn.Module):
            def __init__(self, dim: int = 64, inter: int = 64, n_experts: int = 4):
                super().__init__()
                self.input_layernorm = TinyRMSNorm(dim)
                self.linear_attn = nn.Module()
                self.linear_attn.in_proj = nn.Linear(dim, dim * 2, bias=False)
                self.linear_attn.norm = TinyRMSNormGated(dim)
                self.linear_attn.out_proj = nn.Linear(dim, dim, bias=False)
                self.post_attention_layernorm = TinyRMSNorm(dim)
                # Explicit MoE routers (both `router.proj` and `mlp.gate` / `shared_expert_gate` styles)
                self.router = nn.Module()
                self.router.proj = nn.Linear(dim, n_experts, bias=False)
                self.mlp = nn.Module()
                self.mlp.gate = nn.Linear(dim, n_experts, bias=False)
                self.mlp.shared_expert_gate = nn.Linear(dim, 1, bias=False)
                self.mlp.shared_expert = nn.Module()
                self.mlp.shared_expert.gate_proj = nn.Linear(dim, inter, bias=False)
                self.mlp.shared_expert.down_proj = nn.Linear(inter, dim, bias=False)
                self.mlp.experts = Tiny3DMoEExperts(n_experts, dim, inter)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.input_layernorm(x)
                v, g = self.linear_attn.in_proj(h).chunk(2, dim=-1)
                x = x + self.linear_attn.out_proj(self.linear_attn.norm(v, g))
                h2 = self.post_attention_layernorm(x)
                router_logits = 0.5 * (self.router.proj(h2) + self.mlp.gate(h2))
                probs = F.softmax(router_logits.float(), dim=-1)
                top_w, top_idx = torch.topk(probs, k=2, dim=-1)
                top_w = top_w / top_w.sum(dim=-1, keepdim=True)
                moe_out = self.mlp.experts(h2, top_idx, top_w.to(h2.dtype))
                sh_gate = torch.sigmoid(self.mlp.shared_expert_gate(h2))
                sh_out = self.mlp.shared_expert.down_proj(F.silu(self.mlp.shared_expert.gate_proj(h2))) * sh_gate
                return x + moe_out + sh_out

        class Tiny3DMoECausalLM(nn.Module):
            def __init__(self, vocab: int = 64, dim: int = 64, inter: int = 64, n_layers: int = 2):
                super().__init__()
                self.config = type("Cfg", (), {})()
                self.model = nn.Module()
                self.model.embed_tokens = nn.Embedding(vocab, dim)
                self.model.layers = nn.ModuleList([Tiny3DMoEBlock(dim, inter, n_experts=4) for _ in range(n_layers)])
                self.model.norm = TinyRMSNorm(dim)
                self.lm_head = nn.Linear(dim, vocab, bias=False)
                self.lm_head.weight = self.model.embed_tokens.weight

            def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
                h = self.model.embed_tokens(input_ids)
                for layer in self.model.layers:
                    h = layer(h)
                return self.model.norm(h)

        def _make_moe(seed: int = 99) -> nn.Module:
            torch.manual_seed(seed)
            m = Tiny3DMoECausalLM()
            with torch.no_grad():
                for name, p in m.named_parameters():
                    if "embed_tokens" in name or pq.is_moe_router_key(name):
                        continue
                    if p.ndim >= 2:
                        p.mul_(2.5)
                        p[..., 0].mul_(4.0)
            return m

        rng = np.random.default_rng(4242)
        seen: set[Tuple[int, ...]] = set()
        seqs: List[List[int]] = []
        while len(seqs) < 56:
            tok = int(rng.integers(0, 16))
            s = [tok]
            for _ in range(23):
                tok = int((tok * 5 + 3 + int(rng.integers(0, 3))) % 64)
                s.append(tok)
            k = tuple(s)
            if k not in seen:
                seen.add(k)
                seqs.append(s)
        calib_seqs, eval_seqs = seqs[:40], seqs[40:]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_moe = root / "moe_scale_plus_rmsnorm"
            m_moe = _make_moe(seed=99)
            rep = tp["polish_quantized_model"](
                m_moe,
                calib_seqs,
                eval_seqs,
                mode="scale_plus_rmsnorm",
                group_size=32,
                scale_block_size=64,
                steps=25,
                grad_accum=4,
                lr=5e-3,
                lr_norms=3e-3,
                dtype="bf16",
                overlay_dtype="fp16",
                device="cpu",
                seed=13,
                chunk_tokens=16,
                eval_every=25,
                output_dir=out_moe,
                save_format="safetensors",
                model_label="tiny-3d-moe-test",
            )

            # 1. Verify 3D MoE experts quantized & routers strictly excluded
            qmeta = rep["quant_meta"]
            self.assertEqual(qmeta["expert_3d_tensors_quantized"], 4)
            self.assertEqual(qmeta["expert_3d_matrices_quantized"], 16)
            for bid in (0, 1):
                self.assertIn(f"model.layers.{bid}.router.proj", qmeta["excluded_router_layers"])
                self.assertIn(f"model.layers.{bid}.mlp.gate", qmeta["excluded_router_layers"])
                self.assertIn(f"model.layers.{bid}.mlp.shared_expert_gate", qmeta["excluded_router_layers"])
                self.assertIsInstance(m_moe.model.layers[bid].router.proj, nn.Linear)
                self.assertIsInstance(m_moe.model.layers[bid].mlp.gate, nn.Linear)
                self.assertIsInstance(m_moe.model.layers[bid].mlp.shared_expert_gate, nn.Linear)
                self.assertIsInstance(m_moe.model.layers[bid].mlp.shared_expert.gate_proj, tp["FrozenInt4Linear"])
                self.assertIsInstance(m_moe.model.layers[bid].mlp.experts.gate_up_proj, tp["FrozenInt4Expert3D"])
                self.assertIsInstance(m_moe.model.layers[bid].mlp.experts.down_proj, tp["FrozenInt4Expert3D"])

            # 2. Verify overlay contains 3D expert scale_mult + gated norm weights, zero router weights
            self.assertIn("model.layers.0.mlp.experts.gate_up_proj.scale_mult", rep["tensor_specs"])
            self.assertIn("model.layers.0.mlp.experts.down_proj.scale_mult", rep["tensor_specs"])
            self.assertIn("model.layers.0.linear_attn.norm.weight", rep["tensor_specs"])
            self.assertFalse(any(pq.is_moe_router_key(k) for k in rep["tensor_specs"]))

            # 3. Verify frozen bitstream & base-scale immutability + KL recovery + offline verify
            self.assertTrue(rep["bitstream_immutable"])
            self.assertTrue(rep["base_scale_immutable"])
            self.assertLess(rep["kl_after"], rep["kl_before"])
            self.assertGreater(rep["kl_reduction_pct"], 5.0)

            ver = pq.verify_polish_artifacts(
                out_moe / "polish_report.json",
                expected_bitstream_sha256=rep["bitstream_sha256"],
            )
            self.assertEqual(ver["status"], "ok")

            # 4. Reload serialized FP16 overlay onto a freshly quantized 3D MoE model & confirm parity!
            m_fresh = _make_moe(seed=99)
            m_fresh.to(device="cpu", dtype=torch.bfloat16)
            h_teacher_eval, _, _ = tp["precompute_teacher_hiddens"](
                m_fresh, eval_seqs, device="cpu", cache_dtype=torch.bfloat16, compute_nll=False, chunk_tokens=16
            )
            tp["quantize_model_linears_in_place"](
                m_fresh, group_size=32, scale_block_size=64, train_scales=True, compute_dtype=torch.bfloat16
            )
            self.assertEqual(tp["hash_model_int4_bitstream"](m_fresh), rep["bitstream_sha256"])
            self.assertEqual(tp["hash_model_base_scales"](m_fresh), rep["base_scale_sha256"])
            ov_arrays, _, _ = pq.load_overlay_as_numpy(out_moe / "overlay.safetensors")
            loaded = 0
            loaded_norms: set[str] = set()
            with torch.no_grad():
                for pname, p in m_fresh.named_parameters():
                    if pname in ov_arrays:
                        if not pq.is_scale_mult_key(pname):
                            p.data = p.data.float()
                            loaded_norms.add(pname)
                        p.copy_(torch.from_numpy(ov_arrays[pname]).to(device=p.device, dtype=p.dtype))
                        loaded += 1
            self.assertEqual(loaded, len(ov_arrays))
            patched_norms = tp["_wrap_fp32_norm_modules"](m_fresh, loaded_norms)
            try:
                ev_reload = tp["evaluate_student_against_teacher"](
                    m_fresh, eval_seqs, h_teacher_eval, device="cpu", compute_dtype=torch.bfloat16, chunk_tokens=16
                )
            finally:
                for mod, orig_fwd in patched_norms:
                    mod.forward = orig_fwd
            self.assertLess(abs(ev_reload["full_vocab_kl"] - rep["kl_after"]), 0.05)

            # 5. Also verify rmsnorm_only mode on the same 3D-MoE model (scale_param_count == 0, immutable bitstream)
            out_moe_norm = root / "moe_rmsnorm_only"
            m_moe_norm = _make_moe(seed=99)
            rep_norm = tp["polish_quantized_model"](
                m_moe_norm,
                calib_seqs,
                eval_seqs,
                mode="rmsnorm_only",
                group_size=32,
                scale_block_size=64,
                steps=20,
                grad_accum=4,
                lr=3e-3,
                dtype="bf16",
                overlay_dtype="fp16",
                device="cpu",
                seed=13,
                chunk_tokens=16,
                eval_every=20,
                output_dir=out_moe_norm,
                save_format="safetensors",
                model_label="tiny-3d-moe-rmsnorm-only",
            )
            self.assertEqual(rep_norm["scale_param_count"], 0)
            self.assertEqual(rep_norm["bitstream_sha256"], rep["bitstream_sha256"])
            self.assertTrue(rep_norm["bitstream_immutable"])
            self.assertLess(rep_norm["kl_after"], rep_norm["kl_before"])
            self.assertEqual(
                pq.verify_polish_artifacts(
                    out_moe_norm / "polish_report.json",
                    expected_bitstream_sha256=rep["bitstream_sha256"],
                )["status"],
                "ok",
            )


if __name__ == "__main__":
    unittest.main()
