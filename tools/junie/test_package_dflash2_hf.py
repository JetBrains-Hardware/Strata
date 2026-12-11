"""Unit tests for tools/junie/package_dflash2_hf.py."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import package_dflash2_hf as pkg  # noqa: E402

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def _fake_tree_factory() -> dict[tuple[str, str, str | None], list[dict]]:
    return {
        ("incoai/Qwen4-35B-A3B-DFlash2", "main", None): [
            {
                "type": "file",
                "path": "model.safetensors",
                "size": 790326328,
                "lfs": {"oid": "9" * 64, "size": 790326328},
            },
            {
                "type": "file",
                "path": "config.json",
                "size": 2072,
            },
            {
                "type": "file",
                "path": "LICENSE",
                "size": 11338,
            },
            {
                "type": "file",
                "path": "README.md",
                "size": 2726,
            },
        ],
        ("RadixArk/Qwen4-35B-A3B-Dflash2", "main", None): [
            {
                "type": "file",
                "path": "model.safetensors",
                "size": 790326352,
                "lfs": {"oid": "5" * 64, "size": 790326352},
            },
            {
                "type": "file",
                "path": "config.json",
                "size": 2072,
            },
        ],
        ("custom/dflash2-collection", "main", None): [
            {"type": "directory", "path": "qwen4"},
            {"type": "file", "path": "LICENSE", "size": 100},
        ],
        ("custom/dflash2-collection", "main", "qwen4"): [
            {
                "type": "file",
                "path": "qwen4/drafter.safetensors",
                "size": 123456,
                "lfs": {"oid": "a" * 64, "size": 123456},
            },
            {
                "type": "file",
                "path": "qwen4/config.json",
                "size": 512,
            },
        ],
    }


def _make_synthetic_df2p(
    path: Path,
    *,
    matrix_dtype: str = "q4_0",
    selector_dtype: str = "q4_0",
    truncate: int = 0,
    magic: bytes = b"DF2P",
    include_end: bool = True,
) -> Path:
    """Create a minimal valid (or deliberately broken) DF2P v1 file without numpy."""
    tensors = [
        ("fc.weight", matrix_dtype, 64, 64, 0, 512),
        ("hidden_norm.weight", "f32", 64, 1, 512, 256),
        ("candidate_selector.predecessor_codebook", selector_dtype, 128, 32, 768, 512),
        ("candidate_selector.successor_codebook", selector_dtype, 128, 32, 1280, 512),
    ]
    lines = [
        "cfg hidden 2048",
        "cfg layers 5",
        "cfg vocab 248320",
        "cfg block 8",
        "cfg taps 19,23,27,31,35",
    ]
    for name, dtype, rows, cols, off, nbytes in tensors:
        lines.append(f"t {name} {dtype} {rows} {cols} {off} {nbytes}")
    if include_end:
        lines.append("end")
    js = ("\n".join(lines) + "\n").encode("utf-8")
    js += b" " * ((-(len(js) + 12)) % 4096)
    payload = b"\x00" * (1280 + 512)
    blob = magic + struct.pack("<II", 1, len(js)) + js + payload
    if truncate > 0:
        blob = blob[:-truncate]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return path


def _write_synthetic_checkpoint(dst_dir: Path) -> None:
    """Write a tiny real BF16 safetensors + config.json accepted by terminal/tools/dflash2_pack.py."""
    import numpy as np

    L, H, INTER, HEADS, KV, HD, RANK, VOCAB = 2, 64, 96, 2, 1, 32, 32, 128
    cfg = {
        "num_hidden_layers": L,
        "hidden_size": H,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV,
        "head_dim": HD,
        "intermediate_size": INTER,
        "sliding_window": 128,
        "rope_parameters": {"rope_theta": 1000000.0},
        "rms_norm_eps": 1e-6,
        "vocab_size": VOCAB,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "mask_token_id": 7,
            "selector_rank": RANK,
            "selector_top_k": 4,
            "target_layer_ids": [1, 2, 3],
        },
    }
    rng = np.random.default_rng(42)

    def r(*shape: int):
        return rng.standard_normal(shape).astype(np.float32) * 0.1

    arrays = {"fc.weight": r(H, H * 3), "hidden_norm.weight": r(H), "norm.weight": r(H)}
    for l in range(L):
        p = f"layers.{l}."
        arrays[p + "self_attn.q_proj.weight"] = r(HEADS * HD, H)
        arrays[p + "self_attn.k_proj.weight"] = r(KV * HD, H)
        arrays[p + "self_attn.v_proj.weight"] = r(KV * HD, H)
        arrays[p + "self_attn.o_proj.weight"] = r(H, HEADS * HD)
        arrays[p + "mlp.gate_proj.weight"] = r(INTER, H)
        arrays[p + "mlp.up_proj.weight"] = r(INTER, H)
        arrays[p + "mlp.down_proj.weight"] = r(H, INTER)
        arrays[p + "attention_conv.kernel_projection.weight"] = r(32, H)
        arrays[p + "mlp_conv.kernel_projection.weight"] = r(32, H)
        for n in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
            arrays[p + n + ".weight"] = r(HD if "_norm" in n else H)
        arrays[p + "attention_conv.base_kernel"] = r(2, 16)
        arrays[p + "mlp_conv.base_kernel"] = r(2, 16)
    arrays["candidate_selector.hidden_projection.weight"] = r(RANK, H)
    arrays["candidate_selector.predecessor_codebook"] = r(VOCAB, RANK)
    arrays["candidate_selector.successor_codebook"] = r(VOCAB, RANK)

    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    at = 0
    for name, arr in arrays.items():
        bf16 = (np.ascontiguousarray(arr, np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
        header[name] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [at, at + len(bf16)]}
        blobs.append(bf16)
        at += len(bf16)
    js = json.dumps(header).encode("utf-8")
    js += b" " * ((8 - len(js) % 8) % 8)

    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(js)) + js + b"".join(blobs))
    (dst_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (dst_dir / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")


class TestParseAndInfer(unittest.TestCase):
    def test_parse_repo_url(self) -> None:
        spec = pkg.parse_hf_spec("https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2")
        self.assertEqual(spec, pkg.HFSpec("incoai/Qwen4-35B-A3B-DFlash2", "main", None))

    def test_parse_tree_and_blob_urls(self) -> None:
        spec = pkg.parse_hf_spec(
            "https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/blob/rev123/model.safetensors"
        )
        self.assertEqual(spec, pkg.HFSpec("incoai/Qwen4-35B-A3B-DFlash2", "rev123", None))

        spec2 = pkg.parse_hf_spec(
            "https://huggingface.co/custom/dflash2-collection/blob/main/qwen4/config.json"
        )
        self.assertEqual(spec2, pkg.HFSpec("custom/dflash2-collection", "main", "qwen4"))

    def test_parse_repo_id_and_subpath(self) -> None:
        spec = pkg.parse_hf_spec("custom/dflash2-collection/qwen4", revision="v2")
        self.assertEqual(spec, pkg.HFSpec("custom/dflash2-collection", "v2", "qwen4"))

    def test_invalid_specs_rejected(self) -> None:
        with self.assertRaises(pkg.PackageError):
            pkg.parse_hf_spec("only-one-part")
        with self.assertRaises(pkg.PackageError):
            pkg.parse_hf_spec("https://example.com/incoai/Qwen4-35B-A3B-DFlash2")

    def test_infer_pack_stem(self) -> None:
        self.assertEqual(
            pkg.infer_pack_stem("incoai/Qwen4-35B-A3B-DFlash2"),
            "qwen4-35b-a3b-dflash2-incoai",
        )
        self.assertEqual(
            pkg.infer_pack_stem("RadixArk/Qwen4-35B-A3B-Dflash2"),
            "qwen4-35b-a3b-dflash2-radixark",
        )
        self.assertEqual(
            pkg.infer_pack_stem("incoai/incoai-dflash2"),
            "incoai-dflash2",
        )
        self.assertEqual(
            pkg.infer_pack_stem("custom/dflash2-collection", "qwen4"),
            "dflash2-collection-custom-qwen4",
        )


class TestVerifyPack(unittest.TestCase):
    def test_verify_valid_formats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p1 = _make_synthetic_df2p(root / "a.pack", matrix_dtype="q4_0", selector_dtype="q4_0")
            info = pkg.verify_df2p_pack(p1, expected_format="q4_0-selq4")
            self.assertEqual(info.tensor_count, 4)
            self.assertEqual(info.cfg["hidden"], "2048")

            p2 = _make_synthetic_df2p(root / "b.pack", matrix_dtype="q4_0", selector_dtype="bf16")
            pkg.verify_df2p_pack(p2, expected_format="q4_0")

            p3 = _make_synthetic_df2p(root / "c.pack", matrix_dtype="q8_0", selector_dtype="bf16")
            pkg.verify_df2p_pack(p3, expected_format="q8_0")

    def test_verify_rejects_corrupt_or_mismatched_packs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaises(pkg.PackageError):
                pkg.verify_df2p_pack(_make_synthetic_df2p(root / "bad_magic.pack", magic=b"NOPE"))
            with self.assertRaises(pkg.PackageError):
                pkg.verify_df2p_pack(_make_synthetic_df2p(root / "trunc.pack", truncate=16))
            with self.assertRaises(pkg.PackageError):
                pkg.verify_df2p_pack(_make_synthetic_df2p(root / "no_end.pack", include_end=False))
            with self.assertRaises(pkg.PackageError):
                p = _make_synthetic_df2p(root / "wrong_sel.pack", matrix_dtype="q4_0", selector_dtype="bf16")
                pkg.verify_df2p_pack(p, expected_format="q4_0-selq4")


class TestResolveAndPackage(unittest.TestCase):
    def _fetcher(self, repo_id: str, revision: str, subpath: str | None = None, *, token=None):
        trees = _fake_tree_factory()
        key = (repo_id, revision, subpath)
        if key not in trees:
            raise pkg.PackageError(f"Missing fake tree {key}")
        return trees[key]

    def test_resolve_default_incoai_repo(self) -> None:
        spec = pkg.parse_hf_spec("https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2")
        resolved = pkg.resolve_hf_inputs(spec, tree_fetcher=self._fetcher)
        self.assertEqual(resolved.safetensors.path, "model.safetensors")
        self.assertEqual(resolved.config.path, "config.json")
        self.assertIsNotNone(resolved.license_file)
        assert resolved.license_file is not None
        self.assertEqual(resolved.license_file.path, "LICENSE")
        self.assertEqual(resolved.pack_name, "qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack")

    def test_resolve_subpath_with_single_custom_safetensors(self) -> None:
        spec = pkg.parse_hf_spec("custom/dflash2-collection/qwen4")
        resolved = pkg.resolve_hf_inputs(spec, tree_fetcher=self._fetcher, fmt="q4_0")
        self.assertEqual(resolved.safetensors.path, "qwen4/drafter.safetensors")
        self.assertEqual(resolved.config.path, "qwen4/config.json")
        self.assertIsNotNone(resolved.license_file)
        self.assertEqual(resolved.pack_name, "dflash2-collection-custom-qwen4.q4_0.pack")

    def test_dry_run_prints_plan_without_downloading(self) -> None:
        buf = io.StringIO()
        args = pkg.build_parser().parse_args([
            "--hf", "https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2",
            "--out-dir", "dist",
            "--dry-run",
        ])
        rc = pkg.run_package(
            args,
            tree_fetcher=self._fetcher,
            downloader=lambda *a, **kw: self.fail("downloader must not run in --dry-run"),
            runner=lambda *a, **kw: self.fail("runner must not run in --dry-run"),
            out=buf,
        )
        self.assertEqual(rc, 0)
        text = buf.getvalue()
        self.assertIn("incoai/Qwen4-35B-A3B-DFlash2@main", text)
        self.assertIn("model.safetensors", text)
        self.assertIn("qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack", text)
        self.assertIn("--q4_0 --q4_0-selector", text)

    def test_end_to_end_mock_pack_and_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "dist"
            recorded_cmds: list[list[str]] = []

            def fake_download(repo_id, revision, hf_file, dest: Path, **kw) -> Path:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(f"fixture:{hf_file.name}".encode("utf-8"))
                return dest

            def fake_runner(cmd: list[str], check: bool = False):
                recorded_cmds.append(cmd)
                # cmd: [python, dflash2_pack.py, st, cfg, out_path, --q4_0, --q4_0-selector]
                out_path = Path(cmd[4])
                _make_synthetic_df2p(out_path, matrix_dtype="q4_0", selector_dtype="q4_0")
                return subprocess.CompletedProcess(cmd, 0)

            args = pkg.build_parser().parse_args([
                "--hf", "https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2",
                "--out-dir", str(out_dir),
                "--cache-dir", str(root / "cache"),
            ])
            buf = io.StringIO()
            rc = pkg.run_package(
                args,
                tree_fetcher=self._fetcher,
                downloader=fake_download,
                runner=fake_runner,
                check_deps=False,
                out=buf,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(recorded_cmds), 1)
            self.assertIn("--q4_0", recorded_cmds[0])
            self.assertIn("--q4_0-selector", recorded_cmds[0])

            out_pack = out_dir / "qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack"
            sha_file = out_pack.with_name(out_pack.name + ".sha256")
            self.assertTrue(out_pack.is_file())
            self.assertTrue(sha_file.is_file())
            expected_sha = hashlib.sha256(out_pack.read_bytes()).hexdigest()
            self.assertEqual(
                sha_file.read_text(encoding="utf-8").strip(),
                f"{expected_sha}  {out_pack.name}",
            )

            # Second run without --force must refuse to overwrite
            with self.assertRaises(pkg.PackageError):
                pkg.run_package(
                    args,
                    tree_fetcher=self._fetcher,
                    downloader=fake_download,
                    runner=fake_runner,
                    check_deps=False,
                    out=buf,
                )

            # Standalone --verify succeeds
            v_args = pkg.build_parser().parse_args(["--verify", str(out_pack)])
            self.assertEqual(pkg.run_package(v_args, out=buf), 0)

    def test_zip_mode_with_license_and_keep_pack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "dist"

            def fake_download(repo_id, revision, hf_file, dest: Path, **kw) -> Path:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(f"fixture:{hf_file.name}".encode("utf-8"))
                return dest

            def fake_runner(cmd: list[str], check: bool = False):
                _make_synthetic_df2p(Path(cmd[4]), matrix_dtype="q4_0", selector_dtype="q4_0")
                return subprocess.CompletedProcess(cmd, 0)

            args = pkg.build_parser().parse_args([
                "--hf", "incoai/Qwen4-35B-A3B-DFlash2",
                "--out-dir", str(out_dir),
                "--cache-dir", str(root / "cache"),
                "--zip",
                "--keep-work",
            ])
            buf = io.StringIO()
            rc = pkg.run_package(
                args,
                tree_fetcher=self._fetcher,
                downloader=fake_download,
                runner=fake_runner,
                check_deps=False,
                out=buf,
            )
            self.assertEqual(rc, 0)
            out_zip = out_dir / "qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.zip"
            out_pack = out_dir / "qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack"
            self.assertTrue(out_zip.is_file())
            self.assertTrue(out_zip.with_name(out_zip.name + ".sha256").is_file())
            self.assertTrue(out_pack.is_file())
            self.assertTrue(out_pack.with_name(out_pack.name + ".sha256").is_file())

            with zipfile.ZipFile(out_zip) as zf:
                names = set(zf.namelist())
                self.assertEqual(names, {out_pack.name, "LICENSE"})
                self.assertEqual(zf.getinfo(out_pack.name).compress_type, zipfile.ZIP_STORED)

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_real_dflash2_pack_local_dir_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "incoai-dflash2"
            out_dir = root / "dist"
            _write_synthetic_checkpoint(src_dir)

            for fmt in ("q4_0-selq4", "q4_0", "q8_0"):
                args = pkg.build_parser().parse_args([
                    "--local-dir", str(src_dir),
                    "--format", fmt,
                    "--out-dir", str(out_dir),
                    "--name", "qwen4-35b-a3b-dflash2-incoai",
                ])
                buf = io.StringIO()
                rc = pkg.run_package(args, out=buf)
                self.assertEqual(rc, 0, msg=buf.getvalue())
                pack_path = out_dir / f"qwen4-35b-a3b-dflash2-incoai.{fmt}.pack"
                self.assertTrue(pack_path.is_file())
                info = pkg.verify_df2p_pack(pack_path, expected_format=fmt)
                self.assertGreater(info.tensor_count, 20)


if __name__ == "__main__":
    unittest.main()
