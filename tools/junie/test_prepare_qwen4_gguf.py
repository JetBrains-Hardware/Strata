"""Unit tests for tools/junie/prepare_qwen4_gguf.py."""
from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import prepare_qwen4_gguf as prep  # noqa: E402
import strata_server  # noqa: E402


def _write_minimal_gguf(path: Path, metadata: dict[str, str]) -> Path:
    """Write a minimal valid GGUF v3 file containing string metadata (no tensors)."""
    buf = bytearray()
    buf += struct.pack("<I", 0x46554747)  # "GGUF"
    buf += struct.pack("<IQQ", 3, 0, len(metadata))
    for key, val in metadata.items():
        kb = key.encode("utf-8")
        vb = val.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        buf += struct.pack("<I", 8)  # GGUF string
        buf += struct.pack("<Q", len(vb)) + vb
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return path


def _touch(path: Path, content: bytes = b"stub") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _make_bin_dir(root: Path, *, with_vision: bool = True) -> Path:
    bin_dir = root / "runtime"
    bin_dir.mkdir(parents=True, exist_ok=True)
    ext = ".exe" if os.name == "nt" else ""
    _touch(bin_dir / f"strata{ext}", b"stub")
    _touch(bin_dir / f"strata-inkling{ext}", b"stub")
    if with_vision:
        _touch(bin_dir / f"strata-vision{ext}", b"stub")
    return bin_dir


def _make_mock_runner(
    recorded: list[list[str]],
    *,
    run_real_profile: bool = False,
):
    """Return a subprocess.run-compatible mock that simulates the Strata preparation tools."""
    def fake_runner(cmd: list[str], **_kwargs):
        cmd_list = [str(c) for c in cmd]
        recorded.append(cmd_list)
        tool = Path(cmd_list[1]).name

        if tool == "qwen4_split_gguf.py":
            out_path = Path(cmd_list[cmd_list.index("--out") + 1])
            _write_minimal_gguf(out_path, {"general.architecture": "qwen4exp"})
            return subprocess.CompletedProcess(cmd_list, 0)

        if tool == "iq_pack.py":
            src_gguf = cmd_list[cmd_list.index("--gguf") + 1]
            out_dir = Path(cmd_list[cmd_list.index("--out") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "dense.bin").write_bytes(b"DENSE_PACK_BYTES")
            (out_dir / "index.txt").write_text("# strata pack index v3\n", encoding="utf-8")
            (out_dir / "native_experts.txt").write_text("# strata native experts v3\n", encoding="utf-8")
            (out_dir / "conversions.json").write_text('{"schema": 1, "tensors": []}\n', encoding="utf-8")
            if "--compat-bf16" in cmd_list:
                # Mirror iq_pack.py writing an absolute host path so we verify sanitization.
                (out_dir / "compat-bf16.json").write_text(
                    json.dumps({"source": src_gguf, "rounding": "nearest-even", "tensors": []}, indent=2) + "\n",
                    encoding="utf-8",
                )
            tok_dir = out_dir / "tokenizer"
            tok_dir.mkdir(parents=True, exist_ok=True)
            (tok_dir / "vocab.json").write_text('{"<|endoftext|>": 0}\n', encoding="utf-8")
            (tok_dir / "chat_template.jinja").write_text("{{ messages }}\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd_list, 0)

        if tool == "qwen4_neutral_profile.py":
            if run_real_profile:
                return subprocess.run(cmd_list, check=False, capture_output=True, text=True)
            out_path = Path(cmd_list[2])
            _touch(out_path, b"STRP" + b"\x00" * 64)
            return subprocess.CompletedProcess(cmd_list, 0)

        if tool == "qwen4_mtp_rt.py":
            out_dir = Path(cmd_list[cmd_list.index("--out") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "dense.bin").write_bytes(b"MTP_DENSE")
            (out_dir / "dense.txt").write_text("fc_embedding.weight q8_0 1 1 0 9\n", encoding="utf-8")
            (out_dir / "experts.bin").write_bytes(b"MTP_EXPERTS")
            (out_dir / "experts.txt").write_text("format native\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd_list, 0)

        raise AssertionError(f"Unexpected tool invocation: {cmd_list}")

    return fake_runner


class TestCliAndShardDetection(unittest.TestCase):
    def test_windows_wmi_guard(self):
        if sys.platform == "win32":
            self.assertIsNone(sys.modules.get("_wmi"))

    def test_detect_ple_exact_pair_preferred_over_other_shard2(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = _touch(root / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
            s2_exact = _touch(root / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")
            _touch(root / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf")

            found = prep.detect_ple_gguf(s1)
            self.assertEqual(found, s2_exact.resolve())

    def test_detect_ple_shared_single_shard2_for_gsq_rco(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = _touch(root / "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf")
            s2_shared = _touch(root / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf")

            found = prep.detect_ple_gguf(s1)
            self.assertEqual(found, s2_shared.resolve())

    def test_detect_ple_ngram_fallback_and_ambiguity_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = _touch(root / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf")
            ngram = _touch(root / "Qwen4-35B-A3B-ngram-Q8_0.gguf")
            self.assertEqual(prep.detect_ple_gguf(s1), ngram.resolve())

            # Multiple unrelated shard-2 files without an exact match -> error
            _touch(root / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")
            _touch(root / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf")
            with self.assertRaises(prep.PrepareError) as ctx:
                prep.detect_ple_gguf(s1)
            self.assertIn("--ple-gguf", str(ctx.exception))

            # Explicit override still succeeds
            self.assertEqual(prep.detect_ple_gguf(s1, explicit=ngram), ngram.resolve())

    def test_detect_ple_missing_errors_clearly(self):
        with tempfile.TemporaryDirectory() as td:
            s1 = _touch(Path(td) / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
            with self.assertRaises(prep.PrepareError) as ctx:
                prep.detect_ple_gguf(s1)
            self.assertIn("--ple-gguf", str(ctx.exception))

    def test_quant_and_model_name_inference(self):
        self.assertEqual(prep.infer_quant("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), "UD-Q4_K_XL")
        self.assertEqual(prep.infer_quant("Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"), "GSQ-RCO-IQ2_S")
        self.assertEqual(prep.infer_quant("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"), "GSQ-RCO-IQ3_XXS")
        self.assertEqual(prep.infer_quant("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"), "GSQ-RCO-IQ3_S")
        self.assertEqual(
            prep.infer_model_name("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "UD-Q4_K_XL"),
            "qwen4-35b-a3b-ud-q4_k_xl",
        )
        # Reserved .strata tier name must be avoided
        self.assertEqual(prep.infer_model_name("Qwen4-35B-A3B.gguf", None), "qwen4-35b-a3b-gguf")

    def test_cli_validation_errors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = _touch(root / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
            _touch(root / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")
            out_dir = root / "bundle"

            cases = [
                ([], "--gguf"),
                (["--gguf", str(s1)], "--out"),
                (["--verify", str(out_dir), "--gguf", str(s1)], "--verify"),
                (["--gguf", str(s1), "--out", str(out_dir), "--mtp-experts", "native"], "--mtp-experts"),
                (["--gguf", str(s1), "--out", str(out_dir), "--mtp-from-shard1", "--mtp-spec", "1"], "--mtp-spec"),
                (["--gguf", str(s1), "--out", str(out_dir), "--model-name", "qwen4-35b-a3b-compact"], "collides"),
            ]
            for argv, expected_msg in cases:
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    rc = prep.main(argv)
                self.assertEqual(rc, 2, f"argv={argv} stderr={err.getvalue()}")
                self.assertIn(expected_msg, err.getvalue())

    def test_path_safety_helper(self):
        self.assertTrue(prep.is_safe_relative_posix_path("trunk40.gguf"))
        self.assertTrue(prep.is_safe_relative_posix_path("pack/tokenizer/vocab.json"))
        for bad in (
            "",
            "/etc/passwd",
            "C:/Users/model/trunk40.gguf",
            "C:\\Users\\model\\trunk40.gguf",
            "pack\\tokenizer",
            "../trunk40.gguf",
            "pack/../trunk40.gguf",
            "./trunk40.gguf",
            "pack//dense.bin",
            "~/trunk40.gguf",
            "\\\\server\\share\\file.gguf",
        ):
            self.assertFalse(prep.is_safe_relative_posix_path(bad), f"should reject {bad!r}")


class TestDryRunCommandGeneration(unittest.TestCase):
    def test_dry_run_unsloth_minimal_and_full(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = _touch(root / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
            s2 = _touch(root / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")
            mtp = _touch(root / "mtp-Qwen4-35B-A3B-Q8_0.gguf")
            mmproj = _touch(root / "mmproj-BF16.gguf")
            out_dir = root / "out-unsloth"

            def fail_if_called(*_a, **_kw):
                raise AssertionError("subprocess runner must not execute during --dry-run")

            # 1) Minimal Unsloth (no MTP, no mmproj)
            args1 = prep.build_parser().parse_args(["--gguf", str(s1), "--out", str(out_dir), "--dry-run"])
            plan1 = prep.build_prepare_plan(args1, python_exe="/py")
            self.assertEqual(plan1.ple_src, s2.resolve())
            self.assertEqual(plan1.ple_mode, "copy")
            self.assertEqual(plan1.quant, "UD-Q4_K_XL")
            self.assertEqual(plan1.run_env, {})
            self.assertNotIn("--iq1s-as-iq1m", plan1.split_cmd)
            self.assertIn("--compat-bf16", plan1.pack_cmd)
            self.assertEqual(Path(plan1.profile_cmd[1]).name, "qwen4_neutral_profile.py")
            self.assertEqual(plan1.profile_cmd[2], str((out_dir / "expert-profile-40x256.bin").resolve()))
            self.assertIsNone(plan1.mtp_cmd)
            self.assertIsNone(plan1.mmproj_src)

            out_buf, err_buf = io.StringIO(), io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc = prep.main(["--gguf", str(s1), "--out", str(out_dir), "--dry-run"], runner=fail_if_called)
            self.assertEqual(rc, 0, err_buf.getvalue())
            self.assertFalse(out_dir.exists(), "--dry-run must not create --out directory")
            self.assertIn("qwen4_split_gguf.py", out_buf.getvalue())
            self.assertIn("iq_pack.py", out_buf.getvalue())
            self.assertIn("--compat-bf16", out_buf.getvalue())
            self.assertIn("qwen4_neutral_profile.py", out_buf.getvalue())
            self.assertIn("copy PLE GGUF", out_buf.getvalue())
            self.assertNotIn("qwen4_mtp_rt.py", out_buf.getvalue())

            # 2) Unsloth with --mtp-gguf + --mmproj + --link-ple
            args2 = prep.build_parser().parse_args([
                "--gguf", str(s1),
                "--out", str(out_dir),
                "--mtp-gguf", str(mtp),
                "--mmproj", str(mmproj),
                "--link-ple",
                "--dry-run",
            ])
            plan2 = prep.build_prepare_plan(args2, python_exe="/py")
            self.assertEqual(plan2.ple_mode, "link")
            self.assertEqual(plan2.mtp_source, "gguf")
            self.assertEqual(plan2.mtp_experts, "iq4_nl")
            self.assertEqual(plan2.mtp_spec, 3)
            self.assertIsNotNone(plan2.mtp_cmd)
            assert plan2.mtp_cmd is not None
            self.assertEqual(Path(plan2.mtp_cmd[1]).name, "qwen4_mtp_rt.py")
            self.assertEqual(plan2.mtp_cmd[plan2.mtp_cmd.index("--gguf") + 1], str(mtp.resolve()))
            self.assertEqual(plan2.mtp_cmd[plan2.mtp_cmd.index("--experts") + 1], "iq4_nl")
            self.assertEqual(plan2.mmproj_src, mmproj.resolve())

            out_buf2, err_buf2 = io.StringIO(), io.StringIO()
            with redirect_stdout(out_buf2), redirect_stderr(err_buf2):
                rc2 = prep.main(
                    [
                        "--gguf", str(s1),
                        "--out", str(out_dir),
                        "--mtp-gguf", str(mtp),
                        "--mmproj", str(mmproj),
                        "--link-ple",
                        "--dry-run",
                    ],
                    runner=fail_if_called,
                )
            self.assertEqual(rc2, 0, err_buf2.getvalue())
            self.assertIn("link PLE GGUF", out_buf2.getvalue())
            self.assertIn("qwen4_mtp_rt.py", out_buf2.getvalue())
            self.assertIn("copy draft vocab (cjk)", out_buf2.getvalue())
            self.assertIn("copy mmproj", out_buf2.getvalue())
            self.assertFalse(out_dir.exists())

    def test_dry_run_gsq_rco_with_mtp_from_shard1_and_iq1s(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1_iq2s = _touch(root / "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf")
            s1_iq3xxs = _touch(root / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
            s2 = _touch(root / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf")
            out_dir = root / "out-gsq"

            args_iq2s = prep.build_parser().parse_args([
                "--gguf", str(s1_iq2s),
                "--out", str(out_dir),
                "--mtp-from-shard1",
                "--iq1s-as-iq1m",
                "--no-sha256",
                "--dry-run",
            ])
            plan_iq2s = prep.build_prepare_plan(args_iq2s, python_exe="/py")
            self.assertEqual(plan_iq2s.ple_src, s2.resolve())
            self.assertEqual(plan_iq2s.quant, "GSQ-RCO-IQ2_S")
            self.assertEqual(plan_iq2s.model_name, "qwen4-35b-a3b-gsq-rco-iq2_s")
            self.assertEqual(plan_iq2s.run_env, {"STRATA_SPEC_COST": "1"})
            self.assertIn("--iq1s-as-iq1m", plan_iq2s.split_cmd)
            self.assertIn("--compat-bf16", plan_iq2s.pack_cmd)
            self.assertFalse(plan_iq2s.compute_sha256)
            assert plan_iq2s.mtp_cmd is not None
            self.assertEqual(plan_iq2s.mtp_cmd[plan_iq2s.mtp_cmd.index("--gguf") + 1], str(s1_iq2s.resolve()))
            self.assertEqual(plan_iq2s.mtp_cmd[plan_iq2s.mtp_cmd.index("--experts") + 1], "native")

            # IQ3_XXS has no STRATA_SPEC_COST env and tests --no-compat-bf16 + explicit --mtp-experts q8_0
            args_iq3 = prep.build_parser().parse_args([
                "--gguf", str(s1_iq3xxs),
                "--out", str(out_dir),
                "--mtp-from-shard1",
                "--mtp-experts", "q8_0",
                "--no-compat-bf16",
                "--dry-run",
            ])
            plan_iq3 = prep.build_prepare_plan(args_iq3, python_exe="/py")
            self.assertEqual(plan_iq3.quant, "GSQ-RCO-IQ3_XXS")
            self.assertEqual(plan_iq3.run_env, {})
            self.assertNotIn("--compat-bf16", plan_iq3.pack_cmd)
            assert plan_iq3.mtp_cmd is not None
            self.assertEqual(plan_iq3.mtp_cmd[plan_iq3.mtp_cmd.index("--experts") + 1], "q8_0")


class TestEndToEndBundleAndVerify(unittest.TestCase):
    def test_end_to_end_unsloth_bundle_verify_and_strata_server(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "downloads"
            s1 = _write_minimal_gguf(
                src_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                {"general.architecture": "qwen4exp"},
            )
            s2 = _touch(src_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", b"PLE_SHARD_PAYLOAD_12345")
            mtp = _touch(src_dir / "mtp-Qwen4-35B-A3B-Q8_0.gguf", b"MTP_GGUF_DATA")
            mmproj = _touch(src_dir / "mmproj-BF16.gguf", b"MMPROJ_DATA_67890")
            out_dir = root / "published-bundle"

            recorded: list[list[str]] = []
            runner = _make_mock_runner(recorded, run_real_profile=True)

            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = prep.main(
                    [
                        "--gguf", str(s1),
                        "--out", str(out_dir),
                        "--mtp-gguf", str(mtp),
                        "--mtp-spec", "4",
                        "--mmproj", str(mmproj),
                    ],
                    runner=runner,
                )
            self.assertEqual(rc, 0, err.getvalue())
            self.assertEqual(
                [Path(c[1]).name for c in recorded],
                ["qwen4_split_gguf.py", "iq_pack.py", "qwen4_neutral_profile.py", "qwen4_mtp_rt.py"],
            )

            # Real qwen4_neutral_profile.py produced the exact 81,944-byte STRP v1 profile
            profile_path = out_dir / "expert-profile-40x256.bin"
            self.assertEqual(profile_path.stat().st_size, 81_944)
            self.assertEqual(profile_path.read_bytes()[:4], b"STRP")

            # PLE and mmproj were copied (publish-ready independent files)
            self.assertTrue((out_dir / "ple.gguf").is_file())
            self.assertFalse((out_dir / "ple.gguf").is_symlink())
            self.assertEqual((out_dir / "ple.gguf").read_bytes(), s2.read_bytes())
            self.assertEqual((out_dir / "mmproj-BF16.gguf").read_bytes(), mmproj.read_bytes())

            # pack/compat-bf16.json was sanitized so no host absolute path leaks
            compat_json = json.loads((out_dir / "pack" / "compat-bf16.json").read_text(encoding="utf-8"))
            self.assertEqual(compat_json["source"], "trunk40.gguf")

            # Inspect qwen4-bundle.json: zero absolute paths anywhere
            manifest_text = (out_dir / "qwen4-bundle.json").read_text(encoding="utf-8")
            manifest = json.loads(manifest_text)
            self.assertEqual(prep._find_absolute_paths(manifest), [])
            self.assertNotIn(str(root), manifest_text)
            self.assertNotIn("\\", manifest_text)

            self.assertEqual(manifest["schema_version"], 1)
            self.assertEqual(manifest["family"], "qwen4")
            self.assertEqual(manifest["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")
            self.assertEqual(manifest["quant"], "UD-Q4_K_XL")
            self.assertEqual(manifest["trunk"], "trunk40.gguf")
            self.assertEqual(manifest["ple_gguf"], "ple.gguf")
            self.assertEqual(manifest["pack"], "pack")
            self.assertEqual(manifest["tokenizer"], "pack/tokenizer")
            self.assertEqual(manifest["expert_profile"], "expert-profile-40x256.bin")
            self.assertEqual(manifest["mtp_rt"], "mtp-rt")
            self.assertEqual(manifest["mtp_spec"], 4)
            self.assertEqual(manifest["mmproj"], "mmproj-BF16.gguf")
            self.assertEqual(manifest["prepare_options"]["draft_vocab"], "cjk")

            # Default draft_vocab.bin (cjk) was copied into mtp-rt/ and recorded in files
            expected_vocab = (REPO_ROOT / "terminal" / "data" / "draft_vocab.bin").read_bytes()
            self.assertTrue((out_dir / "mtp-rt" / "draft_vocab.bin").is_file())
            self.assertEqual((out_dir / "mtp-rt" / "draft_vocab.bin").read_bytes(), expected_vocab)
            self.assertIn("mtp-rt/draft_vocab.bin", manifest["files"])
            self.assertEqual(manifest["files"]["mtp-rt/draft_vocab.bin"]["size"], len(expected_vocab))

            # Verify SHA-256 recorded for ple.gguf matches actual hash
            expected_ple_sha = hashlib.sha256(s2.read_bytes()).hexdigest()
            self.assertEqual(manifest["files"]["ple.gguf"]["size"], len(s2.read_bytes()))
            self.assertEqual(manifest["files"]["ple.gguf"]["sha256"], expected_ple_sha)

            # --verify passes on the produced bundle
            v_out, v_err = io.StringIO(), io.StringIO()
            with redirect_stdout(v_out), redirect_stderr(v_err):
                v_rc = prep.main(["--verify", str(out_dir)])
            self.assertEqual(v_rc, 0, v_err.getvalue())
            self.assertIn("OK:", v_out.getvalue())
            self.assertIn("strata_server.build_qwen4_config accepted", v_out.getvalue())

            # Real strata_server.detect_family + build_qwen4_config accept the bundle seamlessly!
            bin_dir = _make_bin_dir(root, with_vision=True)
            layout = strata_server.resolve_layout(bin_dir=bin_dir, environ={})
            detected = strata_server.detect_family(out_dir, "auto", server_root=layout.server_root)
            self.assertEqual(detected.family, "qwen4")
            self.assertEqual(detected.bundle_dir, out_dir.resolve())

            srv_args = strata_server.build_parser().parse_args(["--bin-dir", str(bin_dir), "--model", str(out_dir)])
            cfg = strata_server.build_qwen4_config(srv_args, detected, layout)
            self.assertEqual(cfg["arch"], "qwen4exp_q4_lite")
            self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")
            self.assertEqual(cfg["qwen4_mtp"], str((out_dir / "mtp-rt").resolve()))
            self.assertEqual(cfg["qwen4_mtp_spec"], 4)
            self.assertEqual(cfg["vision"]["mmproj"], str((out_dir / "mmproj-BF16.gguf").resolve()))
            self.assertEqual(cfg["args"][cfg["args"].index("--ple-gguf") + 1], str((out_dir / "ple.gguf").resolve()))
            self.assertEqual(cfg["args"][cfg["args"].index("--native") + 1], str((out_dir / "trunk40.gguf").resolve()))
            self.assertEqual(cfg["args"][cfg["args"].index("--pack") + 1], str((out_dir / "pack").resolve()))
            self.assertEqual(
                cfg["args"][cfg["args"].index("--expert-profile") + 1],
                str((out_dir / "expert-profile-40x256.bin").resolve()),
            )

            # Verify compatibility with real Strata serve/qwen4_kind and strict offline check
            strata_server.ensure_import_paths(REPO_ROOT / "terminal")
            from serve import qwen4_kind
            from strata_control import offline

            self.assertTrue(qwen4_kind.is_qwen4(cfg))
            self.assertFalse(qwen4_kind.is_strata_build(cfg))
            self.assertEqual(offline.ensure_strictly_offline(cfg), [])
            expanded = qwen4_kind.extra_args(cfg, cfg["args"], exe=None, announce=False)
            self.assertEqual(expanded[expanded.index("--mtp") + 1], str((out_dir / "mtp-rt").resolve()))
            self.assertEqual(expanded[expanded.index("--spec") + 1], "4")

            # Overwriting without --force is refused
            o_out, o_err = io.StringIO(), io.StringIO()
            with redirect_stdout(o_out), redirect_stderr(o_err):
                o_rc = prep.main(["--gguf", str(s1), "--out", str(out_dir)], runner=runner)
            self.assertEqual(o_rc, 2)
            self.assertIn("--force", o_err.getvalue())

            # Overwriting WITH --force succeeds and updates the bundle (now without MTP or mmproj)
            recorded.clear()
            f_out, f_err = io.StringIO(), io.StringIO()
            with redirect_stdout(f_out), redirect_stderr(f_err):
                f_rc = prep.main(
                    ["--gguf", str(s1), "--out", str(out_dir), "--force", "--no-sha256"],
                    runner=runner,
                )
            self.assertEqual(f_rc, 0, f_err.getvalue())
            new_manifest = json.loads((out_dir / "qwen4-bundle.json").read_text(encoding="utf-8"))
            self.assertNotIn("mtp_rt", new_manifest)
            self.assertNotIn("mmproj", new_manifest)
            self.assertNotIn("sha256", new_manifest["files"]["ple.gguf"])
            self.assertFalse((out_dir / "mtp-rt").exists())
            self.assertFalse((out_dir / "mmproj-BF16.gguf").exists())

            v2_out, v2_err = io.StringIO(), io.StringIO()
            with redirect_stdout(v2_out), redirect_stderr(v2_err):
                v2_rc = prep.main(["--verify", str(out_dir)])
            self.assertEqual(v2_rc, 0, v2_err.getvalue())

    def test_end_to_end_gsq_rco_link_ple_and_env(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "gsq"
            s1 = _write_minimal_gguf(
                src_dir / "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
                {"general.architecture": "qwen4exp"},
            )
            _touch(src_dir / "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf", b"SHARED_Q8_PLE")
            out_dir = root / "gsq-bundle"

            recorded: list[list[str]] = []
            runner = _make_mock_runner(recorded)

            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = prep.main(
                    [
                        "--gguf", str(s1),
                        "--out", str(out_dir),
                        "--link-ple",
                        "--mtp-from-shard1",
                        "--iq1s-as-iq1m",
                    ],
                    runner=runner,
                )
            self.assertEqual(rc, 0, err.getvalue())

            manifest = json.loads((out_dir / "qwen4-bundle.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["quant"], "GSQ-RCO-IQ2_S")
            self.assertEqual(manifest["env"], {"STRATA_SPEC_COST": "1"})
            self.assertEqual(manifest["prepare_options"]["ple_mode"], "link")
            self.assertEqual(manifest["prepare_options"]["iq1s_as_iq1m"], True)
            self.assertEqual(manifest["prepare_options"]["mtp_experts"], "native")

            # Verify strata_server picks up STRATA_SPEC_COST=1 and mtp-rt
            bin_dir = _make_bin_dir(root, with_vision=False)
            layout = strata_server.resolve_layout(bin_dir=bin_dir, environ={})
            detected = strata_server.detect_family(out_dir, "qwen4", server_root=layout.server_root)
            srv_args = strata_server.build_parser().parse_args(["--bin-dir", str(bin_dir), "--model", str(out_dir)])
            cfg = strata_server.build_qwen4_config(srv_args, detected, layout)
            self.assertEqual(cfg["env"], {"STRATA_SPEC_COST": "1"})
            self.assertEqual(cfg["qwen4_mtp"], str((out_dir / "mtp-rt").resolve()))

            # --verify passes
            ok, errors = prep.verify_bundle(out_dir, check_sha256=True, out=io.StringIO())
            self.assertTrue(ok, errors)

    def test_draft_vocab_presets_and_none_option(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            s1 = _write_minimal_gguf(
                src / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                {"general.architecture": "qwen4exp"},
            )
            _touch(src / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", b"PLE")
            mtp = _touch(src / "mtp-Qwen4-35B-A3B-Q8_0.gguf", b"MTP")

            # 1) --draft-vocab en copies draft_vocab_en.bin
            out_en = root / "bundle-en"
            recorded: list[list[str]] = []
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_en = prep.main(
                    ["--gguf", str(s1), "--out", str(out_en), "--mtp-gguf", str(mtp), "--draft-vocab", "en"],
                    runner=_make_mock_runner(recorded),
                )
            self.assertEqual(rc_en, 0)
            want_en = (REPO_ROOT / "terminal" / "data" / "draft_vocab_en.bin").read_bytes()
            self.assertEqual((out_en / "mtp-rt" / "draft_vocab.bin").read_bytes(), want_en)
            m_en = json.loads((out_en / "qwen4-bundle.json").read_text(encoding="utf-8"))
            self.assertEqual(m_en["prepare_options"]["draft_vocab"], "en")
            self.assertIn("mtp-rt/draft_vocab.bin", m_en["files"])
            ok_en, errs_en = prep.verify_bundle(out_en, check_sha256=True, out=io.StringIO())
            self.assertTrue(ok_en, errs_en)

            # Deleting draft_vocab.bin when draft_vocab="en" causes verify_bundle to fail
            (out_en / "mtp-rt" / "draft_vocab.bin").unlink()
            ok_missing, errs_missing = prep.verify_bundle(out_en, check_sha256=False, out=io.StringIO())
            self.assertFalse(ok_missing)
            self.assertTrue(any("draft_vocab.bin" in e for e in errs_missing), errs_missing)

            # 2) --draft-vocab none skips copying draft_vocab.bin
            out_none = root / "bundle-none"
            dry_buf = io.StringIO()
            with redirect_stdout(dry_buf), redirect_stderr(io.StringIO()):
                rc_dry = prep.main(
                    ["--gguf", str(s1), "--out", str(out_none), "--mtp-gguf", str(mtp), "--draft-vocab", "none", "--dry-run"],
                )
            self.assertEqual(rc_dry, 0)
            self.assertNotIn("copy draft vocab", dry_buf.getvalue())

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_none = prep.main(
                    ["--gguf", str(s1), "--out", str(out_none), "--mtp-gguf", str(mtp), "--draft-vocab", "none"],
                    runner=_make_mock_runner(recorded),
                )
            self.assertEqual(rc_none, 0)
            self.assertFalse((out_none / "mtp-rt" / "draft_vocab.bin").exists())
            m_none = json.loads((out_none / "qwen4-bundle.json").read_text(encoding="utf-8"))
            self.assertEqual(m_none["prepare_options"]["draft_vocab"], "none")
            self.assertNotIn("mtp-rt/draft_vocab.bin", m_none["files"])
            ok_none, errs_none = prep.verify_bundle(out_none, check_sha256=True, out=io.StringIO())
            self.assertTrue(ok_none, errs_none)

    def test_mid_run_failure_rolls_back_partial_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            s1 = _write_minimal_gguf(
                src / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                {"general.architecture": "qwen4exp"},
            )
            _touch(src / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", b"PLE")
            mtp = _touch(src / "mtp-Qwen4-35B-A3B-Q8_0.gguf", b"MTP")

            base_runner = _make_mock_runner([])

            def fail_in_mtp(cmd, **kwargs):
                if Path(cmd[1]).name == "qwen4_mtp_rt.py":
                    out_dir = Path(cmd[cmd.index("--out") + 1])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / "dense.bin").write_bytes(b"PARTIAL_MTP")
                    return subprocess.CompletedProcess(cmd, 1)
                return base_runner(cmd, **kwargs)

            # Case A: newly created out_dir is removed completely on mid-run failure
            fresh_out = root / "fresh-failed"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_a = prep.main(
                    ["--gguf", str(s1), "--out", str(fresh_out), "--mtp-gguf", str(mtp)],
                    runner=fail_in_mtp,
                )
            self.assertEqual(rc_a, 2)
            self.assertFalse(fresh_out.exists(), "newly created out_dir must be removed on failure")

            # Case B: pre-existing out_dir (--force) cleans managed outputs while keeping unrelated files
            existing_out = root / "existing-failed"
            keep_file = _touch(existing_out / "keep.txt", b"do-not-delete")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_b = prep.main(
                    ["--gguf", str(s1), "--out", str(existing_out), "--mtp-gguf", str(mtp), "--force"],
                    runner=fail_in_mtp,
                )
            self.assertEqual(rc_b, 2)
            self.assertTrue(keep_file.is_file(), "unrelated files in pre-existing out_dir must survive rollback")
            for leftover in ("trunk40.gguf", "ple.gguf", "pack", "expert-profile-40x256.bin", "mtp-rt", "qwen4-bundle.json"):
                self.assertFalse((existing_out / leftover).exists(), f"{leftover} must be cleaned up on rollback")

            # Case C: qwen4_mtp_rt.py exits 0 but omits dense.txt / experts.txt -> rejected and rolled back
            def incomplete_mtp(cmd, **kwargs):
                if Path(cmd[1]).name == "qwen4_mtp_rt.py":
                    out_dir = Path(cmd[cmd.index("--out") + 1])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / "dense.bin").write_bytes(b"MTP_DENSE")
                    (out_dir / "experts.bin").write_bytes(b"MTP_EXPERTS")
                    return subprocess.CompletedProcess(cmd, 0)
                return base_runner(cmd, **kwargs)

            incomplete_out = root / "incomplete-mtp"
            err_c = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err_c):
                rc_c = prep.main(
                    ["--gguf", str(s1), "--out", str(incomplete_out), "--mtp-gguf", str(mtp)],
                    runner=incomplete_mtp,
                )
            self.assertEqual(rc_c, 2)
            self.assertIn("dense.txt", err_c.getvalue())
            self.assertIn("experts.txt", err_c.getvalue())
            self.assertFalse(incomplete_out.exists())

    def test_source_collision_rejected_and_unrelated_files_excluded(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) --out colliding with input trunk40.gguf is rejected
            same_dir = root / "same"
            trunk_src = _write_minimal_gguf(same_dir / "trunk40.gguf", {"general.architecture": "qwen4exp"})
            ple_src = _touch(same_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", b"PLE")

            err1 = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err1):
                rc1 = prep.main(["--gguf", str(trunk_src), "--out", str(same_dir), "--force"])
            self.assertEqual(rc1, 2)
            self.assertIn("collides", err1.getvalue())

            # Also rejected when --out/ple.gguf collides with --ple-gguf
            s1 = _write_minimal_gguf(root / "s1" / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", {"general.architecture": "qwen4exp"})
            ple_in_out = _touch(root / "out-ple" / "ple.gguf", b"PLE")
            err2 = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err2):
                rc2 = prep.main(["--gguf", str(s1), "--ple-gguf", str(ple_in_out), "--out", str(root / "out-ple"), "--force"])
            self.assertEqual(rc2, 2)
            self.assertIn("collides", err2.getvalue())

            # 2) Unrelated files in pre-existing --out (with --force) are excluded from manifest files
            out_dir = root / "preexisting-out"
            _touch(out_dir / "notes.txt", b"unrelated user note")
            _touch(out_dir / "misc" / "extra.bin", b"unrelated nested file")

            recorded: list[list[str]] = []
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc3 = prep.main(
                    ["--gguf", str(s1), "--ple-gguf", str(ple_src), "--out", str(out_dir), "--force"],
                    runner=_make_mock_runner(recorded),
                )
            self.assertEqual(rc3, 0)
            manifest = json.loads((out_dir / "qwen4-bundle.json").read_text(encoding="utf-8"))
            self.assertNotIn("notes.txt", manifest["files"])
            self.assertNotIn("misc/extra.bin", manifest["files"])
            self.assertIn("trunk40.gguf", manifest["files"])
            self.assertIn("pack/native_experts.txt", manifest["files"])
            ok, errors = prep.verify_bundle(out_dir, check_sha256=True, out=io.StringIO())
            self.assertTrue(ok, errors)

    def test_case_insensitive_quant_lookup_sets_spec_cost_env(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            s1 = _write_minimal_gguf(src / "custom-model-00001-of-00002.gguf", {"general.architecture": "qwen4exp"})
            _touch(src / "custom-model-00002-of-00002.gguf", b"PLE")
            out_dir = root / "out-lower-quant"

            args = prep.build_parser().parse_args([
                "--gguf", str(s1),
                "--out", str(out_dir),
                "--quant", "gsq-rco-iq2_s",
                "--dry-run",
            ])
            plan = prep.build_prepare_plan(args)
            self.assertEqual(plan.quant, "GSQ-RCO-IQ2_S")
            self.assertEqual(plan.run_env, {"STRATA_SPEC_COST": "1"})

            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = prep.main(
                    ["--gguf", str(s1), "--out", str(out_dir), "--quant", "gsq-rco-iq2_s"],
                    runner=_make_mock_runner([]),
                )
            self.assertEqual(rc, 0)
            manifest = json.loads((out_dir / "qwen4-bundle.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["quant"], "GSQ-RCO-IQ2_S")
            self.assertEqual(manifest["env"], {"STRATA_SPEC_COST": "1"})


class TestVerifyFailureModes(unittest.TestCase):
    def _build_valid_bundle(self, root: Path) -> Path:
        src = root / "src"
        s1 = _write_minimal_gguf(
            src / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            {"general.architecture": "qwen4exp"},
        )
        _touch(src / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", b"0123456789ABCDEF")
        mtp = _touch(src / "mtp-Qwen4-35B-A3B-Q8_0.gguf", b"MTP")
        out_dir = root / "bundle"
        recorded: list[list[str]] = []
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = prep.main(
                ["--gguf", str(s1), "--out", str(out_dir), "--mtp-gguf", str(mtp)],
                runner=_make_mock_runner(recorded),
            )
        self.assertEqual(rc, 0)
        return out_dir

    def test_verify_detects_same_size_tamper_via_sha256(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = self._build_valid_bundle(Path(td))
            ple = bundle / "ple.gguf"
            # Tamper with same byte length (16 bytes)
            ple.write_bytes(b"FEDCBA9876543210")

            # Full verify catches SHA-256 mismatch
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = prep.main(["--verify", str(bundle)])
            self.assertEqual(rc, 1)
            self.assertIn("SHA-256 mismatch", err.getvalue())

            # --verify --no-sha256 skips digest check and passes structural/size check
            out2, err2 = io.StringIO(), io.StringIO()
            with redirect_stdout(out2), redirect_stderr(err2):
                rc2 = prep.main(["--verify", str(bundle), "--no-sha256"])
            self.assertEqual(rc2, 0, err2.getvalue())

    def test_verify_detects_size_mismatch_and_missing_files(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = self._build_valid_bundle(Path(td))
            (bundle / "ple.gguf").write_bytes(b"SHORT")
            ok, errors = prep.verify_bundle(bundle, check_sha256=False, out=io.StringIO())
            self.assertFalse(ok)
            self.assertTrue(any("Size mismatch" in e for e in errors), errors)

            (bundle / "ple.gguf").unlink()
            ok2, errors2 = prep.verify_bundle(bundle, check_sha256=False, out=io.StringIO())
            self.assertFalse(ok2)
            self.assertTrue(any("Missing PLE GGUF" in e for e in errors2), errors2)

            (bundle / "mtp-rt" / "experts.bin").unlink()
            ok3, errors3 = prep.verify_bundle(bundle, check_sha256=False, out=io.StringIO())
            self.assertFalse(ok3)
            self.assertTrue(any("mtp-rt/experts.bin" in e for e in errors3), errors3)

    def test_verify_rejects_absolute_and_traversal_paths_in_manifest(self):
        bad_variants = [
            ("trunk", "/abs/path/trunk40.gguf"),
            ("ple_gguf", "C:\\models\\ple.gguf"),
            ("pack", "C:/models/pack"),
            ("tokenizer", "pack\\tokenizer"),
            ("expert_profile", "../outside/profile.bin"),
        ]
        for key, bad_val in bad_variants:
            with tempfile.TemporaryDirectory() as td:
                bundle = self._build_valid_bundle(Path(td))
                mpath = bundle / "qwen4-bundle.json"
                data = json.loads(mpath.read_text(encoding="utf-8"))
                data[key] = bad_val
                mpath.write_text(json.dumps(data, indent=2), encoding="utf-8")

                ok, errors = prep.verify_bundle(bundle, check_sha256=False, out=io.StringIO())
                self.assertFalse(ok, f"{key}={bad_val!r} must fail verification")
                self.assertTrue(
                    any("Absolute path" in e or "safe relative POSIX path" in e for e in errors),
                    f"{key}={bad_val!r} -> {errors}",
                )

    def test_verify_rejects_absolute_path_in_metadata_field(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = self._build_valid_bundle(Path(td))
            mpath = bundle / "qwen4-bundle.json"
            data = json.loads(mpath.read_text(encoding="utf-8"))
            data["source"]["shard1"] = "C:/Users/me/Qwen4-00001-of-00002.gguf"
            mpath.write_text(json.dumps(data, indent=2), encoding="utf-8")

            ok, errors = prep.verify_bundle(bundle, check_sha256=False, out=io.StringIO())
            self.assertFalse(ok)
            self.assertTrue(any("Absolute path" in e for e in errors), errors)

    def test_verify_rejects_invalid_schema_and_corrupt_trunk(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = self._build_valid_bundle(Path(td))
            mpath = bundle / "qwen4-bundle.json"

            # Bad schema_version
            data = json.loads(mpath.read_text(encoding="utf-8"))
            data["schema_version"] = 0
            mpath.write_text(json.dumps(data, indent=2), encoding="utf-8")
            ok, errors = prep.verify_bundle(bundle, check_sha256=False, out=io.StringIO())
            self.assertFalse(ok)
            self.assertTrue(any("schema_version" in e for e in errors), errors)

            # Non-GGUF magic in trunk40.gguf
            data["schema_version"] = 1
            mpath.write_text(json.dumps(data, indent=2), encoding="utf-8")
            trunk = bundle / "trunk40.gguf"
            orig = trunk.read_bytes()
            trunk.write_bytes(b"NOPE" + orig[4:])
            ok2, errors2 = prep.verify_bundle(bundle, check_sha256=False, out=io.StringIO())
            self.assertFalse(ok2)
            self.assertTrue(any("GGUF magic" in e for e in errors2), errors2)

            # Missing manifest
            mpath.unlink()
            ok3, errors3 = prep.verify_bundle(bundle, check_sha256=False, out=io.StringIO())
            self.assertFalse(ok3)
            self.assertTrue(any("Missing manifest" in e for e in errors3), errors3)

    def test_tool_failure_aborts_without_manifest_and_file_out_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s1 = _touch(root / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
            _touch(root / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")

            # Existing regular file at --out rejected even with --force
            file_out = _touch(root / "not-a-dir")
            out1, err1 = io.StringIO(), io.StringIO()
            with redirect_stdout(out1), redirect_stderr(err1):
                rc1 = prep.main(["--gguf", str(s1), "--out", str(file_out), "--force"])
            self.assertEqual(rc1, 2)
            self.assertIn("not a directory", err1.getvalue())

            # Tool subprocess failure aborts without writing qwen4-bundle.json
            out_dir = root / "failed-bundle"

            def failing_runner(cmd, **_kwargs):
                return subprocess.CompletedProcess(cmd, 1)

            out2, err2 = io.StringIO(), io.StringIO()
            with redirect_stdout(out2), redirect_stderr(err2):
                rc2 = prep.main(["--gguf", str(s1), "--out", str(out_dir)], runner=failing_runner)
            self.assertEqual(rc2, 2)
            self.assertIn("exit 1", err2.getvalue())
            self.assertFalse((out_dir / "qwen4-bundle.json").exists())

    def test_verify_rejects_bad_mtp_spec_bad_env_and_absolute_compat_bf16(self):
        # 1) Bad mtp_spec values
        for bad_spec in (1, 0, -2, "3", True):
            with tempfile.TemporaryDirectory() as td:
                bundle = self._build_valid_bundle(Path(td))
                mpath = bundle / "qwen4-bundle.json"
                data = json.loads(mpath.read_text(encoding="utf-8"))
                data["mtp_spec"] = bad_spec
                mpath.write_text(json.dumps(data, indent=2), encoding="utf-8")

                ok, errors = prep.verify_bundle(bundle, check_sha256=False, out=io.StringIO())
                self.assertFalse(ok, f"mtp_spec={bad_spec!r} should fail")
                self.assertTrue(any("mtp_spec" in e for e in errors), errors)

        # 2) Bad env values
        for bad_env in ("STRATA_SPEC_COST=1", ["STRATA_SPEC_COST"], {"STRATA_SPEC_COST": 1}, {"": "1"}):
            with tempfile.TemporaryDirectory() as td:
                bundle = self._build_valid_bundle(Path(td))
                mpath = bundle / "qwen4-bundle.json"
                data = json.loads(mpath.read_text(encoding="utf-8"))
                data["env"] = bad_env
                mpath.write_text(json.dumps(data, indent=2), encoding="utf-8")

                ok, errors = prep.verify_bundle(bundle, check_sha256=False, out=io.StringIO())
                self.assertFalse(ok, f"env={bad_env!r} should fail")
                self.assertTrue(any("env" in e for e in errors), errors)

        # 3) Absolute host path leaked into pack/compat-bf16.json
        for bad_src in ("/abs/path/trunk40.gguf", "C:\\models\\trunk40.gguf", "../trunk40.gguf"):
            with tempfile.TemporaryDirectory() as td:
                bundle = self._build_valid_bundle(Path(td))
                compat_path = bundle / "pack" / "compat-bf16.json"
                compat_data = json.loads(compat_path.read_text(encoding="utf-8"))
                compat_data["source"] = bad_src
                compat_path.write_text(json.dumps(compat_data, indent=2), encoding="utf-8")

                ok, errors = prep.verify_bundle(bundle, check_sha256=False, out=io.StringIO())
                self.assertFalse(ok, f"compat-bf16 source={bad_src!r} should fail")
                self.assertTrue(any("compat-bf16.json" in e for e in errors), errors)


if __name__ == "__main__":
    unittest.main()
