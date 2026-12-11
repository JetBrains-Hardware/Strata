"""Unit tests for tools/junie/strata_server.py."""
from __future__ import annotations

import http.client
import importlib.util
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import strata_server  # noqa: E402


def _write_minimal_gguf(path: Path, metadata: dict[str, str]) -> Path:
    """Write a minimal valid GGUF v3 file containing string metadata (no tensors)."""
    buf = bytearray()
    buf += struct.pack("<I", 0x46554747)  # "GGUF"
    buf += struct.pack("<IQQ", 3, 0, len(metadata))  # version=3, n_tensors=0, n_kv
    for key, val in metadata.items():
        kb = key.encode("utf-8")
        vb = val.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        buf += struct.pack("<I", 8)  # GGUF_META string type
        buf += struct.pack("<Q", len(vb)) + vb
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return path


def _touch(path: Path, content: bytes = b"") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def _make_bin_dir(root: Path, *, with_vision: bool = True, build_info: dict[str, Any] | None = None) -> Path:
    bin_dir = root / "runtime"
    bin_dir.mkdir(parents=True, exist_ok=True)
    ext = ".exe" if os.name == "nt" else ""
    _touch(bin_dir / f"strata-inkling{ext}", b"stub")
    _touch(bin_dir / f"strata{ext}", b"stub")
    if with_vision:
        _touch(bin_dir / f"strata-vision{ext}", b"stub")
    if build_info is not None:
        (bin_dir / "build-info.json").write_text(json.dumps(build_info), encoding="utf-8")
    return bin_dir


def _make_qwen4_bundle(
    root: Path,
    *,
    name: str = "qwen4-ud-q4_k_xl",
    with_manifest: bool = True,
    with_ple: bool = True,
    with_profile: bool = True,
    with_mtp: bool = True,
    with_mmproj: bool = True,
    manifest_extra: dict[str, Any] | None = None,
) -> Path:
    bundle = root / name
    bundle.mkdir(parents=True, exist_ok=True)
    trunk = _write_minimal_gguf(bundle / "trunk40.gguf", {"general.architecture": "qwen4exp"})
    pack = bundle / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    tok = pack / "tokenizer"
    tok.mkdir(parents=True, exist_ok=True)
    (tok / "vocab.json").write_text("{}", encoding="utf-8")

    ple = None
    if with_ple:
        ple = _touch(bundle / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", b"ple")
    profile = None
    if with_profile:
        profile = _touch(bundle / "expert-profile-40x256.bin", b"STRP")
    mtp = None
    if with_mtp:
        mtp = bundle / "mtp-rt"
        mtp.mkdir(parents=True, exist_ok=True)
        _touch(mtp / "dense.bin", b"mtp")
    mmproj = None
    if with_mmproj:
        mmproj = _touch(bundle / "mmproj-BF16.gguf", b"mmproj")

    if with_manifest:
        manifest: dict[str, Any] = {
            "family": "qwen4",
            "model_name": "qwen4-35b-a3b-ud-q4_k_xl",
            "trunk": trunk.name,
            "pack": "pack",
            "tokenizer": "pack/tokenizer",
        }
        if ple is not None:
            manifest["ple_gguf"] = ple.name
        if profile is not None:
            manifest["expert_profile"] = profile.name
        if mtp is not None:
            manifest["mtp_rt"] = mtp.name
        if mmproj is not None:
            manifest["mmproj"] = mmproj.name
        if manifest_extra:
            manifest.update(manifest_extra)
        (bundle / "qwen4-bundle.json").write_text(json.dumps(manifest), encoding="utf-8")
    return bundle


class TestLayoutResolution(unittest.TestCase):
    def test_windows_wmi_guard(self):
        if sys.platform == "win32":
            self.assertIsNone(sys.modules.get("_wmi"))

    def test_packaged_layout(self):
        with tempfile.TemporaryDirectory() as td:
            rt = Path(td) / "strata-runtime"
            srv = rt / "server"
            (srv / "serve").mkdir(parents=True)
            (srv / "strata_control").mkdir(parents=True)
            (srv / "tools").mkdir(parents=True)
            script = _touch(srv / "strata_server.py", b"# stub")
            build_info = _touch(rt / "build-info.json", b'{"version": "0.2.29"}')

            layout = strata_server.resolve_layout(script_path=script, environ={})
            self.assertEqual(layout.mode, "packaged")
            self.assertEqual(layout.server_root, srv.resolve())
            self.assertEqual(layout.bin_dir, rt.resolve())
            self.assertEqual(layout.build_info_path, build_info.resolve())

    def test_packaged_layout_bin_dir_override(self):
        with tempfile.TemporaryDirectory() as td:
            rt = Path(td) / "strata-runtime"
            srv = rt / "server"
            (srv / "serve").mkdir(parents=True)
            script = _touch(srv / "strata_server.py", b"# stub")
            custom_bin = Path(td) / "custom-bins"
            custom_bin.mkdir()
            custom_info = _touch(custom_bin / "build-info.json", b'{"version": "custom"}')

            layout = strata_server.resolve_layout(script_path=script, bin_dir=custom_bin, environ={})
            self.assertEqual(layout.mode, "packaged")
            self.assertEqual(layout.server_root, srv.resolve())
            self.assertEqual(layout.bin_dir, custom_bin.resolve())
            self.assertEqual(layout.build_info_path, custom_info.resolve())

    def test_source_layout_and_overrides(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "Strata"
            (repo / "terminal" / "serve").mkdir(parents=True)
            (repo / "engine" / "build").mkdir(parents=True)
            script = _touch(repo / "tools" / "junie" / "strata_server.py", b"# stub")

            layout = strata_server.resolve_layout(script_path=script, environ={})
            self.assertEqual(layout.mode, "source")
            self.assertEqual(layout.server_root, (repo / "terminal").resolve())
            self.assertEqual(layout.bin_dir, (repo / "engine" / "build").resolve())

            env_bin = Path(td) / "env-bins"
            env_bin.mkdir()
            layout_env = strata_server.resolve_layout(
                script_path=script,
                environ={"STRATA_BIN_DIR": str(env_bin)},
            )
            self.assertEqual(layout_env.bin_dir, env_bin.resolve())

            cli_bin = Path(td) / "cli-bins"
            cli_bin.mkdir()
            layout_cli = strata_server.resolve_layout(
                script_path=script,
                bin_dir=cli_bin,
                environ={"STRATA_BIN_DIR": str(env_bin)},
            )
            self.assertEqual(layout_cli.bin_dir, cli_bin.resolve())

    def test_real_repo_layout(self):
        layout = strata_server.resolve_layout(environ={})
        self.assertEqual(layout.mode, "source")
        self.assertEqual(layout.server_root, (REPO_ROOT / "terminal").resolve())


class TestVersionCheck(unittest.TestCase):
    def test_version_pass_with_stub_binaries(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = _make_bin_dir(
                root,
                with_vision=True,
                build_info={"version": "0.2.29", "engine_version": "0.1.74", "backend": "cuda"},
            )
            calls: list[list[str]] = []

            def fake_runner(cmd, **kwargs):
                calls.append(list(cmd))
                path_var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
                self.assertIn(str(bin_dir.resolve()), kwargs["env"][path_var])
                if "--version" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="strata-inkling 0.1.74\n", stderr="")
                if "--geometry" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="q4_lite\n", stderr="")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = strata_server.main(
                    ["--version", "--bin-dir", str(bin_dir)],
                    runner=fake_runner,
                    environ={},
                )
            self.assertEqual(rc, 0, err.getvalue())
            self.assertEqual(len(calls), 2)
            self.assertIn("0.2.29", out.getvalue())
            self.assertIn("strata-inkling 0.1.74", out.getvalue())
            self.assertIn("q4_lite", out.getvalue())
            self.assertEqual(err.getvalue(), "")

    def test_version_skip_engine_check(self):
        with tempfile.TemporaryDirectory() as td:
            empty_bin = Path(td) / "empty"
            empty_bin.mkdir()
            (empty_bin / "build-info.json").write_text('{"version": "0.2.29-test"}', encoding="utf-8")

            def fail_if_called(*_a, **_kw):
                raise AssertionError("runner should not be called with --skip-engine-check")

            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = strata_server.main(
                    ["--version", "--skip-engine-check", "--bin-dir", str(empty_bin)],
                    runner=fail_if_called,
                    environ={},
                )
            self.assertEqual(rc, 0)
            self.assertIn("0.2.29-test", out.getvalue())

    def test_version_fails_on_wrong_geometry(self):
        with tempfile.TemporaryDirectory() as td:
            bin_dir = _make_bin_dir(Path(td))

            def fake_runner(cmd, **_kwargs):
                if "--version" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="strata-inkling 0.1.74\n", stderr="")
                return subprocess.CompletedProcess(cmd, 0, stdout="flash_next\n", stderr="")

            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = strata_server.main(
                    ["--version", "--bin-dir", str(bin_dir)],
                    runner=fake_runner,
                    environ={},
                )
            self.assertNotEqual(rc, 0)
            self.assertIn("flash_next", err.getvalue())
            self.assertIn("q4_lite", err.getvalue())

    def test_version_fails_on_missing_or_crashing_binaries(self):
        with tempfile.TemporaryDirectory() as td:
            empty_bin = Path(td) / "empty"
            empty_bin.mkdir()
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = strata_server.main(["--version", "--bin-dir", str(empty_bin)], environ={})
            self.assertNotEqual(rc, 0)
            self.assertIn("missing strata-inkling", err.getvalue())
            self.assertIn("missing strata binary", err.getvalue())

            bin_dir = _make_bin_dir(Path(td))

            def failing_runner(cmd, **_kwargs):
                if "--version" in cmd:
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="missing cudart64_12.dll")
                return subprocess.CompletedProcess(cmd, 0, stdout="q4_lite\n", stderr="")

            out2, err2 = io.StringIO(), io.StringIO()
            with redirect_stdout(out2), redirect_stderr(err2):
                rc2 = strata_server.main(
                    ["--version", "--bin-dir", str(bin_dir)],
                    runner=failing_runner,
                    environ={},
                )
            self.assertNotEqual(rc2, 0)
            self.assertIn("missing cudart64_12.dll", err2.getvalue())


class TestFamilyDetection(unittest.TestCase):
    def setUp(self):
        self.server_root = (REPO_ROOT / "terminal").resolve()

    def test_detect_inkling_by_gguf_header(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_minimal_gguf(Path(td) / "generic_model.gguf", {"general.architecture": "inkling2_loop"})
            detected = strata_server.detect_family(p, "auto", server_root=self.server_root)
            self.assertEqual(detected.family, "inkling")
            self.assertEqual(detected.model_path, p.resolve())

            p2 = _write_minimal_gguf(Path(td) / "generic_model2.gguf", {"general.architecture": "inkling2"})
            detected2 = strata_server.detect_family(p2, "auto", server_root=self.server_root)
            self.assertEqual(detected2.family, "inkling")

    def test_detect_inkling_by_filename_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            p = _touch(Path(td) / "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf", b"not-a-real-gguf")
            detected = strata_server.detect_family(p, "auto", server_root=self.server_root)
            self.assertEqual(detected.family, "inkling")

    def test_detect_qwen4_bundle_with_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = _make_qwen4_bundle(Path(td), with_manifest=True)
            detected = strata_server.detect_family(bundle, "auto", server_root=self.server_root)
            self.assertEqual(detected.family, "qwen4")
            self.assertEqual(detected.bundle_dir, bundle.resolve())
            self.assertIsNotNone(detected.manifest)

    def test_detect_qwen4_bundle_without_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = _make_qwen4_bundle(Path(td), with_manifest=False)
            detected = strata_server.detect_family(bundle, "auto", server_root=self.server_root)
            self.assertEqual(detected.family, "qwen4")
            self.assertEqual(detected.bundle_dir, bundle.resolve())
            self.assertIsNone(detected.manifest)

    def test_detect_qwen4_from_trunk40_path(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = _make_qwen4_bundle(Path(td), with_manifest=False)
            trunk = bundle / "trunk40.gguf"
            detected = strata_server.detect_family(trunk, "auto", server_root=self.server_root)
            self.assertEqual(detected.family, "qwen4")
            self.assertEqual(detected.bundle_dir, bundle.resolve())
            self.assertEqual(detected.trunk_path, trunk.resolve())

    def test_reject_raw_unprepared_qwen4_gguf(self):
        with tempfile.TemporaryDirectory() as td:
            raw_gguf = _write_minimal_gguf(
                Path(td) / "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
                {"general.architecture": "qwen4exp"},
            )
            with self.assertRaises(strata_server.ConfigError) as ctx:
                strata_server.detect_family(raw_gguf, "auto", server_root=self.server_root)
            self.assertIn("tools/junie/prepare_qwen4_gguf.py", str(ctx.exception))

            # Also rejected if passed as a directory containing raw Qwen4 GGUF
            with self.assertRaises(strata_server.ConfigError) as ctx2:
                strata_server.detect_family(Path(td), "auto", server_root=self.server_root)
            self.assertIn("tools/junie/prepare_qwen4_gguf.py", str(ctx2.exception))

            # Also rejected with explicit --family qwen4
            with self.assertRaises(strata_server.ConfigError) as ctx3:
                strata_server.detect_family(raw_gguf, "qwen4", server_root=self.server_root)
            self.assertIn("tools/junie/prepare_qwen4_gguf.py", str(ctx3.exception))

    def test_family_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = _make_qwen4_bundle(Path(td))
            with self.assertRaises(strata_server.ConfigError):
                strata_server.detect_family(bundle, "inkling", server_root=self.server_root)

            ink = _write_minimal_gguf(Path(td) / "ink.gguf", {"general.architecture": "inkling2_loop"})
            with self.assertRaises(strata_server.ConfigError):
                strata_server.detect_family(ink, "qwen4", server_root=self.server_root)


class TestInklingConfigSynthesis(unittest.TestCase):
    def _run_print_config(self, argv: list[str], environ: dict[str, str] | None = None) -> dict[str, Any]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = strata_server.main([*argv, "--print-config"], environ=environ if environ is not None else {})
        self.assertEqual(rc, 0, err.getvalue())
        return json.loads(out.getvalue())

    def test_inkling_full_flags_and_real_strata_compat(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = _make_bin_dir(root)
            model = _write_minimal_gguf(root / "models" / "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf", {"general.architecture": "inkling2_loop"})
            vision = _touch(root / "models" / "Inkling-2-Mini-Vision-v2.strata", b"vision")
            draft = _touch(root / "models" / "dflash2.safetensors", b"df2")
            tok = root / "tok"
            tok.mkdir()
            (tok / "vocab.json").write_text("{}", encoding="utf-8")
            slots = root / "slots"

            cfg = self._run_print_config(
                [
                    "--bin-dir", str(bin_dir),
                    "--model", str(model),
                    "--ctx-size", "65536",
                    "--kv-cache", "q8_0",
                    "--parallel", "4",
                    "--reasoning", "off",
                    "--drafting", "on",
                    "--draft-model", str(draft),
                    "--tokenizer", str(tok),
                    "--alias", "my-inkling",
                    "--gpu", "0",
                    "--slot-save-path", str(slots),
                    "--extra-engine-arg=--fast-kernels",
                    "--extra-engine-arg=--kv-prealloc",
                ]
            )

            self.assertEqual(cfg["arch"], "inkling2_loop")
            self.assertEqual(cfg["model_name"], "my-inkling")
            self.assertEqual(cfg["tokenizer"], str(tok.resolve()))
            self.assertEqual(cfg["parallel"], 4)
            self.assertEqual(cfg["gpu"], 0)
            self.assertEqual(cfg["reasoning_effort"], "none")
            self.assertEqual(cfg["drafting"], "dflash2")
            self.assertEqual(cfg["env"]["STRATA_INK_DFLASH2"], str(draft.resolve()))
            self.assertEqual(cfg["slot_save_path"], str(slots.resolve()))
            self.assertIn("--native", cfg["args"])
            self.assertIn(str(model.resolve()), cfg["args"])
            self.assertIn("--max-context", cfg["args"])
            self.assertIn("65536", cfg["args"])
            self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "k8v8")
            self.assertEqual(cfg["args"][cfg["args"].index("--parallel") + 1], "4")
            self.assertEqual(cfg["args"][cfg["args"].index("--draft") + 1], "on")
            self.assertEqual(cfg["args"][cfg["args"].index("--vision") + 1], str(vision.resolve()))
            self.assertIn("--fast-kernels", cfg["args"])
            self.assertIn("--kv-prealloc", cfg["args"])

            # Verify compatibility with real Strata serve modules
            strata_server.ensure_import_paths(REPO_ROOT / "terminal")
            from serve import inkling_kind
            from serve.server_parts import http_api
            from strata_control import offline

            self.assertTrue(inkling_kind.is_inkling(cfg))
            self.assertEqual(http_api.clean_shared_defaults({"reasoning_effort": cfg["reasoning_effort"]}), {"reasoning_effort": "none"})
            self.assertEqual(offline.ensure_strictly_offline(cfg), [])

    def test_inkling_kv_mappings(self):
        expected = {
            "auto": "auto",
            "kvq": "kvq",
            "fp16": "fp16",
            "f16": "fp16",
            "bf16": "fp16",
            "fp8": "fp8",
            "fp8_e4m3": "fp8",
            "k8v8": "k8v8",
            "int8": "k8v8",
            "q8_0": "k8v8",
            "k8v4": "k8v4",
            "q4_0": "k8v4",
        }
        for raw, mapped in expected.items():
            self.assertEqual(strata_server.map_kv_cache(raw, "inkling"), mapped, raw)
        with self.assertRaises(strata_server.ConfigError):
            strata_server.map_kv_cache("not_a_kv", "inkling")

    def test_inkling_drafting_reasoning_and_no_vision(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = _make_bin_dir(root)
            model = _write_minimal_gguf(root / "Inkling-2-Mini.gguf", {"general.architecture": "inkling2_loop"})
            _touch(root / "Inkling-2-Mini-Vision-v2.strata", b"vision")

            # Auto drafting without sidecar -> off; --no-vision -> no --vision; --reasoning on -> high
            cfg = self._run_print_config(
                [
                    "--bin-dir", str(bin_dir),
                    "--model", str(model),
                    "--no-vision",
                    "--reasoning", "on",
                ]
            )
            self.assertEqual(cfg["drafting"], "off")
            self.assertEqual(cfg["args"][cfg["args"].index("--draft") + 1], "off")
            self.assertNotIn("--vision", cfg["args"])
            self.assertIs(cfg["ui_vision_enabled"], False)
            self.assertEqual(cfg["reasoning_effort"], "high")

            # Auto drafting with dflash2.safetensors beside model -> auto
            _touch(root / "dflash2.safetensors", b"df2")
            cfg2 = self._run_print_config(["--bin-dir", str(bin_dir), "--model", str(model)])
            self.assertEqual(cfg2["drafting"], "auto")
            self.assertEqual(cfg2["args"][cfg2["args"].index("--draft") + 1], "auto")

            # Explicit --drafting off overrides sidecar
            cfg3 = self._run_print_config(["--bin-dir", str(bin_dir), "--model", str(model), "--drafting", "off"])
            self.assertEqual(cfg3["drafting"], "off")
            self.assertEqual(cfg3["args"][cfg3["args"].index("--draft") + 1], "off")

    def test_inkling_explicit_kvq_and_tuning_flags(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = _make_bin_dir(root)
            model = _write_minimal_gguf(root / "Inkling-2-Mini.gguf", {"general.architecture": "inkling2_loop"})
            cfg = self._run_print_config(
                [
                    "--bin-dir", str(bin_dir),
                    "--model", str(model),
                    "--kv-cache", "kvq",
                    "--chunk", "2048",
                    "--vram-reserve-mib", "1024",
                    "--kvq-rcap", "8192",
                    "--kvq-lead2", "off",
                    "--kvq-score-m", "4",
                    "--kvq-phase-sep", "off",
                    "--kvq-exact", "on",
                    "--kvq-prof", "on",
                    "--dspark-kv-cap", "8192",
                    "--emulate-vram-mib", "16303",
                    "--tier-shadow-mb", "1024",
                    "--tier-bg-d2h", "6",
                ]
            )
            args = cfg["args"]
            for flag, val in (
                ("--kv", "kvq"),
                ("--chunk", "2048"),
                ("--vram-reserve-mib", "1024"),
                ("--kvq-rcap", "8192"),
                ("--kvq-lead2", "off"),
                ("--kvq-score-m", "4"),
                ("--kvq-phase-sep", "off"),
                ("--kvq-exact", "on"),
                ("--kvq-prof", "on"),
                ("--dspark-kv-cap", "8192"),
                ("--emulate-vram-mib", "16303"),
                ("--tier-shadow-mb", "1024"),
                ("--tier-bg-d2h", "6"),
            ):
                self.assertIn(flag, args)
                self.assertEqual(args[args.index(flag) + 1], val)

            # Qwen4-only flags must be rejected cleanly on Inkling
            with self.assertRaises(strata_server.ConfigError):
                strata_server.build_inkling_config(
                    strata_server.build_parser().parse_args(["--model", str(model), "--kv-resident", "16384"]),
                    strata_server.DetectedModel(family="inkling", model_path=model),
                    strata_server.resolve_layout(bin_dir=bin_dir),
                )

            # Explicit --draft-model pointing to dspark GGUF
            dspark = _touch(root / "dspark-Inkling-2-Mini-Q8_0.gguf", b"dspark")
            cfg4 = self._run_print_config(
                ["--bin-dir", str(bin_dir), "--model", str(model), "--draft-model", str(dspark)]
            )
            self.assertEqual(cfg4["drafting"], "dspark")
            self.assertEqual(cfg4["env"]["STRATA_INK_DRAFTER"], "dspark")
            self.assertEqual(cfg4["args"][cfg4["args"].index("--dspark") + 1], str(dspark.resolve()))
            self.assertEqual(cfg4["args"][cfg4["args"].index("--draft") + 1], "dspark")


class TestQwen4ConfigSynthesis(unittest.TestCase):
    def _run_print_config(self, argv: list[str]) -> dict[str, Any]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = strata_server.main([*argv, "--print-config"], environ={})
        self.assertEqual(rc, 0, err.getvalue())
        return json.loads(out.getvalue())

    def test_qwen4_with_mtp_and_vision_and_real_strata_compat(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = _make_bin_dir(root, with_vision=True)
            bundle = _make_qwen4_bundle(
                root,
                with_manifest=True,
                with_mtp=True,
                with_mmproj=True,
                manifest_extra={"mtp_spec": 4, "env": {"STRATA_SPEC_COST": "1"}},
            )

            cfg = self._run_print_config(
                [
                    "--bin-dir", str(bin_dir),
                    "--model", str(bundle),
                    "--ctx-size", "32768",
                    "--kv-cache", "q4_0",
                    "--reasoning", "off",
                    "--drafting", "on",
                    "--alias", "qwen4-local",
                ]
            )

            self.assertEqual(cfg["arch"], "qwen4exp_q4_lite")
            self.assertEqual(cfg["model_name"], "qwen4-local")
            self.assertEqual(cfg["drafting"], "off")
            self.assertEqual(cfg["qwen4_mtp"], str((bundle / "mtp-rt").resolve()))
            self.assertEqual(cfg["qwen4_mtp_mode"], "on")
            self.assertEqual(cfg["qwen4_mtp_spec"], 4)
            self.assertEqual(cfg["env"]["STRATA_SPEC_COST"], "1")
            self.assertEqual(cfg["reasoning_effort"], "none")
            self.assertEqual(cfg["effort"], "off")
            self.assertEqual(cfg["thinking"], "off")

            args = cfg["args"]
            self.assertEqual(args[args.index("--pack") + 1], str((bundle / "pack").resolve()))
            self.assertEqual(args[args.index("--native") + 1], str((bundle / "trunk40.gguf").resolve()))
            self.assertEqual(args[args.index("--native-dense-gguf") + 1], str((bundle / "trunk40.gguf").resolve()))
            self.assertEqual(args[args.index("--ple-gguf") + 1], str((bundle / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf").resolve()))
            self.assertEqual(args[args.index("--expert-profile") + 1], str((bundle / "expert-profile-40x256.bin").resolve()))
            self.assertEqual(args[args.index("--expert-cache") + 1], "auto")
            self.assertEqual(args[args.index("--prefill") + 1], "4096")
            self.assertEqual(args[args.index("--kv") + 1], "q4_0")
            self.assertEqual(args[args.index("--max-context") + 1], "32768")
            self.assertIn("--vision", args)
            # Bare --vision switch (next item is --spec, not a file path)
            self.assertEqual(args[args.index("--vision") + 1], "--spec")
            self.assertEqual(cfg["vision"]["mmproj"], str((bundle / "mmproj-BF16.gguf").resolve()))
            self.assertEqual(cfg["vision"]["model"], str((bundle / "trunk40.gguf").resolve()))
            self.assertIs(cfg["vision"]["gpu"], False)
            self.assertTrue(Path(cfg["vision"]["exe"]).name.startswith("strata-vision"))

            # Verify compatibility with real Strata serve modules
            strata_server.ensure_import_paths(REPO_ROOT / "terminal")
            from serve import qwen4_kind
            from serve.server_parts import http_api
            from strata_control import offline

            self.assertTrue(qwen4_kind.is_qwen4(cfg))
            self.assertFalse(qwen4_kind.is_strata_build(cfg))
            self.assertEqual(http_api.clean_shared_defaults({"reasoning_effort": cfg["reasoning_effort"]}, qwen4=True), {"reasoning_effort": "none"})
            self.assertEqual(offline.ensure_strictly_offline(cfg), [])
            expanded = qwen4_kind.extra_args(cfg, cfg["args"], exe=None, announce=False)
            self.assertEqual(expanded[expanded.index("--mtp") + 1], str((bundle / "mtp-rt").resolve()))
            self.assertEqual(expanded[expanded.index("--spec") + 1], "4")
            self.assertEqual(expanded[expanded.index("--spec-min-p") + 1], "0.5")
            self.assertIn("--vision", expanded)

    def test_qwen4_without_mtp_and_without_vision(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = _make_bin_dir(root, with_vision=False)
            bundle = _make_qwen4_bundle(
                root,
                name="qwen4-35b-a3b",  # intentionally bare family name to test anti-collision guard
                with_manifest=False,
                with_mtp=False,
                with_mmproj=True,
            )

            cfg = self._run_print_config(
                [
                    "--bin-dir", str(bin_dir),
                    "--model", str(bundle),
                    "--reasoning", "on",
                ]
            )
            # Without strata-vision binary, vision must be omitted
            self.assertNotIn("vision", cfg)
            self.assertNotIn("--vision", cfg["args"])
            # Without mtp-rt, qwen4_mtp is omitted and --spec 2 stays
            self.assertNotIn("qwen4_mtp", cfg)
            self.assertEqual(cfg["args"][cfg["args"].index("--spec") + 1], "2")
            # Default KV for Qwen4 is int8
            self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "int8")
            # Reasoning on -> high
            self.assertEqual(cfg["reasoning_effort"], "high")
            self.assertEqual(cfg["effort"], "high")
            # Bare "qwen4-35b-a3b" bundle dir name must not collide with .strata tier name
            self.assertNotEqual(cfg["model_name"], "qwen4-35b-a3b")

            strata_server.ensure_import_paths(REPO_ROOT / "terminal")
            from serve import qwen4_kind
            self.assertFalse(qwen4_kind.is_strata_build(cfg))

    def test_qwen4_no_vision_and_drafting_off(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = _make_bin_dir(root, with_vision=True)
            bundle = _make_qwen4_bundle(root, with_mtp=True, with_mmproj=True)

            cfg = self._run_print_config(
                [
                    "--bin-dir", str(bin_dir),
                    "--model", str(bundle),
                    "--no-vision",
                    "--drafting", "off",
                ]
            )
            self.assertNotIn("vision", cfg)
            self.assertNotIn("--vision", cfg["args"])
            self.assertIs(cfg["ui_vision_enabled"], False)
            self.assertNotIn("qwen4_mtp", cfg)
            self.assertIs(cfg["mtp"], False)
            self.assertEqual(cfg["qwen4_mtp_mode"], "off")

    def test_qwen4_kv_mappings(self):
        expected = {
            "auto": "int8",
            "fp16": "fp16",
            "f16": "fp16",
            "bf16": "fp16",
            "int8": "int8",
            "q8_0": "int8",
            "k8v8": "int8",
            "fp8": "fp8",
            "fp8_e4m3": "fp8",
            "k8v4": "k8v4",
            "q4_0": "q4_0",
            "q4": "q4_0",
        }
        for raw, mapped in expected.items():
            self.assertEqual(strata_server.map_kv_cache(raw, "qwen4"), mapped, raw)
        with self.assertRaises(strata_server.ConfigError):
            strata_server.map_kv_cache("bogus", "qwen4")

    def test_qwen4_explicit_kv_stream_and_early_pf_flags(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = _make_bin_dir(root)
            bundle = _make_qwen4_bundle(root)
            cfg = self._run_print_config(
                [
                    "--bin-dir", str(bin_dir),
                    "--model", str(bundle),
                    "--vram-reserve-mib", "16735",
                    "--kv-resident", "16384",
                    "--kv-early-pf", "on",
                    "--kv-early-lead", "2",
                    "--kv-early-max-miss", "1024",
                    "--kv-early-rows", "2",
                    "--kv-early-hc", "off",
                    "--resident-experts",
                    "--exchange-rotate", "on",
                    "--resident-shadow-mb", "1024",
                    "--shadow-bg-d2h", "32",
                    "--ple-io", "direct",
                    "--adapt-every", "1",
                    "--adapt-decay", "0.85",
                    "--adapt-nowait", "on",
                ]
            )
            args = cfg["args"]
            self.assertIn("--resident-experts", args)
            for flag, val in (
                ("--vram-reserve-mib", "16735"),
                ("--kv-resident", "16384"),
                ("--kv-early-pf", "on"),
                ("--kv-early-lead", "2"),
                ("--kv-early-max-miss", "1024"),
                ("--kv-early-rows", "2"),
                ("--kv-early-hc", "off"),
                ("--exchange-rotate", "on"),
                ("--resident-shadow-mb", "1024"),
                ("--shadow-bg-d2h", "32"),
                ("--ple-io", "direct"),
                ("--adapt-every", "1"),
                ("--adapt-decay", "0.85"),
                ("--adapt-nowait", "on"),
            ):
                self.assertIn(flag, args)
                self.assertEqual(args[args.index(flag) + 1], val)
            self.assertEqual(args.count("--vram-reserve-mib"), 1)

            # Inkling-only flags must be rejected cleanly on Qwen4
            with self.assertRaises(strata_server.ConfigError):
                strata_server.build_qwen4_config(
                    strata_server.build_parser().parse_args(["--model", str(bundle), "--kvq-rcap", "4096"]),
                    strata_server.DetectedModel(family="qwen4", model_path=bundle, bundle_dir=bundle),
                    strata_server.resolve_layout(bin_dir=bin_dir),
                )

    def test_qwen4_dflash2_pack_drafting(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = _make_bin_dir(root)
            bundle = _make_qwen4_bundle(root)
            df2 = bundle / "qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack"
            df2.write_bytes(b"DF2P")
            cfg = self._run_print_config(
                [
                    "--bin-dir", str(bin_dir),
                    "--model", str(bundle),
                    "--draft-model", str(df2),
                    "--draft-vocab", "en",
                    "--spec", "8",
                ]
            )
            self.assertEqual(cfg["drafting"], "dflash2")
            self.assertEqual(cfg["dflash2"]["pack"], str(df2.resolve()))
            self.assertEqual(cfg["dflash2"]["tap"], "block-input")
            # Must not emit mtp=False / qwen4_mtp_mode="off", which cause qwen4_kind.draft_layer_off()
            # to strip all --draft dflash2 flags back to plain --spec 2.
            self.assertNotIn("mtp", cfg)
            self.assertNotIn("qwen4_mtp_mode", cfg)
            args = cfg["args"]
            for flag, val in (
                ("--draft", "dflash2"),
                ("--draft-model", str(df2.resolve())),
                ("--draft-tap", "block-input"),
                ("--draft-fallback", "none"),
                ("--spec", "8"),
                ("--draft-conf", "0.35"),
            ):
                self.assertIn(flag, args)
                self.assertEqual(args[args.index(flag) + 1], val)
            self.assertIn("--mtp-draft-vocab", args)
            self.assertTrue(args[args.index("--mtp-draft-vocab") + 1].endswith("draft_vocab_en.bin"))

            # Verify DFlash2 flags survive serve/qwen4_kind.py (draft_layer_off + extra_args) intact.
            strata_server.ensure_import_paths(REPO_ROOT / "terminal")
            from serve import qwen4_kind
            self.assertFalse(qwen4_kind.draft_layer_off(cfg))
            resolved = qwen4_kind.extra_args(cfg, cfg["args"], announce=False)
            for flag, val in (
                ("--draft", "dflash2"),
                ("--draft-model", str(df2.resolve())),
                ("--draft-tap", "block-input"),
                ("--draft-fallback", "none"),
                ("--spec", "8"),
                ("--draft-conf", "0.35"),
            ):
                self.assertIn(flag, resolved)
                self.assertEqual(resolved[resolved.index(flag) + 1], val)
            self.assertIn("--mtp-draft-vocab", resolved)

    def test_qwen4_missing_ple_errors_clearly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = _make_bin_dir(root)
            bundle = _make_qwen4_bundle(root, with_manifest=False, with_ple=False)
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = strata_server.main(["--bin-dir", str(bin_dir), "--model", str(bundle), "--print-config"], environ={})
            self.assertEqual(rc, 2)
            self.assertIn("--ple-gguf", err.getvalue())

    def test_qwen4_reserved_alias_uses_aliases_and_passes_real_engine_args(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = _make_bin_dir(root, with_vision=True)
            bundle = _make_qwen4_bundle(root, with_manifest=True, with_mtp=True, with_mmproj=True)

            for reserved in ("qwen4-35b-a3b", "Qwen4-35B-A3B-Compact"):
                cfg = self._run_print_config(
                    [
                        "--bin-dir", str(bin_dir),
                        "--model", str(bundle),
                        "--alias", reserved,
                    ]
                )
                self.assertEqual(cfg["model_name"], "qwen4-35b-a3b-gguf")
                self.assertEqual(cfg["aliases"], [reserved])

                strata_server.ensure_import_paths(REPO_ROOT / "terminal")
                from serve import qwen4_kind

                self.assertTrue(qwen4_kind.is_qwen4(cfg))
                self.assertFalse(qwen4_kind.is_strata_build(cfg))

                try:
                    from serve import server as serve_server
                except ModuleNotFoundError:
                    final_args = qwen4_kind.extra_args(cfg, cfg["args"], exe=None, announce=False)
                else:
                    final_args = serve_server.engine_args(cfg, announce=False)

                self.assertEqual(final_args[final_args.index("--pack") + 1], str((bundle / "pack").resolve()))
                self.assertEqual(final_args[final_args.index("--native") + 1], str((bundle / "trunk40.gguf").resolve()))
                self.assertEqual(final_args[final_args.index("--native-dense-gguf") + 1], str((bundle / "trunk40.gguf").resolve()))
                self.assertEqual(
                    final_args[final_args.index("--ple-gguf") + 1],
                    str((bundle / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf").resolve()),
                )


class TestServerForwardingAndCleanup(unittest.TestCase):
    def test_synthesized_launch_forwards_argv_and_cleans_temp_config(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = _make_bin_dir(root)
            model = _write_minimal_gguf(root / "Inkling-2-Mini.gguf", {"general.architecture": "inkling2_loop"})
            slots = root / "slots"
            captured: dict[str, Any] = {}

            def fake_server_main(argv: list[str]) -> int:
                captured["argv"] = list(argv)
                cfg_path = Path(argv[argv.index("--config") + 1])
                captured["cfg_path"] = cfg_path
                captured["exists_during"] = cfg_path.is_file()
                captured["cfg_json"] = json.loads(cfg_path.read_text(encoding="utf-8"))
                return 0

            rc = strata_server.main(
                [
                    "--bin-dir", str(bin_dir),
                    "--model", str(model),
                    "--host", "0.0.0.0",
                    "--port", "19999",
                    "--gpu", "0,1",
                    "--parallel", "2",
                    "--slot-save-path", str(slots),
                ],
                server_main=fake_server_main,
                environ={"STRATA_API_KEY": "env-secret-key"},
            )
            self.assertEqual(rc, 0)
            self.assertTrue(captured["exists_during"])
            self.assertFalse(captured["cfg_path"].exists(), "temp config must be deleted after serve.server returns")
            argv = captured["argv"]
            self.assertEqual(argv[:2], ["--engine", "strata"])
            self.assertEqual(argv[argv.index("--host") + 1], "0.0.0.0")
            self.assertEqual(argv[argv.index("--port") + 1], "19999")
            self.assertIn("--offline", argv)
            self.assertEqual(argv[argv.index("--api-key") + 1], "env-secret-key")
            self.assertEqual(argv[argv.index("--slot-save-path") + 1], str(slots))
            self.assertEqual(argv[argv.index("--gpu") + 1], "0,1")
            self.assertEqual(argv[argv.index("--parallel") + 1], "2")
            self.assertEqual(captured["cfg_json"]["arch"], "inkling2_loop")

    def test_temp_config_cleaned_up_on_exception(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = _make_bin_dir(root)
            model = _write_minimal_gguf(root / "Inkling-2-Mini.gguf", {"general.architecture": "inkling2_loop"})
            seen_path: list[Path] = []

            def crashing_server_main(argv: list[str]) -> int:
                p = Path(argv[argv.index("--config") + 1])
                seen_path.append(p)
                self.assertTrue(p.is_file())
                raise RuntimeError("boom")

            with self.assertRaises(RuntimeError):
                strata_server.main(
                    ["--bin-dir", str(bin_dir), "--model", str(model), "--no-offline", "--no-api-key"],
                    server_main=crashing_server_main,
                    environ={"STRATA_API_KEY": "ignored-because-no-api-key"},
                )
            self.assertEqual(len(seen_path), 1)
            self.assertFalse(seen_path[0].exists(), "temp config must be cleaned up even on exception")

    def test_config_passthrough_preserves_file_and_forwards_flags(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            user_cfg = root / "user-config.json"
            user_cfg.write_text(json.dumps({"exe": "strata", "args": []}), encoding="utf-8")
            captured: list[str] = []

            def fake_server_main(argv: list[str]) -> int:
                captured.extend(argv)
                return 0

            rc = strata_server.main(
                [
                    "--config", str(user_cfg),
                    "--host", "127.0.0.1",
                    "--port", "18080",
                    "--api-key", "cli-key",
                    "--slot-save-path", str(root / "slots"),
                    "--gpu", "1",
                    "--parallel", "8",
                    "--no-offline",
                ],
                server_main=fake_server_main,
                environ={"STRATA_API_KEY": "env-key"},
            )
            self.assertEqual(rc, 0)
            self.assertTrue(user_cfg.is_file(), "user --config file must not be deleted")
            self.assertEqual(captured[captured.index("--config") + 1], str(user_cfg.resolve()))
            self.assertEqual(captured[captured.index("--api-key") + 1], "cli-key")
            self.assertEqual(captured[captured.index("--port") + 1], "18080")
            self.assertEqual(captured[captured.index("--gpu") + 1], "1")
            self.assertEqual(captured[captured.index("--parallel") + 1], "8")
            self.assertEqual(captured[captured.index("--slot-save-path") + 1], str(root / "slots"))
            self.assertNotIn("--offline", captured)

    def test_empty_api_key_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            user_cfg = Path(td) / "cfg.json"
            user_cfg.write_text("{}", encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = strata_server.main(["--config", str(user_cfg), "--api-key", "   "], environ={})
            self.assertEqual(rc, 2)
            self.assertIn("--api-key", err.getvalue())

    def test_no_api_key_emits_explicit_none_and_clears_empty_env(self):
        with tempfile.TemporaryDirectory() as td:
            user_cfg = Path(td) / "cfg.json"
            user_cfg.write_text(json.dumps({"exe": "strata", "args": [], "api_key": "file-key"}), encoding="utf-8")

            # 1) Non-empty STRATA_API_KEY in env -> emits --api-key none --no-api-key
            captured1: list[str] = []
            rc1 = strata_server.main(
                ["--config", str(user_cfg), "--no-api-key"],
                server_main=lambda argv: (captured1.extend(argv), 0)[1],
                environ={"STRATA_API_KEY": "secret"},
            )
            self.assertEqual(rc1, 0)
            self.assertEqual(captured1[captured1.index("--api-key") + 1], "none")
            self.assertIn("--no-api-key", captured1)

            # 2) Empty STRATA_API_KEY="" in real os.environ -> removed during server_main and restored after
            seen_env_present: list[bool] = []
            captured2: list[str] = []

            def check_env_server_main(argv: list[str]) -> int:
                captured2.extend(argv)
                seen_env_present.append("STRATA_API_KEY" in os.environ)
                return 0

            with mock.patch.dict(os.environ, {"STRATA_API_KEY": ""}, clear=False):
                rc2 = strata_server.main(
                    ["--config", str(user_cfg), "--no-api-key"],
                    server_main=check_env_server_main,
                )
                self.assertEqual(rc2, 0)
                self.assertEqual(seen_env_present, [False])
                self.assertEqual(os.environ.get("STRATA_API_KEY"), "")
                self.assertEqual(captured2[captured2.index("--api-key") + 1], "none")
                self.assertIn("--no-api-key", captured2)

    def test_config_passthrough_omits_host_by_default_and_rejects_reasoning(self):
        with tempfile.TemporaryDirectory() as td:
            user_cfg = Path(td) / "cfg.json"
            user_cfg.write_text(json.dumps({"exe": "strata", "args": [], "host": "0.0.0.0"}), encoding="utf-8")
            captured: list[str] = []

            rc = strata_server.main(
                ["--config", str(user_cfg)],
                server_main=lambda argv: (captured.extend(argv), 0)[1],
                environ={},
            )
            self.assertEqual(rc, 0)
            self.assertNotIn("--host", captured)

            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc_bad = strata_server.main(
                    ["--config", str(user_cfg), "--reasoning", "off"],
                    server_main=lambda _argv: 0,
                    environ={},
                )
            self.assertEqual(rc_bad, 2)
            self.assertIn("--reasoning", err.getvalue())

    def test_shared_settings_sidecar_cleaned_up(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = _make_bin_dir(root)
            model = _write_minimal_gguf(root / "Inkling-2-Mini.gguf", {"general.architecture": "inkling2_loop"})
            sidecar_paths: list[Path] = []

            def server_writing_sidecar(argv: list[str]) -> int:
                cfg_p = Path(argv[argv.index("--config") + 1])
                sidecar = Path(str(cfg_p.with_suffix("")) + ".shared-settings.json")
                sidecar.write_text('{"temperature": 0.5}', encoding="utf-8")
                sidecar_paths.append(sidecar)
                return 0

            rc = strata_server.main(
                ["--bin-dir", str(bin_dir), "--model", str(model)],
                server_main=server_writing_sidecar,
                environ={},
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(sidecar_paths), 1)
            self.assertFalse(sidecar_paths[0].exists(), ".shared-settings.json sidecar must be deleted on exit")

    def test_explicit_tokenizer_on_inkling_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = _make_bin_dir(root)
            model = _write_minimal_gguf(root / "Inkling-2-Mini.gguf", {"general.architecture": "inkling2_loop"})
            explicit_tok = root / "custom-tokenizer-without-vocab"
            explicit_tok.mkdir()
            seen_cfg: dict[str, Any] = {}

            def fake_server_main(argv: list[str]) -> int:
                cfg_p = Path(argv[argv.index("--config") + 1])
                seen_cfg.update(json.loads(cfg_p.read_text(encoding="utf-8")))
                return 0

            with mock.patch.object(
                strata_server,
                "_maybe_extract_gguf_tokenizer",
                side_effect=AssertionError("_maybe_extract_gguf_tokenizer must not run when --tokenizer is explicit"),
            ):
                rc = strata_server.main(
                    ["--bin-dir", str(bin_dir), "--model", str(model), "--tokenizer", str(explicit_tok)],
                    server_main=fake_server_main,
                    environ={},
                )
            self.assertEqual(rc, 0)
            self.assertEqual(seen_cfg["tokenizer"], str(explicit_tok.resolve()))


def _import_real_serve_server():
    """Import real `serve.server` from `terminal/`, stubbing only missing optional
    third-party packages (jinja2/regex/numpy) when running in a stdlib-only interpreter."""
    strata_server.ensure_import_paths(REPO_ROOT / "terminal")
    if importlib.util.find_spec("jinja2") is None and "jinja2" not in sys.modules:
        j = types.ModuleType("jinja2")
        j.__path__ = []
        jexc = types.ModuleType("jinja2.exceptions")
        jexc.TemplateError = type("TemplateError", (Exception,), {})
        jexc.UndefinedError = type("UndefinedError", (jexc.TemplateError,), {})
        j.exceptions = jexc
        j.TemplateError = jexc.TemplateError
        j.UndefinedError = jexc.UndefinedError
        j.StrictUndefined = object
        je = types.ModuleType("jinja2.ext")
        je.Extension = object
        js = types.ModuleType("jinja2.sandbox")
        js.ImmutableSandboxedEnvironment = object
        j.ext = je
        j.sandbox = js
        for name, mod in (
            ("jinja2", j),
            ("jinja2.exceptions", jexc),
            ("jinja2.ext", je),
            ("jinja2.sandbox", js),
        ):
            sys.modules[name] = mod
    if importlib.util.find_spec("regex") is None and "regex" not in sys.modules:
        r = types.ModuleType("regex")
        r.compile = lambda pat, *a, **kw: pat
        sys.modules["regex"] = r
    if importlib.util.find_spec("numpy") is None and "numpy" not in sys.modules:
        sys.modules["numpy"] = types.ModuleType("numpy")
    from serve import server as serve_server
    return serve_server


class _DeterministicTemplate:
    """Minimal ChatTemplate stand-in that deterministically reflects messages, tools, and kwargs."""

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs) -> str:
        payload = {
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": add_generation_prompt,
            "kwargs": kwargs,
        }
        return json.dumps(payload, sort_keys=True, ensure_ascii=False)


class TestOpenAIInputTokensEndpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.serve_server = _import_real_serve_server()

    def _make_service(self, *, api_key: str = "", config_effort: str | None = None, cors_origins: list[str] | None = None):
        S = self.serve_server
        tok = S.ByteTokenizer()
        engine = S.MockEngine(tok, ["Thinking.</think>\n\nHello from mock."])
        svc = S.Service(engine, tok, _DeterministicTemplate(), model_name="test-model")
        svc.api_key = api_key
        svc.config_effort = config_effort
        if cors_origins is not None:
            svc.cors_origins = list(cors_origins)
        return svc

    @contextmanager
    def _running_server(self, handler_cls):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield httpd.server_address[1]
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=5)

    def _request(
        self,
        port: int,
        method: str,
        path: str,
        body: bytes | dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any] | bytes]:
        req_headers = {"Host": f"127.0.0.1:{port}"}
        if isinstance(body, dict):
            raw = json.dumps(body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        else:
            raw = body
        if headers:
            req_headers.update(headers)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request(method, path, body=raw, headers=req_headers)
            resp = conn.getresponse()
            data = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            parsed: dict[str, Any] | bytes
            try:
                parsed = json.loads(data.decode("utf-8")) if data else {}
            except ValueError:
                parsed = data
            return resp.status, resp_headers, parsed
        finally:
            conn.close()

    def test_input_tokens_basic_tools_reasoning_and_no_load(self):
        S = self.serve_server
        svc = self._make_service(config_effort="high")
        svc.load = mock.Mock(side_effect=AssertionError("svc.load() must not be called for input_tokens"))

        calls: list[dict[str, Any]] = []
        orig_encode_prompt = svc.encode_prompt

        def spy_encode_prompt(messages, tools, kwargs, store: bool = True):
            ids = orig_encode_prompt(messages, tools, kwargs, store=store)
            calls.append({"messages": messages, "tools": tools, "kwargs": dict(kwargs), "store": store, "n": len(ids)})
            return ids

        svc.encode_prompt = spy_encode_prompt
        wrapped = strata_server.wrap_make_handler(S.make_handler, S)

        with self._running_server(wrapped(svc)) as port:
            # 1) Basic OpenAI messages (also inherits svc.config_effort="high" via with_shared)
            base_req = {"model": "test-model", "messages": [{"role": "user", "content": "Hello world"}]}
            status, _, data = self._request(port, "POST", "/v1/chat/completions/input_tokens", base_req)
            self.assertEqual(status, 200, data)
            self.assertEqual(set(data.keys()), {"input_tokens"})
            self.assertIsInstance(data["input_tokens"], int)
            self.assertEqual(data["input_tokens"], calls[-1]["n"])
            self.assertIs(calls[-1]["store"], False)
            _, _, expected_base_kw = S.openai_to_messages(svc.with_shared(base_req, "openai"))
            self.assertEqual(calls[-1]["kwargs"], expected_base_kw)
            self.assertEqual(calls[-1]["kwargs"].get("reasoning_effort"), "xhigh")
            base_tokens = data["input_tokens"]

            # 2) /v1/v1 alias and query string return identical count
            status_alias, _, data_alias = self._request(
                port,
                "POST",
                "/v1/v1/chat/completions/input_tokens?beta=true",
                base_req,
            )
            self.assertEqual(status_alias, 200, data_alias)
            self.assertEqual(data_alias, {"input_tokens": base_tokens})
            self.assertIs(calls[-1]["store"], False)

            # 3) Tools increase token count; tool_choice="none" removes tools like _openai
            tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file from disk",
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                    },
                }
            ]
            status_t, _, data_t = self._request(
                port,
                "POST",
                "/v1/chat/completions/input_tokens",
                {**base_req, "tools": tools},
            )
            self.assertEqual(status_t, 200, data_t)
            self.assertGreater(data_t["input_tokens"], base_tokens)
            self.assertIsNotNone(calls[-1]["tools"])
            self.assertIs(calls[-1]["store"], False)

            status_tn, _, data_tn = self._request(
                port,
                "POST",
                "/v1/chat/completions/input_tokens",
                {**base_req, "tools": tools, "tool_choice": "none"},
            )
            self.assertEqual(status_tn, 200, data_tn)
            self.assertEqual(data_tn["input_tokens"], base_tokens)
            self.assertIsNone(calls[-1]["tools"])

            # 4) Explicit reasoning_effort overrides shared config_effort
            status_re, _, data_re = self._request(
                port,
                "POST",
                "/v1/chat/completions/input_tokens",
                {**base_req, "reasoning_effort": "low"},
            )
            self.assertEqual(status_re, 200, data_re)
            self.assertEqual(calls[-1]["kwargs"].get("reasoning_effort"), "low")
            self.assertEqual(data_re["input_tokens"], calls[-1]["n"])

            # 5) chat_template_kwargs.enable_thinking=False disables thinking (same as _openai)
            status_ctk, _, data_ctk = self._request(
                port,
                "POST",
                "/v1/chat/completions/input_tokens",
                {**base_req, "chat_template_kwargs": {"enable_thinking": False}},
            )
            self.assertEqual(status_ctk, 200, data_ctk)
            self.assertEqual(calls[-1]["kwargs"], {"enable_thinking": False})
            self.assertEqual(data_ctk["input_tokens"], calls[-1]["n"])

            # 6) Top-level enable_thinking matches _openai (ignored; shared config_effort applies)
            top_req = {**base_req, "enable_thinking": False}
            status_top, _, data_top = self._request(
                port,
                "POST",
                "/v1/chat/completions/input_tokens",
                top_req,
            )
            self.assertEqual(status_top, 200, data_top)
            expected_req = svc.with_shared(top_req, "openai")
            exp_msgs, exp_tools, exp_kw = S.openai_to_messages(expected_req)
            self.assertEqual(calls[-1]["kwargs"], exp_kw)
            self.assertEqual(data_top["input_tokens"], len(orig_encode_prompt(exp_msgs, exp_tools, exp_kw, store=False)))

            # 7) response_format json_object injects format directive just like _openai
            status_rf, _, data_rf = self._request(
                port,
                "POST",
                "/v1/chat/completions/input_tokens",
                {**base_req, "response_format": {"type": "json_object"}},
            )
            self.assertEqual(status_rf, 200, data_rf)
            self.assertGreater(data_rf["input_tokens"], base_tokens)

        svc.load.assert_not_called()

    def test_input_tokens_validation_errors(self):
        S = self.serve_server
        svc = self._make_service()
        wrapped = strata_server.wrap_make_handler(S.make_handler, S)

        with self._running_server(wrapped(svc)) as port:
            bad_cases: list[tuple[str, bytes | dict[str, Any]]] = [
                ("empty_messages", {"messages": []}),
                ("missing_messages", {}),
                ("non_list_messages", {"messages": 5}),
                ("bad_chat_template_kwargs", {"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": "bad"}),
                ("bad_stop", {"messages": [{"role": "user", "content": "hi"}], "stop": 123}),
                ("bad_sampling", {"messages": [{"role": "user", "content": "hi"}], "temperature": "hot"}),
                ("invalid_json", b"{not-json"),
                ("non_object_json", b"[]"),
            ]
            for label, payload in bad_cases:
                status, _, data = self._request(
                    port,
                    "POST",
                    "/v1/chat/completions/input_tokens",
                    payload,
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(status, 400, f"{label}: {data}")
                self.assertEqual(data["error"]["type"], "invalid_request_error", f"{label}: {data}")

            # Oversized body -> 413 via serve.server.BadBody
            with mock.patch.object(S, "body_limit", return_value=32):
                st_big, _, d_big = self._request(
                    port,
                    "POST",
                    "/v1/chat/completions/input_tokens",
                    {"messages": [{"role": "user", "content": "x" * 100}]},
                )
                self.assertEqual(st_big, 413, d_big)
                self.assertEqual(d_big["error"]["type"], "invalid_request_error")

    def test_input_tokens_auth_foreign_page_cors_and_delegation(self):
        S = self.serve_server
        req_body = {"model": "test-model", "messages": [{"role": "user", "content": "ping"}]}

        # 1) API key required -> 401 without/wrong key, 200 with Bearer or x-api-key
        svc_auth = self._make_service(api_key="top-secret")
        wrapped = strata_server.wrap_make_handler(S.make_handler, S)
        with self._running_server(wrapped(svc_auth)) as port:
            st_no, _, d_no = self._request(port, "POST", "/v1/chat/completions/input_tokens", req_body)
            self.assertEqual(st_no, 401, d_no)
            self.assertEqual(d_no["error"]["type"], "authentication_error")

            st_bad, _, d_bad = self._request(
                port,
                "POST",
                "/v1/chat/completions/input_tokens",
                req_body,
                headers={"Authorization": "Bearer wrong-key"},
            )
            self.assertEqual(st_bad, 401, d_bad)

            st_bearer, _, d_bearer = self._request(
                port,
                "POST",
                "/v1/chat/completions/input_tokens",
                req_body,
                headers={"Authorization": "Bearer top-secret"},
            )
            self.assertEqual(st_bearer, 200, d_bearer)
            self.assertGreater(d_bearer["input_tokens"], 0)

            st_xkey, _, d_xkey = self._request(
                port,
                "POST",
                "/v1/chat/completions/input_tokens",
                req_body,
                headers={"x-api-key": "top-secret"},
            )
            self.assertEqual(st_xkey, 200, d_xkey)
            self.assertEqual(d_xkey, d_bearer)

        # 2) Foreign page check + CORS + delegation of other routes
        svc_open = self._make_service(cors_origins=["https://allowed.example"])
        with self._running_server(wrapped(svc_open)) as port:
            st_evil, _, d_evil = self._request(
                port,
                "POST",
                "/v1/chat/completions/input_tokens",
                req_body,
                headers={"Origin": "https://evil.example"},
            )
            self.assertEqual(st_evil, 403, d_evil)

            st_opt, h_opt, _ = self._request(
                port,
                "OPTIONS",
                "/v1/chat/completions/input_tokens",
                headers={"Origin": "https://allowed.example"},
            )
            self.assertEqual(st_opt, 204)
            self.assertEqual(h_opt.get("access-control-allow-origin"), "https://allowed.example")

            st_ct, _, _ = self._request(
                port,
                "POST",
                "/v1/chat/completions/input_tokens",
                json.dumps(req_body).encode("utf-8"),
                headers={"Origin": "https://allowed.example", "Content-Type": "text/plain"},
            )
            self.assertEqual(st_ct, 415)

            st_ok, h_ok, d_ok = self._request(
                port,
                "POST",
                "/v1/chat/completions/input_tokens",
                req_body,
                headers={"Origin": "https://allowed.example"},
            )
            self.assertEqual(st_ok, 200, d_ok)
            self.assertEqual(h_ok.get("access-control-allow-origin"), "https://allowed.example")

            # Other routes delegate unchanged to super().do_POST()
            st_anth, _, d_anth = self._request(
                port,
                "POST",
                "/v1/messages/count_tokens",
                {"model": "test-model", "messages": [{"role": "user", "content": "ping"}]},
            )
            self.assertEqual(st_anth, 200, d_anth)
            self.assertIn("input_tokens", d_anth)

            st_chat, _, d_chat = self._request(
                port,
                "POST",
                "/v1/chat/completions",
                {**req_body, "stream": False},
            )
            self.assertEqual(st_chat, 200, d_chat)
            self.assertEqual(d_chat["choices"][0]["message"]["content"], "Hello from mock.")
            self.assertEqual(d_chat["usage"]["prompt_tokens"], d_ok["input_tokens"])

            st_404, _, _ = self._request(port, "POST", "/v1/does-not-exist", req_body)
            self.assertEqual(st_404, 404)

    def test_invoke_server_main_wraps_and_restores_make_handler(self):
        S = self.serve_server
        orig_make_handler = S.make_handler
        svc = self._make_service()

        # 1) Normal return: wrapped during server_main, restored afterwards
        seen_during: list[Any] = []

        def fake_server_main(_argv: list[str]) -> int:
            seen_during.append(S.make_handler)
            self.assertIsNot(S.make_handler, orig_make_handler)
            with self._running_server(S.make_handler(svc)) as port:
                status, _, data = self._request(
                    port,
                    "POST",
                    "/v1/chat/completions/input_tokens",
                    {"messages": [{"role": "user", "content": "inside invoke"}]},
                )
                self.assertEqual(status, 200, data)
                self.assertGreater(data["input_tokens"], 0)
            return 0

        rc = strata_server._invoke_server_main(fake_server_main, [], no_api_key=False)
        self.assertEqual(rc, 0)
        self.assertEqual(len(seen_during), 1)
        self.assertIs(S.make_handler, orig_make_handler)

        # Verify restored original make_handler returns 404 for the wrapped-only route
        with self._running_server(S.make_handler(svc)) as port:
            st_after, _, _ = self._request(
                port,
                "POST",
                "/v1/chat/completions/input_tokens",
                {"messages": [{"role": "user", "content": "after restore"}]},
            )
            self.assertEqual(st_after, 404)

        # 2) Exception raised inside server_main: still restored in finally
        def crashing_server_main(_argv: list[str]) -> int:
            self.assertIsNot(S.make_handler, orig_make_handler)
            raise RuntimeError("server crashed")

        with self.assertRaises(RuntimeError):
            strata_server._invoke_server_main(crashing_server_main, [], no_api_key=False)
        self.assertIs(S.make_handler, orig_make_handler)


class TestPresetAndAutoPrepare(unittest.TestCase):
    def test_resolve_vram_preset_tiers_and_auto_detection(self):
        def fake_smi(mib_output: str):
            def _runner(cmd, **kw):
                return subprocess.CompletedProcess(cmd, 0, stdout=mib_output, stderr="")
            return _runner

        self.assertEqual(strata_server.resolve_vram_preset("off"), (None, None))
        self.assertEqual(strata_server.resolve_vram_preset("12gb"), ("12gb", None))
        self.assertEqual(strata_server.resolve_vram_preset("16gb"), ("16gb", None))
        self.assertEqual(strata_server.resolve_vram_preset("24gb"), ("24gb", None))
        self.assertEqual(strata_server.resolve_vram_preset("32gb"), ("24gb", None))

        self.assertEqual(
            strata_server.resolve_vram_preset("auto", runner=fake_smi("12288\n"), which_fn=lambda _: "nvidia-smi"),
            ("12gb", 12288),
        )
        self.assertEqual(
            strata_server.resolve_vram_preset("auto", runner=fake_smi("16303\n"), which_fn=lambda _: "nvidia-smi"),
            ("16gb", 16303),
        )
        self.assertEqual(
            strata_server.resolve_vram_preset("auto", runner=fake_smi("32607\n"), which_fn=lambda _: "nvidia-smi"),
            ("24gb", 32607),
        )
        # Fallback when nvidia-smi is unavailable -> safe 16gb tier
        self.assertEqual(
            strata_server.resolve_vram_preset("auto", which_fn=lambda _: None),
            ("16gb", None),
        )

    def test_qwen4_preset_12gb_16gb_24gb_and_explicit_overrides(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            _touch(strata_server.expected_binary_path(bin_dir, "strata"))
            bundle = _make_qwen4_bundle(root / "bundle", with_manifest=True)
            df2 = _touch(bundle / "qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack", b"DF2P")
            layout = strata_server.Layout("source", REPO_ROOT / "terminal", bin_dir, None)
            detected = strata_server.detect_family(bundle, "auto", server_root=layout.server_root)

            # 16 GB preset with DFlash2 -> streamed KV + resident experts + spec 8 + draft-vocab en
            args_16 = strata_server.build_parser().parse_args(["--model", str(bundle), "--draft-model", str(df2)])
            eff_16 = strata_server.apply_preset_defaults(args_16, "qwen4", "16gb", layout, has_dflash2=True)
            cfg_16 = strata_server.build_qwen4_config(eff_16, detected, layout)
            ea_16 = cfg_16["args"]
            self.assertEqual(ea_16[ea_16.index("--kv") + 1], "int8")
            self.assertEqual(ea_16[ea_16.index("--max-context") + 1], "311296")
            self.assertEqual(ea_16[ea_16.index("--kv-resident") + 1], "16384")
            self.assertIn("--resident-experts", ea_16)
            self.assertEqual(ea_16[ea_16.index("--ple-io") + 1], "direct")
            self.assertEqual(ea_16[ea_16.index("--spec") + 1], "8")
            self.assertIn("--mtp-draft-vocab", ea_16)
            self.assertTrue(ea_16[ea_16.index("--mtp-draft-vocab") + 1].endswith("draft_vocab_en.bin"))

            # 12 GB preset -> spec 6
            args_12 = strata_server.build_parser().parse_args(["--model", str(bundle), "--draft-model", str(df2)])
            eff_12 = strata_server.apply_preset_defaults(args_12, "qwen4", "12gb", layout, has_dflash2=True)
            cfg_12 = strata_server.build_qwen4_config(eff_12, detected, layout)
            self.assertEqual(cfg_12["args"][cfg_12["args"].index("--spec") + 1], "6")

            # 24/32 GB preset -> full VRAM kv-resident 0, no resident-experts, spec 8
            args_32 = strata_server.build_parser().parse_args(["--model", str(bundle), "--draft-model", str(df2)])
            eff_32 = strata_server.apply_preset_defaults(args_32, "qwen4", "24gb", layout, has_dflash2=True)
            cfg_32 = strata_server.build_qwen4_config(eff_32, detected, layout)
            self.assertEqual(cfg_32["args"][cfg_32["args"].index("--kv-resident") + 1], "0")
            self.assertNotIn("--resident-experts", cfg_32["args"])
            self.assertEqual(cfg_32["args"][cfg_32["args"].index("--spec") + 1], "8")

            # Explicit CLI override beats preset default
            args_ov = strata_server.build_parser().parse_args([
                "--model", str(bundle), "--ctx-size", "65536", "--spec", "4", "--draft-model", str(df2),
            ])
            eff_ov = strata_server.apply_preset_defaults(args_ov, "qwen4", "16gb", layout, has_dflash2=True)
            cfg_ov = strata_server.build_qwen4_config(eff_ov, detected, layout)
            self.assertEqual(cfg_ov["args"][cfg_ov["args"].index("--max-context") + 1], "65536")
            self.assertEqual(cfg_ov["args"][cfg_ov["args"].index("--spec") + 1], "4")

    def test_inkling_preset_16gb_and_32gb(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            _touch(strata_server.expected_binary_path(bin_dir, "strata-inkling"))
            model = _write_minimal_gguf(root / "Inkling-2-Mini-UD-Q3_K_XL.gguf", {"general.architecture": "inkling2"})
            layout = strata_server.Layout("source", REPO_ROOT / "terminal", bin_dir, None)
            detected = strata_server.detect_family(model, "auto", server_root=layout.server_root)

            args_16 = strata_server.build_parser().parse_args(["--model", str(model)])
            eff_16 = strata_server.apply_preset_defaults(args_16, "inkling", "16gb", layout)
            cfg_16 = strata_server.build_inkling_config(eff_16, detected, layout)
            self.assertEqual(cfg_16["args"][cfg_16["args"].index("--kv") + 1], "kvq")
            self.assertEqual(cfg_16["args"][cfg_16["args"].index("--chunk") + 1], "4096")
            self.assertEqual(cfg_16["args"][cfg_16["args"].index("--tier-shadow-mb") + 1], "1024")

            args_32 = strata_server.build_parser().parse_args(["--model", str(model)])
            eff_32 = strata_server.apply_preset_defaults(args_32, "inkling", "24gb", layout)
            cfg_32 = strata_server.build_inkling_config(eff_32, detected, layout)
            self.assertEqual(cfg_32["args"][cfg_32["args"].index("--kv") + 1], "fp8")
            self.assertNotIn("--tier-shadow-mb", cfg_32["args"])

    def test_auto_prepare_qwen4_runs_once_then_reuses_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            _touch(strata_server.expected_binary_path(bin_dir, "strata"))
            raw_dir = root / "raw"
            shard1 = _write_minimal_gguf(
                raw_dir / "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
                {"general.architecture": "qwen4exp"},
            )
            shard2 = _touch(raw_dir / "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf", b"ple")
            mmproj = _touch(root / "mmproj-BF16.gguf", b"mmproj")  # parent dir auto-discovery
            layout = strata_server.Layout("source", REPO_ROOT / "terminal", bin_dir, None)

            calls: list[list[str]] = []

            def fake_runner(cmd: list[str], **kw):
                calls.append(cmd)
                out_dir = Path(cmd[cmd.index("--out") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                _write_minimal_gguf(out_dir / "trunk40.gguf", {"general.architecture": "qwen4exp"})
                _touch(out_dir / "ple.gguf", b"ple")
                _touch(out_dir / "expert-profile-40x256.bin", b"STRP")
                _touch(out_dir / "pack" / "native_experts.txt", b"experts")
                _touch(out_dir / "pack" / "tokenizer" / "vocab.json", b"{}")
                _touch(out_dir / "mmproj-BF16.gguf", b"mmproj")
                (out_dir / "qwen4-bundle.json").write_text(
                    json.dumps({
                        "schema_version": 1,
                        "model_name": "Qwen4-35B-A3B-UD-Q3_K_XL",
                        "trunk": "trunk40.gguf",
                        "ple_gguf": "ple.gguf",
                        "pack": "pack",
                        "expert_profile": "expert-profile-40x256.bin",
                        "mmproj": "mmproj-BF16.gguf",
                    }),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(cmd, 0)

            args = strata_server.build_parser().parse_args([
                "--model", str(shard1),
                "--auto-prepare",
                "--preset", "16gb",
            ])

            # 1) --print-config before preparation prints pending plan without invoking prepare script
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_plan = strata_server.main(
                    ["--bin-dir", str(bin_dir), "--model", str(shard1), "--auto-prepare", "--preset", "16gb", "--print-config"],
                    runner=fake_runner,
                )
            self.assertEqual(rc_plan, 0)
            self.assertEqual(len(calls), 0)
            plan_json = json.loads(buf.getvalue())
            self.assertTrue(plan_json["auto_prepare_pending"])
            self.assertEqual(plan_json["ple_gguf"], str(shard2.resolve()))
            self.assertEqual(plan_json["mmproj"], str(mmproj.resolve()))
            self.assertEqual(plan_json["resolved_tier"], "16gb")

            # 2) First real auto-prepare invokes prepare_qwen4_gguf.py once
            prepared_1 = strata_server.auto_prepare_qwen4(
                shard1, args, layout, runner=fake_runner, err=io.StringIO()
            )
            self.assertEqual(len(calls), 1)
            self.assertIn("--ple-gguf", calls[0])
            self.assertIn("--mmproj", calls[0])
            self.assertTrue((prepared_1 / ".strata-source.json").is_file())

            # 3) Second call reuses cached bundle with zero subprocess calls
            prepared_2 = strata_server.auto_prepare_qwen4(
                raw_dir, args, layout, runner=fake_runner, err=io.StringIO()
            )
            self.assertEqual(prepared_2, prepared_1)
            self.assertEqual(len(calls), 1)

    def test_auto_prepare_dflash2_packs_once_and_reuses(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            df_dir = root / "incoai-dflash2"
            _touch(df_dir / "model.safetensors", b"weights")
            _touch(df_dir / "config.json", b"{}")
            layout = strata_server.Layout("source", REPO_ROOT / "terminal", root, None)

            calls: list[list[str]] = []

            def fake_runner(cmd: list[str], **kw):
                calls.append(cmd)
                out_pack = Path(cmd[cmd.index("--out") + 1])
                _touch(out_pack, b"DF2P" + b"\x00" * 4096)
                return subprocess.CompletedProcess(cmd, 0)

            args = strata_server.build_parser().parse_args(["--auto-prepare"])
            packed_1 = strata_server.auto_prepare_dflash2(
                str(df_dir), args, layout, runner=fake_runner, err=io.StringIO()
            )
            self.assertEqual(len(calls), 1)
            self.assertTrue(str(packed_1).endswith("incoai-dflash2.q4_0-selq4.pack"))

            packed_2 = strata_server.auto_prepare_dflash2(
                str(df_dir), args, layout, runner=fake_runner, err=io.StringIO()
            )
            self.assertEqual(packed_2, packed_1)
            self.assertEqual(len(calls), 1)

    @unittest.skipUnless(sys.platform == "win32", "Windows PowerShell launcher test")
    def test_run_strata_ps1_positional_ggufs_and_dry_run(self):
        ps1 = HERE / "run-strata.ps1"
        self.assertTrue(ps1.is_file())
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bin_dir = root / "bin"
            _touch(strata_server.expected_binary_path(bin_dir, "strata"))
            _touch(strata_server.expected_binary_path(bin_dir, "strata-inkling"))

            # 1) Raw Qwen4 shard1 + shard2 + mmproj + .pack passed positionally with -DryRun
            raw_dir = root / "qwen4-raw"
            shard1 = _write_minimal_gguf(
                raw_dir / "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
                {"general.architecture": "qwen4exp"},
            )
            shard2 = _touch(raw_dir / "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf", b"ple")
            mmproj = _touch(raw_dir / "mmproj-BF16.gguf", b"mmproj")
            df2 = _touch(raw_dir / "qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack", b"DF2P")

            res = subprocess.run(
                [
                    "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", str(ps1),
                    str(shard1), str(shard2), str(mmproj), str(df2),
                    "-Tier", "16gb",
                    "-DryRun",
                    "--bin-dir", str(bin_dir),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, msg=f"stdout={res.stdout}\nstderr={res.stderr}")
            plan = json.loads(res.stdout)
            self.assertTrue(plan["auto_prepare_pending"])
            self.assertEqual(plan["ple_gguf"], str(shard2.resolve()))
            self.assertEqual(plan["mmproj"], str(mmproj.resolve()))
            self.assertEqual(plan["resolved_tier"], "16gb")

            # 2) Inkling GGUF passed positionally with -Tier 32gb -DryRun -> full synthesized config
            ink = _write_minimal_gguf(
                root / "Inkling-2-Mini-UD-Q3_K_XL.gguf",
                {"general.architecture": "inkling2"},
            )
            res2 = subprocess.run(
                [
                    "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
                    "-File", str(ps1),
                    str(ink),
                    "-Tier", "32gb",
                    "-DryRun",
                    "--bin-dir", str(bin_dir),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res2.returncode, 0, msg=f"stdout={res2.stdout}\nstderr={res2.stderr}")
            cfg = json.loads(res2.stdout)
            self.assertEqual(cfg["arch"], strata_server.INKLING_ARCH)
            self.assertEqual(cfg["args"][cfg["args"].index("--kv") + 1], "fp8")
            self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "131072")


if __name__ == "__main__":
    unittest.main()
