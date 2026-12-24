"""Unit tests for tools/junie/build_windows_cuda.py and build_windows_cuda.ps1."""
from __future__ import annotations

import sys

if sys.platform == "win32":
    sys.modules["_wmi"] = None

from contextlib import redirect_stdout
import hashlib
import http.client
import io
import json
import os
import shutil
import struct
import subprocess
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PACKAGING_DIR = REPO_ROOT / "tools" / "packaging"
for _p in (str(HERE), str(PACKAGING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import binary_deps  # noqa: E402
import build_windows_cuda as bwc  # noqa: E402


def _write_minimal_pe(path: Path, imports: list[str], *, pe32: bool = False, machine: int | None = None) -> Path:
    """Write a minimal valid PE32+ (x64/ARM64) or PE32 (x86) file with an import directory readable by `binary_deps.pe_imports()`."""
    pe_off = 0x80
    opt_size = 224 if pe32 else 240  # PE32 / PE32+ standard optional header with 16 data directories
    sec_off = pe_off + 24 + opt_size
    raw_off = 0x200
    sec_va = 0x1000

    # Build .rdata section: import descriptors (20 bytes each + 20-byte NUL terminator) + ASCII DLL strings.
    num_imp = len(imports)
    desc_table_size = (num_imp + 1) * 20 if num_imp else 0
    rdata = bytearray()
    if num_imp:
        str_offset = desc_table_size
        str_blob = bytearray()
        for dll in imports:
            name_rva = sec_va + str_offset + len(str_blob)
            rdata += struct.pack("<IIIII", 0, 0, 0, name_rva, 0)
            str_blob += dll.encode("ascii") + b"\x00"
        rdata += b"\x00" * 20
        rdata += str_blob
    else:
        rdata += b"\x00" * 16

    sec_size = max(len(rdata), 16)
    buf = bytearray(raw_off + sec_size)

    # DOS header
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, pe_off)

    # PE signature + COFF header
    buf[pe_off:pe_off + 4] = b"PE\x00\x00"
    coff_machine = machine if machine is not None else (0x014C if pe32 else 0x8664)
    struct.pack_into("<H", buf, pe_off + 4, coff_machine)  # i386 / AMD64 / ARM64
    struct.pack_into("<H", buf, pe_off + 6, 1)  # NumberOfSections
    struct.pack_into("<H", buf, pe_off + 20, opt_size)

    # Optional header (PE32 vs PE32+)
    opt = pe_off + 24
    struct.pack_into("<H", buf, opt, 0x010B if pe32 else 0x020B)
    dd = opt + (96 if pe32 else 112)
    if num_imp:
        struct.pack_into("<II", buf, dd + 8, sec_va, desc_table_size)  # Import Directory
    # Delay Import Directory stays (0, 0)

    # Section header (.rdata)
    buf[sec_off:sec_off + 6] = b".rdata"
    struct.pack_into("<IIII", buf, sec_off + 8, sec_size, sec_va, sec_size, raw_off)

    # Section payload
    buf[raw_off:raw_off + len(rdata)] = rdata

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return path


class TestArchAndVersionParsing(unittest.TestCase):
    def test_windows_wmi_guard(self):
        if sys.platform == "win32":
            self.assertIsNone(sys.modules.get("_wmi"))

    def test_default_multi_arch_formatting(self):
        spec = bwc.parse_archs(bwc.DEFAULT_ARCHS)
        self.assertFalse(spec.is_native)
        self.assertEqual(spec.numbers, (75, 80, 86, 89, 120))
        expected = "75-real;80-real;86-real;89-real;120-real;120-virtual"
        self.assertEqual(spec.cmake_archs, expected)
        self.assertEqual(spec.inkling_archs, expected)
        self.assertEqual(spec.vision_archs, expected)

    def test_custom_arch_lists_and_deduplication(self):
        spec = bwc.parse_archs("86, 89 120;86")
        self.assertEqual(spec.numbers, (86, 89, 120))
        self.assertEqual(spec.cmake_archs, "86-real;89-real;120-real;120-virtual")

        single = bwc.parse_archs("120")
        self.assertEqual(single.numbers, (120,))
        self.assertEqual(single.cmake_archs, "120-real;120-virtual")

    def test_native_arch(self):
        for text in ("native", "NATIVE", "  native  "):
            spec = bwc.parse_archs(text)
            self.assertTrue(spec.is_native)
            self.assertEqual(spec.numbers, ())
            self.assertEqual(spec.cmake_archs, "native")
            self.assertEqual(spec.inkling_archs, "native")
            self.assertEqual(spec.vision_archs, "native")

    def test_invalid_archs_rejected(self):
        for bad in ("", "   ", "abc", "75;abc", "native;120", "30", "1000", "75-real"):
            with self.subTest(bad=bad), self.assertRaises(bwc.BuildError):
                bwc.parse_archs(bad)

    def test_cuda_version_and_build_id_sanitization(self):
        self.assertEqual(bwc.parse_cuda_version("13.5"), ("13.5", 13))
        self.assertEqual(bwc.parse_cuda_version("12.9"), ("12.9", 12))
        for bad in ("", "13", "13.5.1", "cuda13", "10.2"):
            with self.subTest(bad=bad), self.assertRaises(bwc.BuildError):
                bwc.parse_cuda_version(bad)

        self.assertEqual(bwc.sanitize_build_id("v0.2.29-3-gabcdef-dirty"), "v0.2.29-3-gabcdef-dirty")
        self.assertEqual(bwc.sanitize_build_id("feature/junie build:1"), "feature-junie-build-1")
        with self.assertRaises(bwc.BuildError):
            bwc.sanitize_build_id("///...")

    def test_resolve_build_id_excludes_junie_tags(self):
        seen: list[list[str]] = []

        def fake_run(cmd, **_kwargs):
            seen.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout="v0.2.29-107-g1234abcd\n", stderr="")

        bid = bwc.resolve_build_id(Path("."), runner=fake_run)
        self.assertEqual(bid, "v0.2.29-107-g1234abcd")
        self.assertEqual(len(seen), 1)
        self.assertIn("--exclude", seen[0])
        self.assertEqual(seen[0][seen[0].index("--exclude") + 1], "junie-*")

    def test_native_archs_resolves_nvidia_smi_compute_cap(self):
        def fake_which(name, path=None):
            return r"C:\Windows\System32\nvidia-smi.exe" if name == "nvidia-smi" else None

        def fake_runner_blackwell(cmd, **_kwargs):
            self.assertEqual(cmd[1:], ["--query-gpu=compute_cap", "--format=csv,noheader"])
            return SimpleNamespace(returncode=0, stdout="12.0\n", stderr="")

        resolved = bwc.resolve_native_archs(runner=fake_runner_blackwell, which_fn=fake_which)
        self.assertFalse(resolved.is_native)
        self.assertEqual(resolved.numbers, (120,))
        self.assertEqual(resolved.cmake_archs, "120-real;120-virtual")
        self.assertEqual(resolved.inkling_archs, "120-real;120-virtual")

        def fake_runner_multi(cmd, **_kwargs):
            return SimpleNamespace(returncode=0, stdout="12.0\n8.9\n12.0\n", stderr="")

        multi = bwc.resolve_native_archs(runner=fake_runner_multi, which_fn=fake_which)
        self.assertEqual(multi.numbers, (89, 120))
        self.assertEqual(multi.cmake_archs, "89-real;120-real;120-virtual")

        # Fallback to raw 'native' when nvidia-smi is unavailable
        fallback = bwc.resolve_native_archs(which_fn=lambda *_a, **_kw: None)
        self.assertTrue(fallback.is_native)
        self.assertEqual(fallback.cmake_archs, "native")

        # End-to-end through run_build --archs native --dry-run
        ap = bwc.build_parser()
        args = ap.parse_args(["--archs", "native", "--dry-run", "--build-id", "nat1"])

        def run_build_fake_runner(cmd, **_kwargs):
            if isinstance(cmd, list) and cmd and "nvidia-smi" in str(cmd[0]):
                return SimpleNamespace(returncode=0, stdout="12.0\n", stderr="")
            if isinstance(cmd, list) and cmd and cmd[0] == "git":
                return SimpleNamespace(returncode=0, stdout="deadbeef1234\n", stderr="")
            return SimpleNamespace(returncode=1, stdout="", stderr="")

        with redirect_stdout(io.StringIO()):
            summary = bwc.run_build(
                args,
                repo=REPO_ROOT,
                environ={},
                runner=run_build_fake_runner,
                which_fn=lambda name, path=None: r"C:\Windows\System32\nvidia-smi.exe" if name == "nvidia-smi" else None,
            )
        self.assertEqual(summary["archs"], [120])
        self.assertEqual(summary["cuda_archs"], "120-real;120-virtual")
        self.assertIn("-DSTRATA_INK_CUDA_ARCHS=120-real;120-virtual", summary["commands"]["inkling_configure"])


class TestCMakeConfigureCommands(unittest.TestCase):
    def setUp(self):
        self.cuda = bwc.CudaToolkit(
            version="13.5",
            major=13,
            root=Path(r"C:\CUDA\v13.5"),
            nvcc=Path(r"C:\CUDA\v13.5\bin\nvcc.exe"),
        )
        self.repo = Path(r"C:\src\Strata")

    def test_strata_inkling_vision_default_commands(self):
        spec = bwc.parse_archs(bwc.DEFAULT_ARCHS)
        expected_arch = "75-real;80-real;86-real;89-real;120-real;120-virtual"

        strata_cmd = bwc.strata_configure_cmd("cmake", self.repo, Path(r"C:\b\strata"), self.cuda, spec)
        self.assertIn("-G", strata_cmd)
        self.assertIn("Ninja", strata_cmd)
        self.assertIn("-DCMAKE_BUILD_TYPE=Release", strata_cmd)
        self.assertIn("-DSTRATA_ENABLE_CUDA=ON", strata_cmd)
        self.assertIn("-DSTRATA_BUILD_TESTS=OFF", strata_cmd)
        self.assertIn("-DSTRATA_NATIVE_EXPERTS=ON", strata_cmd)
        self.assertIn("-DSTRATA_PORTABLE=ON", strata_cmd)
        self.assertIn("-DSTRATA_BUILD_HY4_FLASH=OFF", strata_cmd)
        self.assertIn("-DSTRATA_GEOMETRY=q4_lite", strata_cmd)
        self.assertIn("-DSTRATA_BUILD_INKLING=OFF", strata_cmd)
        self.assertIn("-DSTRATA_BUILD_INKLING2=OFF", strata_cmd)
        self.assertIn("-DCMAKE_CUDA_FLAGS=-Xcompiler=/Zc:preprocessor", strata_cmd)
        self.assertIn(f"-DCMAKE_CUDA_ARCHITECTURES={expected_arch}", strata_cmd)
        self.assertIn("-DCMAKE_CUDA_COMPILER=C:/CUDA/v13.5/bin/nvcc.exe", strata_cmd)
        self.assertIn("-DCUDAToolkit_ROOT=C:/CUDA/v13.5", strata_cmd)
        self.assertNotIn("-DSTRATA_KEEP_SYMBOLS=ON", strata_cmd)
        self.assertEqual(strata_cmd[strata_cmd.index("-S") + 1], str(self.repo / "engine"))

        ink_cmd = bwc.inkling_configure_cmd("cmake", self.repo, Path(r"C:\b\inkling"), self.cuda, spec)
        self.assertIn("-DSTRATA_ENABLE_CUDA=ON", ink_cmd)
        self.assertIn("-DSTRATA_BUILD_TESTS=OFF", ink_cmd)
        self.assertIn("-DCMAKE_CUDA_FLAGS=-Xcompiler=/Zc:preprocessor", ink_cmd)
        self.assertIn(f"-DSTRATA_INK_CUDA_ARCHS={expected_arch}", ink_cmd)
        self.assertIn(f"-DCMAKE_CUDA_ARCHITECTURES={expected_arch}", ink_cmd)
        self.assertEqual(ink_cmd[ink_cmd.index("-S") + 1], str(self.repo / "engine" / "src" / "inkling2"))

        vis_cmd = bwc.vision_configure_cmd("cmake", self.repo, Path(r"C:\b\vision"), self.cuda, spec)
        self.assertIn("-DSTRATA_VISION_CUDA=ON", vis_cmd)
        self.assertIn("-DSTRATA_PORTABLE=ON", vis_cmd)
        self.assertIn("-DCMAKE_C_COMPILER=cl", vis_cmd)
        self.assertIn("-DCMAKE_CXX_COMPILER=cl", vis_cmd)
        self.assertIn("-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared", vis_cmd)
        self.assertIn("-DCMAKE_CUDA_FLAGS=-Xcompiler=/Zc:preprocessor", vis_cmd)
        self.assertIn(f"-DCMAKE_CUDA_ARCHITECTURES={expected_arch}", vis_cmd)
        self.assertEqual(vis_cmd[vis_cmd.index("-S") + 1], str(self.repo / "terminal" / "tools" / "vision"))

    def test_use_ccache_and_native_arch(self):
        spec = bwc.parse_archs("native")
        for fn in (bwc.strata_configure_cmd, bwc.inkling_configure_cmd, bwc.vision_configure_cmd):
            cmd = fn("cmake", self.repo, Path(r"C:\b\x"), self.cuda, spec, ccache_exe="ccache")
            self.assertIn("-DCMAKE_C_COMPILER_LAUNCHER=ccache", cmd)
            self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=ccache", cmd)
            self.assertIn("-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache", cmd)
            self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=native", cmd)
        strata_cmd = bwc.strata_configure_cmd("cmake", self.repo, Path(r"C:\b\x"), self.cuda, spec, ccache_exe="ccache")
        self.assertIn("-DSTRATA_KEEP_SYMBOLS=ON", strata_cmd)
        ink_cmd = bwc.inkling_configure_cmd("cmake", self.repo, Path(r"C:\b\x"), self.cuda, spec, ccache_exe="ccache")
        self.assertIn("-DSTRATA_INK_CUDA_ARCHS=native", ink_cmd)

    def test_apply_nvcc_threads_env(self):
        env: dict[str, str] = {}
        bwc.apply_nvcc_threads_env(env, None)
        self.assertNotIn("NVCC_PREPEND_FLAGS", env)

        bwc.apply_nvcc_threads_env(env, 0)
        self.assertEqual(env["NVCC_PREPEND_FLAGS"], "--threads 0")

        env = {"NVCC_PREPEND_FLAGS": "-lineinfo"}
        bwc.apply_nvcc_threads_env(env, 2)
        self.assertEqual(env["NVCC_PREPEND_FLAGS"], "-lineinfo --threads 2")

        with self.assertRaises(bwc.BuildError):
            bwc.apply_nvcc_threads_env(env, -1)


class TestToolchainDiscovery(unittest.TestCase):
    def test_find_cuda_prefers_versioned_env_and_lists_installed_on_error(self):
        with tempfile.TemporaryDirectory() as td:
            cu134 = Path(td) / "v13.4"
            cu135 = Path(td) / "v13.5"
            for root in (cu134, cu135):
                (root / "bin").mkdir(parents=True)
                (root / "bin" / "nvcc.exe").write_bytes(b"stub")

            def fake_runner(cmd, **_kwargs):
                exe = str(cmd[0])
                if "v13.5" in exe:
                    return SimpleNamespace(returncode=0, stdout="Cuda compilation tools, release 13.5, V13.5.37\n", stderr="")
                return SimpleNamespace(returncode=0, stdout="Cuda compilation tools, release 13.4, V13.4.0\n", stderr="")

            env = {
                "CUDA_PATH": str(cu134),
                "CUDA_PATH_V13_4": str(cu134),
                "CUDA_PATH_V13_5": str(cu135),
            }
            found = bwc.find_cuda("13.5", environ=env, runner=fake_runner)
            self.assertEqual(found.root, cu135)
            self.assertEqual(found.version, "13.5")
            self.assertEqual(found.major, 13)

            with self.assertRaises(bwc.BuildError) as ctx:
                bwc.find_cuda("13.9", environ=env, runner=fake_runner)
            msg = str(ctx.exception)
            self.assertIn("CUDA_PATH_V13_9", msg)
            self.assertIn("CUDA_PATH_V13_5", msg)
            self.assertIn("CUDA_PATH_V13_4", msg)

    def test_discover_msvc_env_uses_vswhere_and_vcvars64(self):
        with tempfile.TemporaryDirectory() as td:
            pf86 = Path(td) / "PF86"
            vswhere = pf86 / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
            vswhere.parent.mkdir(parents=True)
            vswhere.write_bytes(b"stub")

            vs_dir = Path(td) / "VS2022"
            bat = vs_dir / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            bat.parent.mkdir(parents=True)
            bat.write_text("@echo off\n", encoding="utf-8")

            cl_dir = vs_dir / "VC" / "bin"
            cl_dir.mkdir(parents=True)

            def fake_runner(cmd, **_kwargs):
                if isinstance(cmd, list) and str(cmd[0]).endswith("vswhere.exe"):
                    return SimpleNamespace(returncode=0, stdout=str(vs_dir) + "\n", stderr="")
                return SimpleNamespace(
                    returncode=0,
                    stdout=f"PATH={cl_dir}\nVCToolsRedistDir={vs_dir}\\VC\\Redist\\MSVC\\14.44\\\n",
                    stderr="",
                )

            def fake_which(name, path=None):
                if name == "cl" and path and str(cl_dir) in path:
                    return str(cl_dir / "cl.exe")
                return None

            env = bwc.discover_msvc_env(
                environ={"PROGRAMFILES(X86)": str(pf86), "PROGRAMFILES": str(Path(td) / "PF"), "PATH": r"C:\Windows"},
                runner=fake_runner,
                which_fn=fake_which,
            )
            self.assertIn(str(cl_dir), env["PATH"])
            self.assertIn("VCTOOLSREDISTDIR", env)


class TestServerStagingAndImports(unittest.TestCase):
    def test_stage_server_filters_and_imports_cleanly_from_staged_dir(self):
        with tempfile.TemporaryDirectory() as td:
            staged_server = Path(td) / "runtime" / "server"
            files = bwc.stage_server_tree(REPO_ROOT, staged_server)
            self.assertIn("strata_server.py", files)
            self.assertIn("serve/server.py", files)
            self.assertIn("tools/strata_tokenizer.py", files)
            self.assertIn("tools/gguf_reader.py", files)
            self.assertIn("tools/inkling_tokenizer.py", files)
            self.assertIn("tools/hy4_tokenizer.py", files)
            self.assertIn("tools/ling32_tokenizer.py", files)
            self.assertIn("data/draft_vocab_en.bin", files)
            self.assertIn("data/draft_vocab.bin", files)
            # The chat/monitor UI and the telemetry client are part of the runtime: the server
            # serves serve/web/* per request and /v1/telemetry imports strata_cli.client.
            self.assertIn("serve/web/index.html", files)
            self.assertIn("serve/web/monitor.html", files)
            self.assertIn("strata_cli/__init__.py", files)
            self.assertIn("strata_cli/client.py", files)

            # Verify excluded files/dirs are completely absent
            all_paths = list(staged_server.rglob("*"))
            for p in all_paths:
                rel = p.relative_to(staged_server).as_posix()
                self.assertNotIn("__pycache__", p.parts, f"__pycache__ leaked: {rel}")
                self.assertNotIn("fixtures", p.parts, f"fixtures leaked: {rel}")
                if p.is_file():
                    self.assertFalse(p.name.startswith("test_"), f"test file leaked: {rel}")
                    self.assertFalse(p.name.endswith((".pyc", ".pyo", ".bak")), f"artifact leaked: {rel}")

            # Verify real imports directly from staged server/ with repo paths stripped from sys.path.
            # When optional third-party wheels (jinja2, regex, numpy) are absent in a stdlib-only test
            # interpreter, stub only those missing third-party packages so every staged local module
            # (strata_server, serve.server, strata_control.*, tools.*) is imported for real.
            probe_code = (
                "import importlib.util, pathlib, sys, types\n"
                f"repo = str(pathlib.Path({str(REPO_ROOT)!r}).resolve()).lower()\n"
                f"srv = pathlib.Path({str(staged_server)!r}).resolve()\n"
                "sys.path = [p for p in sys.path if not (p and str(pathlib.Path(p).resolve()).lower().startswith(repo))]\n"
                "sys.path.insert(0, str(srv / 'tools'))\n"
                "sys.path.insert(0, str(srv))\n"
                "if importlib.util.find_spec('jinja2') is None:\n"
                "    j = types.ModuleType('jinja2'); j.__path__ = []\n"
                "    jexc = types.ModuleType('jinja2.exceptions')\n"
                "    jexc.TemplateError = type('TemplateError', (Exception,), {})\n"
                "    jexc.UndefinedError = type('UndefinedError', (jexc.TemplateError,), {})\n"
                "    j.exceptions = jexc; j.TemplateError = jexc.TemplateError\n"
                "    j.UndefinedError = jexc.UndefinedError; j.StrictUndefined = object\n"
                "    je = types.ModuleType('jinja2.ext'); je.Extension = object\n"
                "    js = types.ModuleType('jinja2.sandbox'); js.ImmutableSandboxedEnvironment = object\n"
                "    j.ext = je; j.sandbox = js\n"
                "    for n, m in (('jinja2', j), ('jinja2.exceptions', jexc), ('jinja2.ext', je), ('jinja2.sandbox', js)):\n"
                "        sys.modules[n] = m\n"
                "if importlib.util.find_spec('regex') is None:\n"
                "    r = types.ModuleType('regex'); r.compile = lambda pat, *a, **kw: pat\n"
                "    sys.modules['regex'] = r\n"
                "if importlib.util.find_spec('numpy') is None:\n"
                "    class _StubArr(list):\n"
                "        def astype(self, *a, **kw): return self\n"
                "        def reshape(self, *a, **kw): return self\n"
                "        def view(self, *a, **kw): return self\n"
                "        def tobytes(self): return b''\n"
                "        def __mul__(self, o): return self\n"
                "        def __rmul__(self, o): return self\n"
                "        def __add__(self, o): return self\n"
                "        def __radd__(self, o): return self\n"
                "        def __sub__(self, o): return self\n"
                "        def __rsub__(self, o): return self\n"
                "        def __truediv__(self, o): return self\n"
                "        def __neg__(self): return self\n"
                "        def __getitem__(self, i): return self\n"
                "    np_mod = types.ModuleType('numpy')\n"
                "    for _n in ('bool_', 'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64'):\n"
                "        setattr(np_mod, _n, int)\n"
                "    for _n in ('float16', 'float32', 'float64'):\n"
                "        setattr(np_mod, _n, float)\n"
                "    for _n in ('ndarray', 'dtype', 'generic', 'integer', 'floating'):\n"
                "        setattr(np_mod, _n, type(_n, (), {}))\n"
                "    for _fn in ('array', 'asarray', 'frombuffer', 'zeros', 'ones', 'arange'):\n"
                "        setattr(np_mod, _fn, lambda *a, **kw: _StubArr())\n"
                "    sys.modules['numpy'] = np_mod\n"
                "import strata_server, prepare_qwen4_gguf, package_qwen4_hf, package_dflash2_hf, serve.server, strata_cli.client, strata_tokenizer, gguf_reader, inkling_tokenizer, hy4_tokenizer, ling32_tokenizer, dflash2_pack, qwen4_split_gguf, iq_pack\n"
                "from tools.gguf_reader import GGUFFile\n"
                "from tools import inkling_tokenizer as pkg_ink_tok\n"
                "mods = [strata_server, prepare_qwen4_gguf, package_qwen4_hf, package_dflash2_hf, serve.server, strata_cli.client, strata_tokenizer, gguf_reader, inkling_tokenizer, hy4_tokenizer, ling32_tokenizer, dflash2_pack, qwen4_split_gguf, iq_pack, pkg_ink_tok]\n"
                "assert (srv / 'tools' / 'qwen4_neutral_profile.py').is_file()\n"
                "assert (srv / 'serve' / 'web' / 'index.html').is_file()\n"
                "assert (srv / 'strata_cli' / 'client.py').is_file()\n"
                "for m in mods:\n"
                "    p = pathlib.Path(m.__file__).resolve()\n"
                "    assert p.is_relative_to(srv), f'{m.__name__} imported from {p}, expected under {srv}'\n"
                "assert GGUFFile is not None\n"
                "print('STAGED_IMPORTS_OK')\n"
            )
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            env.pop("PYTHONPATH", None)
            res = subprocess.run(
                [sys.executable, "-B", "-c", probe_code],
                capture_output=True,
                text=True,
                cwd=str(staged_server),
                env=env,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, f"stdout={res.stdout}\nstderr={res.stderr}")
            self.assertIn("STAGED_IMPORTS_OK", res.stdout)


class TestDllClassificationAndBundling(unittest.TestCase):
    def _make_fake_toolkit_and_redist(self, root: Path) -> tuple[Path, Path]:
        cuda_root = root / "cuda"
        cuda_x64 = cuda_root / "bin" / "x64"
        _write_minimal_pe(cuda_x64 / "cudart64_13.dll", ["KERNEL32.dll"])
        _write_minimal_pe(cuda_x64 / "cublas64_13.dll", ["KERNEL32.dll", "cublasLt64_13.dll", "cudart64_13.dll"])
        _write_minimal_pe(cuda_x64 / "cublasLt64_13.dll", ["KERNEL32.dll", "cudart64_13.dll"])
        _write_minimal_pe(cuda_x64 / "nvrtc64_130_0.dll", ["KERNEL32.dll"])

        redist_root = root / "redist"
        crt = redist_root / "x64" / "Microsoft.VC143.CRT"
        omp = redist_root / "x64" / "Microsoft.VC143.OpenMP"
        _write_minimal_pe(crt / "msvcp140.dll", ["KERNEL32.dll", "vcruntime140.dll", "vcruntime140_1.dll", "ucrtbase.dll"])
        _write_minimal_pe(crt / "vcruntime140.dll", ["KERNEL32.dll", "ucrtbase.dll"])
        _write_minimal_pe(crt / "vcruntime140_1.dll", ["KERNEL32.dll", "vcruntime140.dll"])
        _write_minimal_pe(omp / "vcomp140.dll", ["KERNEL32.dll", "ucrtbase.dll"])
        return cuda_root, redist_root

    def test_cuda_dlls_go_to_cudart_and_vc_dlls_go_to_strata(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cuda_root, redist_root = self._make_fake_toolkit_and_redist(root)
            strata_stage = root / "stage_strata"
            cudart_stage = root / "stage_cudart"
            strata_stage.mkdir()

            _write_minimal_pe(
                strata_stage / "strata.exe",
                ["KERNEL32.dll", "nvcuda.dll", "cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"],
            )
            _write_minimal_pe(
                strata_stage / "strata-inkling.exe",
                ["KERNEL32.dll", "cudart64_13.dll", "cublas64_13.dll", "VCOMP140.DLL", "MSVCP140.dll"],
            )

            cudart_dlls = bwc.collect_cuda_dlls(cuda_root, 13, cudart_stage)
            self.assertEqual(sorted(d.lower() for d in cudart_dlls), ["cublas64_13.dll", "cublaslt64_13.dll", "cudart64_13.dll"])

            search_dirs = bwc.vc_redist_search_dirs(
                {"VCTOOLSREDISTDIR": str(redist_root), "PATH": str(cuda_root / "bin" / "x64")},
                cuda_root=cuda_root,
            )
            # CUDA bin dir must never be in VC redist search dirs
            for d in search_dirs:
                self.assertFalse(bwc._is_under(d, cuda_root))

            bundled = bwc.bundle_vc_redist_dlls(strata_stage, cudart_stage, search_dirs)
            # Transitive vcruntime140.dll & vcruntime140_1.dll pulled via msvcp140.dll!
            self.assertEqual(
                sorted(d.lower() for d in bundled),
                ["msvcp140.dll", "vcomp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"],
            )
            # Zero CUDA DLLs in strata_stage
            strata_names = {p.name.lower() for p in strata_stage.iterdir()}
            self.assertFalse(any(bwc.is_cuda_dll(n) for n in strata_names))

            # Combined audit passes cleanly via real binary_deps.uncovered()
            bwc.audit_combined_dlls(strata_stage, cudart_stage)

    def test_unknown_uncovered_dll_fails_build(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cuda_root, redist_root = self._make_fake_toolkit_and_redist(root)
            strata_stage = root / "stage_strata"
            cudart_stage = root / "stage_cudart"
            strata_stage.mkdir()

            # Even if mystery_vendor.dll exists on PATH, it is NOT a VC redistributable and must fail audit
            extra_dir = root / "extra_path"
            _write_minimal_pe(extra_dir / "mystery_vendor.dll", ["KERNEL32.dll"])
            _write_minimal_pe(strata_stage / "strata.exe", ["KERNEL32.dll", "cudart64_13.dll", "mystery_vendor.dll"])

            bwc.collect_cuda_dlls(cuda_root, 13, cudart_stage)
            search_dirs = bwc.vc_redist_search_dirs(
                {"VCTOOLSREDISTDIR": str(redist_root), "PATH": str(extra_dir)},
                cuda_root=cuda_root,
            )
            bwc.bundle_vc_redist_dlls(strata_stage, cudart_stage, search_dirs)
            with self.assertRaises(bwc.BuildError) as ctx:
                bwc.audit_combined_dlls(strata_stage, cudart_stage)
            self.assertIn("mystery_vendor.dll", str(ctx.exception))

    def test_unexpected_extra_cuda_dll_fails_build(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cuda_root, redist_root = self._make_fake_toolkit_and_redist(root)
            strata_stage = root / "stage_strata"
            cudart_stage = root / "stage_cudart"
            strata_stage.mkdir()

            _write_minimal_pe(strata_stage / "strata.exe", ["KERNEL32.dll", "cudart64_13.dll", "nvrtc64_130_0.dll"])
            bwc.collect_cuda_dlls(cuda_root, 13, cudart_stage)
            search_dirs = bwc.vc_redist_search_dirs({"VCTOOLSREDISTDIR": str(redist_root)}, cuda_root=cuda_root)
            bwc.bundle_vc_redist_dlls(strata_stage, cudart_stage, search_dirs)
            self.assertFalse((strata_stage / "nvrtc64_130_0.dll").exists())
            with self.assertRaises(bwc.BuildError) as ctx:
                bwc.audit_combined_dlls(strata_stage, cudart_stage)
            self.assertIn("nvrtc64_130_0.dll", str(ctx.exception))

    def test_missing_required_cuda_dll_fails(self):
        with tempfile.TemporaryDirectory() as td:
            cuda_root = Path(td) / "cuda"
            _write_minimal_pe(cuda_root / "bin" / "x64" / "cudart64_13.dll", ["KERNEL32.dll"])
            with self.assertRaises(bwc.BuildError) as ctx:
                bwc.collect_cuda_dlls(cuda_root, 13, Path(td) / "cudart")
            self.assertIn("cublas64_13.dll", str(ctx.exception))
            self.assertIn("cublasLt64_13.dll", str(ctx.exception))

    def test_pe32_skipped_in_favor_of_pe64_and_non_x64_fails_audit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cuda_root, redist_root = self._make_fake_toolkit_and_redist(root)
            x86_dir = root / "x86_first"
            pe32_vcomp = _write_minimal_pe(x86_dir / "vcomp140.dll", ["KERNEL32.dll"], pe32=True)
            self.assertFalse(bwc.is_pe_x64(pe32_vcomp))

            strata_stage = root / "stage_strata"
            cudart_stage = root / "stage_cudart"
            strata_stage.mkdir()
            _write_minimal_pe(strata_stage / "strata-inkling.exe", ["KERNEL32.dll", "cudart64_13.dll", "VCOMP140.DLL"])
            bwc.collect_cuda_dlls(cuda_root, 13, cudart_stage)

            # Put x86 PE32 directory BEFORE x64 redist directory: bundle_vc_redist_dlls must skip PE32 and pick PE32+
            search_dirs = [x86_dir, redist_root / "x64" / "Microsoft.VC143.OpenMP"]
            bundled = bwc.bundle_vc_redist_dlls(strata_stage, cudart_stage, search_dirs)
            self.assertEqual([d.lower() for d in bundled], ["vcomp140.dll"])
            self.assertTrue(bwc.is_pe_x64(strata_stage / "vcomp140.dll"))
            bwc.audit_combined_dlls(strata_stage, cudart_stage)

            # Overwriting staged DLL with PE32 must fail audit_combined_dlls
            _write_minimal_pe(strata_stage / "vcomp140.dll", ["KERNEL32.dll"], pe32=True)
            with self.assertRaises(bwc.BuildError) as ctx:
                bwc.audit_combined_dlls(strata_stage, cudart_stage)
            self.assertIn("PE32+ x64", str(ctx.exception))
            self.assertIn("vcomp140.dll", str(ctx.exception).lower())

            # PE32 CUDA DLL must fail collect_cuda_dlls
            bad_cuda = root / "bad_cuda"
            _write_minimal_pe(bad_cuda / "bin" / "x64" / "cudart64_13.dll", ["KERNEL32.dll"], pe32=True)
            _write_minimal_pe(bad_cuda / "bin" / "x64" / "cublas64_13.dll", ["KERNEL32.dll"])
            _write_minimal_pe(bad_cuda / "bin" / "x64" / "cublasLt64_13.dll", ["KERNEL32.dll"])
            with self.assertRaises(bwc.BuildError) as ctx2:
                bwc.collect_cuda_dlls(bad_cuda, 13, root / "bad_cudart")
            self.assertIn("non-x64", str(ctx2.exception))

    def test_debug_vc_dlls_rejected_and_fail_audit(self):
        for dbg in ("msvcp140d.dll", "vcruntime140_1d.dll", "vcomp140d.dll", "msvcp140d_atomic_wait.dll"):
            self.assertFalse(bwc.is_vc_redist_dll(dbg), f"Debug DLL must be rejected: {dbg}")
        for rel in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll", "vcomp140.dll"):
            self.assertTrue(bwc.is_vc_redist_dll(rel), f"Release DLL must be accepted: {rel}")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cuda_root, redist_root = self._make_fake_toolkit_and_redist(root)
            dbg_dir = root / "dbg_redist"
            _write_minimal_pe(dbg_dir / "msvcp140d.dll", ["KERNEL32.dll"])

            strata_stage = root / "stage_strata"
            cudart_stage = root / "stage_cudart"
            strata_stage.mkdir()
            _write_minimal_pe(strata_stage / "strata.exe", ["KERNEL32.dll", "cudart64_13.dll", "msvcp140d.dll"])
            bwc.collect_cuda_dlls(cuda_root, 13, cudart_stage)

            bundled = bwc.bundle_vc_redist_dlls(strata_stage, cudart_stage, [dbg_dir, redist_root / "x64" / "Microsoft.VC143.CRT"])
            self.assertEqual(bundled, [])
            self.assertFalse((strata_stage / "msvcp140d.dll").exists())
            with self.assertRaises(bwc.BuildError) as ctx:
                bwc.audit_combined_dlls(strata_stage, cudart_stage)
            self.assertIn("msvcp140d.dll", str(ctx.exception))

    def test_cudart_stage_vc_imports_bundled_into_strata_stage(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cuda_root, redist_root = self._make_fake_toolkit_and_redist(root)
            # Make cublas64_13.dll import msvcp140.dll (which transitively imports vcruntime140.dll + vcruntime140_1.dll)
            _write_minimal_pe(
                cuda_root / "bin" / "x64" / "cublas64_13.dll",
                ["KERNEL32.dll", "cublasLt64_13.dll", "cudart64_13.dll", "msvcp140.dll"],
            )
            strata_stage = root / "stage_strata"
            cudart_stage = root / "stage_cudart"
            strata_stage.mkdir()
            _write_minimal_pe(strata_stage / "strata.exe", ["KERNEL32.dll", "cudart64_13.dll", "cublas64_13.dll"])

            bwc.collect_cuda_dlls(cuda_root, 13, cudart_stage)
            search_dirs = bwc.vc_redist_search_dirs({"VCTOOLSREDISTDIR": str(redist_root)}, cuda_root=cuda_root)
            bundled = bwc.bundle_vc_redist_dlls(strata_stage, cudart_stage, search_dirs)
            self.assertEqual(
                sorted(d.lower() for d in bundled),
                ["msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"],
            )
            # VC DLLs must go ONLY into strata_stage, never into cudart_stage
            self.assertFalse((cudart_stage / "msvcp140.dll").exists())
            bwc.audit_combined_dlls(strata_stage, cudart_stage)


def _make_fake_python_tarball(dest_path: Path, *, include_non_x64_runtime: bool = False) -> tuple[Path, str]:
    """Build a synthetic standalone CPython `.tar.gz` with PE32+ x64 binaries plus prunable bloat/stubs."""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td)
        py = src / "python"
        _write_minimal_pe(py / "python.exe", ["KERNEL32.dll", "python312.dll", "VCRUNTIME140.dll"])
        _write_minimal_pe(py / "pythonw.exe", ["KERNEL32.dll", "python312.dll", "VCRUNTIME140.dll"])
        _write_minimal_pe(py / "python312.dll", ["KERNEL32.dll", "VCRUNTIME140.dll"])
        _write_minimal_pe(py / "vcruntime140.dll", ["KERNEL32.dll", "ucrtbase.dll"])
        _write_minimal_pe(py / "vcruntime140_1.dll", ["KERNEL32.dll", "vcruntime140.dll"])
        _write_minimal_pe(py / "DLLs" / "_ssl.pyd", ["KERNEL32.dll", "python312.dll", "VCRUNTIME140.dll", "libssl-3.dll", "libcrypto-3.dll"])
        _write_minimal_pe(py / "DLLs" / "_msi.pyd", ["KERNEL32.dll", "python312.dll", "Cabinet.dll", "msi.dll"])
        _write_minimal_pe(py / "DLLs" / "libssl-3.dll", ["KERNEL32.dll", "libcrypto-3.dll", "VCRUNTIME140.dll"])
        _write_minimal_pe(py / "DLLs" / "libcrypto-3.dll", ["KERNEL32.dll", "VCRUNTIME140.dll"])
        # Dangling Tcl/Tk files that prune_bundled_python must remove
        _write_minimal_pe(py / "DLLs" / "_tkinter.pyd", ["KERNEL32.dll", "python312.dll", "tcl86t.dll", "tk86t.dll"])
        _write_minimal_pe(py / "DLLs" / "tcl86t.dll", ["KERNEL32.dll"])
        _write_minimal_pe(py / "DLLs" / "tk86t.dll", ["KERNEL32.dll"])
        # Non-runtime directories & PE32 stubs that prune_bundled_python must strip
        _write_minimal_pe(py / "Lib" / "site-packages" / "pip" / "_vendor" / "distlib" / "t32.exe", ["KERNEL32.dll"], pe32=True)
        (py / "Lib" / "site-packages" / "pip-24.2.dist-info" / "METADATA").parent.mkdir(parents=True, exist_ok=True)
        (py / "Lib" / "site-packages" / "pip-24.2.dist-info" / "METADATA").write_text("Name: pip\n", encoding="utf-8")
        _write_minimal_pe(py / "Lib" / "site-packages" / "setuptools" / "cli-32.exe", ["KERNEL32.dll"], pe32=True)
        (py / "Lib" / "site-packages" / "wheel" / "__init__.py").parent.mkdir(parents=True, exist_ok=True)
        (py / "Lib" / "site-packages" / "wheel" / "__init__.py").write_text("", encoding="utf-8")
        _write_minimal_pe(py / "Lib" / "venv" / "scripts" / "nt" / "venvlauncher.exe", ["KERNEL32.dll"], pe32=True)
        (py / "Lib" / "ensurepip" / "_bundled" / "pip.whl").parent.mkdir(parents=True, exist_ok=True)
        (py / "Lib" / "ensurepip" / "_bundled" / "pip.whl").write_bytes(b"zip")
        (py / "Lib" / "test" / "test_all.py").parent.mkdir(parents=True, exist_ok=True)
        (py / "Lib" / "test" / "test_all.py").write_text("", encoding="utf-8")
        (py / "Lib" / "idlelib" / "idle.py").parent.mkdir(parents=True, exist_ok=True)
        (py / "Lib" / "idlelib" / "idle.py").write_text("", encoding="utf-8")
        (py / "Lib" / "tkinter" / "__init__.py").parent.mkdir(parents=True, exist_ok=True)
        (py / "Lib" / "tkinter" / "__init__.py").write_text("", encoding="utf-8")
        (py / "Lib" / "turtledemo" / "__init__.py").parent.mkdir(parents=True, exist_ok=True)
        (py / "Lib" / "turtledemo" / "__init__.py").write_text("", encoding="utf-8")
        (py / "Lib" / "lib2to3" / "__init__.py").parent.mkdir(parents=True, exist_ok=True)
        (py / "Lib" / "lib2to3" / "__init__.py").write_text("", encoding="utf-8")
        (py / "Lib" / "__pycache__" / "os.cpython-312.pyc").parent.mkdir(parents=True, exist_ok=True)
        (py / "Lib" / "__pycache__" / "os.cpython-312.pyc").write_bytes(b"pyc")
        (py / "tcl" / "init.tcl").parent.mkdir(parents=True, exist_ok=True)
        (py / "tcl" / "init.tcl").write_text("", encoding="utf-8")
        _write_minimal_pe(py / "Scripts" / "pip.exe", ["KERNEL32.dll"])
        (py / "include" / "Python.h").parent.mkdir(parents=True, exist_ok=True)
        (py / "include" / "Python.h").write_text("/* h */\n", encoding="utf-8")
        (py / "libs" / "python312.lib").parent.mkdir(parents=True, exist_ok=True)
        (py / "libs" / "python312.lib").write_bytes(b"lib")
        (py / "python312.pdb").write_bytes(b"pdb")
        if include_non_x64_runtime:
            _write_minimal_pe(py / "DLLs" / "bad32.pyd", ["KERNEL32.dll"], pe32=True)

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(dest_path, "w:gz") as tf:
            tf.add(py, arcname="python")
    return dest_path, bwc.sha256_file(dest_path)


class TestBundledPythonHelpers(unittest.TestCase):
    def test_filter_requirements_lock_real_file(self):
        real_lock = REPO_ROOT / bwc.PYTHON_LOCK_REL
        filtered = bwc.filter_requirements_lock(real_lock, bwc.SERVER_PYTHON_PACKAGES)
        specs = bwc.parse_lock_package_specs(filtered)
        names = [s.split("==")[0] for s in specs]
        self.assertEqual(names, list(bwc.SERVER_PYTHON_PACKAGES))

        # Every selected package block carries a 64-hex SHA-256 hash
        self.assertEqual(len(specs), len(bwc.SERVER_PYTHON_PACKAGES))
        self.assertGreaterEqual(filtered.count("--hash=sha256:"), len(bwc.SERVER_PYTHON_PACKAGES))

        # Non-server TUI/CLI packages must be excluded
        low = filtered.lower()
        for excluded in ("textual==", "rich==", "requests==", "tqdm==", "pyyaml==", "colorama=="):
            self.assertNotIn(excluded, low)

        # Missing required package raises BuildError clearly
        with self.assertRaises(bwc.BuildError) as ctx:
            bwc.filter_requirements_lock(real_lock, (*bwc.SERVER_PYTHON_PACKAGES, "nonexistent-pkg"))
        self.assertIn("nonexistent-pkg", str(ctx.exception))

        # Entry without --hash=sha256 raises BuildError
        with tempfile.TemporaryDirectory() as td:
            bad_lock = Path(td) / "bad.txt"
            bad_lock.write_text("jinja2==3.1.6\n", encoding="utf-8")
            with self.assertRaises(bwc.BuildError) as ctx2:
                bwc.filter_requirements_lock(bad_lock, ("jinja2",))
            self.assertIn("--hash=sha256", str(ctx2.exception))

    def test_fetch_standalone_python_atomic_download_cache_reuse_and_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_tar, digest = _make_fake_python_tarball(root / "src.tar.gz")
            payload = src_tar.read_bytes()
            cache_dir = root / "cache"
            pin = {
                "file": "cpython-3.12.15+20261009-x86_64-pc-windows-msvc-install_only.tar.gz",
                "sha256": digest,
                "url": "https://example.invalid/cpython.tar.gz",
            }
            calls = {"n": 0}

            def fake_urlopen(req, timeout=None, context=None):
                calls["n"] += 1
                self.assertEqual(req.full_url, pin["url"])
                self.assertIsNotNone(context)
                return io.BytesIO(payload)

            with redirect_stdout(io.StringIO()):
                p1 = bwc.fetch_standalone_python(cache_dir, pin=pin, urlopen_fn=fake_urlopen)
                self.assertEqual(calls["n"], 1)
                self.assertTrue(p1.is_file())
                self.assertEqual(bwc.sha256_file(p1), digest)
                # No leftover .part files
                self.assertEqual([p for p in cache_dir.iterdir() if ".part" in p.name], [])

                # Second call reuses verified cached tarball without network!
                p2 = bwc.fetch_standalone_python(cache_dir, pin=pin, urlopen_fn=fake_urlopen)
                self.assertEqual(p2, p1)
                self.assertEqual(calls["n"], 1)

                # Bad SHA-256 fails and removes .part file
                bad_pin = {**pin, "sha256": "0" * 64}
                with self.assertRaises(bwc.BuildError) as ctx:
                    bwc.fetch_standalone_python(root / "cache_bad", pin=bad_pin, urlopen_fn=fake_urlopen)
                self.assertIn("SHA-256 mismatch", str(ctx.exception))
                self.assertEqual(list((root / "cache_bad").iterdir()), [])

                # HTTPException during streaming read is converted cleanly to BuildError and cleans up .part
                class _TruncatedResp:
                    def __enter__(self):
                        return self
                    def __exit__(self, *_a):
                        return False
                    def read(self, _n=-1):
                        raise http.client.IncompleteRead(b"partial")

                with self.assertRaises(bwc.BuildError) as ctx_http:
                    bwc.fetch_standalone_python(
                        root / "cache_http_err",
                        pin=pin,
                        urlopen_fn=lambda *_a, **_kw: _TruncatedResp(),
                    )
                self.assertIn("Failed to download standalone CPython", str(ctx_http.exception))
                self.assertEqual(list((root / "cache_http_err").iterdir()), [])

    def test_extract_standalone_python_safe_and_rejects_traversal_and_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            good_tar, _ = _make_fake_python_tarball(root / "good.tar.gz")
            out_ok = root / "ok"
            out_ok.mkdir()
            py_exe = bwc.extract_standalone_python(good_tar, out_ok)
            self.assertEqual(py_exe, out_ok / "python" / "python.exe")
            self.assertTrue(py_exe.is_file())

            # Traversal member rejected
            trav_tar = root / "trav.tar.gz"
            with tarfile.open(trav_tar, "w:gz") as tf:
                ti = tarfile.TarInfo(name="python/../../escape.txt")
                data = b"pwn"
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
            with self.assertRaises(bwc.BuildError):
                bwc.extract_standalone_python(trav_tar, root / "out_trav")

            # Outside python/ member rejected
            outside_tar = root / "outside.tar.gz"
            with tarfile.open(outside_tar, "w:gz") as tf:
                ti = tarfile.TarInfo(name="strata.exe")
                ti.size = 3
                tf.addfile(ti, io.BytesIO(b"bad"))
            with self.assertRaises(bwc.BuildError):
                bwc.extract_standalone_python(outside_tar, root / "out_out")

            # Symlink member rejected
            sym_tar = root / "sym.tar.gz"
            with tarfile.open(sym_tar, "w:gz") as tf:
                ti = tarfile.TarInfo(name="python/link.txt")
                ti.type = tarfile.SYMTYPE
                ti.linkname = "../secret.txt"
                tf.addfile(ti)
            with self.assertRaises(bwc.BuildError):
                bwc.extract_standalone_python(sym_tar, root / "out_sym")

    def test_prune_bundled_python_strips_bloat_and_catches_non_x64(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tar_path, _ = _make_fake_python_tarball(root / "py.tar.gz")
            stage = root / "stage"
            stage.mkdir()
            bwc.extract_standalone_python(tar_path, stage)
            py_dir = stage / "python"

            # Add a valid x64 wheel .pyd and a __pycache__ inside site-packages
            _write_minimal_pe(
                py_dir / "Lib" / "site-packages" / "regex" / "_regex.cp312-win_amd64.pyd",
                ["KERNEL32.dll", "python312.dll", "VCRUNTIME140.dll"],
            )
            (py_dir / "Lib" / "site-packages" / "regex" / "__pycache__").mkdir(parents=True)
            (py_dir / "Lib" / "site-packages" / "regex" / "__pycache__" / "r.pyc").write_bytes(b"x")

            pruned = bwc.prune_bundled_python(py_dir)
            self.assertTrue(len(pruned) > 0)

            for gone in (
                "Lib/site-packages/pip",
                "Lib/site-packages/pip-24.2.dist-info",
                "Lib/site-packages/setuptools",
                "Lib/site-packages/wheel",
                "Lib/ensurepip",
                "Lib/venv",
                "Lib/test",
                "Lib/idlelib",
                "Lib/tkinter",
                "Lib/turtledemo",
                "Lib/lib2to3",
                "tcl",
                "Scripts",
                "include",
                "libs",
                "DLLs/_tkinter.pyd",
                "DLLs/tcl86t.dll",
                "DLLs/tk86t.dll",
                "python312.pdb",
            ):
                self.assertFalse((py_dir / gone).exists(), f"Expected pruned path to be gone: {gone}")
            self.assertEqual(list(py_dir.rglob("__pycache__")), [])
            self.assertEqual(list(py_dir.rglob("*.pdb")), [])
            self.assertTrue((py_dir / "python.exe").is_file())
            self.assertTrue((py_dir / "Lib" / "site-packages" / "regex" / "_regex.cp312-win_amd64.pyd").is_file())

            # Any leftover non-x64 .exe, .dll, or .pyd must raise BuildError
            for bad_rel in ("DLLs/bad32.pyd", "DLLs/bad32.dll", "bad32.exe"):
                bad_path = py_dir / bad_rel
                _write_minimal_pe(bad_path, ["KERNEL32.dll"], pe32=True)
                with self.subTest(bad_rel=bad_rel), self.assertRaises(bwc.BuildError) as ctx:
                    bwc.prune_bundled_python(py_dir)
                self.assertIn(bad_rel, str(ctx.exception))
                bad_path.unlink()

    def test_audit_combined_dlls_with_bundled_python_and_pyd_checks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            strata_stage = root / "strata"
            cudart_stage = root / "cudart"
            strata_stage.mkdir()
            cudart_stage.mkdir()

            _write_minimal_pe(strata_stage / "strata.exe", ["KERNEL32.dll", "cudart64_13.dll", "vcruntime140.dll"])
            _write_minimal_pe(strata_stage / "vcruntime140.dll", ["KERNEL32.dll", "ucrtbase.dll"])
            _write_minimal_pe(cudart_stage / "cudart64_13.dll", ["KERNEL32.dll"])

            tar_path, _ = _make_fake_python_tarball(root / "py.tar.gz")
            bwc.extract_standalone_python(tar_path, strata_stage)
            _write_minimal_pe(
                strata_stage / "python" / "Lib" / "site-packages" / "PIL" / "_imaging.cp312-win_amd64.pyd",
                ["KERNEL32.dll", "python312.dll", "VCRUNTIME140.dll"],
            )
            bwc.prune_bundled_python(strata_stage / "python")

            # Clean pass with engine + cudart + bundled python (including DLLs/*.pyd, _msi.pyd -> Cabinet.dll, site-packages/*.pyd)
            bwc.audit_combined_dlls(strata_stage, cudart_stage)

            # Non-x64 .pyd in site-packages fails audit_combined_dlls
            bad_pyd = strata_stage / "python" / "Lib" / "site-packages" / "PIL" / "_bad32.pyd"
            _write_minimal_pe(bad_pyd, ["KERNEL32.dll", "python312.dll"], pe32=True)
            with self.assertRaises(bwc.BuildError) as ctx:
                bwc.audit_combined_dlls(strata_stage, cudart_stage)
            self.assertIn("_bad32.pyd", str(ctx.exception))
            bad_pyd.unlink()

            # Uncovered DLL imported by a .pyd fails audit_combined_dlls
            missing_dep_pyd = strata_stage / "python" / "Lib" / "site-packages" / "PIL" / "_missing.pyd"
            _write_minimal_pe(missing_dep_pyd, ["KERNEL32.dll", "python312.dll", "mystery_missing.dll"])
            with self.assertRaises(bwc.BuildError) as ctx2:
                bwc.audit_combined_dlls(strata_stage, cudart_stage)
            self.assertIn("mystery_missing.dll", str(ctx2.exception))
            missing_dep_pyd.unlink()

            # Top-level engine binary must NOT pass by relying on vcruntime140.dll inside python/
            (strata_stage / "vcruntime140.dll").unlink()
            with self.assertRaises(bwc.BuildError) as ctx3:
                bwc.audit_combined_dlls(strata_stage, cudart_stage)
            self.assertIn("vcruntime140.dll", str(ctx3.exception).lower())


class TestEndToEndMockedPackaging(unittest.TestCase):
    def _run_mocked_build(
        self,
        root: Path,
        extra_argv: list[str] | None = None,
    ) -> tuple[dict, list[dict], list[dict], int]:
        cuda_root = root / "cuda135"
        (cuda_root / "bin").mkdir(parents=True)
        (cuda_root / "bin" / "nvcc.exe").write_bytes(b"stub")
        _write_minimal_pe(cuda_root / "bin" / "x64" / "cudart64_13.dll", ["KERNEL32.dll"])
        _write_minimal_pe(cuda_root / "bin" / "x64" / "cublas64_13.dll", ["KERNEL32.dll", "cublasLt64_13.dll"])
        _write_minimal_pe(cuda_root / "bin" / "x64" / "cublasLt64_13.dll", ["KERNEL32.dll", "cudart64_13.dll"])

        redist_root = root / "redist"
        crt = redist_root / "x64" / "Microsoft.VC143.CRT"
        omp = redist_root / "x64" / "Microsoft.VC143.OpenMP"
        _write_minimal_pe(crt / "msvcp140.dll", ["KERNEL32.dll", "vcruntime140.dll", "vcruntime140_1.dll", "ucrtbase.dll"])
        _write_minimal_pe(crt / "vcruntime140.dll", ["KERNEL32.dll", "ucrtbase.dll"])
        _write_minimal_pe(crt / "vcruntime140_1.dll", ["KERNEL32.dll"])
        _write_minimal_pe(omp / "vcomp140.dll", ["KERNEL32.dll"])

        fake_py_tar, fake_py_sha = _make_fake_python_tarball(root / "fake_cpython.tar.gz")
        fake_py_bytes = fake_py_tar.read_bytes()

        build_dir = root / "build"
        out_dir = root / "dist"
        summary_path = root / "summary.json"
        smoke_calls: list[dict] = []
        pip_calls: list[dict] = []
        download_count = {"n": 0}

        def fake_urlopen(req, timeout=None, context=None):
            download_count["n"] += 1
            return io.BytesIO(fake_py_bytes)

        def fake_runner(cmd, **kwargs):
            if isinstance(cmd, list) and cmd and str(cmd[0]).endswith("nvcc.exe"):
                return SimpleNamespace(returncode=0, stdout="Cuda compilation tools, release 13.5, V13.5.37\n", stderr="")
            if isinstance(cmd, list) and cmd and cmd[0] == "git":
                if "describe" in cmd:
                    return SimpleNamespace(returncode=0, stdout="v0.2.29-test\n", stderr="")
                if "rev-parse" in cmd:
                    return SimpleNamespace(returncode=0, stdout="deadbeef1234\n", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            if isinstance(cmd, list) and len(cmd) >= 4 and cmd[1:4] == ["-m", "pip", "install"]:
                pip_calls.append({"cmd": list(cmd), "env": dict(kwargs.get("env") or {})})
                py_dir = Path(cmd[0]).parent
                sp = py_dir / "Lib" / "site-packages"
                _write_minimal_pe(
                    sp / "regex" / "_regex.cp312-win_amd64.pyd",
                    ["KERNEL32.dll", "python312.dll", "VCRUNTIME140.dll"],
                )
                _write_minimal_pe(
                    sp / "PIL" / "_imaging.cp312-win_amd64.pyd",
                    ["KERNEL32.dll", "python312.dll", "VCRUNTIME140.dll"],
                )
                (sp / "jinja2" / "__init__.py").parent.mkdir(parents=True, exist_ok=True)
                (sp / "jinja2" / "__init__.py").write_text("__version__ = '3.1.6'\n", encoding="utf-8")
                (sp / "jinja2" / "__pycache__").mkdir(parents=True, exist_ok=True)
                (sp / "jinja2" / "__pycache__" / "__init__.cpython-312.pyc").write_bytes(b"pyc")
                return SimpleNamespace(returncode=0, stdout="Successfully installed\n", stderr="")
            if isinstance(cmd, list) and len(cmd) >= 3 and ("--version" in cmd or "-c" in cmd):
                smoke_calls.append({"cmd": list(cmd), "env": dict(kwargs.get("env") or {})})
                if "--version" in cmd:
                    return SimpleNamespace(
                        returncode=0,
                        stdout="strata_server test-build (packaged)\nstrata-inkling: 0.1.74\nstrata geometry: q4_lite\n",
                        stderr="",
                    )
                return SimpleNamespace(
                    returncode=0,
                    stdout="bundled imports ok: jinja2=3.1.6 regex=2026.9.10 PIL=13.0.0 psutil=7.2.2 zstandard=0.25.0\n",
                    stderr="",
                )
            if isinstance(cmd, list) and "--build" in cmd:
                bdir = Path(cmd[cmd.index("--build") + 1])
                target = cmd[cmd.index("--target") + 1]
                if target == "strata":
                    _write_minimal_pe(
                        bdir / "strata.exe",
                        ["KERNEL32.dll", "nvcuda.dll", "cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"],
                    )
                elif target == "strata-inkling":
                    _write_minimal_pe(
                        bdir / "strata-inkling.exe",
                        ["KERNEL32.dll", "cudart64_13.dll", "cublas64_13.dll", "VCOMP140.DLL", "MSVCP140.dll"],
                    )
                elif target == "strata-vision":
                    _write_minimal_pe(
                        bdir / "bin" / "strata-vision.exe",
                        ["KERNEL32.dll", "cudart64_13.dll", "cublas64_13.dll"],
                    )
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def fake_which(name, path=None):
            mapping = {
                "cl": r"C:\VS\cl.exe",
                "cmake": r"C:\CMake\cmake.exe",
                "ninja": r"C:\Ninja\ninja.exe",
                "ccache": r"C:\Tools\ccache.exe",
            }
            return mapping.get(name)

        env = {
            "CUDA_PATH_V13_5": str(cuda_root),
            "VCTOOLSREDISTDIR": str(redist_root),
            "PATH": str(cuda_root / "bin" / "x64") + os.pathsep + r"C:\Windows\System32",
            "PIP_USER": "1",
            "PIP_TARGET": r"C:\bad-target",
            "PIP_PREFIX": r"C:\bad-prefix",
            "PIP_NO_INDEX": "1",
            "PIP_FIND_LINKS": r"C:\bad-links",
            "PIP_CONSTRAINT": r"C:\bad-constraints.txt",
            "PIP_BUILD_CONSTRAINT": r"C:\bad-build-constraints.txt",
        }
        argv = [
            "--cuda", "13.5",
            "--build-id", "test-build",
            "--build-dir", str(build_dir),
            "--out", str(out_dir),
            "--summary-json", str(summary_path),
            *(extra_argv or []),
        ]
        patched_pin = {**bwc.BUNDLED_PYTHON_PIN, "sha256": fake_py_sha}
        with (
            mock.patch.object(bwc, "_is_windows_host", return_value=True),
            mock.patch.object(bwc, "BUNDLED_PYTHON_PIN", patched_pin),
            redirect_stdout(io.StringIO()),
        ):
            rc = bwc.main(
                argv,
                repo=REPO_ROOT,
                environ=env,
                runner=fake_runner,
                which_fn=fake_which,
                urlopen_fn=fake_urlopen,
            )
        self.assertEqual(rc, 0)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        return summary, smoke_calls, pip_calls, download_count["n"]

    def test_full_mocked_packaging_zips_sha256_build_info_and_summary(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            summary, smoke_calls, pip_calls, downloads = self._run_mocked_build(root)

            self.assertFalse(summary["dry_run"])
            self.assertFalse(summary["skip_python"])
            self.assertEqual(summary["build_id"], "test-build")
            self.assertEqual(summary["cuda_version"], "13.5")
            self.assertEqual(summary["binaries"], ["strata.exe", "strata-inkling.exe", "strata-vision.exe"])
            self.assertEqual(summary["bundled_python"], bwc.BUNDLED_PYTHON_VERSION)
            self.assertEqual(
                [p.split("==")[0] for p in summary["bundled_python_packages"]],
                list(bwc.SERVER_PYTHON_PACKAGES),
            )
            self.assertEqual(downloads, 1)

            # Verify pip install command flags and isolated env
            self.assertEqual(len(pip_calls), 1)
            pip_cmd = pip_calls[0]["cmd"]
            self.assertTrue(pip_cmd[0].replace("\\", "/").endswith("python/python.exe"))
            for flag in ("--require-hashes", "--no-deps", "--only-binary=:all:", "--no-warn-script-location", "--cache-dir"):
                self.assertIn(flag, pip_cmd)
            pip_env = pip_calls[0]["env"]
            self.assertEqual(pip_env.get("PYTHONNOUSERSITE"), "1")
            self.assertEqual(pip_env.get("PYTHONUTF8"), "1")
            self.assertEqual(pip_env.get("PIP_DISABLE_PIP_VERSION_CHECK"), "1")
            self.assertNotIn("PYTHONPATH", pip_env)
            self.assertNotIn("PYTHONHOME", pip_env)
            for scrubbed in (
                "PIP_USER",
                "PIP_TARGET",
                "PIP_PREFIX",
                "PIP_NO_INDEX",
                "PIP_FIND_LINKS",
                "PIP_CONSTRAINT",
                "PIP_BUILD_CONSTRAINT",
            ):
                self.assertNotIn(scrubbed, pip_env)

            # Verify BOTH smoke test calls ran with bundled python/python.exe -I -B
            self.assertEqual(len(smoke_calls), 2)
            for sc in smoke_calls:
                self.assertTrue(sc["cmd"][0].replace("\\", "/").endswith("python/python.exe"))
                self.assertIn("-I", sc["cmd"])
                self.assertEqual(sc["env"].get("PYTHONNOUSERSITE"), "1")
                self.assertEqual(sc["env"].get("PYTHONUTF8"), "1")
                self.assertEqual(sc["env"].get("PYTHONDONTWRITEBYTECODE"), "1")
                # CUDA toolkit dir must be stripped from smoke-test PATH so staged cudart is actually tested
                self.assertNotIn("cuda135", sc["env"].get("PATH", "").lower())
            self.assertIn("--version", smoke_calls[0]["cmd"])
            self.assertIn("-c", smoke_calls[1]["cmd"])
            probe_src = smoke_calls[1]["cmd"][smoke_calls[1]["cmd"].index("-c") + 1]
            for mod in (
                "serve.server",
                "strata_cli.client",
                "jinja2",
                "numpy",
                "regex",
                "PIL",
                "from PIL import Image",
                "psutil",
                "zstandard",
                "strata_tokenizer",
                "prepare_qwen4_gguf",
                "package_dflash2_hf",
                "qwen4_split_gguf",
                "iq_pack",
                "dflash2_pack",
                "ssl",
                "sqlite3",
                "ctypes",
                "multiprocessing",
            ):
                self.assertIn(mod, probe_src)

            # Check Strata ZIP + SHA-256
            strata_zip = Path(summary["artifacts"]["strata"]["path"])
            strata_sha_file = Path(summary["artifacts"]["strata"]["sha256_path"])
            self.assertEqual(strata_zip.name, "strata-test-build-bin-win-cuda-13.5-x64.zip")
            self.assertTrue(strata_zip.is_file())
            self.assertTrue(strata_sha_file.is_file())
            actual_strata_sha = hashlib.sha256(strata_zip.read_bytes()).hexdigest()
            self.assertEqual(summary["artifacts"]["strata"]["sha256"], actual_strata_sha)
            self.assertEqual(strata_sha_file.read_text(encoding="utf-8").strip(), f"{actual_strata_sha}  {strata_zip.name}")

            with zipfile.ZipFile(strata_zip) as zf:
                names = set(zf.namelist())
                self.assertIn("strata.exe", names)
                self.assertIn("strata-inkling.exe", names)
                self.assertIn("strata-vision.exe", names)
                self.assertIn("run-strata.ps1", names)
                self.assertIn("server/prepare_qwen4_gguf.py", names)
                self.assertIn("server/package_qwen4_hf.py", names)
                self.assertIn("server/package_dflash2_hf.py", names)
                self.assertIn("server/tools/qwen4_split_gguf.py", names)
                self.assertIn("server/tools/iq_pack.py", names)
                self.assertIn("server/tools/qwen4_neutral_profile.py", names)
                self.assertIn("server/tools/dflash2_pack.py", names)
                self.assertIn("build-info.json", names)
                self.assertIn("LICENSE", names)
                for notice in (
                    "licenses/BASALT-MIT.txt",
                    "licenses/STRATA-NVFP4-MIT.txt",
                    "licenses/UPSTREAM-PRS-MIT.txt",
                    "licenses/DFLASH2-TJM8874-MIT.txt",
                    "licenses/strata-static-components.txt",
                    "licenses/microsoft-vc-runtime.txt",
                ):
                    self.assertIn(notice, names)
                self.assertNotIn("licenses/QWEN4-35B-A3B-APACHE-2.0.txt", names)
                self.assertNotIn("licenses/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt", names)
                self.assertIn("python/python.exe", names)
                self.assertIn("python/python312.dll", names)
                self.assertIn("python/Lib/site-packages/sitecustomize.py", names)
                self.assertIn("python/Lib/site-packages/regex/_regex.cp312-win_amd64.pyd", names)
                self.assertIn("python/Lib/site-packages/PIL/_imaging.cp312-win_amd64.pyd", names)
                self.assertIn("server/strata_server.py", names)
                self.assertIn("server/serve/server.py", names)
                self.assertIn("server/tools/strata_tokenizer.py", names)
                self.assertIn("server/tools/gguf_reader.py", names)
                low_names = {n.lower() for n in names}
                self.assertIn("vcomp140.dll", low_names)
                self.assertIn("msvcp140.dll", low_names)
                self.assertIn("vcruntime140.dll", low_names)
                self.assertIn("vcruntime140_1.dll", low_names)
                self.assertFalse(any(bwc.is_cuda_dll(Path(n).name) for n in names))
                self.assertFalse(any("__pycache__" in n or "/test_" in n for n in names))
                # The runtime must carry the web UI and the telemetry client (regression:
                # SERVER_EXCLUDED_DIRS once dropped serve/web, strata_cli was never staged).
                self.assertIn("server/serve/web/index.html", names)
                self.assertIn("server/serve/web/monitor.html", names)
                self.assertIn("server/strata_cli/__init__.py", names)
                self.assertIn("server/strata_cli/client.py", names)
                self.assertFalse(any(n.startswith(("python/Scripts/", "python/include/", "python/libs/", "python/tcl/")) for n in names))
                self.assertFalse(any(n.endswith(".pdb") for n in names))

                build_info = json.loads(zf.read("build-info.json").decode("utf-8"))
                self.assertEqual(build_info["version"], "test-build")
                self.assertEqual(build_info["backend"], "cuda")
                self.assertEqual(build_info["geometry"], "q4_lite")
                self.assertEqual(build_info["cuda_version"], "13.5")
                self.assertEqual(build_info["bundled_python"], bwc.BUNDLED_PYTHON_VERSION)
                self.assertEqual(build_info["bundled_python_packages"], summary["bundled_python_packages"])

                # Extract and verify packaged strata_server.py --version --skip-engine-check reads build-info.json cleanly under -I
                extract_dir = root / "extracted"
                zf.extractall(extract_dir)
                ver_res = subprocess.run(
                    [sys.executable, "-I", "-B", str(extract_dir / "server" / "strata_server.py"), "--version", "--skip-engine-check"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(ver_res.returncode, 0, ver_res.stderr)
                self.assertIn("strata_server test-build (packaged)", ver_res.stdout)
                self.assertIn("backend=cuda", ver_res.stdout)

            # Check Cudart ZIP + SHA-256
            cudart_zip = Path(summary["artifacts"]["cudart"]["path"])
            cudart_sha_file = Path(summary["artifacts"]["cudart"]["sha256_path"])
            self.assertEqual(cudart_zip.name, "cudart-strata-bin-win-cuda-13.5-x64.zip")
            self.assertTrue(cudart_zip.is_file())
            self.assertTrue(cudart_sha_file.is_file())
            actual_cudart_sha = hashlib.sha256(cudart_zip.read_bytes()).hexdigest()
            self.assertEqual(summary["artifacts"]["cudart"]["sha256"], actual_cudart_sha)
            self.assertEqual(cudart_sha_file.read_text(encoding="utf-8").strip(), f"{actual_cudart_sha}  {cudart_zip.name}")
            with zipfile.ZipFile(cudart_zip) as zf:
                self.assertEqual(sorted(n.lower() for n in zf.namelist()), ["cublas64_13.dll", "cublaslt64_13.dll", "cudart64_13.dll"])

    def test_skip_python_uses_host_smoke_test_and_records_null_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            summary, smoke_calls, pip_calls, downloads = self._run_mocked_build(
                root,
                extra_argv=["--skip-python"],
            )
            self.assertEqual(downloads, 0)
            self.assertEqual(pip_calls, [])
            self.assertTrue(summary["skip_python"])
            self.assertIsNone(summary["bundled_python"])
            self.assertEqual(summary["bundled_python_packages"], [])
            self.assertEqual(len(smoke_calls), 1)
            self.assertEqual(smoke_calls[0]["cmd"][0], sys.executable)
            self.assertIn("-I", smoke_calls[0]["cmd"])
            self.assertIn("--version", smoke_calls[0]["cmd"])

            with zipfile.ZipFile(summary["artifacts"]["strata"]["path"]) as zf:
                names = zf.namelist()
                self.assertFalse(any(n.startswith("python/") for n in names))
                build_info = json.loads(zf.read("build-info.json").decode("utf-8"))
                self.assertIsNone(build_info["bundled_python"])
                self.assertEqual(build_info["bundled_python_packages"], [])

    def test_skip_vision_skip_cudart_and_skip_smoke_test(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            summary, smoke_calls, _pip_calls, _downloads = self._run_mocked_build(
                root,
                extra_argv=["--skip-vision", "--skip-cudart", "--skip-smoke-test", "--skip-python"],
            )
            self.assertEqual(smoke_calls, [])
            self.assertEqual(summary["binaries"], ["strata.exe", "strata-inkling.exe"])
            self.assertIn("strata", summary["artifacts"])
            self.assertNotIn("cudart", summary["artifacts"])
            with zipfile.ZipFile(summary["artifacts"]["strata"]["path"]) as zf:
                self.assertNotIn("strata-vision.exe", zf.namelist())
                self.assertFalse(any(n.startswith("python/") for n in zf.namelist()))


class TestDryRunPythonAndPowerShell(unittest.TestCase):
    def test_dry_run_via_python_cli(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "dist"
            build_dir = Path(td) / "build"
            py_cache = Path(td) / "custom-py-cache"
            summary_path = Path(td) / "dry-summary.json"
            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(HERE / "build_windows_cuda.py"),
                    "--dry-run",
                    "--build-id", "dry1",
                    "--build-dir", str(build_dir),
                    "--python-cache-dir", str(py_cache),
                    "--out", str(out_dir),
                    "--summary-json", str(summary_path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, f"stdout={res.stdout}\nstderr={res.stderr}")
            self.assertIn("strata_configure", res.stdout)
            self.assertIn("inkling_configure", res.stdout)
            self.assertIn("vision_configure", res.stdout)
            self.assertIn(f"python={bwc.BUNDLED_PYTHON_VERSION}", res.stdout)
            self.assertIn("jinja2==", res.stdout)
            self.assertFalse(build_dir.exists())
            self.assertFalse(py_cache.exists())
            self.assertFalse(out_dir.exists())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertTrue(summary["dry_run"])
            self.assertFalse(summary["skip_python"])
            self.assertEqual(summary["bundled_python"], bwc.BUNDLED_PYTHON_VERSION)
            self.assertEqual(
                [p.split("==")[0] for p in summary["bundled_python_packages"]],
                list(bwc.SERVER_PYTHON_PACKAGES),
            )
            self.assertEqual(summary["python_cache_dir"], str(py_cache.resolve()))
            self.assertEqual(summary["cuda_archs"], "75-real;80-real;86-real;89-real;120-real;120-virtual")

    @unittest.skipUnless(sys.platform == "win32" and shutil.which("powershell.exe"), "Windows PowerShell required")
    def test_dry_run_via_powershell_wrapper(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "dist"
            build_dir = Path(td) / "build"
            py_cache = Path(td) / "ps-py-cache"
            summary_path = Path(td) / "ps-summary.json"
            ps1 = HERE / "build_windows_cuda.ps1"
            res = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-ExecutionPolicy", "Bypass",
                    "-File", str(ps1),
                    "-DryRun",
                    "-Archs", "86;120",
                    "-BuildId", "psdry",
                    "-Jobs", "4",
                    "-BuildDir", str(build_dir),
                    "-PythonCacheDir", str(py_cache),
                    "-OutDir", str(out_dir),
                    "-SummaryJson", str(summary_path),
                    "-SkipVision",
                    "-UseCcache",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(res.returncode, 0, f"stdout={res.stdout}\nstderr={res.stderr}")
            self.assertFalse(build_dir.exists())
            self.assertFalse(py_cache.exists())
            self.assertFalse(out_dir.exists())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["build_id"], "psdry")
            self.assertEqual(summary["jobs"], 4)
            self.assertEqual(summary["cuda_archs"], "86-real;120-real;120-virtual")
            self.assertTrue(summary["skip_vision"])
            self.assertFalse(summary["skip_python"])
            self.assertEqual(summary["bundled_python"], bwc.BUNDLED_PYTHON_VERSION)
            self.assertEqual(summary["python_cache_dir"], str(py_cache.resolve()))
            self.assertTrue(summary["use_ccache"])
            self.assertNotIn("vision_configure", summary["commands"])
            self.assertIn("-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache", summary["commands"]["strata_configure"])

            # Verify -SkipPython switch forwarding
            summary_skip = Path(td) / "ps-summary-skip.json"
            res_skip = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-ExecutionPolicy", "Bypass",
                    "-File", str(ps1),
                    "-DryRun",
                    "-SkipPython",
                    "-SummaryJson", str(summary_skip),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(res_skip.returncode, 0, f"stdout={res_skip.stdout}\nstderr={res_skip.stderr}")
            skip_data = json.loads(summary_skip.read_text(encoding="utf-8"))
            self.assertTrue(skip_data["skip_python"])
            self.assertIsNone(skip_data["bundled_python"])
            self.assertEqual(skip_data["bundled_python_packages"], [])

    @unittest.skipUnless(sys.platform == "win32" and shutil.which("powershell.exe"), "Windows PowerShell required")
    def test_powershell_stderr_merge_safe_under_error_action_stop(self):
        # Verify PowerShell 5.1 `& .\tools\junie\build_windows_cuda.ps1 -DryRun 2>&1` succeeds cleanly
        # even when the caller has $ErrorActionPreference = 'Stop' (and also when Python writes to stderr).
        ps_cmd = (
            "$ErrorActionPreference = 'Stop'; "
            "& .\\tools\\junie\\build_windows_cuda.ps1 -DryRun 2>&1; "
            "exit $LASTEXITCODE"
        )
        res = subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            timeout=60,
        )
        self.assertEqual(res.returncode, 0, f"stdout={res.stdout}\nstderr={res.stderr}")
        self.assertIn("[dry-run] strata_configure:", res.stdout)

        # Also verify native stderr output does not raise a terminating NativeCommandError in PS 5.1
        with tempfile.TemporaryDirectory() as td:
            stub = Path(td) / "warn_py.cmd"
            stub.write_text("@echo off\r\necho warning: synthetic stderr line 1>&2\r\necho ok stdout\r\nexit /b 0\r\n", encoding="utf-8")
            ps_cmd_warn = (
                "$ErrorActionPreference = 'Stop'; "
                f"& .\\tools\\junie\\build_windows_cuda.ps1 -Python '{stub}' -DryRun 2>&1; "
                "exit $LASTEXITCODE"
            )
            res2 = subprocess.run(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd_warn],
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
                timeout=60,
            )
            self.assertEqual(res2.returncode, 0, f"stdout={res2.stdout}\nstderr={res2.stderr}")
            self.assertIn("ok stdout", res2.stdout)
            self.assertIn("warning: synthetic stderr line", res2.stdout + res2.stderr)


class TestWindowsArm64Support(unittest.TestCase):
    def test_parse_target_arch(self):
        self.assertEqual(bwc.parse_target_arch("x64"), "x64")
        self.assertEqual(bwc.parse_target_arch("AMD64"), "x64")
        self.assertEqual(bwc.parse_target_arch("x86_64"), "x64")
        self.assertEqual(bwc.parse_target_arch("arm64"), "arm64")
        self.assertEqual(bwc.parse_target_arch("AARCH64"), "arm64")
        with self.assertRaises(bwc.BuildError):
            bwc.parse_target_arch("x86")

    def test_arm64_configure_commands_include_toolchain_and_target_dir(self):
        cuda = bwc.CudaToolkit("13.5", 13, Path(r"C:\CUDA\v13.5-arm64"), Path(r"C:\CUDA\v13.5-arm64\bin\nvcc.exe"))
        spec = bwc.parse_archs(bwc.DEFAULT_ARCHS_BY_TARGET["arm64"])
        self.assertEqual(spec.numbers, (75, 80, 86, 89, 120, 121))
        self.assertEqual(spec.cmake_archs, "75-real;80-real;86-real;89-real;120-real;121-real;121-virtual")

        expected_tc = f"-DCMAKE_TOOLCHAIN_FILE={(REPO_ROOT / bwc.WIN_ARM64_TOOLCHAIN_REL).as_posix()}"
        for fn in (bwc.strata_configure_cmd, bwc.inkling_configure_cmd, bwc.vision_configure_cmd):
            cmd = fn("cmake", REPO_ROOT, Path(r"C:\build\arm64"), cuda, spec, target_arch="arm64")
            self.assertIn(expected_tc, cmd)
            self.assertIn("-DCMAKE_CUDA_FLAGS=-target-dir=arm64 -Xcompiler=/Zc:preprocessor", cmd)

    def test_arm64_lock_file_and_toolchain_file_exist(self):
        self.assertTrue((REPO_ROOT / bwc.WIN_ARM64_TOOLCHAIN_REL).is_file())
        lock_path = REPO_ROOT / bwc.PYTHON_LOCK_REL_BY_ARCH["arm64"]
        self.assertTrue(lock_path.is_file())
        filtered = bwc.filter_requirements_lock(lock_path, bwc.SERVER_PYTHON_PACKAGES)
        specs = bwc.parse_lock_package_specs(filtered)
        self.assertEqual([s.split("==")[0] for s in specs], list(bwc.SERVER_PYTHON_PACKAGES))

    def test_discover_msvc_env_arm64_calls_vcvarsall_amd64_arm64(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vswhere = root / "Program Files (x86)" / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
            vswhere.parent.mkdir(parents=True)
            vswhere.write_text("", encoding="utf-8")
            vs_dir = root / "VS2022"
            vcvarsall = vs_dir / "VC" / "Auxiliary" / "Build" / "vcvarsall.bat"
            vcvarsall.parent.mkdir(parents=True)
            vcvarsall.write_text("@echo off\n", encoding="utf-8")

            seen_cmds: list[object] = []

            def fake_runner(cmd, **_kwargs):
                seen_cmds.append(cmd)
                if isinstance(cmd, list) and str(vswhere) in cmd[0]:
                    self.assertIn("Microsoft.VisualStudio.Component.VC.Tools.ARM64", cmd)
                    return SimpleNamespace(returncode=0, stdout=str(vs_dir) + "\n", stderr="")
                if isinstance(cmd, str) and "vcvarsall.bat" in cmd:
                    self.assertIn("amd64_arm64", cmd)
                    return SimpleNamespace(
                        returncode=0,
                        stdout=(
                            f"PATH={vs_dir}\\VC\\Tools\\MSVC\\14.44\\bin\\Hostx64\\arm64\n"
                            "VSCMD_ARG_TGT_ARCH=arm64\n"
                            f"VCToolsInstallDir={vs_dir}\\VC\\Tools\\MSVC\\14.44\\\n"
                        ),
                        stderr="",
                    )
                return SimpleNamespace(returncode=1, stdout="", stderr="unexpected")

            def fake_which(name, path=None):
                if name == "cl" and path and "Hostx64\\arm64" in path:
                    return r"C:\VS2022\VC\Tools\MSVC\14.44\bin\Hostx64\arm64\cl.exe"
                return None

            env = {
                "PROGRAMFILES(X86)": str(root / "Program Files (x86)"),
                "PROGRAMFILES": str(root / "Program Files"),
                "PATH": r"C:\VS2022\VC\Tools\MSVC\14.44\bin\Hostx64\x64",
            }
            loaded = bwc.discover_msvc_env(target_arch="arm64", environ=env, runner=fake_runner, which_fn=fake_which)
            self.assertEqual(loaded.get("VSCMD_ARG_TGT_ARCH"), "arm64")
            self.assertEqual(len(seen_cmds), 2)

    def test_arm64_pe_validation_and_vcruntime_pruning(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            py_dir = root / "python"
            _write_minimal_pe(py_dir / "python.exe", ["KERNEL32.dll", "python312.dll"], machine=0xAA64)
            _write_minimal_pe(py_dir / "python312.dll", ["KERNEL32.dll", "vcruntime140.dll"], machine=0xAA64)
            _write_minimal_pe(py_dir / "vcruntime140.dll", ["KERNEL32.dll"], machine=0xAA64)
            # Upstream CPython arm64 archive includes x64-only vcruntime140_1.dll
            _write_minimal_pe(py_dir / "vcruntime140_1.dll", ["KERNEL32.dll"], machine=0x8664)
            _write_minimal_pe(py_dir / "Lib" / "site-packages" / "pip" / "_vendor" / "distlib" / "t64.exe", ["KERNEL32.dll"], machine=0x8664)
            # Cross-target `pip install --target` writes host-arch console script wrappers into site-packages/bin/
            _write_minimal_pe(py_dir / "Lib" / "site-packages" / "bin" / "f2py.exe", ["KERNEL32.dll"], machine=0x8664)
            _write_minimal_pe(py_dir / "Lib" / "site-packages" / "bin" / "numpy-config.exe", ["KERNEL32.dll"], machine=0x8664)

            pruned = bwc.prune_bundled_python(py_dir, target_arch="arm64")
            self.assertIn("vcruntime140_1.dll", pruned)
            self.assertIn("Lib/site-packages/bin", pruned)
            self.assertFalse((py_dir / "vcruntime140_1.dll").exists())
            self.assertFalse((py_dir / "Lib" / "site-packages" / "bin").exists())
            self.assertTrue(bwc.is_pe_arch(py_dir / "python.exe", "arm64"))
            self.assertFalse(bwc.is_pe_arch(py_dir / "python.exe", "x64"))

            # Collecting CUDA DLLs for arm64 reads bin/arm64 and rejects x64 DLLs
            cuda_root = root / "cuda135"
            for dll in bwc.required_cuda_dlls(13):
                _write_minimal_pe(cuda_root / "bin" / "x64" / dll, ["KERNEL32.dll"], machine=0x8664)
                _write_minimal_pe(cuda_root / "bin" / "arm64" / dll, ["KERNEL32.dll"], machine=0xAA64)
            cudart_stage = root / "cudart"
            collected = bwc.collect_cuda_dlls(cuda_root, 13, cudart_stage, target_arch="arm64")
            self.assertEqual(collected, list(bwc.required_cuda_dlls(13)))
            for dll in collected:
                self.assertTrue(bwc.is_pe_arch(cudart_stage / dll, "arm64"))

    def test_full_mocked_arm64_cross_packaging(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cuda_root = root / "cuda135-arm64"
            (cuda_root / "bin").mkdir(parents=True)
            (cuda_root / "bin" / "nvcc.exe").write_text("", encoding="utf-8")
            for dll in bwc.required_cuda_dlls(13):
                _write_minimal_pe(cuda_root / "bin" / "arm64" / dll, ["KERNEL32.dll"], machine=0xAA64)

            redist_root = root / "vcredist"
            _write_minimal_pe(redist_root / "arm64" / "Microsoft.VC143.OpenMP" / "vcomp140.dll", ["KERNEL32.dll"], machine=0xAA64)
            _write_minimal_pe(redist_root / "arm64" / "Microsoft.VC143.CRT" / "msvcp140.dll", ["KERNEL32.dll", "vcruntime140.dll"], machine=0xAA64)
            _write_minimal_pe(redist_root / "arm64" / "Microsoft.VC143.CRT" / "vcruntime140.dll", ["KERNEL32.dll"], machine=0xAA64)

            # Build fake standalone ARM64 CPython tarball (including the x64 vcruntime140_1.dll bug)
            py_src = root / "py_arm64_src" / "python"
            _write_minimal_pe(py_src / "python.exe", ["KERNEL32.dll", "python312.dll"], machine=0xAA64)
            _write_minimal_pe(py_src / "python312.dll", ["KERNEL32.dll", "vcruntime140.dll"], machine=0xAA64)
            _write_minimal_pe(py_src / "vcruntime140.dll", ["KERNEL32.dll"], machine=0xAA64)
            _write_minimal_pe(py_src / "vcruntime140_1.dll", ["KERNEL32.dll"], machine=0x8664)
            (py_src / "Lib" / "site-packages").mkdir(parents=True)
            py_tar = root / "fake-arm64-python.tar.gz"
            with tarfile.open(py_tar, "w:gz") as tf:
                tf.add(py_src, arcname="python")
            fake_py_bytes = py_tar.read_bytes()
            fake_py_sha = hashlib.sha256(fake_py_bytes).hexdigest()

            build_dir = root / "build-arm64"
            out_dir = root / "dist"
            summary_path = root / "summary-arm64.json"
            pip_calls: list[list[str]] = []

            class _Resp(io.BytesIO):
                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    self.close()

            def fake_urlopen(_req, timeout=None, context=None):
                return _Resp(fake_py_bytes)

            def fake_runner(cmd, **kwargs):
                if isinstance(cmd, list) and cmd and str(cmd[0]).endswith("nvcc.exe"):
                    return SimpleNamespace(returncode=0, stdout="Cuda compilation tools, release 13.5, V13.5.37\n", stderr="")
                if isinstance(cmd, list) and cmd[:2] == ["git", "-C"]:
                    if "describe" in cmd:
                        return SimpleNamespace(returncode=0, stdout="junie-arm64-test\n", stderr="")
                    if "rev-parse" in cmd:
                        return SimpleNamespace(returncode=0, stdout="deadbeef1234\n", stderr="")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                if isinstance(cmd, list) and "-m" in cmd and "pip" in cmd:
                    pip_calls.append(list(cmd))
                    target_dir = Path(cmd[cmd.index("--target") + 1])
                    _write_minimal_pe(target_dir / "regex" / "_regex.cp312-win_arm64.pyd", ["KERNEL32.dll", "python312.dll"], machine=0xAA64)
                    return SimpleNamespace(returncode=0, stdout="ok", stderr="")
                if isinstance(cmd, list) and "--build" in cmd:
                    bdir = Path(cmd[cmd.index("--build") + 1])
                    target = cmd[cmd.index("--target") + 1]
                    if target == "strata":
                        _write_minimal_pe(bdir / "strata.exe", ["KERNEL32.dll", "cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"], machine=0xAA64)
                    elif target == "strata-inkling":
                        _write_minimal_pe(bdir / "strata-inkling.exe", ["KERNEL32.dll", "cudart64_13.dll", "cublas64_13.dll", "vcomp140.dll", "msvcp140.dll"], machine=0xAA64)
                    elif target == "strata-vision":
                        _write_minimal_pe(bdir / "bin" / "strata-vision.exe", ["KERNEL32.dll", "cudart64_13.dll", "cublas64_13.dll"], machine=0xAA64)
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            def fake_which(name, path=None):
                mapping = {
                    "cl": r"C:\VS\VC\Tools\MSVC\14.44\bin\Hostx64\arm64\cl.exe",
                    "cmake": r"C:\CMake\cmake.exe",
                    "ninja": r"C:\Ninja\ninja.exe",
                }
                return mapping.get(name)

            env = {
                "PROCESSOR_ARCHITECTURE": "AMD64",
                "VSCMD_ARG_TGT_ARCH": "arm64",
                "CUDA_PATH_V13_5": str(cuda_root),
                "VCTOOLSREDISTDIR": str(redist_root),
                "PATH": str(cuda_root / "bin" / "arm64") + os.pathsep + str(cuda_root / "bin"),
            }
            patched_pins = {
                **bwc.BUNDLED_PYTHON_PINS,
                "arm64": {**bwc.BUNDLED_PYTHON_PINS["arm64"], "sha256": fake_py_sha},
            }
            with (
                mock.patch.object(bwc, "_is_windows_host", return_value=True),
                mock.patch.object(bwc, "BUNDLED_PYTHON_PINS", patched_pins),
                redirect_stdout(io.StringIO()),
            ):
                rc = bwc.main(
                    [
                        "--arch", "arm64",
                        "--cuda", "13.5",
                        "--build-id", "test-arm64",
                        "--build-dir", str(build_dir),
                        "--out", str(out_dir),
                        "--summary-json", str(summary_path),
                    ],
                    repo=REPO_ROOT,
                    environ=env,
                    runner=fake_runner,
                    which_fn=fake_which,
                    urlopen_fn=fake_urlopen,
                )
            self.assertEqual(rc, 0)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["platform"], "win-arm64")
            self.assertEqual(summary["arch"], "arm64")
            self.assertTrue(summary["skip_smoke_test"])
            self.assertIsNone(summary["smoke_test_output"])
            self.assertEqual(len(pip_calls), 1)
            self.assertIn("--platform", pip_calls[0])
            self.assertIn("win_arm64", pip_calls[0])
            self.assertIn("--target", pip_calls[0])

            strata_zip = Path(summary["artifacts"]["strata"]["path"])
            cudart_zip = Path(summary["artifacts"]["cudart"]["path"])
            self.assertEqual(strata_zip.name, "strata-test-arm64-bin-win-cuda-13.5-arm64.zip")
            self.assertEqual(cudart_zip.name, "cudart-strata-bin-win-cuda-13.5-arm64.zip")
            with zipfile.ZipFile(strata_zip) as zf:
                names = set(zf.namelist())
                self.assertIn("strata.exe", names)
                self.assertIn("strata-inkling.exe", names)
                self.assertIn("strata-vision.exe", names)
                self.assertIn("python/python.exe", names)
                self.assertNotIn("python/vcruntime140_1.dll", names)
                info = json.loads(zf.read("build-info.json").decode("utf-8"))
                self.assertEqual(info["platform"], "win-arm64")
                self.assertEqual(info["arch"], "arm64")

    @unittest.skipUnless(sys.platform == "win32" and shutil.which("powershell.exe"), "Windows PowerShell required")
    def test_powershell_arm64_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            summary_path = Path(td) / "ps-arm64.json"
            res = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-ExecutionPolicy", "Bypass",
                    "-File", str(HERE / "build_windows_cuda.ps1"),
                    "-DryRun",
                    "-Arch", "arm64",
                    "-BuildId", "psarm64",
                    "-SummaryJson", str(summary_path),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(res.returncode, 0, f"stdout={res.stdout}\nstderr={res.stderr}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["platform"], "win-arm64")
            self.assertEqual(summary["arch"], "arm64")
            self.assertEqual(summary["cuda_archs"], "75-real;80-real;86-real;89-real;120-real;121-real;121-virtual")
            self.assertTrue(summary["planned_artifacts"]["strata_zip"].endswith("strata-psarm64-bin-win-cuda-13.5-arm64.zip"))


if __name__ == "__main__":
    unittest.main()
