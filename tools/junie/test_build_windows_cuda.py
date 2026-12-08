"""Unit tests for tools/junie/build_windows_cuda.py and build_windows_cuda.ps1."""
from __future__ import annotations

import sys

if sys.platform == "win32":
    sys.modules["_wmi"] = None

from contextlib import redirect_stdout
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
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


def _write_minimal_pe(path: Path, imports: list[str], *, pe32: bool = False) -> Path:
    """Write a minimal valid PE32+ (x64) or PE32 (x86) file with an import directory readable by `binary_deps.pe_imports()`."""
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
    struct.pack_into("<H", buf, pe_off + 4, 0x014C if pe32 else 0x8664)  # i386 vs AMD64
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

            # Verify excluded files/dirs are completely absent
            all_paths = list(staged_server.rglob("*"))
            for p in all_paths:
                rel = p.relative_to(staged_server).as_posix()
                self.assertNotIn("__pycache__", p.parts, f"__pycache__ leaked: {rel}")
                self.assertNotIn("web", p.parts, f"serve/web leaked: {rel}")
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
                "    sys.modules['numpy'] = types.ModuleType('numpy')\n"
                "import strata_server, serve.server, strata_tokenizer, gguf_reader, inkling_tokenizer, hy4_tokenizer, ling32_tokenizer, dflash2_pack\n"
                "from tools.gguf_reader import GGUFFile\n"
                "from tools import inkling_tokenizer as pkg_ink_tok\n"
                "mods = [strata_server, serve.server, strata_tokenizer, gguf_reader, inkling_tokenizer, hy4_tokenizer, ling32_tokenizer, dflash2_pack, pkg_ink_tok]\n"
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


class TestEndToEndMockedPackaging(unittest.TestCase):
    def _run_mocked_build(self, root: Path, extra_argv: list[str] | None = None) -> tuple[dict, list[dict]]:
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

        build_dir = root / "build"
        out_dir = root / "dist"
        summary_path = root / "summary.json"
        smoke_calls: list[dict] = []

        def fake_runner(cmd, **kwargs):
            if isinstance(cmd, list) and cmd and str(cmd[0]).endswith("nvcc.exe"):
                return SimpleNamespace(returncode=0, stdout="Cuda compilation tools, release 13.5, V13.5.37\n", stderr="")
            if isinstance(cmd, list) and cmd and cmd[0] == "git":
                if "describe" in cmd:
                    return SimpleNamespace(returncode=0, stdout="v0.2.29-test\n", stderr="")
                if "rev-parse" in cmd:
                    return SimpleNamespace(returncode=0, stdout="deadbeef1234\n", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            if isinstance(cmd, list) and len(cmd) >= 2 and str(cmd[0]) == sys.executable and "--version" in cmd:
                smoke_calls.append({"cmd": list(cmd), "env": dict(kwargs.get("env") or {})})
                return SimpleNamespace(
                    returncode=0,
                    stdout="strata_server test-build (packaged)\nstrata-inkling: 0.1.74\nstrata geometry: q4_lite\n",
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
        }
        argv = [
            "--cuda", "13.5",
            "--build-id", "test-build",
            "--build-dir", str(build_dir),
            "--out", str(out_dir),
            "--summary-json", str(summary_path),
            *(extra_argv or []),
        ]
        with mock.patch.object(os, "name", "nt"), redirect_stdout(io.StringIO()):
            rc = bwc.main(argv, repo=REPO_ROOT, environ=env, runner=fake_runner, which_fn=fake_which)
        self.assertEqual(rc, 0)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        return summary, smoke_calls

    def test_full_mocked_packaging_zips_sha256_build_info_and_summary(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            summary, smoke_calls = self._run_mocked_build(root)

            self.assertFalse(summary["dry_run"])
            self.assertEqual(summary["build_id"], "test-build")
            self.assertEqual(summary["cuda_version"], "13.5")
            self.assertEqual(summary["binaries"], ["strata.exe", "strata-inkling.exe", "strata-vision.exe"])
            self.assertEqual(len(smoke_calls), 1)
            self.assertEqual(smoke_calls[0]["env"].get("PYTHONDONTWRITEBYTECODE"), "1")
            # CUDA toolkit dir must be stripped from smoke-test PATH so staged cudart is actually tested
            self.assertNotIn("cuda135", smoke_calls[0]["env"].get("PATH", "").lower())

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
                self.assertIn("build-info.json", names)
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
                self.assertFalse(any("__pycache__" in n or "/test_" in n or "/web/" in n for n in names))

                build_info = json.loads(zf.read("build-info.json").decode("utf-8"))
                self.assertEqual(build_info["version"], "test-build")
                self.assertEqual(build_info["backend"], "cuda")
                self.assertEqual(build_info["geometry"], "q4_lite")
                self.assertEqual(build_info["cuda_version"], "13.5")

                # Extract and verify packaged strata_server.py --version --skip-engine-check reads build-info.json cleanly
                extract_dir = root / "extracted"
                zf.extractall(extract_dir)
                ver_res = subprocess.run(
                    [sys.executable, "-B", str(extract_dir / "server" / "strata_server.py"), "--version", "--skip-engine-check"],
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

    def test_skip_vision_skip_cudart_and_skip_smoke_test(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            summary, smoke_calls = self._run_mocked_build(
                root,
                extra_argv=["--skip-vision", "--skip-cudart", "--skip-smoke-test"],
            )
            self.assertEqual(smoke_calls, [])
            self.assertEqual(summary["binaries"], ["strata.exe", "strata-inkling.exe"])
            self.assertIn("strata", summary["artifacts"])
            self.assertNotIn("cudart", summary["artifacts"])
            with zipfile.ZipFile(summary["artifacts"]["strata"]["path"]) as zf:
                self.assertNotIn("strata-vision.exe", zf.namelist())


class TestDryRunPythonAndPowerShell(unittest.TestCase):
    def test_dry_run_via_python_cli(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "dist"
            build_dir = Path(td) / "build"
            summary_path = Path(td) / "dry-summary.json"
            res = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(HERE / "build_windows_cuda.py"),
                    "--dry-run",
                    "--build-id", "dry1",
                    "--build-dir", str(build_dir),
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
            self.assertFalse(build_dir.exists())
            self.assertFalse(out_dir.exists())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["cuda_archs"], "75-real;80-real;86-real;89-real;120-real;120-virtual")

    @unittest.skipUnless(sys.platform == "win32" and shutil.which("powershell.exe"), "Windows PowerShell required")
    def test_dry_run_via_powershell_wrapper(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "dist"
            build_dir = Path(td) / "build"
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
            self.assertFalse(out_dir.exists())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertTrue(summary["dry_run"])
            self.assertEqual(summary["build_id"], "psdry")
            self.assertEqual(summary["jobs"], 4)
            self.assertEqual(summary["cuda_archs"], "86-real;120-real;120-virtual")
            self.assertTrue(summary["skip_vision"])
            self.assertTrue(summary["use_ccache"])
            self.assertNotIn("vision_configure", summary["commands"])
            self.assertIn("-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache", summary["commands"]["strata_configure"])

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


if __name__ == "__main__":
    unittest.main()
