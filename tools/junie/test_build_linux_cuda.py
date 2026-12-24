"""Unit tests for tools/junie/build_linux_cuda.py and build_linux_cuda.sh."""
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
import tarfile
import tempfile
import unittest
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
import build_linux_cuda as blc  # noqa: E402
import elf_check  # noqa: E402


def _write_minimal_elf(
    path: Path,
    needed: list[str] = (),
    *,
    machine: int = 62,
    runpath: str | None = "$ORIGIN",
    is64: bool = True,
) -> Path:
    """Write a minimal valid ELF64 LE file with SHT_DYNAMIC (DT_NEEDED + optional DT_RUNPATH)
    readable by `binary_deps.elf_needed()` and `elf_check.runpath_entries()`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not is64:
        # Minimal ELF32 LE header (for rejecting 32-bit ELFs)
        buf = bytearray(64)
        buf[0:4] = b"\x7fELF"
        buf[4] = 1  # ELFCLASS32
        buf[5] = 1  # ELFDATA2LSB
        buf[6] = 1
        struct.pack_into("<HH", buf, 16, 2, machine)
        path.write_bytes(bytes(buf))
        return path

    # Build .dynstr table
    dynstr = bytearray(b"\x00")
    entries: list[tuple[int, int]] = []
    for lib in needed:
        off = len(dynstr)
        dynstr += lib.encode("ascii") + b"\x00"
        entries.append((1, off))  # DT_NEEDED = 1
    if runpath is not None:
        off = len(dynstr)
        dynstr += runpath.encode("ascii") + b"\x00"
        entries.append((29, off))  # DT_RUNPATH = 29
    entries.append((0, 0))  # DT_NULL = 0

    dynamic = bytearray()
    for tag, val in entries:
        dynamic += struct.pack("<qQ", tag, val)

    # Layout:
    # 0x00..0x40: ELF64 header (64 bytes)
    # 0x40..    : .dynstr
    # aligned   : .dynamic
    # aligned   : section header table (3 entries: NULL, .dynstr (idx 1), .dynamic (idx 2))
    dynstr_off = 0x40
    dynstr_size = len(dynstr)
    dyn_off = (dynstr_off + dynstr_size + 7) & ~7
    dyn_size = len(dynamic)
    shoff = (dyn_off + dyn_size + 7) & ~7
    shentsize = 64
    shnum = 3

    buf = bytearray(shoff + shnum * shentsize)
    # ELF64 header
    buf[0:4] = b"\x7fELF"
    buf[4] = 2  # ELFCLASS64
    buf[5] = 1  # ELFDATA2LSB
    buf[6] = 1  # EV_CURRENT
    struct.pack_into("<HHI", buf, 16, 3, machine, 1)  # ET_DYN, e_machine, EV_CURRENT
    struct.pack_into("<Q", buf, 0x28, shoff)
    struct.pack_into("<HHH", buf, 0x3A, shentsize, shnum, 0)

    buf[dynstr_off:dynstr_off + dynstr_size] = dynstr
    buf[dyn_off:dyn_off + dyn_size] = dynamic

    # Section 0: SHT_NULL (all zeros)
    # Section 1: SHT_STRTAB (.dynstr)
    struct.pack_into("<IIQQQQIIQQ", buf, shoff + 1 * shentsize, 0, 3, 0, 0, dynstr_off, dynstr_size, 0, 0, 1, 0)
    # Section 2: SHT_DYNAMIC (.dynamic), sh_link = 1 (.dynstr)
    struct.pack_into("<IIQQQQIIQQ", buf, shoff + 2 * shentsize, 0, 6, 0, 0, dyn_off, dyn_size, 1, 0, 8, 16)

    path.write_bytes(bytes(buf))
    return path


def _supports_symlinks(directory: Path) -> bool:
    src = directory / "_sym_target"
    dst = directory / "_sym_link"
    src.write_text("ok", encoding="utf-8")
    try:
        os.symlink("_sym_target", dst)
        return True
    except OSError:
        return False
    finally:
        dst.unlink(missing_ok=True)
        src.unlink(missing_ok=True)


class TestLinuxConfigureAndToolchain(unittest.TestCase):
    def test_configure_commands_include_origin_rpath_and_no_msvc_flags(self):
        cuda = blc.CudaToolkit("13.5", 13, Path("/usr/local/cuda-13.5"), Path("/usr/local/cuda-13.5/bin/nvcc"))
        spec_x64 = blc.bwc.parse_archs(blc.DEFAULT_ARCHS_BY_TARGET["x64"])
        spec_arm = blc.bwc.parse_archs(blc.DEFAULT_ARCHS_BY_TARGET["arm64"])
        self.assertEqual(spec_arm.numbers, (75, 80, 86, 89, 120, 121))

        for fn, spec in (
            (blc.strata_configure_cmd, spec_x64),
            (blc.inkling_configure_cmd, spec_arm),
            (blc.vision_configure_cmd, spec_x64),
        ):
            cmd = fn("cmake", REPO_ROOT, Path("/tmp/build"), cuda, spec, ccache_exe="ccache")
            self.assertIn("-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", cmd)
            self.assertIn("-DCMAKE_SKIP_BUILD_RPATH=OFF", cmd)
            self.assertIn("-DCMAKE_INSTALL_RPATH=$ORIGIN", cmd)
            self.assertIn("-DCMAKE_EXE_LINKER_FLAGS=-Wl,--enable-new-dtags", cmd)
            self.assertIn("-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache", cmd)
            # Must never carry MSVC-only flags
            self.assertFalse(any("/Zc:preprocessor" in arg for arg in cmd))
            self.assertFalse(any("CMAKE_C_COMPILER=cl" in arg for arg in cmd))

    def test_find_cuda_linux_checks_cuda_home_and_verifies_release(self):
        with tempfile.TemporaryDirectory() as td:
            cu_root = Path(td) / "cuda-13.5"
            nvcc = cu_root / "bin" / "nvcc"
            nvcc.parent.mkdir(parents=True)
            nvcc.write_text("#!/bin/sh\n", encoding="utf-8")

            def fake_runner(cmd, **_kwargs):
                if str(nvcc) in cmd[0]:
                    return SimpleNamespace(returncode=0, stdout="Cuda compilation tools, release 13.5, V13.5.37\n", stderr="")
                return SimpleNamespace(returncode=1, stdout="", stderr="")

            found = blc.find_cuda_linux(
                "13.5",
                environ={"CUDA_HOME": str(cu_root), "PATH": ""},
                runner=fake_runner,
                which_fn=lambda *_a, **_k: None,
            )
            self.assertEqual(found.version, "13.5")
            self.assertEqual(found.major, 13)
            self.assertEqual(found.root, cu_root)

            with self.assertRaises(blc.BuildError):
                blc.find_cuda_linux(
                    "12.8",
                    environ={"CUDA_HOME": str(cu_root), "PATH": ""},
                    runner=fake_runner,
                    which_fn=lambda *_a, **_k: None,
                )

    def test_linux_lock_files_exist_for_both_archs(self):
        for arch in ("x64", "arm64"):
            lock_path = REPO_ROOT / blc.PYTHON_LOCK_REL_BY_ARCH[arch]
            self.assertTrue(lock_path.is_file(), f"Missing {lock_path}")
            filtered = blc.bwc.filter_requirements_lock(lock_path, blc.SERVER_PYTHON_PACKAGES)
            specs = blc.bwc.parse_lock_package_specs(filtered)
            self.assertEqual([s.split("==")[0] for s in specs], list(blc.SERVER_PYTHON_PACKAGES))


class TestLinuxElfAuditAndBundling(unittest.TestCase):
    def test_minimal_elf_helpers_match_binary_deps_and_elf_check(self):
        with tempfile.TemporaryDirectory() as td:
            elf_x64 = _write_minimal_elf(Path(td) / "strata", ["libc.so.6", "libcudart.so.13"], machine=62, runpath="$ORIGIN")
            elf_arm = _write_minimal_elf(Path(td) / "strata-arm", ["libc.so.6"], machine=183, runpath="$ORIGIN")
            elf_32 = _write_minimal_elf(Path(td) / "bad32", [], machine=3, is64=False)

            self.assertTrue(blc.is_elf_arch(elf_x64, "x64"))
            self.assertFalse(blc.is_elf_arch(elf_x64, "arm64"))
            self.assertTrue(blc.is_elf_arch(elf_arm, "arm64"))
            self.assertFalse(blc.is_elf_arch(elf_arm, "x64"))
            self.assertFalse(blc.is_elf_arch(elf_32, "x64"))
            self.assertEqual(binary_deps.elf_needed(elf_x64), ["libc.so.6", "libcudart.so.13"])
            self.assertEqual(elf_check.runpath_entries(elf_x64.read_bytes()), ["$ORIGIN"])
            self.assertEqual(elf_check.problems(elf_x64), [])

    def test_collect_cuda_sos_and_bundle_runtime_sos_and_audit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cuda_root = root / "cuda"
            for so in blc.required_cuda_sos(13):
                _write_minimal_elf(cuda_root / "lib64" / so, ["libc.so.6"], machine=183, runpath=None)

            sys_lib = root / "syslib"
            _write_minimal_elf(sys_lib / "libgomp.so.1", ["libc.so.6"], machine=183, runpath=None)

            strata_stage = root / "strata"
            cudart_stage = root / "cudart"
            _write_minimal_elf(
                strata_stage / "strata",
                ["libc.so.6", "libcuda.so.1", "libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13"],
                machine=183,
                runpath="$ORIGIN",
            )
            _write_minimal_elf(
                strata_stage / "strata-inkling",
                ["libc.so.6", "libcudart.so.13", "libcublas.so.13", "libgomp.so.1"],
                machine=183,
                runpath="$ORIGIN",
            )

            cudart_libs = blc.collect_cuda_sos(cuda_root, 13, cudart_stage, target_arch="arm64")
            self.assertEqual(cudart_libs, list(blc.required_cuda_sos(13)))

            bundled = blc.bundle_runtime_sos(
                strata_stage,
                cudart_stage,
                target_arch="arm64",
                cuda_root=cuda_root,
                search_dirs=[sys_lib],
                runner=lambda *_a, **_k: SimpleNamespace(returncode=1, stdout="", stderr=""),
            )
            self.assertEqual(bundled, ["libgomp.so.1"])
            self.assertTrue((strata_stage / "libgomp.so.1").is_file())

            # Audit passes cleanly
            blc.audit_combined_elf(
                strata_stage,
                cudart_stage,
                target_arch="arm64",
                engine_binaries=("strata", "strata-inkling"),
            )

            # Leaked CUDA .so in strata_stage fails audit
            shutil.copy2(cudart_stage / "libcudart.so.13", strata_stage / "libcudart.so.13")
            with self.assertRaises(blc.BuildError) as ctx:
                blc.audit_combined_elf(strata_stage, cudart_stage, target_arch="arm64")
            self.assertIn("must not be bundled", str(ctx.exception))
            (strata_stage / "libcudart.so.13").unlink()

            # Build-host RUNPATH fails audit
            _write_minimal_elf(
                strata_stage / "strata",
                ["libc.so.6", "libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13"],
                machine=183,
                runpath="/usr/local/cuda/lib64",
            )
            with self.assertRaises(blc.BuildError) as ctx2:
                blc.audit_combined_elf(strata_stage, cudart_stage, target_arch="arm64")
            self.assertIn("RUNPATH", str(ctx2.exception))

            # Wrong ELF arch fails audit
            _write_minimal_elf(strata_stage / "strata", ["libc.so.6"], machine=62, runpath="$ORIGIN")
            with self.assertRaises(blc.BuildError) as ctx3:
                blc.audit_combined_elf(strata_stage, cudart_stage, target_arch="arm64")
            self.assertIn("ELF64 LE arm64", str(ctx3.exception))


class TestLinuxPythonExtractionAndPruning(unittest.TestCase):
    def test_extract_rejects_traversal_and_escaping_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Escaping symlink tar
            bad_tar = root / "bad_sym.tar.gz"
            with tarfile.open(bad_tar, "w:gz") as tf:
                ti = tarfile.TarInfo("python/bin/escape")
                ti.type = tarfile.SYMTYPE
                ti.linkname = "../../etc/passwd"
                tf.addfile(ti)
            with self.assertRaises(blc.BuildError):
                blc.extract_standalone_python_linux(bad_tar, root / "out1")

            # Absolute symlink tar
            abs_tar = root / "abs_sym.tar.gz"
            with tarfile.open(abs_tar, "w:gz") as tf:
                ti = tarfile.TarInfo("python/bin/abs")
                ti.type = tarfile.SYMTYPE
                ti.linkname = "/usr/bin/python3"
                tf.addfile(ti)
            with self.assertRaises(blc.BuildError):
                blc.extract_standalone_python_linux(abs_tar, root / "out2")

            # Path traversal member
            trav_tar = root / "trav.tar.gz"
            with tarfile.open(trav_tar, "w:gz") as tf:
                ti = tarfile.TarInfo("python/../evil.txt")
                data = b"x"
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
            with self.assertRaises(blc.BuildError):
                blc.extract_standalone_python_linux(trav_tar, root / "out3")

    def test_prune_bundled_python_linux_and_python_elf_audit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            py_dir = root / "strata" / "python"
            _write_minimal_elf(py_dir / "bin" / "python3", ["libc.so.6", "libpython3.12.so.1.0"], machine=62, runpath="$ORIGIN/../lib")
            _write_minimal_elf(py_dir / "lib" / "libpython3.12.so.1.0", ["libc.so.6"], machine=62, runpath=None)
            _write_minimal_elf(py_dir / "lib" / "libpython3.so", ["$ORIGIN/../lib/libpython3.12.so.1.0"], machine=62, runpath=None)
            _write_minimal_elf(
                py_dir / "lib" / "python3.12" / "lib-dynload" / "_crypt.cpython-312-x86_64-linux-gnu.so",
                ["libc.so.6", "libcrypt.so.1"],
                machine=62,
                runpath=None,
            )
            _write_minimal_elf(
                py_dir / "lib" / "python3.12" / "site-packages" / "PIL" / "_imaging.cpython-312-x86_64-linux-gnu.so",
                ["libc.so.6", "libz.so.1"],
                machine=62,
                runpath=None,
            )
            # Non-runtime bloat that must be pruned
            (py_dir / "include").mkdir(parents=True)
            (py_dir / "include" / "Python.h").write_text("", encoding="utf-8")
            (py_dir / "lib" / "libpython3.12.a").write_bytes(b"archive")
            (py_dir / "lib" / "python3.12" / "tkinter").mkdir(parents=True)
            (py_dir / "lib" / "python3.12" / "tkinter" / "__init__.py").write_text("", encoding="utf-8")
            (py_dir / "lib" / "python3.12" / "site-packages" / "pip").mkdir(parents=True)
            (py_dir / "lib" / "python3.12" / "site-packages" / "pip" / "__init__.py").write_text("", encoding="utf-8")
            (py_dir / "bin" / "pip3").write_text("#!/bin/sh\n", encoding="utf-8")

            pruned = blc.prune_bundled_python_linux(py_dir, target_arch="x64", staging_root=root / "strata")
            self.assertIn("include", pruned)
            self.assertIn("lib/libpython3.12.a", pruned)
            self.assertIn("lib/python3.12/tkinter", pruned)
            self.assertIn("lib/python3.12/site-packages/pip", pruned)
            self.assertIn("bin/pip3", pruned)
            self.assertFalse((py_dir / "include").exists())

            # Audit succeeds with $ORIGIN/../lib/libpython3.12.so.1.0 and libcrypt.so.1
            _write_minimal_elf(root / "strata" / "strata", ["libc.so.6"], machine=62, runpath="$ORIGIN")
            _write_minimal_elf(root / "strata" / "strata-inkling", ["libc.so.6"], machine=62, runpath="$ORIGIN")
            (root / "cudart").mkdir()
            blc.audit_combined_elf(root / "strata", root / "cudart", target_arch="x64")


class TestLinuxEndToEndMockedPackaging(unittest.TestCase):
    def _run_mocked_linux_build(self, root: Path, *, arch: str, extra_argv: list[str] | None = None):
        machine = blc.ELF_MACHINE_BY_ARCH[arch]
        cuda_root = root / f"cuda135-{arch}"
        (cuda_root / "bin").mkdir(parents=True)
        (cuda_root / "bin" / "nvcc").write_text("#!/bin/sh\n", encoding="utf-8")
        for so in blc.required_cuda_sos(13):
            _write_minimal_elf(cuda_root / "lib64" / so, ["libc.so.6"], machine=machine, runpath=None)

        sys_lib = root / f"syslib-{arch}"
        _write_minimal_elf(sys_lib / "libgomp.so.1", ["libc.so.6"], machine=machine, runpath=None)

        # Build fake Linux standalone CPython tarball
        py_src = root / f"py_src_{arch}" / "python"
        _write_minimal_elf(py_src / "bin" / "python3", ["libc.so.6", "libpython3.12.so.1.0"], machine=machine, runpath="$ORIGIN/../lib")
        _write_minimal_elf(py_src / "lib" / "libpython3.12.so.1.0", ["libc.so.6"], machine=machine, runpath=None)
        (py_src / "lib" / "python3.12" / "site-packages").mkdir(parents=True)
        py_tar = root / f"fake-linux-{arch}-python.tar.gz"
        with tarfile.open(py_tar, "w:gz") as tf:
            tf.add(py_src, arcname="python")
            if _supports_symlinks(root):
                ti = tarfile.TarInfo("python/bin/python")
                ti.type = tarfile.SYMTYPE
                ti.linkname = "python3"
                tf.addfile(ti)
        fake_py_bytes = py_tar.read_bytes()
        fake_py_sha = hashlib.sha256(fake_py_bytes).hexdigest()

        build_dir = root / f"build-{arch}"
        out_dir = root / f"dist-{arch}"
        summary_path = root / f"summary-{arch}.json"
        smoke_calls: list[dict[str, object]] = []

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.close()

        def fake_urlopen(_req, timeout=None, context=None):
            return _Resp(fake_py_bytes)

        def fake_runner(cmd, **kwargs):
            if isinstance(cmd, list) and cmd and str(cmd[0]).endswith("nvcc"):
                return SimpleNamespace(returncode=0, stdout="Cuda compilation tools, release 13.5, V13.5.37\n", stderr="")
            if isinstance(cmd, list) and cmd[:2] == ["git", "-C"]:
                if "describe" in cmd:
                    return SimpleNamespace(returncode=0, stdout=f"junie-linux-{arch}\n", stderr="")
                if "rev-parse" in cmd:
                    return SimpleNamespace(returncode=0, stdout="cafebabe1234\n", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            if isinstance(cmd, list) and cmd and cmd[0] == "ldd":
                return SimpleNamespace(returncode=1, stdout="", stderr="")
            if isinstance(cmd, list) and "-m" in cmd and "pip" in cmd:
                py_dir = Path(cmd[0]).parents[1]
                _write_minimal_elf(
                    py_dir / "lib" / "python3.12" / "site-packages" / "regex" / "_regex.cpython-312.so",
                    ["libc.so.6"],
                    machine=machine,
                    runpath=None,
                )
                return SimpleNamespace(returncode=0, stdout="ok", stderr="")
            if isinstance(cmd, list) and ("--version" in cmd or "-c" in cmd) and "-I" in cmd:
                smoke_calls.append({"cmd": list(cmd), "env": dict(kwargs.get("env") or {})})
                return SimpleNamespace(returncode=0, stdout="smoke ok\n", stderr="")
            if isinstance(cmd, list) and "--build" in cmd:
                bdir = Path(cmd[cmd.index("--build") + 1])
                target = cmd[cmd.index("--target") + 1]
                if target == "strata":
                    _write_minimal_elf(
                        bdir / "strata",
                        ["libc.so.6", "libcuda.so.1", "libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13"],
                        machine=machine,
                        runpath="$ORIGIN",
                    )
                elif target == "strata-inkling":
                    _write_minimal_elf(
                        bdir / "strata-inkling",
                        ["libc.so.6", "libcudart.so.13", "libcublas.so.13", "libgomp.so.1"],
                        machine=machine,
                        runpath="$ORIGIN",
                    )
                elif target == "strata-vision":
                    _write_minimal_elf(
                        bdir / "bin" / "strata-vision",
                        ["libc.so.6", "libcudart.so.13", "libcublas.so.13"],
                        machine=machine,
                        runpath="$ORIGIN",
                    )
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def fake_which(name, path=None):
            return {"cmake": "/usr/bin/cmake", "ninja": "/usr/bin/ninja", "ccache": "/usr/bin/ccache"}.get(name)

        env = {
            "CUDA_HOME": str(cuda_root),
            "PATH": f"{cuda_root}/bin:/usr/bin",
            "LD_LIBRARY_PATH": f"{cuda_root}/lib64",
        }
        patched_pins = {
            **blc.BUNDLED_PYTHON_PINS,
            arch: {**blc.BUNDLED_PYTHON_PINS[arch], "sha256": fake_py_sha},
        }
        with (
            mock.patch.object(sys, "platform", "linux"),
            mock.patch.object(blc, "default_host_arch", return_value=arch),
            mock.patch.object(blc, "BUNDLED_PYTHON_PINS", patched_pins),
            redirect_stdout(io.StringIO()),
        ):
            rc = blc.main(
                [
                    "--arch", arch,
                    "--cuda", "13.5",
                    "--build-id", f"test-{arch}",
                    "--build-dir", str(build_dir),
                    "--out", str(out_dir),
                    "--summary-json", str(summary_path),
                    *(extra_argv or []),
                ],
                repo=REPO_ROOT,
                environ=env,
                runner=fake_runner,
                which_fn=fake_which,
                urlopen_fn=fake_urlopen,
                lib_search_dirs=[sys_lib],
            )
        self.assertEqual(rc, 0)
        return json.loads(summary_path.read_text(encoding="utf-8")), smoke_calls

    def test_full_mocked_linux_x64_and_arm64_packaging(self):
        for arch in ("x64", "arm64"):
            with self.subTest(arch=arch), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                summary, smoke_calls = self._run_mocked_linux_build(root, arch=arch)
                self.assertEqual(summary["platform"], f"linux-{arch}")
                self.assertEqual(summary["arch"], arch)
                self.assertEqual(summary["binaries"], ["strata", "strata-inkling", "strata-vision"])
                self.assertEqual(summary["bundled_libs"], ["libgomp.so.1"])
                self.assertEqual(summary["cudart_libs"], list(blc.required_cuda_sos(13)))
                self.assertEqual(len(smoke_calls), 2)
                # CUDA toolkit must be stripped from smoke test LD_LIBRARY_PATH
                self.assertNotIn(f"cuda135-{arch}", smoke_calls[0]["env"].get("LD_LIBRARY_PATH", ""))

                strata_tar = Path(summary["artifacts"]["strata"]["path"])
                cudart_tar = Path(summary["artifacts"]["cudart"]["path"])
                self.assertEqual(strata_tar.name, f"strata-test-{arch}-bin-ubuntu-cuda-13.5-{arch}.tar.gz")
                self.assertEqual(cudart_tar.name, f"cudart-strata-bin-ubuntu-cuda-13.5-{arch}.tar.gz")
                self.assertEqual(elf_check.archive_problems(strata_tar, entrypoint="strata"), [])

                with tarfile.open(strata_tar, "r:gz") as tf:
                    names = set(tf.getnames())
                    self.assertIn("strata", names)
                    self.assertIn("strata-inkling", names)
                    self.assertIn("strata-vision", names)
                    self.assertIn("libgomp.so.1", names)
                    self.assertIn("python/bin/python3", names)
                    self.assertIn("server/strata_server.py", names)
                    self.assertIn("build-info.json", names)
                    self.assertIn("LICENSE", names)
                    for notice in (
                        "licenses/BASALT-MIT.txt",
                        "licenses/STRATA-NVFP4-MIT.txt",
                        "licenses/UPSTREAM-PRS-MIT.txt",
                        "licenses/DFLASH2-TJM8874-MIT.txt",
                        "licenses/strata-static-components.txt",
                    ):
                        self.assertIn(notice, names)
                    self.assertNotIn("licenses/QWEN4-35B-A3B-APACHE-2.0.txt", names)
                    self.assertNotIn("licenses/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt", names)
                    self.assertIn("run-strata.sh", names)
                    self.assertIn("server/prepare_qwen4_gguf.py", names)
                    self.assertIn("server/package_qwen4_hf.py", names)
                    self.assertIn("server/package_dflash2_hf.py", names)
                    self.assertIn("server/tools/qwen4_split_gguf.py", names)
                    self.assertIn("server/tools/iq_pack.py", names)
                    self.assertIn("server/tools/dflash2_pack.py", names)
                    # Regression: the runtime must carry the web UI (served per request) and
                    # strata_cli (imported by /v1/telemetry and strata_control).
                    self.assertIn("server/serve/web/index.html", names)
                    self.assertIn("server/serve/web/monitor.html", names)
                    self.assertIn("server/strata_cli/client.py", names)
                    for bin_name in ("strata", "strata-inkling", "strata-vision", "run-strata.sh", "python/bin/python3"):
                        self.assertTrue(tf.getmember(bin_name).mode & 0o111, f"{bin_name} not executable")
                    info = json.loads(tf.extractfile("build-info.json").read().decode("utf-8"))
                    self.assertEqual(info["platform"], f"linux-{arch}")
                    self.assertEqual(info["arch"], arch)

                with tarfile.open(cudart_tar, "r:gz") as tf:
                    self.assertEqual(set(tf.getnames()), set(blc.required_cuda_sos(13)))

    def test_dry_run_python_cli_x64_and_arm64(self):
        for arch in ("x64", "arm64"):
            with self.subTest(arch=arch), tempfile.TemporaryDirectory() as td:
                summary_path = Path(td) / f"dry-{arch}.json"
                with redirect_stdout(io.StringIO()):
                    rc = blc.main(
                        [
                            "--dry-run",
                            "--arch", arch,
                            "--cuda", "13.5",
                            "--build-id", f"dry-{arch}",
                            "--summary-json", str(summary_path),
                        ],
                        repo=REPO_ROOT,
                    )
                self.assertEqual(rc, 0)
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                self.assertTrue(summary["dry_run"])
                self.assertEqual(summary["platform"], f"linux-{arch}")
                self.assertTrue(
                    summary["planned_artifacts"]["strata_tar_gz"].endswith(
                        f"strata-dry-{arch}-bin-ubuntu-cuda-13.5-{arch}.tar.gz"
                    )
                )
                self.assertTrue(
                    summary["planned_artifacts"]["cudart_tar_gz"].endswith(
                        f"cudart-strata-bin-ubuntu-cuda-13.5-{arch}.tar.gz"
                    )
                )


if __name__ == "__main__":
    unittest.main()
