#!/usr/bin/env python3
"""Build and package Linux (Ubuntu) CUDA runtime artifacts (x64 and ARM64) for junie-local.

Supports both Inkling-2-Mini GGUF (`strata-inkling`) and Qwen4-35B-A3B GGUF
(`strata` built with `-DSTRATA_GEOMETRY=q4_lite` + optional `strata-vision`),
packaged alongside the standalone `server/` wrapper (`strata_server.py`, `serve/`,
`strata_control/`, and required `tools/` helpers) and a pinned self-contained
CPython 3.12 runtime with hash-locked server wheels in `python/`.

Outputs in `--out` (default `<repo>/dist`):
  - `strata-<build>-bin-ubuntu-cuda-<cuda>-<arch>.tar.gz` (+ `.sha256`)
  - `cudart-strata-bin-ubuntu-cuda-<cuda>-<arch>.tar.gz` (+ `.sha256`, unless `--skip-cudart`)
"""
from __future__ import annotations

import argparse
import datetime
import fnmatch
import json
import os
import platform
import re
import shlex
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PACKAGING_DIR = REPO_ROOT / "tools" / "packaging"
for _p in (str(HERE), str(PACKAGING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import binary_deps  # noqa: E402
import build_windows_cuda as bwc  # noqa: E402
import collect_libs  # noqa: E402
import elf_check  # noqa: E402
import package_terminal  # noqa: E402

ArchSpec = bwc.ArchSpec
ArtifactInfo = bwc.ArtifactInfo
BuildError = bwc.BuildError
CudaToolkit = bwc.CudaToolkit

DEFAULT_CUDA_VERSION = bwc.DEFAULT_CUDA_VERSION
SUPPORTED_TARGET_ARCHS = bwc.SUPPORTED_TARGET_ARCHS
DEFAULT_ARCHS_BY_TARGET: dict[str, str] = dict(bwc.DEFAULT_ARCHS_BY_TARGET)
DEFAULT_JOBS = bwc.DEFAULT_JOBS
QWEN4_GEOMETRY = bwc.QWEN4_GEOMETRY
SHA256_CHUNK_BYTES = bwc.SHA256_CHUNK_BYTES
SERVER_PYTHON_PACKAGES = bwc.SERVER_PYTHON_PACKAGES
BUNDLED_PYTHON_VERSION: str = bwc.BUNDLED_PYTHON_VERSION

ELF_MACHINE_BY_ARCH: dict[str, int] = {
    "x64": 62,     # EM_X86_64
    "arm64": 183,  # EM_AARCH64
}

BUNDLED_PYTHON_PINS: dict[str, dict[str, str]] = {
    "x64": dict(package_terminal.PYTHON_PINS["linux-x86_64"]),
    "arm64": dict(package_terminal.PYTHON_PINS["linux-aarch64"]),
}

PYTHON_LOCK_REL_BY_ARCH: dict[str, str] = {
    "x64": "tools/packaging/locks/runtime-linux-x86_64-cp312.txt",
    "arm64": "tools/packaging/locks/runtime-linux-aarch64-cp312.txt",
}

# Linux OS/manylinux ABI libraries allowed inside bundled `python/` (CPython stdlib `_crypt`
# and PEP 600 / auditwheel manylinux wheels such as Pillow's `libz.so.1`), not listed in `binary_deps.LINUX_OS`.
PYTHON_EXTRA_LINUX_OS: frozenset[str] = frozenset({"libcrypt.so.1", "libcrypt.so.2", "libz.so.1"})

# CUDA toolkit shared library patterns: never copied into the Strata archive (the 3 runtime .so files live in cudart).
CUDA_SO_PATTERNS: tuple[str, ...] = (
    "libcudart.so*",
    "libcublas.so*",
    "libcublaslt.so*",
    "libcusparse.so*",
    "libcufft.so*",
    "libcurand.so*",
    "libcusolver.so*",
    "libnvrtc.so*",
    "libnvrtc-builtins.so*",
    "libnvjitlink.so*",
    "libcudadevrt*",
)

LINUX_RPATH_CMAKE_ARGS: tuple[str, ...] = (
    "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
    "-DCMAKE_SKIP_BUILD_RPATH=OFF",
    "-DCMAKE_INSTALL_RPATH=$ORIGIN",
    "-DCMAKE_EXE_LINKER_FLAGS=-Wl,--enable-new-dtags",
)


def default_host_arch() -> str:
    """Return normalized host CPU architecture (`x64` or `arm64`)."""
    machine = platform.machine().strip().lower()
    if machine in ("aarch64", "arm64"):
        return "arm64"
    return "x64"


def required_cuda_sos(cuda_major: int) -> tuple[str, ...]:
    """Return the 3 required CUDA runtime SONAMEs for `<cuda_major>`."""
    return (
        f"libcudart.so.{cuda_major}",
        f"libcublas.so.{cuda_major}",
        f"libcublasLt.so.{cuda_major}",
    )


def is_cuda_so(name: str) -> bool:
    """Return True when `name` is a CUDA toolkit redistributable shared library."""
    low = name.lower()
    return any(fnmatch.fnmatchcase(low, pat) for pat in CUDA_SO_PATTERNS)


def is_elf_file(path: Path) -> bool:
    """Return True when `path` starts with the ELF magic header."""
    try:
        with path.open("rb") as fh:
            return fh.read(4) == b"\x7fELF"
    except OSError:
        return False


def is_elf_arch(path: Path, target_arch: str) -> bool:
    """Return True when `path` is a 64-bit little-endian ELF binary matching `target_arch`."""
    expected_machine = ELF_MACHINE_BY_ARCH[bwc.parse_target_arch(target_arch)]
    try:
        with path.open("rb") as fh:
            hdr = fh.read(20)
        if len(hdr) < 20 or hdr[:4] != b"\x7fELF":
            return False
        ei_class = hdr[4]   # 2 = ELFCLASS64
        ei_data = hdr[5]    # 1 = ELFDATA2LSB
        if ei_class != 2 or ei_data != 1:
            return False
        e_machine = struct.unpack_from("<H", hdr, 18)[0]
        return e_machine == expected_machine
    except (OSError, struct.error):
        return False


def find_cuda_linux(
    cuda_version: str,
    *,
    environ: Mapping[str, str] | None = None,
    runner: Callable[..., Any] = subprocess.run,
    which_fn: Callable[..., str | None] = shutil.which,
) -> CudaToolkit:
    """Locate the Linux CUDA Toolkit matching `cuda_version`."""
    cu_ver, cu_major = bwc.parse_cuda_version(cuda_version)
    env = dict(os.environ if environ is None else environ)

    candidates: list[tuple[str, Path]] = []
    for var in ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"):
        raw = env.get(var, "").strip()
        if raw:
            candidates.append((var, Path(raw)))

    nvcc_on_path = which_fn("nvcc", path=env.get("PATH"))
    if nvcc_on_path:
        nvcc_p = Path(nvcc_on_path)
        if nvcc_p.parent.name == "bin":
            candidates.append(("PATH(nvcc)", nvcc_p.parent.parent))

    candidates.append((f"/usr/local/cuda-{cu_ver}", Path(f"/usr/local/cuda-{cu_ver}")))
    candidates.append(("/usr/local/cuda", Path("/usr/local/cuda")))

    checked: list[str] = []
    seen: set[str] = set()
    for label, root in candidates:
        key = str(root)
        if key in seen:
            continue
        seen.add(key)
        nvcc = root / "bin" / "nvcc"
        if not nvcc.is_file():
            checked.append(f"{label}={root} (missing bin/nvcc)")
            continue
        try:
            res = runner(
                [str(nvcc), "--version"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=20,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            checked.append(f"{label}={root} (nvcc --version error: {exc})")
            continue
        out = (res.stdout or "") + "\n" + (res.stderr or "")
        m = re.search(r"release\s+(\d+\.\d+)", out)
        found_ver = m.group(1) if m else "unknown"
        if res.returncode == 0 and found_ver == cu_ver:
            return CudaToolkit(version=cu_ver, major=cu_major, root=root, nvcc=nvcc)
        checked.append(f"{label}={root} (nvcc reports release {found_ver})")

    detail = "; ".join(checked) if checked else "no candidates found"
    raise BuildError(f"CUDA {cu_ver} toolkit not found on Linux (checked: {detail}).")


def strata_configure_cmd(
    cmake: str,
    repo: Path,
    build_dir: Path,
    cuda: CudaToolkit,
    arch_spec: ArchSpec,
    *,
    ccache_exe: str | None = None,
) -> list[str]:
    """Build the Linux CMake configure command for `strata` (Qwen4-35B-A3B `q4_lite` geometry)."""
    return [
        cmake,
        "-G", "Ninja",
        "-S", str(repo / "engine"),
        "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_BUILD_TESTS=OFF",
        "-DSTRATA_NATIVE_EXPERTS=ON",
        "-DSTRATA_PORTABLE=ON",
        "-DSTRATA_BUILD_HY4_FLASH=OFF",
        f"-DSTRATA_GEOMETRY={QWEN4_GEOMETRY}",
        "-DSTRATA_BUILD_INKLING=OFF",
        "-DSTRATA_BUILD_INKLING2=OFF",
        *LINUX_RPATH_CMAKE_ARGS,
        f"-DCMAKE_CUDA_ARCHITECTURES={arch_spec.cmake_archs}",
        f"-DCMAKE_CUDA_COMPILER={cuda.nvcc.as_posix()}",
        f"-DCUDAToolkit_ROOT={cuda.root.as_posix()}",
        *bwc.ccache_cmake_args(ccache_exe),
    ]


def inkling_configure_cmd(
    cmake: str,
    repo: Path,
    build_dir: Path,
    cuda: CudaToolkit,
    arch_spec: ArchSpec,
    *,
    ccache_exe: str | None = None,
) -> list[str]:
    """Build the Linux CMake configure command for `strata-inkling` (standalone `engine/src/inkling2/`)."""
    return [
        cmake,
        "-G", "Ninja",
        "-S", str(repo / "engine" / "src" / "inkling2"),
        "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_BUILD_TESTS=OFF",
        *LINUX_RPATH_CMAKE_ARGS,
        f"-DSTRATA_INK_CUDA_ARCHS={arch_spec.inkling_archs}",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch_spec.cmake_archs}",
        f"-DCMAKE_CUDA_COMPILER={cuda.nvcc.as_posix()}",
        f"-DCUDAToolkit_ROOT={cuda.root.as_posix()}",
        *bwc.ccache_cmake_args(ccache_exe),
    ]


def vision_configure_cmd(
    cmake: str,
    repo: Path,
    build_dir: Path,
    cuda: CudaToolkit,
    arch_spec: ArchSpec,
    *,
    ccache_exe: str | None = None,
) -> list[str]:
    """Build the Linux CMake configure command for `strata-vision` (`terminal/tools/vision/`)."""
    return [
        cmake,
        "-G", "Ninja",
        "-S", str(repo / "terminal" / "tools" / "vision"),
        "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_VISION_CUDA=ON",
        "-DSTRATA_PORTABLE=ON",
        "-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared",
        *LINUX_RPATH_CMAKE_ARGS,
        f"-DCMAKE_CUDA_ARCHITECTURES={arch_spec.vision_archs}",
        f"-DCMAKE_CUDA_COMPILER={cuda.nvcc.as_posix()}",
        f"-DCUDAToolkit_ROOT={cuda.root.as_posix()}",
        *bwc.ccache_cmake_args(ccache_exe),
    ]


def cuda_lib_search_dirs(cuda_root: Path, target_arch: str) -> list[Path]:
    """Return ordered CUDA library directories on Linux for `target_arch`."""
    arch = bwc.parse_target_arch(target_arch)
    dirs = [cuda_root / "lib64"]
    if arch == "arm64":
        dirs.append(cuda_root / "targets" / "sbsa-linux" / "lib")
        dirs.append(cuda_root / "targets" / "aarch64-linux" / "lib")
    else:
        dirs.append(cuda_root / "targets" / "x86_64-linux" / "lib")
    dirs.append(cuda_root / "lib")
    return dirs


def collect_cuda_sos(
    cuda_root: Path,
    cuda_major: int,
    cudart_stage: Path,
    *,
    target_arch: str,
) -> list[str]:
    """Copy the 3 dereferenced ELF64 CUDA runtime shared libraries into `cudart_stage`."""
    arch = bwc.parse_target_arch(target_arch)
    expected_machine = ELF_MACHINE_BY_ARCH[arch]
    cudart_stage.mkdir(parents=True, exist_ok=True)
    search_dirs = cuda_lib_search_dirs(cuda_root, arch)
    collected: list[str] = []
    missing: list[str] = []
    wrong_arch: list[str] = []

    for soname in required_cuda_sos(cuda_major):
        hit: Path | None = None
        bad_arch_hit: Path | None = None
        for d in search_dirs:
            cand = d / soname
            if not cand.is_file():
                continue
            if is_elf_arch(cand, arch):
                hit = cand
                break
            bad_arch_hit = cand
        if hit is None:
            if bad_arch_hit is not None:
                wrong_arch.append(str(bad_arch_hit))
            else:
                missing.append(soname)
            continue
        dst = cudart_stage / soname
        shutil.copy2(hit, dst, follow_symlinks=True)
        if not is_elf_arch(dst, arch):
            raise BuildError(f"Staged CUDA shared library is not ELF64 {arch}: {dst}")
        collected.append(soname)

    if wrong_arch:
        raise BuildError(
            f"Found non-{arch} CUDA shared library (expected ELF64 LE e_machine={expected_machine}): "
            + ", ".join(wrong_arch)
        )
    if missing:
        searched = ", ".join(str(d) for d in search_dirs)
        raise BuildError(
            f"Missing required CUDA {cuda_major} shared library(s): {', '.join(missing)} (searched: {searched})"
        )
    return collected


def _system_lib_search_dirs(target_arch: str) -> list[Path]:
    triple = "aarch64-linux-gnu" if bwc.parse_target_arch(target_arch) == "arm64" else "x86_64-linux-gnu"
    return [
        Path(f"/lib/{triple}"),
        Path(f"/usr/lib/{triple}"),
        Path("/lib64"),
        Path("/usr/lib64"),
        Path("/lib"),
        Path("/usr/lib"),
    ]


def _ldd_resolve_map(
    binaries: Sequence[Path],
    search_dirs: Sequence[Path],
    *,
    runner: Callable[..., Any] = subprocess.run,
) -> dict[str, Path]:
    resolved: dict[str, Path] = {}
    env = dict(os.environ)
    ld_extra = [str(d) for d in search_dirs if d.is_dir()]
    if ld_extra:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(ld_extra + ([existing] if existing else []))
    for binary in binaries:
        try:
            res = runner(
                ["ldd", str(binary)],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=30,
                env=env,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if res.returncode != 0:
            continue
        for line in (res.stdout or "").splitlines():
            m = collect_libs.LDD_LINE.match(line)
            if not m:
                continue
            soname, path_str = m.group(1), m.group(2)
            p = Path(path_str)
            if soname not in resolved and p.is_file():
                resolved[soname] = p
    return resolved


def bundle_runtime_sos(
    strata_stage: Path,
    cudart_stage: Path,
    *,
    target_arch: str,
    cuda_root: Path | None = None,
    search_dirs: Sequence[Path] | None = None,
    runner: Callable[..., Any] = subprocess.run,
) -> list[str]:
    """Bundle non-OS, non-driver, non-CUDA runtime `.so` libraries (e.g. `libgomp.so.1`)
    needed by staged engine binaries or `cudart_stage` into `strata_stage`."""
    arch = bwc.parse_target_arch(target_arch)
    cudart_names = {p.name for p in cudart_stage.iterdir() if p.is_file()} if cudart_stage.is_dir() else set()
    dirs: list[Path] = list(search_dirs) if search_dirs is not None else _system_lib_search_dirs(arch)
    bundled: list[str] = []

    for _ in range(8):
        missing = list(binary_deps.uncovered(strata_stage))
        if cudart_stage.is_dir():
            missing.extend(binary_deps.uncovered(cudart_stage))
        if not missing:
            break

        existing = {p.name for p in strata_stage.iterdir() if p.is_file()}
        binaries = [p for p in sorted(strata_stage.iterdir()) if p.is_file() and is_elf_file(p)]
        if cudart_stage.is_dir():
            binaries.extend(p for p in sorted(cudart_stage.iterdir()) if p.is_file() and is_elf_file(p))
        ldd_map = _ldd_resolve_map(binaries, dirs, runner=runner)

        progressed = False
        needed_names = sorted({lib for _rel, lib in missing})
        for soname in needed_names:
            if soname in existing or soname in cudart_names:
                continue
            if is_cuda_so(soname):
                continue

            hit: Path | None = None
            ldd_hit = ldd_map.get(soname)
            if ldd_hit is not None and not bwc._is_under(ldd_hit, cuda_root) and is_elf_arch(ldd_hit, arch):
                hit = ldd_hit
            if hit is None:
                for d in dirs:
                    if bwc._is_under(d, cuda_root):
                        continue
                    cand = d / soname
                    if cand.is_file() and is_elf_arch(cand, arch):
                        hit = cand
                        break
            if hit is None:
                continue

            shutil.copy2(hit, strata_stage / soname, follow_symlinks=True)
            existing.add(soname)
            bundled.append(soname)
            if soname in collect_libs.BUNDLE_FROM_SYSTEM:
                try:
                    collect_libs.copy_notice(soname, strata_stage, str(hit))
                except OSError:
                    pass
            progressed = True
        if not progressed:
            break

    return bundled


def extract_standalone_python_linux(archive: Path, dest_root: Path) -> Path:
    """Safely extract Linux standalone CPython tarball into `dest_root`.

    Validates all paths stay strictly under `dest_root/python/` and allows only relative symlinks
    whose resolved target stays strictly inside `dest_root/python/`. Refuses hardlinks, absolute
    symlinks, escaping symlinks, and special files.
    """
    dest_resolved = dest_root.resolve()
    py_root_resolved = (dest_resolved / "python").resolve()
    try:
        with tarfile.open(archive, mode="r:*") as tf:
            for member in tf.getmembers():
                if member.islnk():
                    raise BuildError(f"Refusing hardlink in standalone CPython archive: {member.name!r}")
                if not (member.isdir() or member.isfile() or member.issym()):
                    raise BuildError(f"Refusing special tar entry in standalone CPython archive: {member.name!r}")

                raw_name = member.name.replace("\\", "/")
                if raw_name in (".", "./") and member.isdir():
                    continue
                if raw_name.startswith("/") or re.match(r"^[A-Za-z]:", raw_name):
                    raise BuildError(f"Refusing absolute path in standalone CPython archive: {member.name!r}")

                posix_parts = [p for p in PurePosixPath(raw_name).parts if p not in ("", ".")]
                if not posix_parts or any(p == ".." for p in posix_parts):
                    raise BuildError(f"Refusing path traversal in standalone CPython archive: {member.name!r}")
                if posix_parts[0] != "python":
                    raise BuildError(
                        f"Refusing unexpected top-level path outside python/ in CPython archive: {member.name!r}"
                    )

                target = dest_root.joinpath(*posix_parts)
                # Use os.path.abspath (not .resolve()) on target parent so we don't follow symlinks prematurely,
                # then verify resolved parent is inside dest_resolved.
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    target.parent.resolve().relative_to(dest_resolved)
                except ValueError as exc:
                    raise BuildError(
                        f"Refusing path escaping destination root in CPython archive: {member.name!r}"
                    ) from exc

                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.issym():
                    linkname = member.linkname
                    if not linkname or linkname.startswith("/") or re.match(r"^[A-Za-z]:", linkname):
                        raise BuildError(
                            f"Refusing absolute symlink in standalone CPython archive: {member.name!r} -> {linkname!r}"
                        )
                    link_dest = (target.parent / linkname).resolve()
                    try:
                        link_dest.relative_to(py_root_resolved)
                    except ValueError as exc:
                        raise BuildError(
                            f"Refusing escaping symlink in standalone CPython archive: {member.name!r} -> {linkname!r}"
                        ) from exc
                    if target.exists() or target.is_symlink():
                        target.unlink()
                    os.symlink(linkname, target)
                else:
                    src_stream = tf.extractfile(member)
                    if src_stream is None:
                        raise BuildError(f"Failed to read file member {member.name!r} from {archive}")
                    with src_stream, target.open("wb") as dst_fh:
                        shutil.copyfileobj(src_stream, dst_fh, length=SHA256_CHUNK_BYTES)
                    mode = member.mode & 0o777
                    if mode:
                        try:
                            os.chmod(target, mode)
                        except OSError:
                            pass
    except BuildError:
        raise
    except (tarfile.TarError, OSError) as exc:
        raise BuildError(f"Failed to extract standalone CPython archive {archive}: {exc}") from exc

    bundled_py = dest_root / "python" / "bin" / "python3"
    if not bundled_py.is_file():
        raise BuildError(f"Extracted standalone CPython archive did not produce {bundled_py}")
    return bundled_py


def write_python_sitecustomize_linux(python_dir: Path) -> Path:
    """Write Strata's `sitecustomize.py` into `python_dir/lib/pythonX.Y/site-packages`."""
    py_xy = BUNDLED_PYTHON_VERSION.rsplit(".", 1)[0]
    path = python_dir / "lib" / f"python{py_xy}" / "site-packages" / "sitecustomize.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(package_terminal.SITECUSTOMIZE, encoding="utf-8", newline="\n")
    return path


def verify_elf_arch_tree(root: Path, *, target_arch: str, label: str = "python") -> None:
    """Verify every ELF file under `root` is ELF64 LE matching `target_arch`."""
    arch = bwc.parse_target_arch(target_arch)
    expected_machine = ELF_MACHINE_BY_ARCH[arch]
    wrong_arch: list[str] = []
    for entry in sorted(root.rglob("*")):
        if not entry.is_file() or entry.is_symlink():
            continue
        if not is_elf_file(entry):
            continue
        if not is_elf_arch(entry, arch):
            wrong_arch.append(f"{label}/{entry.relative_to(root).as_posix()}")
    if wrong_arch:
        raise BuildError(
            f"Found non-{arch} ELF binary (expected ELF64 LE e_machine={expected_machine}): "
            + ", ".join(wrong_arch)
        )


def prune_bundled_python_linux(
    python_dir: Path,
    *,
    target_arch: str,
    staging_root: Path | None = None,
) -> list[str]:
    """Strip non-runtime files from Linux `python_dir` and verify all remaining ELFs match `target_arch`."""
    arch = bwc.parse_target_arch(target_arch)
    if not python_dir.is_dir():
        raise BuildError(f"Bundled python directory does not exist: {python_dir}")

    py_xy = BUNDLED_PYTHON_VERSION.rsplit(".", 1)[0]
    lib_py = python_dir / "lib" / f"python{py_xy}"
    pruned: list[str] = []

    def _remove(path: Path) -> None:
        if not path.exists() and not path.is_symlink():
            return
        pruned.append(path.relative_to(python_dir).as_posix())
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()

    for rel in (
        "include",
        "tcl",
        "share",
        "lib/pkgconfig",
        f"lib/python{py_xy}/ensurepip",
        f"lib/python{py_xy}/venv",
        f"lib/python{py_xy}/test",
        f"lib/python{py_xy}/idlelib",
        f"lib/python{py_xy}/tkinter",
        f"lib/python{py_xy}/turtledemo",
        f"lib/python{py_xy}/lib2to3",
    ):
        _remove(python_dir / rel)

    unix_lib = python_dir / "lib"
    if unix_lib.is_dir():
        for pat in (f"libpython{py_xy}.a", "libtcl*", "libtk*", "tcl8*", "tk8*", "itcl*", "thread*"):
            for entry in sorted(unix_lib.glob(pat)):
                if pat == "thread*" and not entry.is_dir():
                    continue
                _remove(entry)

    if lib_py.is_dir():
        for cfg_dir in sorted(lib_py.glob(f"config-{py_xy}*")):
            for a_file in sorted(cfg_dir.glob("libpython*.a")):
                _remove(a_file)
        dynload = lib_py / "lib-dynload"
        if dynload.is_dir():
            for entry in sorted(dynload.glob("_tkinter*")):
                _remove(entry)

        site_packages = lib_py / "site-packages"
        if site_packages.is_dir():
            for entry in sorted(site_packages.iterdir()):
                low = entry.name.lower()
                if any(fnmatch.fnmatchcase(low, pat) for pat in ("pip*", "setuptools*", "wheel*")):
                    _remove(entry)

    bindir = python_dir / "bin"
    if bindir.is_dir():
        staging_needle = str(staging_root).encode() if staging_root is not None else None
        for entry in sorted(bindir.iterdir()):
            low = entry.name.lower()
            if any(
                fnmatch.fnmatchcase(low, pat)
                for pat in ("pip*", "wheel*", "2to3*", "idle*", "pydoc*", "python*-config")
            ):
                _remove(entry)
                continue
            if staging_needle and not entry.is_symlink() and entry.is_file():
                try:
                    with entry.open("rb") as fh:
                        head = fh.read(512)
                    if head.startswith(b"#!") and staging_needle in head.split(b"\n", 1)[0]:
                        _remove(entry)
                except OSError:
                    pass

    for cache_dir in sorted(python_dir.rglob("__pycache__"), reverse=True):
        if cache_dir.is_dir():
            _remove(cache_dir)

    verify_elf_arch_tree(python_dir, target_arch=arch, label="python")
    return sorted(pruned)


def stage_bundled_python_linux(
    repo: Path,
    strata_stage: Path,
    python_cache_dir: Path,
    lock_tmp_dir: Path,
    *,
    target_arch: str,
    pin: Mapping[str, str] | None = None,
    packages: Sequence[str] = SERVER_PYTHON_PACKAGES,
    runner: Callable[..., Any] = subprocess.run,
    urlopen_fn: Callable[..., Any] | None = None,
    base_env: Mapping[str, str] | None = None,
) -> tuple[Path, list[str], list[str]]:
    """Fetch, extract, install hash-locked server wheels, write sitecustomize, and prune Linux `python/`."""
    arch = bwc.parse_target_arch(target_arch)
    lock_path = repo / PYTHON_LOCK_REL_BY_ARCH[arch]
    filtered_lock_text = bwc.filter_requirements_lock(lock_path, packages)
    pkg_specs = bwc.parse_lock_package_specs(filtered_lock_text)

    effective_pin = BUNDLED_PYTHON_PINS[arch] if pin is None else pin
    archive = bwc.fetch_standalone_python(python_cache_dir, pin=effective_pin, urlopen_fn=urlopen_fn)
    bundled_py = extract_standalone_python_linux(archive, strata_stage)

    filtered_lock_file = lock_tmp_dir / "server-requirements-lock.txt"
    filtered_lock_file.write_text(filtered_lock_text, encoding="utf-8")

    bwc.install_server_wheels(
        bundled_py,
        filtered_lock_file,
        python_cache_dir / "pip",
        target_arch="x64",  # Linux builds run natively on the target arch; invoke bundled python3 -m pip
        runner=runner,
        base_env=base_env,
    )
    write_python_sitecustomize_linux(strata_stage / "python")
    pruned = prune_bundled_python_linux(
        strata_stage / "python",
        target_arch=arch,
        staging_root=strata_stage,
    )
    print(
        f"[python] staged CPython {BUNDLED_PYTHON_VERSION} (linux-{arch}) with {len(pkg_specs)} wheel(s) "
        f"(pruned {len(pruned)} non-runtime path(s))",
        flush=True,
    )
    return bundled_py, pkg_specs, pruned


def audit_combined_elf(
    strata_stage: Path,
    cudart_stage: Path,
    *,
    target_arch: str,
    engine_binaries: Sequence[str] = ("strata", "strata-inkling"),
) -> None:
    """Verify Linux staging has zero leaked CUDA `.so`s, matching ELF64 arch across all binaries
    (including `python/`), clean `$ORIGIN` RUNPATH on engine binaries, and zero uncovered ELF deps."""
    arch = bwc.parse_target_arch(target_arch)
    expected_machine = ELF_MACHINE_BY_ARCH[arch]

    leaked_cuda = sorted(
        p.relative_to(strata_stage).as_posix()
        for p in strata_stage.rglob("*")
        if (p.is_file() or p.is_symlink()) and is_cuda_so(p.name)
    )
    if leaked_cuda:
        raise BuildError(
            "CUDA runtime shared library(s) must not be bundled into the Strata runtime archive: "
            + ", ".join(leaked_cuda)
        )

    wrong_arch: list[str] = []
    for label, src_dir in (("strata", strata_stage), ("cudart", cudart_stage)):
        if not src_dir.is_dir():
            continue
        for entry in sorted(src_dir.rglob("*")):
            if not entry.is_file() or entry.is_symlink():
                continue
            if not is_elf_file(entry):
                continue
            if not is_elf_arch(entry, arch):
                wrong_arch.append(f"{label}/{entry.relative_to(src_dir).as_posix()}")

    if wrong_arch:
        raise BuildError(
            f"ELF audit failed: staged binary/library is not ELF64 LE {arch} (e_machine={expected_machine}): "
            + ", ".join(wrong_arch)
        )

    # Check RUNPATH on top-level engine binaries: must contain $ORIGIN and no build-host paths.
    rpath_errors: list[str] = []
    for bin_name in engine_binaries:
        bin_path = strata_stage / bin_name
        if not bin_path.is_file():
            continue
        rpath_errors.extend(elf_check.problems(bin_path))
        entries = elf_check.runpath_entries(bin_path.read_bytes())
        if not any(e.startswith(("$ORIGIN", "${ORIGIN}")) for e in entries):
            rpath_errors.append(
                f"{bin_name}: missing $ORIGIN in RUNPATH/RPATH (found: {entries!r})"
            )
    if rpath_errors:
        raise BuildError("ELF RUNPATH audit failed:\n  " + "\n  ".join(rpath_errors))

    uncovered_pairs: list[tuple[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="strata-elf-audit-") as td:
        td_path = Path(td)

        # 1. Strict top-level engine + cudart audit (engine binaries must not rely on libs inside python/).
        combined_engine = td_path / "engine"
        combined_engine.mkdir()
        for src_dir in (strata_stage, cudart_stage):
            if not src_dir.is_dir():
                continue
            for entry in sorted(src_dir.rglob("*")):
                if not entry.is_file() or entry.is_symlink():
                    continue
                rel = entry.relative_to(src_dir)
                if src_dir == strata_stage and rel.parts and rel.parts[0] == "python":
                    continue
                if not is_elf_file(entry):
                    continue
                dst = combined_engine / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    bwc._link_or_copy(entry, dst)
        uncovered_pairs.extend(binary_deps.uncovered(combined_engine))

        # 2. Bundled python/ audit (all bundled .so names inside python/ plus OS libs).
        python_stage = strata_stage / "python"
        if python_stage.is_dir():
            py_provided: set[str] = set()
            for entry in python_stage.rglob("*"):
                if entry.is_file() or entry.is_symlink():
                    if ".so" in entry.name:
                        py_provided.add(entry.name)
            for entry in sorted(python_stage.rglob("*")):
                if not entry.is_file() or entry.is_symlink():
                    continue
                if not is_elf_file(entry):
                    continue
                rel = entry.relative_to(strata_stage).as_posix()
                try:
                    needed = binary_deps.elf_needed(entry)
                except ValueError:
                    continue
                for lib in needed:
                    # Normalize $ORIGIN/../lib/libpython3.12.so.1.0 -> libpython3.12.so.1.0
                    base_lib = lib.rsplit("/", 1)[-1] if "/" in lib else lib
                    if base_lib in py_provided or lib in py_provided:
                        continue
                    if base_lib in PYTHON_EXTRA_LINUX_OS:
                        continue
                    if any(fnmatch.fnmatchcase(base_lib, pat) for pat in binary_deps.LINUX_OS):
                        continue
                    if any(fnmatch.fnmatchcase(base_lib, pat) for pat in binary_deps.LINUX_DRIVER):
                        continue
                    uncovered_pairs.append((rel, lib))

    if uncovered_pairs:
        lines = "\n".join(f"  {rel} -> {lib}" for rel, lib in sorted(set(uncovered_pairs)))
        raise BuildError(
            "ELF audit failed: binary imports are not covered by Strata staging + cudart + Linux OS/driver:\n"
            + lines
        )


def write_build_info_linux(
    strata_stage: Path,
    *,
    target_arch: str,
    build_id: str,
    engine_version: str,
    inkling_version: str,
    cuda_version: str,
    arch_spec: ArchSpec,
    git_sha: str,
    binaries: Sequence[str],
    bundled_libs: Sequence[str],
    cudart_libs: Sequence[str],
    bundled_python: str | None = None,
    bundled_python_packages: Sequence[str] = (),
) -> dict[str, Any]:
    """Write `build-info.json` compatible with `tools/junie/strata_server.py`."""
    arch = bwc.parse_target_arch(target_arch)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "version": build_id,
        "build_id": build_id,
        "engine_version": engine_version,
        "inkling_version": inkling_version,
        "backend": "cuda",
        "platform": f"linux-{arch}",
        "arch": arch,
        "cuda_version": cuda_version,
        "cuda_archs": arch_spec.cmake_archs,
        "archs": "native" if arch_spec.is_native else list(arch_spec.numbers),
        "geometry": QWEN4_GEOMETRY,
        "git_sha": git_sha,
        "built_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "binaries": list(binaries),
        "bundled_libs": sorted(bundled_libs),
        "cudart_libs": list(cudart_libs),
        "bundled_python": bundled_python,
        "bundled_python_packages": list(bundled_python_packages),
    }
    (strata_stage / "build-info.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _strip_cuda_from_colon_path(path_value: str, cuda_root: Path | None) -> str:
    if not path_value or cuda_root is None:
        return path_value
    kept = [seg for seg in path_value.split(":") if seg and not bwc._is_under(Path(seg), cuda_root)]
    return ":".join(kept)


def run_smoke_test_linux(
    strata_stage: Path,
    cudart_stage: Path,
    *,
    python_exe: Path | None = None,
    skip_python: bool = False,
    cuda_root: Path | None = None,
    runner: Callable[..., Any] = subprocess.run,
    base_env: Mapping[str, str] | None = None,
) -> str:
    """Run staged `strata_server.py --version` and (when bundled Python is present) verify server imports."""
    env = dict(os.environ if base_env is None else base_env)
    cleaned_ld = _strip_cuda_from_colon_path(env.get("LD_LIBRARY_PATH", ""), cuda_root)
    cleaned_path = _strip_cuda_from_colon_path(env.get("PATH", ""), cuda_root)
    ld_prefix = [str(strata_stage), str(cudart_stage)]
    env["LD_LIBRARY_PATH"] = ":".join(ld_prefix + ([cleaned_ld] if cleaned_ld else []))
    if cleaned_path:
        env["PATH"] = cleaned_path
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)

    bundled_candidate = strata_stage / "python" / "bin" / "python3"
    if python_exe is not None:
        py = str(python_exe)
        using_bundled = not skip_python
    elif not skip_python and bundled_candidate.is_file():
        py = str(bundled_candidate)
        using_bundled = True
    else:
        py = sys.executable
        using_bundled = False

    ver_cmd = [py, "-I", "-B", str(strata_stage / "server" / "strata_server.py"), "--version"]
    try:
        res = runner(
            ver_cmd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
            env=env,
            cwd=str(strata_stage),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise BuildError(f"Smoke test failed to execute: {exc}") from exc

    ver_output = (res.stdout or "").strip()
    if res.returncode != 0:
        err_out = ((res.stderr or "") + "\n" + ver_output).strip()
        raise BuildError(f"Smoke test (--version) failed (exit {res.returncode}):\n{err_out}")

    outputs = [ver_output] if ver_output else []

    if using_bundled:
        server_dir = str((strata_stage / "server").resolve())
        probe_code = (
            "import pathlib, sys\n"
            f"srv = pathlib.Path({server_dir!r})\n"
            "sys.path.insert(0, str(srv / 'tools'))\n"
            "sys.path.insert(0, str(srv))\n"
            "import ssl, sqlite3, ctypes, multiprocessing\n"
            "import jinja2, numpy, regex, PIL, psutil, zstandard, strata_tokenizer, serve.server\n"
            "import prepare_qwen4_gguf, package_qwen4_hf, package_dflash2_hf\n"
            "import qwen4_split_gguf, iq_pack, dflash2_pack\n"
            "assert (srv / 'tools' / 'qwen4_neutral_profile.py').is_file()\n"
            "from PIL import Image\n"
            "print('bundled imports ok:', "
            "f'jinja2={jinja2.__version__}', "
            "f'numpy={numpy.__version__}', "
            "f'regex={regex.__version__}', "
            "f'PIL={PIL.__version__}', "
            "f'psutil={psutil.__version__}', "
            "f'zstandard={zstandard.__version__}', "
            "f'Image={Image.__name__}')\n"
        )
        imp_cmd = [py, "-I", "-B", "-c", probe_code]
        try:
            imp_res = runner(
                imp_cmd,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=60,
                env=env,
                cwd=str(strata_stage),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise BuildError(f"Smoke test (bundled imports) failed to execute: {exc}") from exc

        imp_output = (imp_res.stdout or "").strip()
        if imp_res.returncode != 0:
            err_out = ((imp_res.stderr or "") + "\n" + imp_output).strip()
            raise BuildError(f"Smoke test (bundled imports) failed (exit {imp_res.returncode}):\n{err_out}")
        if imp_output:
            outputs.append(imp_output)

    return "\n".join(outputs)


def write_tar_gz_atomic(
    src_dir: Path,
    out_tar_gz: Path,
    *,
    executable_paths: Sequence[str] = (),
) -> ArtifactInfo:
    """Create a deterministic `.tar.gz` archive (preserving symlinks and executable modes) and `.sha256` atomically."""
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = out_tar_gz.parent / f".{out_tar_gz.name}.tmp.{os.getpid()}"
    sha_path = out_tar_gz.parent / f"{out_tar_gz.name}.sha256"
    exec_set = set(executable_paths)
    members: list[str] = []

    try:
        entries = sorted(
            (p for p in src_dir.rglob("*") if p.is_file() or p.is_symlink()),
            key=lambda p: p.relative_to(src_dir).as_posix(),
        )
        with tarfile.open(tmp_tar, mode="w:gz", compresslevel=6) as tf:
            for entry in entries:
                arcname = entry.relative_to(src_dir).as_posix()
                info = tf.gettarinfo(str(entry), arcname=arcname)
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                if entry.is_symlink():
                    tf.addfile(info)
                else:
                    if arcname in exec_set or (
                        arcname.startswith("python/bin/") and not arcname.endswith(".py")
                    ):
                        info.mode = 0o755
                    elif os.name != "nt":
                        info.mode = stat.S_IMODE(entry.stat().st_mode)
                    else:
                        info.mode = 0o755 if is_elf_file(entry) and ".so" not in entry.name else 0o644
                    with entry.open("rb") as fh:
                        tf.addfile(info, fileobj=fh)
                members.append(arcname)

        digest = bwc.sha256_file(tmp_tar)
        size = tmp_tar.stat().st_size
        os.replace(tmp_tar, out_tar_gz)
    except BaseException:
        tmp_tar.unlink(missing_ok=True)
        raise

    bwc.write_text_atomic(sha_path, f"{digest}  {out_tar_gz.name}\n")
    return ArtifactInfo(
        path=out_tar_gz,
        sha256_path=sha_path,
        sha256=digest,
        bytes=size,
        members=tuple(members),
    )


def _format_cmd(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(c)) for c in cmd)


def _run_checked(cmd: Sequence[str], env: Mapping[str, str], runner: Callable[..., Any]) -> None:
    print("+ " + _format_cmd(cmd), flush=True)
    res = runner(list(cmd), env=dict(env))
    if res.returncode != 0:
        raise BuildError(f"Command failed with exit code {res.returncode}: {_format_cmd(cmd)}")


def _default_jobs(environ: Mapping[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    raw = env.get("BUILD_JOBS", "").strip()
    if not raw:
        return DEFAULT_JOBS
    try:
        val = int(raw)
    except ValueError as exc:
        raise BuildError(f"Invalid BUILD_JOBS={raw!r}: expected a positive integer") from exc
    if val < 1:
        raise BuildError(f"Invalid BUILD_JOBS={val}: must be >= 1")
    return val


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="build_linux_cuda.py",
        description="Build and package Linux (Ubuntu) CUDA runtime artifacts (x64 and ARM64) for junie-local.",
    )
    ap.add_argument(
        "--arch",
        default=None,
        choices=SUPPORTED_TARGET_ARCHS,
        help="Target Linux CPU architecture: x64 or arm64 (default: host architecture).",
    )
    ap.add_argument(
        "--archs",
        default=None,
        help=(
            f"CUDA architectures: SM list or 'native' "
            f"(default: {DEFAULT_ARCHS_BY_TARGET['x64']!r} for x64, {DEFAULT_ARCHS_BY_TARGET['arm64']!r} for arm64)."
        ),
    )
    ap.add_argument(
        "--cuda",
        default=DEFAULT_CUDA_VERSION,
        metavar="VER",
        help=f"CUDA Toolkit version <major>.<minor> (default: {DEFAULT_CUDA_VERSION}).",
    )
    ap.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=None,
        metavar="N",
        help=f"Parallel build jobs (default: BUILD_JOBS env var or {DEFAULT_JOBS}).",
    )
    ap.add_argument(
        "--nvcc-threads",
        type=int,
        default=None,
        metavar="N",
        help="Pass --threads N to nvcc via NVCC_PREPEND_FLAGS for parallel multi-arch device compilation (0 = all cores).",
    )
    ap.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="CMake build root (default: <repo>/build/junie-linux-cuda-<cuda>-<arch>).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="DIR",
        help="Output directory for .tar.gz archives and .sha256 files (default: <repo>/dist).",
    )
    ap.add_argument(
        "--build-id",
        default=None,
        metavar="ID",
        help="Build identifier for archive names and build-info.json (default: git describe --tags --always --dirty).",
    )
    ap.add_argument("--use-ccache", action="store_true", help="Configure CMake C/CXX/CUDA compiler launchers with ccache.")
    ap.add_argument("--skip-vision", action="store_true", help="Skip building and packaging strata-vision.")
    ap.add_argument("--skip-cudart", action="store_true", help="Skip writing the cudart .tar.gz archive.")
    ap.add_argument("--skip-python", action="store_true", help="Skip bundling standalone CPython and server wheels into python/.")
    ap.add_argument(
        "--python-cache-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="Cache directory for standalone CPython tarball and pip wheels (default: <build-dir>/python-cache).",
    )
    ap.add_argument("--skip-smoke-test", action="store_true", help="Skip running staged strata_server.py --version and import checks.")
    ap.add_argument("--dry-run", action="store_true", help="Print planned toolchains, CMake commands, and outputs without building.")
    ap.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        metavar="PATH",
        help="Write machine-readable build summary JSON to PATH.",
    )
    return ap


def run_build(
    args: argparse.Namespace,
    *,
    repo: Path = REPO_ROOT,
    environ: Mapping[str, str] | None = None,
    runner: Callable[..., Any] = subprocess.run,
    which_fn: Callable[..., str | None] = shutil.which,
    urlopen_fn: Callable[..., Any] | None = None,
    lib_search_dirs: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Execute (or dry-run) the Linux CUDA build and packaging workflow (x64 or arm64)."""
    target_arch = bwc.parse_target_arch(args.arch if getattr(args, "arch", None) else default_host_arch())
    cuda_version, cuda_major = bwc.parse_cuda_version(args.cuda)
    archs_raw = args.archs if args.archs is not None else DEFAULT_ARCHS_BY_TARGET[target_arch]
    arch_spec = bwc.parse_archs(archs_raw)
    if arch_spec.is_native:
        arch_spec = bwc.resolve_native_archs(runner=runner, which_fn=which_fn, env=environ)
    jobs = args.jobs if args.jobs is not None else _default_jobs(environ)
    if jobs < 1:
        raise BuildError(f"--jobs must be >= 1, got {jobs}")
    nvcc_threads: int | None = getattr(args, "nvcc_threads", None)
    if nvcc_threads is not None and nvcc_threads < 0:
        raise BuildError(f"--nvcc-threads must be >= 0, got {nvcc_threads}")

    build_id = bwc.resolve_build_id(repo, args.build_id, runner=runner)
    git_sha = bwc.read_git_sha(repo, runner=runner)
    engine_version = bwc.read_cmake_version(repo / "engine" / "CMakeLists.txt")
    inkling_version = bwc.read_cmake_version(repo / "engine" / "src" / "inkling2" / "CMakeLists.txt")

    build_root = (args.build_dir or (repo / "build" / f"junie-linux-cuda-{cuda_version}-{target_arch}")).resolve()
    out_dir = (args.out or (repo / "dist")).resolve()
    python_cache_dir = (args.python_cache_dir or (build_root / "python-cache")).resolve()

    strata_build = build_root / "strata"
    inkling_build = build_root / "inkling"
    vision_build = build_root / "vision"

    strata_tar = out_dir / f"strata-{build_id}-bin-ubuntu-cuda-{cuda_version}-{target_arch}.tar.gz"
    cudart_tar = out_dir / f"cudart-strata-bin-ubuntu-cuda-{cuda_version}-{target_arch}.tar.gz"

    env = dict(os.environ if environ is None else environ)
    dry_notes: list[str] = []

    if args.dry_run:
        try:
            cuda = find_cuda_linux(cuda_version, environ=env, runner=runner, which_fn=which_fn)
        except BuildError as exc:
            dry_notes.append(str(exc))
            placeholder_root = Path(f"/usr/local/cuda-{cuda_version}")
            cuda = CudaToolkit(
                version=cuda_version,
                major=cuda_major,
                root=placeholder_root,
                nvcc=placeholder_root / "bin" / "nvcc",
            )
        cmake_exe = which_fn("cmake", path=env.get("PATH")) or "cmake"
        ccache_exe: str | None = None
        if args.use_ccache:
            ccache_exe = which_fn("ccache", path=env.get("PATH")) or "ccache"
    else:
        if not sys.platform.startswith("linux"):
            raise BuildError(
                f"build_linux_cuda.py builds Linux {target_arch} CUDA binaries and must run on Linux (use --dry-run elsewhere)."
            )
        host_arch = default_host_arch()
        if host_arch != target_arch:
            raise BuildError(
                f"build_linux_cuda.py builds natively on Linux: host is {host_arch}, cannot build {target_arch}."
            )
        cuda = find_cuda_linux(cuda_version, environ=env, runner=runner, which_fn=which_fn)
        env["CUDA_HOME"] = str(cuda.root)
        env["CUDA_PATH"] = str(cuda.root)
        cuda_bin = str(cuda.root / "bin")
        env["PATH"] = f"{cuda_bin}:{env['PATH']}" if env.get("PATH") else cuda_bin

        cmake_exe = which_fn("cmake", path=env.get("PATH"))
        if not cmake_exe:
            raise BuildError("cmake not found on PATH.")
        if not which_fn("ninja", path=env.get("PATH")):
            raise BuildError("ninja not found on PATH (required for -G Ninja).")
        ccache_exe = None
        if args.use_ccache:
            ccache_exe = which_fn("ccache", path=env.get("PATH"))
            if not ccache_exe:
                raise BuildError("--use-ccache was specified, but ccache was not found on PATH.")

    bwc.apply_nvcc_threads_env(env, nvcc_threads)

    commands: dict[str, list[str]] = {
        "strata_configure": strata_configure_cmd(cmake_exe, repo, strata_build, cuda, arch_spec, ccache_exe=ccache_exe),
        "strata_build": bwc.build_target_cmd(cmake_exe, strata_build, "strata", jobs),
        "inkling_configure": inkling_configure_cmd(cmake_exe, repo, inkling_build, cuda, arch_spec, ccache_exe=ccache_exe),
        "inkling_build": bwc.build_target_cmd(cmake_exe, inkling_build, "strata-inkling", jobs),
    }
    if not args.skip_vision:
        commands["vision_configure"] = vision_configure_cmd(cmake_exe, repo, vision_build, cuda, arch_spec, ccache_exe=ccache_exe)
        commands["vision_build"] = bwc.build_target_cmd(cmake_exe, vision_build, "strata-vision", jobs)

    planned_binaries = ["strata", "strata-inkling"] + ([] if args.skip_vision else ["strata-vision"])
    planned_cudart_libs = list(required_cuda_sos(cuda_major))
    planned_python: str | None = None if args.skip_python else BUNDLED_PYTHON_VERSION
    python_pin = BUNDLED_PYTHON_PINS[target_arch]
    python_lock_rel = PYTHON_LOCK_REL_BY_ARCH[target_arch]
    planned_python_packages: list[str] = (
        []
        if args.skip_python
        else bwc.parse_lock_package_specs(bwc.filter_requirements_lock(repo / python_lock_rel, SERVER_PYTHON_PACKAGES))
    )

    if args.dry_run:
        print(f"[dry-run] platform=linux-{target_arch} build_id={build_id} git_sha={git_sha} engine={engine_version} inkling={inkling_version}")
        nvcc_thr_str = f" nvcc_threads={nvcc_threads}" if nvcc_threads is not None else ""
        print(f"[dry-run] cuda={cuda.version} ({cuda.root}) archs={arch_spec.cmake_archs} jobs={jobs}{nvcc_thr_str}")
        print(f"[dry-run] build_dir={build_root}")
        print(f"[dry-run] out_dir={out_dir}")
        if args.skip_python:
            print("[dry-run] python=skipped (--skip-python)")
        else:
            print(
                f"[dry-run] python={BUNDLED_PYTHON_VERSION} "
                f"({python_pin['file']}, sha256={python_pin['sha256']})"
            )
            print(f"[dry-run] python_cache_dir={python_cache_dir}")
            print(f"[dry-run] python_packages={', '.join(planned_python_packages)}")
        for note in dry_notes:
            print(f"[dry-run] note: {note}")
        for step, cmd in commands.items():
            print(f"[dry-run] {step}: {_format_cmd(cmd)}")
        print(f"[dry-run] strata archive: {strata_tar}")
        if not args.skip_cudart:
            print(f"[dry-run] cudart archive: {cudart_tar} ({', '.join(planned_cudart_libs)})")
        summary: dict[str, Any] = {
            "schema_version": 1,
            "dry_run": True,
            "platform": f"linux-{target_arch}",
            "arch": target_arch,
            "build_id": build_id,
            "git_sha": git_sha,
            "engine_version": engine_version,
            "inkling_version": inkling_version,
            "cuda_version": cuda.version,
            "cuda_root": str(cuda.root),
            "cuda_archs": arch_spec.cmake_archs,
            "archs": "native" if arch_spec.is_native else list(arch_spec.numbers),
            "jobs": jobs,
            "use_ccache": bool(args.use_ccache),
            "skip_vision": bool(args.skip_vision),
            "skip_cudart": bool(args.skip_cudart),
            "skip_python": bool(args.skip_python),
            "skip_smoke_test": bool(args.skip_smoke_test),
            "build_dir": str(build_root),
            "out_dir": str(out_dir),
            "python_cache_dir": None if args.skip_python else str(python_cache_dir),
            "bundled_python": planned_python,
            "bundled_python_packages": planned_python_packages,
            "binaries": planned_binaries,
            "cudart_libs": planned_cudart_libs,
            "commands": commands,
            "planned_artifacts": {
                "strata_tar_gz": str(strata_tar),
                "strata_sha256": str(out_dir / f"{strata_tar.name}.sha256"),
                **({} if args.skip_cudart else {
                    "cudart_tar_gz": str(cudart_tar),
                    "cudart_sha256": str(out_dir / f"{cudart_tar.name}.sha256"),
                }),
            },
            "notes": dry_notes,
        }
        if args.summary_json is not None:
            bwc.write_json_atomic(args.summary_json.resolve(), summary)
        return summary

    # Execute builds
    _run_checked(commands["strata_configure"], env, runner)
    _run_checked(commands["strata_build"], env, runner)
    _run_checked(commands["inkling_configure"], env, runner)
    _run_checked(commands["inkling_build"], env, runner)
    if not args.skip_vision:
        _run_checked(commands["vision_configure"], env, runner)
        _run_checked(commands["vision_build"], env, runner)

    strata_bin = strata_build / "strata"
    if not strata_bin.is_file():
        raise BuildError(f"Expected built binary not found: {strata_bin}")

    inkling_bin = inkling_build / "strata-inkling"
    if not inkling_bin.is_file():
        raise BuildError(f"Expected built binary not found: {inkling_bin}")

    vision_bin: Path | None = None
    if not args.skip_vision:
        for cand in (vision_build / "bin" / "strata-vision", vision_build / "strata-vision"):
            if cand.is_file():
                vision_bin = cand
                break
        if vision_bin is None:
            raise BuildError(f"Expected built binary not found: {vision_build / 'bin' / 'strata-vision'}")

    with tempfile.TemporaryDirectory(prefix="strata-junie-linux-stage-") as td:
        stage_root = Path(td)
        strata_stage = stage_root / "strata"
        cudart_stage = stage_root / "cudart"
        strata_stage.mkdir(parents=True)
        cudart_stage.mkdir(parents=True)

        shutil.copy2(strata_bin, strata_stage / "strata")
        shutil.copy2(inkling_bin, strata_stage / "strata-inkling")
        staged_binaries = ["strata", "strata-inkling"]
        if vision_bin is not None:
            shutil.copy2(vision_bin, strata_stage / "strata-vision")
            staged_binaries.append("strata-vision")

        cudart_libs = collect_cuda_sos(cuda.root, cuda.major, cudart_stage, target_arch=target_arch)
        bundled_libs = bundle_runtime_sos(
            strata_stage,
            cudart_stage,
            target_arch=target_arch,
            cuda_root=cuda.root,
            search_dirs=lib_search_dirs,
            runner=runner,
        )

        bundled_py_exe: Path | None = None
        bundled_python_ver: str | None = None
        bundled_python_pkgs: list[str] = []
        if not args.skip_python:
            bundled_py_exe, bundled_python_pkgs, _pruned = stage_bundled_python_linux(
                repo,
                strata_stage,
                python_cache_dir,
                stage_root,
                target_arch=target_arch,
                runner=runner,
                urlopen_fn=urlopen_fn,
                base_env=env,
            )
            bundled_python_ver = BUNDLED_PYTHON_VERSION

        bwc.stage_server_tree(repo, strata_stage / "server")
        bwc.stage_launcher_script(repo, strata_stage, "run-strata.sh")
        bwc.stage_engine_notices(repo, strata_stage, include_vc_notice=False)
        audit_combined_elf(
            strata_stage,
            cudart_stage,
            target_arch=target_arch,
            engine_binaries=staged_binaries,
        )

        build_info = write_build_info_linux(
            strata_stage,
            target_arch=target_arch,
            build_id=build_id,
            engine_version=engine_version,
            inkling_version=inkling_version,
            cuda_version=cuda.version,
            arch_spec=arch_spec,
            git_sha=git_sha,
            binaries=staged_binaries,
            bundled_libs=bundled_libs,
            cudart_libs=cudart_libs,
            bundled_python=bundled_python_ver,
            bundled_python_packages=bundled_python_pkgs,
        )

        smoke_output: str | None = None
        if not args.skip_smoke_test:
            smoke_output = run_smoke_test_linux(
                strata_stage,
                cudart_stage,
                python_exe=bundled_py_exe,
                skip_python=bool(args.skip_python),
                cuda_root=cuda.root,
                runner=runner,
                base_env=env,
            )
            print(f"[smoke-test] {smoke_output}", flush=True)

        strata_artifact = write_tar_gz_atomic(
            strata_stage,
            strata_tar,
            executable_paths=[*staged_binaries, "run-strata.sh"],
        )
        arch_probs = elf_check.archive_problems(strata_artifact.path, entrypoint="strata")
        if arch_probs:
            raise BuildError("Archive permission audit failed:\n  " + "\n  ".join(arch_probs))
        print(f"packaged: {strata_artifact.path} ({strata_artifact.bytes} bytes, sha256={strata_artifact.sha256})", flush=True)

        cudart_artifact: ArtifactInfo | None = None
        if not args.skip_cudart:
            cudart_artifact = write_tar_gz_atomic(cudart_stage, cudart_tar)
            print(f"packaged: {cudart_artifact.path} ({cudart_artifact.bytes} bytes, sha256={cudart_artifact.sha256})", flush=True)

    summary = {
        "schema_version": 1,
        "dry_run": False,
        "platform": f"linux-{target_arch}",
        "arch": target_arch,
        "build_id": build_id,
        "git_sha": git_sha,
        "engine_version": engine_version,
        "inkling_version": inkling_version,
        "cuda_version": cuda.version,
        "cuda_root": str(cuda.root),
        "cuda_archs": arch_spec.cmake_archs,
        "archs": "native" if arch_spec.is_native else list(arch_spec.numbers),
        "jobs": jobs,
        "use_ccache": bool(args.use_ccache),
        "skip_vision": bool(args.skip_vision),
        "skip_cudart": bool(args.skip_cudart),
        "skip_python": bool(args.skip_python),
        "skip_smoke_test": bool(args.skip_smoke_test),
        "build_dir": str(build_root),
        "out_dir": str(out_dir),
        "python_cache_dir": None if args.skip_python else str(python_cache_dir),
        "bundled_python": bundled_python_ver,
        "bundled_python_packages": bundled_python_pkgs,
        "binaries": staged_binaries,
        "bundled_libs": sorted(bundled_libs),
        "cudart_libs": cudart_libs,
        "build_info": build_info,
        "smoke_test_output": smoke_output,
        "commands": commands,
        "artifacts": {
            "strata": {
                "path": str(strata_artifact.path),
                "sha256_path": str(strata_artifact.sha256_path),
                "sha256": strata_artifact.sha256,
                "bytes": strata_artifact.bytes,
                "file_count": len(strata_artifact.members),
            },
            **({} if cudart_artifact is None else {
                "cudart": {
                    "path": str(cudart_artifact.path),
                    "sha256_path": str(cudart_artifact.sha256_path),
                    "sha256": cudart_artifact.sha256,
                    "bytes": cudart_artifact.bytes,
                    "file_count": len(cudart_artifact.members),
                },
            }),
        },
    }
    if args.summary_json is not None:
        bwc.write_json_atomic(args.summary_json.resolve(), summary)
    return summary


def main(
    argv: Sequence[str] | None = None,
    *,
    repo: Path = REPO_ROOT,
    environ: Mapping[str, str] | None = None,
    runner: Callable[..., Any] = subprocess.run,
    which_fn: Callable[..., str | None] = shutil.which,
    urlopen_fn: Callable[..., Any] | None = None,
    lib_search_dirs: Sequence[Path] | None = None,
) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    try:
        run_build(
            args,
            repo=repo,
            environ=environ,
            runner=runner,
            which_fn=which_fn,
            urlopen_fn=urlopen_fn,
            lib_search_dirs=lib_search_dirs,
        )
    except BuildError as exc:
        print(f"[build_linux_cuda] error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
