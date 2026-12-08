#!/usr/bin/env python3
"""Build and package Windows x64 CUDA runtime artifacts for junie-local.

Supports both Inkling-2-Mini GGUF (`strata-inkling.exe`) and Qwen4-35B-A3B GGUF
(`strata.exe` built with `-DSTRATA_GEOMETRY=q4_lite` + optional `strata-vision.exe`),
packaged alongside the standalone `server/` wrapper (`strata_server.py`, `serve/`,
`strata_control/`, and required `tools/` helpers).

Outputs in `--out` (default `<repo>/dist`):
  - `strata-<build>-bin-win-cuda-<cuda>-x64.zip` (+ `.sha256`)
  - `cudart-strata-bin-win-cuda-<cuda>-x64.zip` (+ `.sha256`, unless `--skip-cudart`)
"""
from __future__ import annotations

import sys

if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation
    # in a worker thread when WMI refuses the account (0x80041003) and the caller has already gone
    # (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and environment.
    sys.modules["_wmi"] = None

import argparse
import dataclasses
import datetime
import fnmatch
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PACKAGING_DIR = REPO_ROOT / "tools" / "packaging"
if str(PACKAGING_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGING_DIR))

import binary_deps  # noqa: E402

DEFAULT_CUDA_VERSION = "13.5"
DEFAULT_ARCHS = "75;80;86;89;120"
DEFAULT_JOBS = 6
QWEN4_GEOMETRY = "q4_lite"
SHA256_CHUNK_BYTES = 1 << 20

# Curated `terminal/tools/` helper modules imported by `strata_server.py`, `serve/`, and `strata_control/`.
SERVER_TOOLS_FILES: tuple[str, ...] = (
    "strata_tokenizer.py",
    "gguf_reader.py",
    "inkling_tokenizer.py",
    "hy4_tokenizer.py",
    "ling32_tokenizer.py",
    "dflash2_pack.py",
)

SERVER_EXCLUDED_DIRS: frozenset[str] = frozenset({"__pycache__", "fixtures", "web"})
SERVER_EXCLUDED_GLOBS: tuple[str, ...] = ("test_*.py", "test_*.js", "*.pyc", "*.pyo", "*.bak", ".DS_Store")

# Redistributable Visual C++ / OpenMP runtime DLL patterns allowed in the Strata runtime ZIP.
VC_REDIST_PATTERNS: tuple[str, ...] = (
    "vcomp140*.dll",
    "vcruntime140*.dll",
    "msvcp140*.dll",
    "concrt140*.dll",
    "vcamp140*.dll",
    "vccorlib140*.dll",
)

# CUDA toolkit DLL patterns: never copied into the Strata ZIP (the 3 runtime DLLs live in the cudart ZIP).
CUDA_DLL_PATTERNS: tuple[str, ...] = (
    "cudart64_*.dll",
    "cublas64_*.dll",
    "cublaslt64_*.dll",
    "cusparse64_*.dll",
    "cufft64_*.dll",
    "curand64_*.dll",
    "cusolver64_*.dll",
    "nvrtc64_*.dll",
    "nvrtc-builtins64_*.dll",
    "nvjitlink_*.dll",
    "cudadevrt*.dll",
)

VS_EDITIONS: tuple[str, ...] = ("BuildTools", "Community", "Professional", "Enterprise")


class BuildError(RuntimeError):
    """User-facing build, toolchain, staging, or packaging error."""


@dataclasses.dataclass(frozen=True)
class ArchSpec:
    raw: str
    is_native: bool
    numbers: tuple[int, ...]
    cmake_archs: str
    inkling_archs: str
    vision_archs: str


@dataclasses.dataclass(frozen=True)
class CudaToolkit:
    version: str
    major: int
    root: Path
    nvcc: Path


@dataclasses.dataclass(frozen=True)
class ArtifactInfo:
    path: Path
    sha256_path: Path
    sha256: str
    bytes: int
    members: tuple[str, ...]


def parse_cuda_version(text: str) -> tuple[str, int]:
    """Validate `<major>.<minor>` CUDA version string and return `(version, major)`."""
    cleaned = str(text or "").strip()
    m = re.fullmatch(r"(\d+)\.(\d+)", cleaned)
    if not m:
        raise BuildError(f"Invalid --cuda version {text!r}: expected '<major>.<minor>' such as '13.5'")
    major = int(m.group(1))
    if major < 11:
        raise BuildError(f"Unsupported --cuda version {cleaned!r}: expected CUDA 11.0 or newer")
    return cleaned, major


def parse_archs(text: str) -> ArchSpec:
    """Parse `--archs` (`native` or semicolon/comma/space-separated SM numbers like `75;80;86;89;120`).

    Multi-arch lists are formatted with `-real` for every SM plus `-virtual` (PTX) for the last SM:
    `75;80;86;89;120` -> `75-real;80-real;86-real;89-real;120-real;120-virtual`.
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        raise BuildError("--archs must not be empty (pass e.g. '75;80;86;89;120' or 'native')")
    tokens = [tok.strip() for tok in re.split(r"[;,\s]+", cleaned) if tok.strip()]
    if not tokens:
        raise BuildError("--archs must not be empty (pass e.g. '75;80;86;89;120' or 'native')")

    low_tokens = [t.lower() for t in tokens]
    if "native" in low_tokens:
        if len(tokens) != 1:
            raise BuildError(f"Invalid --archs {text!r}: 'native' cannot be combined with numeric architectures")
        return ArchSpec(
            raw="native",
            is_native=True,
            numbers=(),
            cmake_archs="native",
            inkling_archs="native",
            vision_archs="native",
        )

    numbers: list[int] = []
    seen: set[int] = set()
    for tok in tokens:
        if not re.fullmatch(r"\d+", tok):
            raise BuildError(
                f"Invalid --archs entry {tok!r} in {text!r}: expected SM numbers like '75;80;86;89;120' or 'native'"
            )
        num = int(tok)
        if num < 52 or num > 999:
            raise BuildError(
                f"Invalid CUDA SM architecture {num} in {text!r}: expected compute capability between 52 and 999"
            )
        if num not in seen:
            seen.add(num)
            numbers.append(num)

    formatted = ";".join([*(f"{n}-real" for n in numbers), f"{numbers[-1]}-virtual"])
    return ArchSpec(
        raw=";".join(str(n) for n in numbers),
        is_native=False,
        numbers=tuple(numbers),
        cmake_archs=formatted,
        inkling_archs=formatted,
        vision_archs=formatted,
    )


def resolve_native_archs(
    *,
    runner: Callable[..., Any] = subprocess.run,
    which_fn: Callable[..., str | None] = shutil.which,
    env: Mapping[str, str] | None = None,
) -> ArchSpec:
    """Resolve `--archs native` via `nvidia-smi` compute capabilities when available.

    Mapping e.g. `12.0` -> `120` produces `120-real;120-virtual`, which lets
    `engine/src/inkling2/cuda/ink_sm120a.cmake` rewrite `120` -> `120a-real` on
    Blackwell GPUs. Falls back to raw `native` if `nvidia-smi` is unavailable.
    """
    norm_env = _normalize_win_env(env)
    nvsmi = which_fn("nvidia-smi", path=norm_env.get("PATH"))
    if not nvsmi:
        return parse_archs("native")
    try:
        res = runner(
            [nvsmi, "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return parse_archs("native")
    if res.returncode != 0:
        return parse_archs("native")

    caps: set[int] = set()
    for line in (res.stdout or "").splitlines():
        m = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", line)
        if m:
            sm = int(m.group(1)) * 10 + int(m.group(2))
            if 52 <= sm <= 999:
                caps.add(sm)
    if not caps:
        return parse_archs("native")
    return parse_archs(";".join(str(n) for n in sorted(caps)))


def sanitize_build_id(text: str) -> str:
    """Sanitize a build identifier for safe use in output archive filenames."""
    raw = str(text or "").strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip(".-")
    if not cleaned:
        raise BuildError(f"Invalid --build-id {text!r}: no filename-safe characters remain after sanitization")
    return cleaned


def resolve_build_id(
    repo: Path,
    explicit: str | None = None,
    *,
    runner: Callable[..., Any] = subprocess.run,
) -> str:
    """Resolve and sanitize `--build-id` (explicit value or `git describe --tags --always --dirty`)."""
    if explicit is not None and str(explicit).strip():
        return sanitize_build_id(explicit)
    try:
        res = runner(
            ["git", "-C", str(repo), "describe", "--tags", "--always", "--dirty"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=20,
        )
        if res.returncode == 0 and (res.stdout or "").strip():
            return sanitize_build_id(res.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        res = runner(
            ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=20,
        )
        if res.returncode == 0 and (res.stdout or "").strip():
            return sanitize_build_id(res.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return "dev"


def read_git_sha(repo: Path, *, runner: Callable[..., Any] = subprocess.run) -> str:
    """Read short git commit SHA (with `-dirty` suffix when tracked files are modified), or 'unknown'."""
    try:
        head = runner(
            ["git", "-C", str(repo), "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=20,
        )
        sha = (head.stdout or "").strip() if head.returncode == 0 else ""
        if not sha:
            return "unknown"
        status = runner(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
        )
        dirty = bool(status.returncode == 0 and (status.stdout or "").strip())
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def read_cmake_version(cmake_lists: Path) -> str:
    """Extract `project(... VERSION X.Y.Z ...)` from a CMakeLists.txt file."""
    try:
        text = cmake_lists.read_text(encoding="utf-8")
    except OSError as exc:
        raise BuildError(f"Failed to read {cmake_lists}: {exc}") from exc
    m = re.search(r"project\([^)]*VERSION\s+([0-9][0-9.]*)", text)
    if not m:
        raise BuildError(f"Could not find project VERSION in {cmake_lists}")
    return m.group(1)


def _normalize_win_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    src = os.environ if environ is None else environ
    return {k.upper(): v for k, v in src.items()}


def _list_installed_cuda_env(env: Mapping[str, str]) -> list[str]:
    entries: list[str] = []
    for k in sorted(env):
        if k.startswith("CUDA_PATH_V") or k == "CUDA_PATH":
            val = env[k].strip()
            if val:
                entries.append(f"{k}={val}")
    return entries


def find_cuda(
    cuda_version: str,
    *,
    environ: Mapping[str, str] | None = None,
    runner: Callable[..., Any] = subprocess.run,
) -> CudaToolkit:
    """Locate the CUDA Toolkit matching `cuda_version` (checking `CUDA_PATH_V<major>_<minor>`, then `CUDA_PATH`)."""
    cu_ver, cu_major = parse_cuda_version(cuda_version)
    env = _normalize_win_env(environ)
    ver_var = "CUDA_PATH_V" + cu_ver.replace(".", "_")

    checked: list[str] = []
    seen_roots: set[str] = set()
    for var in (ver_var, "CUDA_PATH"):
        raw = env.get(var, "").strip()
        if not raw:
            continue
        root = Path(raw)
        key = str(root).lower()
        if key in seen_roots:
            continue
        seen_roots.add(key)
        nvcc = root / "bin" / "nvcc.exe"
        if not nvcc.is_file():
            checked.append(f"{var}={root} (missing bin/nvcc.exe)")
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
            checked.append(f"{var}={root} (nvcc --version error: {exc})")
            continue
        out = (res.stdout or "") + "\n" + (res.stderr or "")
        m = re.search(r"release\s+(\d+\.\d+)", out)
        found_ver = m.group(1) if m else "unknown"
        if res.returncode == 0 and found_ver == cu_ver:
            return CudaToolkit(version=cu_ver, major=cu_major, root=root, nvcc=nvcc)
        checked.append(f"{var}={root} (nvcc reports release {found_ver})")

    installed = _list_installed_cuda_env(env)
    details: list[str] = [f"CUDA {cu_ver} toolkit not found (checked {ver_var} and CUDA_PATH)."]
    if checked:
        details.append("Checked candidates: " + "; ".join(checked))
    if installed:
        details.append("Installed CUDA toolkits in environment: " + ", ".join(installed))
    else:
        details.append("No CUDA_PATH_V* or CUDA_PATH environment variables are set.")
    raise BuildError(" ".join(details))


def find_vcvars64(
    *,
    environ: Mapping[str, str] | None = None,
    runner: Callable[..., Any] = subprocess.run,
) -> Path | None:
    """Locate VS 2022 `vcvars64.bat` via `vswhere.exe`, with standard edition fallbacks."""
    env = _normalize_win_env(environ)
    pf86 = Path(env.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
    pf = Path(env.get("PROGRAMFILES", r"C:\Program Files"))

    vswhere_candidates = (
        pf86 / "Microsoft Visual Studio" / "Installer" / "vswhere.exe",
        pf / "Microsoft Visual Studio" / "Installer" / "vswhere.exe",
    )
    for vswhere in vswhere_candidates:
        if not vswhere.is_file():
            continue
        try:
            res = runner(
                [
                    str(vswhere),
                    "-products", "*",
                    "-latest",
                    "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property", "installationPath",
                ],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=20,
            )
            install_dir = (res.stdout or "").strip().splitlines()
            if res.returncode == 0 and install_dir:
                bat = Path(install_dir[0].strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if bat.is_file():
                    return bat
        except (OSError, subprocess.SubprocessError):
            pass

    for root in (pf, pf86):
        for edition in VS_EDITIONS:
            bat = root / "Microsoft Visual Studio" / "2022" / edition / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if bat.is_file():
                return bat
    return None


def discover_msvc_env(
    *,
    environ: Mapping[str, str] | None = None,
    runner: Callable[..., Any] = subprocess.run,
    which_fn: Callable[..., str | None] = shutil.which,
) -> dict[str, str]:
    """Return a Windows build environment with x64 MSVC (`cl.exe`) on PATH."""
    env = _normalize_win_env(environ)
    if which_fn("cl", path=env.get("PATH")):
        return env

    bat = find_vcvars64(environ=env, runner=runner)
    if bat is None:
        raise BuildError(
            "cl.exe not found and Visual Studio 2022 vcvars64.bat could not be located via vswhere.exe "
            "or default VS 2022 paths. Install Visual Studio 2022 with the C++ x64 build tools workload "
            "or run from an x64 Native Tools Command Prompt."
        )

    cmd = f'cmd /d /s /c ""{bat}" >nul && set"'
    try:
        res = runner(cmd, capture_output=True, text=True, errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        raise BuildError(f"Failed to execute {bat}: {exc}") from exc
    if res.returncode != 0:
        detail = ((res.stderr or "") + "\n" + (res.stdout or "")).strip()
        raise BuildError(f"{bat} exited with code {res.returncode}: {detail}")

    loaded = dict(env)
    for line in (res.stdout or "").splitlines():
        k, sep, v = line.partition("=")
        if sep and k:
            loaded[k.upper()] = v

    if not which_fn("cl", path=loaded.get("PATH")):
        raise BuildError(f"Loaded {bat}, but cl.exe is still not found on PATH.")
    return loaded


def ccache_cmake_args(ccache_exe: str | None) -> list[str]:
    """Return CMake compiler-launcher arguments for ccache when enabled."""
    if not ccache_exe:
        return []
    launcher = Path(ccache_exe).as_posix() if os.sep in ccache_exe or "/" in ccache_exe else ccache_exe
    return [
        f"-DCMAKE_C_COMPILER_LAUNCHER={launcher}",
        f"-DCMAKE_CXX_COMPILER_LAUNCHER={launcher}",
        f"-DCMAKE_CUDA_COMPILER_LAUNCHER={launcher}",
    ]


def strata_configure_cmd(
    cmake: str,
    repo: Path,
    build_dir: Path,
    cuda: CudaToolkit,
    arch_spec: ArchSpec,
    *,
    ccache_exe: str | None = None,
) -> list[str]:
    """Build the CMake configure command for `strata.exe` (Qwen4-35B-A3B `q4_lite` geometry)."""
    cu = cuda.root.as_posix()
    nvcc = cuda.nvcc.as_posix()
    # When ccache is enabled, turn on STRATA_KEEP_SYMBOLS so engine/cmake/strata_symbols.cmake
    # emits MSVC /Z7 instead of /Zi (engine/CMakeLists.txt), allowing ccache to cache host C++ TUs.
    ccache_extra = ["-DSTRATA_KEEP_SYMBOLS=ON"] if ccache_exe else []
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
        "-DCMAKE_CUDA_FLAGS=-Xcompiler=/Zc:preprocessor",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch_spec.cmake_archs}",
        f"-DCMAKE_CUDA_COMPILER={nvcc}",
        f"-DCUDAToolkit_ROOT={cu}",
        *ccache_extra,
        *ccache_cmake_args(ccache_exe),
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
    """Build the CMake configure command for `strata-inkling.exe` (standalone `engine/src/inkling2/`)."""
    cu = cuda.root.as_posix()
    nvcc = cuda.nvcc.as_posix()
    return [
        cmake,
        "-G", "Ninja",
        "-S", str(repo / "engine" / "src" / "inkling2"),
        "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_BUILD_TESTS=OFF",
        "-DCMAKE_CUDA_FLAGS=-Xcompiler=/Zc:preprocessor",
        f"-DSTRATA_INK_CUDA_ARCHS={arch_spec.inkling_archs}",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch_spec.cmake_archs}",
        f"-DCMAKE_CUDA_COMPILER={nvcc}",
        f"-DCUDAToolkit_ROOT={cu}",
        *ccache_cmake_args(ccache_exe),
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
    """Build the CMake configure command for `strata-vision.exe` (`terminal/tools/vision/`)."""
    cu = cuda.root.as_posix()
    nvcc = cuda.nvcc.as_posix()
    return [
        cmake,
        "-G", "Ninja",
        "-S", str(repo / "terminal" / "tools" / "vision"),
        "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_VISION_CUDA=ON",
        "-DSTRATA_PORTABLE=ON",
        "-DCMAKE_C_COMPILER=cl",
        "-DCMAKE_CXX_COMPILER=cl",
        "-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared",
        "-DCMAKE_CUDA_FLAGS=-Xcompiler=/Zc:preprocessor",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch_spec.vision_archs}",
        f"-DCMAKE_CUDA_COMPILER={nvcc}",
        f"-DCUDAToolkit_ROOT={cu}",
        *ccache_cmake_args(ccache_exe),
    ]


def build_target_cmd(cmake: str, build_dir: Path, target: str, jobs: int) -> list[str]:
    """Build the `cmake --build` invocation for a single Ninja target."""
    return [cmake, "--build", str(build_dir), "--target", target, "-j", str(jobs)]


def required_cuda_dlls(cuda_major: int) -> tuple[str, ...]:
    """Return the 3 required CUDA runtime DLL filenames for `<cuda_major>`."""
    return (
        f"cudart64_{cuda_major}.dll",
        f"cublas64_{cuda_major}.dll",
        f"cublasLt64_{cuda_major}.dll",
    )


def is_pe_x64(path: Path) -> bool:
    """Return True when `path` is a PE32+ x64 binary (COFF Machine 0x8664, Optional Header Magic 0x20B)."""
    try:
        with path.open("rb") as fh:
            dos = fh.read(0x40)
            if len(dos) < 0x40 or dos[:2] != b"MZ":
                return False
            pe_off = struct.unpack_from("<I", dos, 0x3C)[0]
            fh.seek(pe_off)
            hdr = fh.read(26)
            if len(hdr) < 26 or hdr[:4] != b"PE\x00\x00":
                return False
            machine = struct.unpack_from("<H", hdr, 4)[0]
            opt_size = struct.unpack_from("<H", hdr, 20)[0]
            opt_magic = struct.unpack_from("<H", hdr, 24)[0]
            return machine == 0x8664 and opt_size >= 2 and opt_magic == 0x20B
    except (OSError, struct.error, ValueError):
        return False


def is_cuda_dll(name: str) -> bool:
    """Return True when `name` is a CUDA toolkit redistributable DLL."""
    low = name.lower()
    return any(fnmatch.fnmatchcase(low, pat) for pat in CUDA_DLL_PATTERNS)


def is_vc_redist_dll(name: str) -> bool:
    """Return True when `name` is a release Visual C++ / OpenMP redistributable DLL (rejecting debug `*d.dll`)."""
    low = name.lower()
    if not low.endswith(".dll") or low[:-4].endswith("d") or "140d" in low[:-4]:
        return False
    return any(fnmatch.fnmatchcase(low, pat) for pat in VC_REDIST_PATTERNS)


def _find_file_case_insensitive(directory: Path, filename: str) -> Path | None:
    if not directory.is_dir():
        return None
    direct = directory / filename
    if direct.is_file():
        return direct
    target = filename.lower()
    try:
        for entry in directory.iterdir():
            if entry.is_file() and entry.name.lower() == target:
                return entry
    except OSError:
        return None
    return None


def collect_cuda_dlls(cuda_root: Path, cuda_major: int, cudart_stage: Path) -> list[str]:
    """Copy the 3 PE x64 CUDA runtime DLLs from `<cuda>/bin/x64` or `<cuda>/bin` into `cudart_stage`."""
    cudart_stage.mkdir(parents=True, exist_ok=True)
    search_dirs = [cuda_root / "bin" / "x64", cuda_root / "bin"]
    collected: list[str] = []
    missing: list[str] = []
    non_x64: list[str] = []

    for dll in required_cuda_dlls(cuda_major):
        hit: Path | None = None
        bad_arch_hit: Path | None = None
        for d in search_dirs:
            cand = _find_file_case_insensitive(d, dll)
            if cand is None:
                continue
            if is_pe_x64(cand):
                hit = cand
                break
            bad_arch_hit = cand
        if hit is None:
            if bad_arch_hit is not None:
                non_x64.append(str(bad_arch_hit))
            else:
                missing.append(dll)
            continue
        dst = cudart_stage / hit.name
        shutil.copy2(hit, dst)
        if not is_pe_x64(dst):
            raise BuildError(f"Staged CUDA runtime DLL is not PE x64: {dst}")
        collected.append(hit.name)

    if non_x64:
        raise BuildError(
            "Found non-x64 CUDA runtime DLL(s) (expected PE32+ x64 0x8664/0x20B): " + ", ".join(non_x64)
        )
    if missing:
        searched = ", ".join(str(d) for d in search_dirs)
        raise BuildError(
            f"Missing required CUDA {cuda_major} runtime DLL(s): {', '.join(missing)} (searched: {searched})"
        )
    return collected


def _is_under(path: Path, parent: Path | None) -> bool:
    if parent is None:
        return False
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def _add_redist_x64_dirs(redist_root: Path, out: list[Path]) -> None:
    x64 = redist_root / "x64"
    if not x64.is_dir():
        return
    # Prefer CRT and OpenMP redistributable folders, excluding debug/onecore/spectre/uwp trees.
    preferred: list[Path] = []
    other: list[Path] = []
    try:
        children = sorted(p for p in x64.iterdir() if p.is_dir())
    except OSError:
        return
    for child in children:
        low = child.name.lower()
        if any(bad in low for bad in ("debug", "onecore", "spectre", "uwp")):
            continue
        if low.endswith(".crt") or low.endswith(".openmp"):
            preferred.append(child)
        else:
            other.append(child)
    out.extend(preferred)
    out.extend(other)


def vc_redist_search_dirs(env: Mapping[str, str], cuda_root: Path | None = None) -> list[Path]:
    """Return ordered directories to search for x64 MSVC/OpenMP redistributable DLLs (excluding CUDA dirs)."""
    norm_env = _normalize_win_env(env)
    candidates: list[Path] = []

    vc_redist = norm_env.get("VCTOOLSREDISTDIR", "").strip()
    if vc_redist:
        _add_redist_x64_dirs(Path(vc_redist), candidates)

    vc_install = norm_env.get("VCINSTALLDIR", "").strip()
    if vc_install:
        msvc_redist_parent = Path(vc_install) / "Redist" / "MSVC"
        if msvc_redist_parent.is_dir():
            versions = sorted((p for p in msvc_redist_parent.iterdir() if p.is_dir()), reverse=True)
            for ver_dir in versions:
                _add_redist_x64_dirs(ver_dir, candidates)

    for raw in norm_env.get("PATH", "").split(os.pathsep):
        raw = raw.strip()
        if not raw:
            continue
        p = Path(raw)
        if p.is_dir() and not _is_under(p, cuda_root):
            candidates.append(p)

    sys_root = norm_env.get("SYSTEMROOT", "").strip()
    if sys_root:
        sys32 = Path(sys_root) / "System32"
        if sys32.is_dir():
            candidates.append(sys32)

    deduped: list[Path] = []
    seen: set[str] = set()
    for d in candidates:
        if not d.is_dir():
            continue
        if _is_under(d, cuda_root):
            continue
        key = str(d.resolve()).lower()
        if key not in seen:
            seen.add(key)
            deduped.append(d)
    return deduped


def bundle_vc_redist_dlls(
    strata_stage: Path,
    cudart_stage: Path,
    search_dirs: Sequence[Path],
) -> list[str]:
    """Detect release PE x64 non-CUDA MSVC/OpenMP DLLs imported by `strata_stage` or `cudart_stage`
    and copy them into `strata_stage`.

    CUDA DLLs are never copied into `strata_stage`. Debug `*d.dll` and non-x64 DLLs are rejected/skipped.
    Unknown non-VC DLLs are left uncovered so `audit_combined_dlls()` fails the build cleanly.
    """
    cudart_names = {p.name.lower() for p in cudart_stage.iterdir() if p.is_file()} if cudart_stage.is_dir() else set()
    bundled: list[str] = []

    for _ in range(8):
        missing = list(binary_deps.uncovered(strata_stage))
        if cudart_stage.is_dir():
            missing.extend(binary_deps.uncovered(cudart_stage))
        if not missing:
            break
        existing_lower = {p.name.lower() for p in strata_stage.iterdir() if p.is_file()}
        progressed = False
        needed_names = sorted({dll for _rel, dll in missing}, key=str.lower)
        for dll in needed_names:
            low = dll.lower()
            if low in existing_lower or low in cudart_names:
                continue
            if is_cuda_dll(dll):
                continue
            if not is_vc_redist_dll(dll):
                continue
            hit: Path | None = None
            for d in search_dirs:
                cand = _find_file_case_insensitive(d, dll)
                if cand is not None and is_pe_x64(cand):
                    hit = cand
                    break
            if hit is None:
                continue
            shutil.copy2(hit, strata_stage / hit.name)
            existing_lower.add(hit.name.lower())
            bundled.append(hit.name)
            progressed = True
        if not progressed:
            break

    return bundled


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def audit_combined_dlls(strata_stage: Path, cudart_stage: Path) -> None:
    """Verify Strata staging carries zero CUDA DLLs, every staged binary is PE x64, and combined imports
    have zero uncovered DLLs."""
    leaked_cuda = sorted(
        p.name for p in strata_stage.iterdir() if p.is_file() and is_cuda_dll(p.name)
    )
    if leaked_cuda:
        raise BuildError(
            "CUDA runtime DLL(s) must not be bundled into the Strata runtime archive: " + ", ".join(leaked_cuda)
        )

    non_x64: list[str] = []
    with tempfile.TemporaryDirectory(prefix="strata-dll-audit-") as td:
        combined = Path(td)
        for label, src_dir in (("strata", strata_stage), ("cudart", cudart_stage)):
            if not src_dir.is_dir():
                continue
            for entry in sorted(src_dir.iterdir()):
                if not entry.is_file():
                    continue
                if entry.suffix.lower() not in (".exe", ".dll"):
                    continue
                if not is_pe_x64(entry):
                    non_x64.append(f"{label}/{entry.name}")
                dst = combined / entry.name
                if not dst.exists():
                    _link_or_copy(entry, dst)

        if non_x64:
            raise BuildError(
                "DLL audit failed: staged binary/DLL is not PE32+ x64 (0x8664/0x20B): " + ", ".join(non_x64)
            )

        uncovered_pairs = binary_deps.uncovered(combined)
        if uncovered_pairs:
            lines = "\n".join(f"  {rel} -> {dll}" for rel, dll in sorted(set(uncovered_pairs)))
            raise BuildError(
                "DLL audit failed: binary imports are not covered by Strata staging + cudart + Windows OS/driver:\n"
                + lines
            )


def _should_exclude_server_entry(name: str, is_dir: bool) -> bool:
    if is_dir:
        return name in SERVER_EXCLUDED_DIRS
    return any(fnmatch.fnmatchcase(name, pat) for pat in SERVER_EXCLUDED_GLOBS)


def _copy_filtered_tree(src: Path, dst: Path) -> list[str]:
    copied: list[str] = []
    if not src.is_dir():
        raise BuildError(f"Expected directory does not exist: {src}")
    for root, dirs, files in os.walk(src):
        root_path = Path(root)
        rel_root = root_path.relative_to(src)
        dirs[:] = sorted(d for d in dirs if not _should_exclude_server_entry(d, is_dir=True))
        out_dir = dst / rel_root
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in sorted(files):
            if _should_exclude_server_entry(fname, is_dir=False):
                continue
            src_file = root_path / fname
            if src_file.is_symlink():
                continue
            dst_file = out_dir / fname
            shutil.copy2(src_file, dst_file)
            copied.append(dst_file.relative_to(dst).as_posix())
    return copied


def stage_server_tree(repo: Path, server_stage: Path) -> list[str]:
    """Stage `server/` (`strata_server.py`, `serve/`, `strata_control/`, and curated `tools/`)."""
    server_stage.mkdir(parents=True, exist_ok=True)
    staged: list[str] = []

    launcher_src = repo / "tools" / "junie" / "strata_server.py"
    if not launcher_src.is_file():
        raise BuildError(f"Missing server launcher: {launcher_src}")
    shutil.copy2(launcher_src, server_stage / "strata_server.py")
    staged.append("strata_server.py")

    for subdir in ("serve", "strata_control"):
        src = repo / "terminal" / subdir
        dst = server_stage / subdir
        rels = _copy_filtered_tree(src, dst)
        staged.extend(f"{subdir}/{r}" for r in rels)

    tools_src = repo / "terminal" / "tools"
    tools_dst = server_stage / "tools"
    tools_dst.mkdir(parents=True, exist_ok=True)
    for mod in SERVER_TOOLS_FILES:
        src_file = tools_src / mod
        if not src_file.is_file():
            raise BuildError(f"Missing required server helper module: {src_file}")
        shutil.copy2(src_file, tools_dst / mod)
        staged.append(f"tools/{mod}")

    return staged


def write_build_info(
    strata_stage: Path,
    *,
    build_id: str,
    engine_version: str,
    inkling_version: str,
    cuda_version: str,
    arch_spec: ArchSpec,
    git_sha: str,
    binaries: Sequence[str],
    bundled_dlls: Sequence[str],
    cudart_dlls: Sequence[str],
) -> dict[str, Any]:
    """Write `build-info.json` compatible with `tools/junie/strata_server.py`."""
    payload: dict[str, Any] = {
        "schema_version": 1,
        "version": build_id,
        "build_id": build_id,
        "engine_version": engine_version,
        "inkling_version": inkling_version,
        "backend": "cuda",
        "platform": "win-x64",
        "cuda_version": cuda_version,
        "cuda_archs": arch_spec.cmake_archs,
        "archs": "native" if arch_spec.is_native else list(arch_spec.numbers),
        "geometry": QWEN4_GEOMETRY,
        "git_sha": git_sha,
        "built_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "binaries": list(binaries),
        "bundled_dlls": sorted(bundled_dlls, key=str.lower),
        "cudart_dlls": list(cudart_dlls),
    }
    (strata_stage / "build-info.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _strip_cuda_from_path(path_value: str, cuda_root: Path | None) -> str:
    if not path_value:
        return ""
    if cuda_root is None:
        return path_value
    kept = [seg for seg in path_value.split(os.pathsep) if seg and not _is_under(Path(seg), cuda_root)]
    return os.pathsep.join(kept)


def run_smoke_test(
    strata_stage: Path,
    cudart_stage: Path,
    *,
    cuda_root: Path | None = None,
    runner: Callable[..., Any] = subprocess.run,
    base_env: Mapping[str, str] | None = None,
) -> str:
    """Run `[sys.executable, '-B', staged/server/strata_server.py, '--version']` with staged + cudart on PATH."""
    env = _normalize_win_env(base_env)
    cleaned_path = _strip_cuda_from_path(env.get("PATH", ""), cuda_root)
    prefix = [str(strata_stage), str(cudart_stage)]
    env["PATH"] = os.pathsep.join(prefix + ([cleaned_path] if cleaned_path else []))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONPATH", None)

    cmd = [sys.executable, "-B", str(strata_stage / "server" / "strata_server.py"), "--version"]
    try:
        res = runner(
            cmd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
            env=env,
            cwd=str(strata_stage),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise BuildError(f"Smoke test failed to execute: {exc}") from exc

    output = (res.stdout or "").strip()
    if res.returncode != 0:
        err_out = ((res.stderr or "") + "\n" + output).strip()
        raise BuildError(f"Smoke test failed (exit {res.returncode}):\n{err_out}")
    return output


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(SHA256_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    write_text_atomic(path, json.dumps(payload, indent=2) + "\n")


def write_zip_atomic(src_dir: Path, out_zip: Path) -> ArtifactInfo:
    """Create a deterministic ZIP archive and accompanying `.sha256` file atomically."""
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.parent / f".{out_zip.name}.tmp.{os.getpid()}"
    sha_path = out_zip.parent / f"{out_zip.name}.sha256"
    members: list[str] = []

    try:
        files = sorted(
            (p for p in src_dir.rglob("*") if p.is_file() and not p.is_symlink()),
            key=lambda p: p.relative_to(src_dir).as_posix(),
        )
        with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for file_path in files:
                arcname = file_path.relative_to(src_dir).as_posix()
                zf.write(file_path, arcname=arcname)
                members.append(arcname)
        digest = sha256_file(tmp_zip)
        size = tmp_zip.stat().st_size
        os.replace(tmp_zip, out_zip)
    except BaseException:
        tmp_zip.unlink(missing_ok=True)
        raise

    write_text_atomic(sha_path, f"{digest}  {out_zip.name}\n")
    return ArtifactInfo(
        path=out_zip,
        sha256_path=sha_path,
        sha256=digest,
        bytes=size,
        members=tuple(members),
    )


def _run_checked(cmd: Sequence[str], env: Mapping[str, str], runner: Callable[..., Any]) -> None:
    print("+ " + subprocess.list2cmdline(list(cmd)), flush=True)
    res = runner(list(cmd), env=dict(env))
    if res.returncode != 0:
        raise BuildError(f"Command failed with exit code {res.returncode}: {subprocess.list2cmdline(list(cmd))}")


def _default_jobs(environ: Mapping[str, str] | None = None) -> int:
    env = _normalize_win_env(environ)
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
        prog="build_windows_cuda.py",
        description="Build and package Windows x64 CUDA runtime artifacts for junie-local (Inkling-2-Mini + Qwen4-35B-A3B).",
    )
    ap.add_argument(
        "--archs",
        default=DEFAULT_ARCHS,
        help=f"CUDA architectures: SM list or 'native' (default: {DEFAULT_ARCHS!r}).",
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
        "--build-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="CMake build root (default: <repo>/build/junie-win-cuda-<cuda>).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="DIR",
        help="Output directory for ZIP archives and .sha256 files (default: <repo>/dist).",
    )
    ap.add_argument(
        "--build-id",
        default=None,
        metavar="ID",
        help="Build identifier for archive names and build-info.json (default: git describe --tags --always --dirty).",
    )
    ap.add_argument("--use-ccache", action="store_true", help="Configure CMake C/CXX/CUDA compiler launchers with ccache.")
    ap.add_argument("--skip-vision", action="store_true", help="Skip building and packaging strata-vision.exe.")
    ap.add_argument("--skip-cudart", action="store_true", help="Skip writing the cudart ZIP archive.")
    ap.add_argument("--skip-smoke-test", action="store_true", help="Skip running staged strata_server.py --version.")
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
) -> dict[str, Any]:
    """Execute (or dry-run) the Windows x64 CUDA build and packaging workflow."""
    cuda_version, cuda_major = parse_cuda_version(args.cuda)
    arch_spec = parse_archs(args.archs)
    if arch_spec.is_native:
        arch_spec = resolve_native_archs(runner=runner, which_fn=which_fn, env=environ)
    jobs = args.jobs if args.jobs is not None else _default_jobs(environ)
    if jobs < 1:
        raise BuildError(f"--jobs must be >= 1, got {jobs}")

    build_id = resolve_build_id(repo, args.build_id, runner=runner)
    git_sha = read_git_sha(repo, runner=runner)
    engine_version = read_cmake_version(repo / "engine" / "CMakeLists.txt")
    inkling_version = read_cmake_version(repo / "engine" / "src" / "inkling2" / "CMakeLists.txt")

    build_root = (args.build_dir or (repo / "build" / f"junie-win-cuda-{cuda_version}")).resolve()
    out_dir = (args.out or (repo / "dist")).resolve()

    strata_build = build_root / "strata"
    inkling_build = build_root / "inkling"
    vision_build = build_root / "vision"

    strata_zip = out_dir / f"strata-{build_id}-bin-win-cuda-{cuda_version}-x64.zip"
    cudart_zip = out_dir / f"cudart-strata-bin-win-cuda-{cuda_version}-x64.zip"

    # Discover toolchains (best-effort placeholders allowed in --dry-run when not installed).
    dry_notes: list[str] = []
    if args.dry_run:
        try:
            cuda = find_cuda(cuda_version, environ=environ, runner=runner)
        except BuildError as exc:
            dry_notes.append(str(exc))
            placeholder_root = Path(f"<CUDA_PATH_V{cuda_version.replace('.', '_')}>")
            cuda = CudaToolkit(
                version=cuda_version,
                major=cuda_major,
                root=placeholder_root,
                nvcc=placeholder_root / "bin" / "nvcc.exe",
            )
        try:
            env = discover_msvc_env(environ=environ, runner=runner, which_fn=which_fn)
        except BuildError as exc:
            dry_notes.append(str(exc))
            env = _normalize_win_env(environ)
        cmake_exe = which_fn("cmake", path=env.get("PATH")) or "cmake"
        ccache_exe: str | None = None
        if args.use_ccache:
            ccache_exe = which_fn("ccache", path=env.get("PATH")) or "ccache"
    else:
        if os.name != "nt":
            raise BuildError("build_windows_cuda.py builds Windows x64 CUDA binaries and must run on Windows (use --dry-run elsewhere).")
        cuda = find_cuda(cuda_version, environ=environ, runner=runner)
        env = discover_msvc_env(environ=environ, runner=runner, which_fn=which_fn)
        env["CUDA_PATH"] = str(cuda.root)
        cuda_bins = [str(d) for d in (cuda.root / "bin" / "x64", cuda.root / "bin") if d.is_dir()]
        env["PATH"] = os.pathsep.join(cuda_bins + ([env["PATH"]] if env.get("PATH") else []))

        cmake_exe = which_fn("cmake", path=env.get("PATH"))
        if not cmake_exe:
            raise BuildError("cmake.exe not found on PATH.")
        if not which_fn("ninja", path=env.get("PATH")):
            raise BuildError("ninja.exe not found on PATH (required for -G Ninja).")
        ccache_exe = None
        if args.use_ccache:
            ccache_exe = which_fn("ccache", path=env.get("PATH"))
            if not ccache_exe:
                raise BuildError("--use-ccache was specified, but ccache was not found on PATH.")

    commands: dict[str, list[str]] = {
        "strata_configure": strata_configure_cmd(cmake_exe, repo, strata_build, cuda, arch_spec, ccache_exe=ccache_exe),
        "strata_build": build_target_cmd(cmake_exe, strata_build, "strata", jobs),
        "inkling_configure": inkling_configure_cmd(cmake_exe, repo, inkling_build, cuda, arch_spec, ccache_exe=ccache_exe),
        "inkling_build": build_target_cmd(cmake_exe, inkling_build, "strata-inkling", jobs),
    }
    if not args.skip_vision:
        commands["vision_configure"] = vision_configure_cmd(cmake_exe, repo, vision_build, cuda, arch_spec, ccache_exe=ccache_exe)
        commands["vision_build"] = build_target_cmd(cmake_exe, vision_build, "strata-vision", jobs)

    planned_binaries = ["strata.exe", "strata-inkling.exe"] + ([] if args.skip_vision else ["strata-vision.exe"])
    planned_cudart_dlls = list(required_cuda_dlls(cuda_major))

    if args.dry_run:
        print(f"[dry-run] build_id={build_id} git_sha={git_sha} engine={engine_version} inkling={inkling_version}")
        print(f"[dry-run] cuda={cuda.version} ({cuda.root}) archs={arch_spec.cmake_archs} jobs={jobs}")
        print(f"[dry-run] build_dir={build_root}")
        print(f"[dry-run] out_dir={out_dir}")
        for note in dry_notes:
            print(f"[dry-run] note: {note}")
        for step, cmd in commands.items():
            print(f"[dry-run] {step}: {subprocess.list2cmdline(cmd)}")
        print(f"[dry-run] strata archive: {strata_zip}")
        if not args.skip_cudart:
            print(f"[dry-run] cudart archive: {cudart_zip} ({', '.join(planned_cudart_dlls)})")
        summary: dict[str, Any] = {
            "schema_version": 1,
            "dry_run": True,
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
            "skip_smoke_test": bool(args.skip_smoke_test),
            "build_dir": str(build_root),
            "out_dir": str(out_dir),
            "binaries": planned_binaries,
            "cudart_dlls": planned_cudart_dlls,
            "commands": commands,
            "planned_artifacts": {
                "strata_zip": str(strata_zip),
                "strata_sha256": str(out_dir / f"{strata_zip.name}.sha256"),
                **({} if args.skip_cudart else {
                    "cudart_zip": str(cudart_zip),
                    "cudart_sha256": str(out_dir / f"{cudart_zip.name}.sha256"),
                }),
            },
            "notes": dry_notes,
        }
        if args.summary_json is not None:
            write_json_atomic(args.summary_json.resolve(), summary)
        return summary

    # Execute builds
    _run_checked(commands["strata_configure"], env, runner)
    _run_checked(commands["strata_build"], env, runner)
    _run_checked(commands["inkling_configure"], env, runner)
    _run_checked(commands["inkling_build"], env, runner)
    if not args.skip_vision:
        _run_checked(commands["vision_configure"], env, runner)
        _run_checked(commands["vision_build"], env, runner)

    strata_exe = strata_build / "strata.exe"
    if not strata_exe.is_file():
        raise BuildError(f"Expected built binary not found: {strata_exe}")

    inkling_exe = inkling_build / "strata-inkling.exe"
    if not inkling_exe.is_file():
        raise BuildError(f"Expected built binary not found: {inkling_exe}")

    vision_exe: Path | None = None
    if not args.skip_vision:
        for cand in (vision_build / "bin" / "strata-vision.exe", vision_build / "strata-vision.exe"):
            if cand.is_file():
                vision_exe = cand
                break
        if vision_exe is None:
            raise BuildError(f"Expected built binary not found: {vision_build / 'bin' / 'strata-vision.exe'}")

    # Stage runtime + cudart, audit DLLs, smoke test, and write atomic archives
    with tempfile.TemporaryDirectory(prefix="strata-junie-stage-") as td:
        stage_root = Path(td)
        strata_stage = stage_root / "strata"
        cudart_stage = stage_root / "cudart"
        strata_stage.mkdir(parents=True)
        cudart_stage.mkdir(parents=True)

        shutil.copy2(strata_exe, strata_stage / "strata.exe")
        shutil.copy2(inkling_exe, strata_stage / "strata-inkling.exe")
        staged_binaries = ["strata.exe", "strata-inkling.exe"]
        if vision_exe is not None:
            shutil.copy2(vision_exe, strata_stage / "strata-vision.exe")
            staged_binaries.append("strata-vision.exe")

        cudart_dlls = collect_cuda_dlls(cuda.root, cuda.major, cudart_stage)
        redist_dirs = vc_redist_search_dirs(env, cuda_root=cuda.root)
        bundled_dlls = bundle_vc_redist_dlls(strata_stage, cudart_stage, redist_dirs)
        audit_combined_dlls(strata_stage, cudart_stage)

        stage_server_tree(repo, strata_stage / "server")
        build_info = write_build_info(
            strata_stage,
            build_id=build_id,
            engine_version=engine_version,
            inkling_version=inkling_version,
            cuda_version=cuda.version,
            arch_spec=arch_spec,
            git_sha=git_sha,
            binaries=staged_binaries,
            bundled_dlls=bundled_dlls,
            cudart_dlls=cudart_dlls,
        )

        smoke_output: str | None = None
        if not args.skip_smoke_test:
            smoke_output = run_smoke_test(
                strata_stage,
                cudart_stage,
                cuda_root=cuda.root,
                runner=runner,
                base_env=env,
            )
            print(f"[smoke-test] {smoke_output}", flush=True)

        strata_artifact = write_zip_atomic(strata_stage, strata_zip)
        print(f"packaged: {strata_artifact.path} ({strata_artifact.bytes} bytes, sha256={strata_artifact.sha256})", flush=True)

        cudart_artifact: ArtifactInfo | None = None
        if not args.skip_cudart:
            cudart_artifact = write_zip_atomic(cudart_stage, cudart_zip)
            print(f"packaged: {cudart_artifact.path} ({cudart_artifact.bytes} bytes, sha256={cudart_artifact.sha256})", flush=True)

    summary = {
        "schema_version": 1,
        "dry_run": False,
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
        "skip_smoke_test": bool(args.skip_smoke_test),
        "build_dir": str(build_root),
        "out_dir": str(out_dir),
        "binaries": staged_binaries,
        "bundled_dlls": sorted(bundled_dlls, key=str.lower),
        "cudart_dlls": cudart_dlls,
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
        write_json_atomic(args.summary_json.resolve(), summary)
    return summary


def main(
    argv: Sequence[str] | None = None,
    *,
    repo: Path = REPO_ROOT,
    environ: Mapping[str, str] | None = None,
    runner: Callable[..., Any] = subprocess.run,
    which_fn: Callable[..., str | None] = shutil.which,
) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    try:
        run_build(args, repo=repo, environ=environ, runner=runner, which_fn=which_fn)
    except BuildError as exc:
        print(f"[build_windows_cuda] error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
