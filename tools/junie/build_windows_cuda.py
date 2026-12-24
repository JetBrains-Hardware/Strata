#!/usr/bin/env python3
"""Build and package Windows CUDA runtime artifacts (x64 and ARM64) for junie-local.

Supports both Inkling-2-Mini GGUF (`strata-inkling.exe`) and Qwen4-35B-A3B GGUF
(`strata.exe` built with `-DSTRATA_GEOMETRY=q4_lite` + optional `strata-vision.exe`),
packaged alongside the standalone `server/` wrapper (`strata_server.py`, `serve/` including the
`serve/web/` UI assets, `strata_control/`, `strata_cli/`, and required `tools/` helpers) and a
pinned self-contained CPython 3.12 runtime with hash-locked server wheels in `python/`.

Outputs in `--out` (default `<repo>/dist`):
  - `strata-<build>-bin-win-cuda-<cuda>-<arch>.zip` (+ `.sha256`)
  - `cudart-strata-bin-win-cuda-<cuda>-<arch>.zip` (+ `.sha256`, unless `--skip-cudart`)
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
import http.client
import json
import os
import re
import shutil
import ssl
import struct
import subprocess
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PACKAGING_DIR = REPO_ROOT / "tools" / "packaging"
if str(PACKAGING_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGING_DIR))

import binary_deps  # noqa: E402
import package_terminal  # noqa: E402

DEFAULT_CUDA_VERSION = "13.5"
DEFAULT_TARGET_ARCH = "x64"
SUPPORTED_TARGET_ARCHS: tuple[str, ...] = ("x64", "arm64")
DEFAULT_ARCHS = "75;80;86;89;120"
DEFAULT_ARCHS_BY_TARGET: dict[str, str] = {
    "x64": DEFAULT_ARCHS,
    "arm64": "75;80;86;89;120;121",
}
DEFAULT_JOBS = 6
QWEN4_GEOMETRY = "q4_lite"
SHA256_CHUNK_BYTES = 1 << 20

WIN_ARM64_TOOLCHAIN_REL: str = "engine/cmake/arm64-windows-msvc-cuda.cmake"
PE_MACHINE_BY_ARCH: dict[str, int] = {
    "x64": 0x8664,
    "arm64": 0xAA64,
}

# Standalone CPython pins (x64 reused directly from `tools/packaging/package_terminal.py`;
# arm64 from the same python-build-standalone 20261009 release SHA256SUMS).
BUNDLED_PYTHON_VERSION: str = package_terminal.PYTHON_VERSION
_WIN_ARM64_PYTHON_FILE: str = (
    f"cpython-{BUNDLED_PYTHON_VERSION}+{package_terminal.PBS_RELEASE}"
    "-aarch64-pc-windows-msvc-install_only.tar.gz"
)
BUNDLED_PYTHON_PINS: dict[str, dict[str, str]] = {
    "x64": dict(package_terminal.PYTHON_PINS["windows-x86_64"]),
    "arm64": {
        "file": _WIN_ARM64_PYTHON_FILE,
        "sha256": "4da354e7366d4437fceea714eab1bbdca1eb17bba4491a3d20b9c6af94b44f68",
        "python": "python/python.exe",
        "archive": "zip",
        "url": package_terminal.PBS_BASE + _WIN_ARM64_PYTHON_FILE.replace("+", "%2B"),
    },
}
BUNDLED_PYTHON_PIN: dict[str, str] = dict(BUNDLED_PYTHON_PINS["x64"])
PYTHON_LOCK_REL: str = "tools/packaging/locks/runtime-windows-x86_64-cp312.txt"
PYTHON_LOCK_REL_BY_ARCH: dict[str, str] = {
    "x64": PYTHON_LOCK_REL,
    "arm64": "tools/junie/locks/runtime-windows-arm64-cp312.txt",
}
SERVER_PYTHON_PACKAGES: tuple[str, ...] = (
    "jinja2",
    "markupsafe",
    "numpy",
    "regex",
    "pillow",
    "psutil",
    "zstandard",
)
# Windows System32 OS DLL imported by CPython 3.12's stdlib `DLLs/_msi.pyd` that is not in `binary_deps.WINDOWS_OS`.
PYTHON_EXTRA_WINDOWS_OS: frozenset[str] = frozenset({"cabinet.dll"})
PE_BINARY_SUFFIXES: frozenset[str] = frozenset({".exe", ".dll", ".pyd"})

# Engine-only third-party notice files bundled into packaged runtime archives (`licenses/`).
# Model and drafter weight notices are shipped separately with the model distributions in junie-local.
ENGINE_NOTICE_FILES: tuple[str, ...] = (
    "notices/BASALT-MIT.txt",
    "notices/STRATA-NVFP4-MIT.txt",
    "notices/UPSTREAM-PRS-MIT.txt",
    "notices/DFLASH2-TJM8874-MIT.txt",
    "tools/packaging/notices/strata-static-components.txt",
)
VC_RUNTIME_NOTICE_REL: str = "tools/packaging/notices/microsoft-vc-runtime.txt"

# Junie launcher + preparation scripts staged into `<runtime>/server/`.
SERVER_JUNIE_SCRIPTS: tuple[str, ...] = (
    "strata_server.py",
    "prepare_qwen4_gguf.py",
    "package_qwen4_hf.py",
    "package_dflash2_hf.py",
)

# Curated `terminal/tools/` helper modules imported by `strata_server.py`, `serve/`,
# `strata_control/`, `prepare_qwen4_gguf.py`, and `package_dflash2_hf.py`.
SERVER_TOOLS_FILES: tuple[str, ...] = (
    "_paths.py",
    "dflash2_pack.py",
    "exit_with_parent.py",
    "gguf_reader.py",
    "hy4_tokenizer.py",
    "inkling_tokenizer.py",
    "iq_pack.py",
    "ling32_tokenizer.py",
    "mtp_pack.py",
    "qwen4_mtp_rt.py",
    "qwen4_neutral_profile.py",
    "qwen4_split_gguf.py",
    "strata_gguf.py",
    "strata_gguf_core.py",
    "strata_quant_tables.py",
    "strata_quants.py",
    "strata_tokenizer.py",
)

# NOTE: `web` must NOT be excluded here. serve/server.py serves the chat UI (`/`) and the
# API-monitor page from `serve/web/` (index.html, monitor.html, app.js, locales, fonts,
# vendored KaTeX) on every request; excluding it made packaged runtimes raise
# FileNotFoundError on `/` (every junie build so far, e.g. release junie-0385cd90c).
SERVER_EXCLUDED_DIRS: frozenset[str] = frozenset({"__pycache__", "fixtures"})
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


def parse_target_arch(text: str | None) -> str:
    """Validate and normalize `--arch` (`x64` or `arm64`)."""
    cleaned = str(text or DEFAULT_TARGET_ARCH).strip().lower()
    aliases = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64"}
    cleaned = aliases.get(cleaned, cleaned)
    if cleaned not in SUPPORTED_TARGET_ARCHS:
        raise BuildError(
            f"Unsupported --arch {text!r}: expected one of {', '.join(SUPPORTED_TARGET_ARCHS)}"
        )
    return cleaned


def _host_windows_arch(environ: Mapping[str, str] | None = None) -> str:
    env = _normalize_win_env(environ)
    raw = (env.get("PROCESSOR_ARCHITEW6432") or env.get("PROCESSOR_ARCHITECTURE") or "").strip().lower()
    if raw in ("arm64", "aarch64"):
        return "arm64"
    return "x64"


def _is_cross_compiling_windows(target_arch: str, environ: Mapping[str, str] | None = None) -> bool:
    return parse_target_arch(target_arch) != _host_windows_arch(environ)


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
    """Resolve and sanitize `--build-id` (explicit value or `git describe --tags --exclude junie-* --always --dirty`)."""
    if explicit is not None and str(explicit).strip():
        return sanitize_build_id(explicit)
    try:
        res = runner(
            ["git", "-C", str(repo), "describe", "--tags", "--exclude", "junie-*", "--always", "--dirty"],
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


def find_vcvars(
    target_arch: str = DEFAULT_TARGET_ARCH,
    *,
    environ: Mapping[str, str] | None = None,
    runner: Callable[..., Any] = subprocess.run,
) -> tuple[Path, str] | None:
    """Locate VS 2022 `vcvars64.bat` (x64) or `vcvarsall.bat` + `amd64_arm64` (arm64)."""
    arch = parse_target_arch(target_arch)
    env = _normalize_win_env(environ)
    pf86 = Path(env.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
    pf = Path(env.get("PROGRAMFILES", r"C:\Program Files"))

    if arch == "x64":
        component = "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
        script_name = "vcvars64.bat"
        script_arg = ""
    else:
        component = "Microsoft.VisualStudio.Component.VC.Tools.ARM64"
        script_name = "vcvarsall.bat"
        script_arg = "amd64_arm64"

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
                    "-requires", component,
                    "-property", "installationPath",
                ],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=20,
            )
            install_dir = (res.stdout or "").strip().splitlines()
            if res.returncode == 0 and install_dir:
                bat = Path(install_dir[0].strip()) / "VC" / "Auxiliary" / "Build" / script_name
                if bat.is_file():
                    return bat, script_arg
        except (OSError, subprocess.SubprocessError):
            pass

    for root in (pf, pf86):
        for edition in VS_EDITIONS:
            bat = root / "Microsoft Visual Studio" / "2022" / edition / "VC" / "Auxiliary" / "Build" / script_name
            if bat.is_file():
                return bat, script_arg
    return None


def find_vcvars64(
    *,
    environ: Mapping[str, str] | None = None,
    runner: Callable[..., Any] = subprocess.run,
) -> Path | None:
    """Locate VS 2022 `vcvars64.bat` via `vswhere.exe`, with standard edition fallbacks."""
    found = find_vcvars("x64", environ=environ, runner=runner)
    return found[0] if found is not None else None


def _cl_matches_target_arch(cl_path: str | None, env: Mapping[str, str], target_arch: str) -> bool:
    if not cl_path:
        return False
    arch = parse_target_arch(target_arch)
    if arch == "x64":
        return True
    tgt = env.get("VSCMD_ARG_TGT_ARCH", "").strip().lower()
    if tgt == "arm64":
        return True
    norm_cl = cl_path.replace("\\", "/").lower()
    return "/arm64/cl.exe" in norm_cl or norm_cl.endswith("/arm64/cl")


def discover_msvc_env(
    *,
    target_arch: str = DEFAULT_TARGET_ARCH,
    environ: Mapping[str, str] | None = None,
    runner: Callable[..., Any] = subprocess.run,
    which_fn: Callable[..., str | None] = shutil.which,
) -> dict[str, str]:
    """Return a Windows build environment with MSVC (`cl.exe`) configured for `target_arch`."""
    arch = parse_target_arch(target_arch)
    env = _normalize_win_env(environ)
    cl_on_path = which_fn("cl", path=env.get("PATH"))
    if _cl_matches_target_arch(cl_on_path, env, arch):
        return env

    if arch == "x64":
        bat = find_vcvars64(environ=env, runner=runner)
        bat_arg = ""
    else:
        found = find_vcvars(arch, environ=env, runner=runner)
        bat, bat_arg = found if found is not None else (None, "")

    if bat is None:
        if arch == "arm64":
            raise BuildError(
                "ARM64 MSVC cross-compiler not found and Visual Studio 2022 vcvarsall.bat could not be located "
                "via vswhere.exe or default VS 2022 paths. Install Visual Studio 2022 with the "
                "'MSVC v143 - VS 2022 C++ ARM64/ARM64EC build tools' component."
            )
        raise BuildError(
            "cl.exe not found and Visual Studio 2022 vcvars64.bat could not be located via vswhere.exe "
            "or default VS 2022 paths. Install Visual Studio 2022 with the C++ x64 build tools workload "
            "or run from an x64 Native Tools Command Prompt."
        )

    call_part = f'"{bat}" {bat_arg}' if bat_arg else f'"{bat}"'
    cmd = f'cmd /d /s /c "{call_part} >nul && set"'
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


def _is_windows_host() -> bool:
    return os.name == "nt"


def _cmake_path(path: Path) -> str:
    return path.as_posix().replace("\\", "/")


def _windows_cuda_flags(target_arch: str) -> str:
    arch = parse_target_arch(target_arch)
    if arch == "arm64":
        return "-target-dir=arm64 -Xcompiler=/Zc:preprocessor"
    return "-Xcompiler=/Zc:preprocessor"


def _windows_toolchain_args(repo: Path, target_arch: str) -> list[str]:
    arch = parse_target_arch(target_arch)
    if arch == "arm64":
        toolchain = _cmake_path(repo / WIN_ARM64_TOOLCHAIN_REL)
        return [f"-DCMAKE_TOOLCHAIN_FILE={toolchain}"]
    return []


def strata_configure_cmd(
    cmake: str,
    repo: Path,
    build_dir: Path,
    cuda: CudaToolkit,
    arch_spec: ArchSpec,
    *,
    target_arch: str = DEFAULT_TARGET_ARCH,
    ccache_exe: str | None = None,
) -> list[str]:
    """Build the CMake configure command for `strata.exe` (Qwen4-35B-A3B `q4_lite` geometry)."""
    cu = _cmake_path(cuda.root)
    nvcc = _cmake_path(cuda.nvcc)
    # When ccache is enabled, turn on STRATA_KEEP_SYMBOLS so engine/cmake/strata_symbols.cmake
    # emits MSVC /Z7 instead of /Zi (engine/CMakeLists.txt), allowing ccache to cache host C++ TUs.
    ccache_extra = ["-DSTRATA_KEEP_SYMBOLS=ON"] if ccache_exe else []
    return [
        cmake,
        "-G", "Ninja",
        "-S", str(repo / "engine"),
        "-B", str(build_dir),
        *_windows_toolchain_args(repo, target_arch),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_BUILD_TESTS=OFF",
        "-DSTRATA_NATIVE_EXPERTS=ON",
        "-DSTRATA_PORTABLE=ON",
        "-DSTRATA_BUILD_HY4_FLASH=OFF",
        f"-DSTRATA_GEOMETRY={QWEN4_GEOMETRY}",
        "-DSTRATA_BUILD_INKLING=OFF",
        "-DSTRATA_BUILD_INKLING2=OFF",
        f"-DCMAKE_CUDA_FLAGS={_windows_cuda_flags(target_arch)}",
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
    target_arch: str = DEFAULT_TARGET_ARCH,
    ccache_exe: str | None = None,
) -> list[str]:
    """Build the CMake configure command for `strata-inkling.exe` (standalone `engine/src/inkling2/`)."""
    cu = _cmake_path(cuda.root)
    nvcc = _cmake_path(cuda.nvcc)
    return [
        cmake,
        "-G", "Ninja",
        "-S", str(repo / "engine" / "src" / "inkling2"),
        "-B", str(build_dir),
        *_windows_toolchain_args(repo, target_arch),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_ENABLE_CUDA=ON",
        "-DSTRATA_BUILD_TESTS=OFF",
        f"-DCMAKE_CUDA_FLAGS={_windows_cuda_flags(target_arch)}",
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
    target_arch: str = DEFAULT_TARGET_ARCH,
    ccache_exe: str | None = None,
) -> list[str]:
    """Build the CMake configure command for `strata-vision.exe` (`terminal/tools/vision/`)."""
    cu = _cmake_path(cuda.root)
    nvcc = _cmake_path(cuda.nvcc)
    return [
        cmake,
        "-G", "Ninja",
        "-S", str(repo / "terminal" / "tools" / "vision"),
        "-B", str(build_dir),
        *_windows_toolchain_args(repo, target_arch),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DSTRATA_VISION_CUDA=ON",
        "-DSTRATA_PORTABLE=ON",
        "-DCMAKE_C_COMPILER=cl",
        "-DCMAKE_CXX_COMPILER=cl",
        "-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared",
        f"-DCMAKE_CUDA_FLAGS={_windows_cuda_flags(target_arch)}",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch_spec.vision_archs}",
        f"-DCMAKE_CUDA_COMPILER={nvcc}",
        f"-DCUDAToolkit_ROOT={cu}",
        *ccache_cmake_args(ccache_exe),
    ]


def build_target_cmd(cmake: str, build_dir: Path, target: str, jobs: int) -> list[str]:
    """Build the `cmake --build` invocation for a single Ninja target."""
    return [cmake, "--build", str(build_dir), "--target", target, "-j", str(jobs)]


def apply_nvcc_threads_env(env: dict[str, str], nvcc_threads: int | None) -> None:
    """Configure `NVCC_PREPEND_FLAGS` with `--threads N` when requested.

    Passing `--threads` via `NVCC_PREPEND_FLAGS` rather than `CMAKE_CUDA_FLAGS`
    parallelizes per-architecture `cicc`/`ptxas` compilation inside `nvcc`
    without altering CMake's configured flags or invalidating ccache entries.
    """
    if nvcc_threads is None:
        return
    if nvcc_threads < 0:
        raise BuildError(f"--nvcc-threads must be >= 0, got {nvcc_threads}")
    existing = env.get("NVCC_PREPEND_FLAGS", "").strip()
    flag = f"--threads {nvcc_threads}"
    env["NVCC_PREPEND_FLAGS"] = f"{existing} {flag}".strip() if existing else flag


def required_cuda_dlls(cuda_major: int) -> tuple[str, ...]:
    """Return the 3 required CUDA runtime DLL filenames for `<cuda_major>`."""
    return (
        f"cudart64_{cuda_major}.dll",
        f"cublas64_{cuda_major}.dll",
        f"cublasLt64_{cuda_major}.dll",
    )


def is_pe_arch(path: Path, target_arch: str = DEFAULT_TARGET_ARCH) -> bool:
    """Return True when `path` is a PE32+ binary matching `target_arch` (x64=0x8664, arm64=0xAA64; Optional Magic 0x20B)."""
    expected_machine = PE_MACHINE_BY_ARCH[parse_target_arch(target_arch)]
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
            return machine == expected_machine and opt_size >= 2 and opt_magic == 0x20B
    except (OSError, struct.error, ValueError):
        return False


def is_pe_x64(path: Path) -> bool:
    """Return True when `path` is a PE32+ x64 binary (COFF Machine 0x8664, Optional Header Magic 0x20B)."""
    return is_pe_arch(path, "x64")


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


def collect_cuda_dlls(
    cuda_root: Path,
    cuda_major: int,
    cudart_stage: Path,
    *,
    target_arch: str = DEFAULT_TARGET_ARCH,
) -> list[str]:
    """Copy the 3 PE32+ CUDA runtime DLLs for `target_arch` into `cudart_stage`."""
    arch = parse_target_arch(target_arch)
    expected_machine = PE_MACHINE_BY_ARCH[arch]
    cudart_stage.mkdir(parents=True, exist_ok=True)
    if arch == "arm64":
        search_dirs = [cuda_root / "bin" / "arm64", cuda_root / "bin"]
    else:
        search_dirs = [cuda_root / "bin" / "x64", cuda_root / "bin"]
    collected: list[str] = []
    missing: list[str] = []
    wrong_arch: list[str] = []

    for dll in required_cuda_dlls(cuda_major):
        hit: Path | None = None
        bad_arch_hit: Path | None = None
        for d in search_dirs:
            cand = _find_file_case_insensitive(d, dll)
            if cand is None:
                continue
            if is_pe_arch(cand, arch):
                hit = cand
                break
            bad_arch_hit = cand
        if hit is None:
            if bad_arch_hit is not None:
                wrong_arch.append(str(bad_arch_hit))
            else:
                missing.append(dll)
            continue
        dst = cudart_stage / hit.name
        shutil.copy2(hit, dst)
        if not is_pe_arch(dst, arch):
            raise BuildError(f"Staged CUDA runtime DLL is not PE {arch}: {dst}")
        collected.append(hit.name)

    if wrong_arch:
        raise BuildError(
            f"Found non-{arch} CUDA runtime DLL(s) (expected PE32+ {arch} 0x{expected_machine:04X}/0x20B): "
            + ", ".join(wrong_arch)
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


def _add_redist_arch_dirs(redist_root: Path, target_arch: str, out: list[Path]) -> None:
    arch = parse_target_arch(target_arch)
    arch_dir = redist_root / arch
    if not arch_dir.is_dir():
        return
    # Prefer CRT and OpenMP redistributable folders, excluding debug/onecore/spectre/uwp trees.
    preferred: list[Path] = []
    other: list[Path] = []
    try:
        children = sorted(p for p in arch_dir.iterdir() if p.is_dir())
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


def vc_redist_search_dirs(
    env: Mapping[str, str],
    cuda_root: Path | None = None,
    *,
    target_arch: str = DEFAULT_TARGET_ARCH,
) -> list[Path]:
    """Return ordered directories to search for MSVC/OpenMP redistributable DLLs for `target_arch` (excluding CUDA dirs)."""
    arch = parse_target_arch(target_arch)
    norm_env = _normalize_win_env(env)
    candidates: list[Path] = []

    vc_redist = norm_env.get("VCTOOLSREDISTDIR", "").strip()
    if vc_redist:
        _add_redist_arch_dirs(Path(vc_redist), arch, candidates)

    vc_install = norm_env.get("VCINSTALLDIR", "").strip()
    if vc_install:
        msvc_redist_parent = Path(vc_install) / "Redist" / "MSVC"
        if msvc_redist_parent.is_dir():
            versions = sorted((p for p in msvc_redist_parent.iterdir() if p.is_dir()), reverse=True)
            for ver_dir in versions:
                _add_redist_arch_dirs(ver_dir, arch, candidates)

    for raw in norm_env.get("PATH", "").split(os.pathsep):
        raw = raw.strip()
        if not raw:
            continue
        p = Path(raw)
        if p.is_dir() and not _is_under(p, cuda_root):
            candidates.append(p)

    # Only fall back to host System32 when building natively for the host architecture.
    if not _is_cross_compiling_windows(arch, norm_env):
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
    *,
    target_arch: str = DEFAULT_TARGET_ARCH,
) -> list[str]:
    """Detect release PE non-CUDA MSVC/OpenMP DLLs matching `target_arch` imported by `strata_stage`
    or `cudart_stage` and copy them into `strata_stage`.

    CUDA DLLs are never copied into `strata_stage`. Debug `*d.dll` and wrong-arch DLLs are rejected/skipped.
    Unknown non-VC DLLs are left uncovered so `audit_combined_dlls()` fails the build cleanly.
    """
    arch = parse_target_arch(target_arch)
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
                if cand is not None and is_pe_arch(cand, arch):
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


def _normalize_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def filter_requirements_lock(
    lock_path: Path,
    packages: Sequence[str] = SERVER_PYTHON_PACKAGES,
) -> str:
    """Filter a hash-pinned requirements lock file for only `packages`.

    Parses multi-line `\\`-continued blocks with `--hash=sha256:...` entries and raises
    `BuildError` if the lock file is missing or any required package (or its SHA-256 hash) is absent.
    """
    try:
        raw_lines = lock_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise BuildError(f"Failed to read Python lock file {lock_path}: {exc}") from exc

    blocks: dict[str, list[str]] = {}
    current: list[str] = []

    def _commit(lines: list[str]) -> None:
        if not lines:
            return
        m = re.match(r"^\s*([A-Za-z0-9_.-]+)==([^\s\\;]+)", lines[0])
        if not m:
            return
        norm = _normalize_pkg_name(m.group(1))
        blocks[norm] = list(lines)

    for line in raw_lines:
        stripped = line.strip()
        if not current:
            if not stripped or stripped.startswith("#"):
                continue
            current = [line]
        else:
            current.append(line)
        if not line.rstrip().endswith("\\"):
            _commit(current)
            current = []
    if current:
        _commit(current)

    wanted: list[tuple[str, str]] = []
    seen: set[str] = set()
    for pkg in packages:
        norm = _normalize_pkg_name(pkg)
        if norm and norm not in seen:
            seen.add(norm)
            wanted.append((pkg, norm))

    missing: list[str] = []
    no_hash: list[str] = []
    selected: list[list[str]] = []
    for raw_name, norm in wanted:
        entry = blocks.get(norm)
        if entry is None:
            missing.append(raw_name)
            continue
        joined = "\n".join(entry)
        if not re.search(r"--hash=sha256:[0-9a-fA-F]{64}\b", joined):
            no_hash.append(raw_name)
            continue
        selected.append(entry)

    if missing:
        raise BuildError(
            f"Required server Python package(s) missing from lock file {lock_path}: {', '.join(missing)}"
        )
    if no_hash:
        raise BuildError(
            f"Lock file {lock_path} has no --hash=sha256 entry for package(s): {', '.join(no_hash)}"
        )

    out_lines = [f"# Filtered server runtime lock from {lock_path.name}"]
    for entry in selected:
        out_lines.extend(entry)
    return "\n".join(out_lines) + "\n"


def parse_lock_package_specs(lock_text: str) -> list[str]:
    """Extract `name==version` entries from filtered requirements lock text."""
    specs: list[str] = []
    for line in lock_text.splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.-]+)==([^\s\\;]+)", line)
        if m:
            specs.append(f"{_normalize_pkg_name(m.group(1))}=={m.group(2)}")
    return specs


def _make_ssl_context() -> ssl.SSLContext:
    """Use `truststore` system certificate store when available (corporate TLS proxies), else default SSL context."""
    try:
        import truststore  # type: ignore[import-not-found]
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return ssl.create_default_context()


def fetch_standalone_python(
    cache_dir: Path,
    *,
    pin: Mapping[str, str] | None = None,
    urlopen_fn: Callable[..., Any] | None = None,
) -> Path:
    """Download (if not already cached and SHA-256-verified) the pinned standalone CPython tarball atomically."""
    pin_cfg = BUNDLED_PYTHON_PIN if pin is None else pin
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / pin_cfg["file"].replace("+", "_")
    expected_sha = str(pin_cfg["sha256"]).strip().lower()

    if archive.is_file():
        got = sha256_file(archive)
        if got == expected_sha:
            print(f"[python] using cached {archive.name} (sha256 verified)", flush=True)
            return archive
        print(f"[python] cached {archive.name} failed sha256 verification; re-downloading", flush=True)
        archive.unlink(missing_ok=True)

    url = pin_cfg["url"]
    print(f"[python] downloading standalone CPython from {url}", flush=True)
    part = cache_dir / f".{archive.name}.part.{os.getpid()}"
    opener = urlopen_fn or urllib.request.urlopen
    ssl_ctx = _make_ssl_context()
    req = urllib.request.Request(url, headers={"User-Agent": "Strata-Build/1.0"})
    digest = hashlib.sha256()

    try:
        with opener(req, timeout=300, context=ssl_ctx) as resp, part.open("wb") as fh:
            while True:
                chunk = resp.read(SHA256_CHUNK_BYTES)
                if not chunk:
                    break
                fh.write(chunk)
                digest.update(chunk)
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
        part.unlink(missing_ok=True)
        raise BuildError(f"Failed to download standalone CPython from {url}: {exc}") from exc
    except BaseException:
        part.unlink(missing_ok=True)
        raise

    got = digest.hexdigest().lower()
    if got != expected_sha:
        part.unlink(missing_ok=True)
        raise BuildError(
            f"Standalone CPython SHA-256 mismatch for {url}: expected {expected_sha}, got {got}"
        )

    os.replace(part, archive)
    return archive


def extract_standalone_python(archive: Path, dest_root: Path) -> Path:
    """Safely extract standalone CPython tarball into `dest_root` (no path traversal, no symlinks)."""
    dest_resolved = dest_root.resolve()
    try:
        with tarfile.open(archive, mode="r:*") as tf:
            for member in tf.getmembers():
                if member.issym() or member.islnk():
                    raise BuildError(f"Refusing symlink/hardlink in standalone CPython archive: {member.name!r}")
                if not (member.isdir() or member.isfile()):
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
                target_resolved = target.resolve()
                try:
                    target_resolved.relative_to(dest_resolved)
                except ValueError as exc:
                    raise BuildError(
                        f"Refusing path escaping destination root in CPython archive: {member.name!r}"
                    ) from exc

                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src_stream = tf.extractfile(member)
                    if src_stream is None:
                        raise BuildError(f"Failed to read file member {member.name!r} from {archive}")
                    with src_stream, target.open("wb") as dst_fh:
                        shutil.copyfileobj(src_stream, dst_fh, length=SHA256_CHUNK_BYTES)
    except BuildError:
        raise
    except (tarfile.TarError, OSError) as exc:
        raise BuildError(f"Failed to extract standalone CPython archive {archive}: {exc}") from exc

    bundled_py = dest_root / "python" / "python.exe"
    if not bundled_py.is_file():
        raise BuildError(f"Extracted standalone CPython archive did not produce {bundled_py}")
    return bundled_py


def install_server_wheels(
    bundled_py: Path,
    filtered_lock_path: Path,
    pip_cache: Path,
    *,
    target_arch: str = DEFAULT_TARGET_ARCH,
    host_python: str | Path | None = None,
    runner: Callable[..., Any] = subprocess.run,
    base_env: Mapping[str, str] | None = None,
) -> None:
    """Install hash-locked server wheels into `bundled_py` using isolated environment and local pip cache.

    When cross-compiling for Windows ARM64 on an x64 host, invokes the host Python's pip with
    `--platform win_arm64 --python-version <X.Y> --implementation cp --abi cp<XY> --target <site-packages>`
    since the bundled ARM64 `python.exe` cannot execute on an x64 host.
    """
    arch = parse_target_arch(target_arch)
    pip_cache.mkdir(parents=True, exist_ok=True)
    src_env = os.environ if base_env is None else base_env
    scrub_vars = {
        "PYTHONPATH",
        "PYTHONHOME",
        "PIP_REQUIRE_VIRTUALENV",
        "PIP_USER",
        "PIP_TARGET",
        "PIP_PREFIX",
        "PIP_NO_INDEX",
        "PIP_FIND_LINKS",
        "PIP_CONSTRAINT",
        "PIP_BUILD_CONSTRAINT",
    }
    env = {k: v for k, v in src_env.items() if k.upper() not in scrub_vars}
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PIP_NO_INPUT"] = "1"
    env["PIP_CONFIG_FILE"] = os.devnull

    if arch == "arm64" and _is_cross_compiling_windows(arch, src_env):
        py_xy = BUNDLED_PYTHON_VERSION.rsplit(".", 1)[0]
        abi = f"cp{py_xy.replace('.', '')}"
        site_packages = bundled_py.parent / "Lib" / "site-packages"
        site_packages.mkdir(parents=True, exist_ok=True)
        installer_py = str(host_python) if host_python is not None else sys.executable
        cmd = [
            installer_py,
            "-m", "pip", "install",
            "--platform", "win_arm64",
            "--python-version", py_xy,
            "--implementation", "cp",
            "--abi", abi,
            "--require-hashes",
            "--no-deps",
            "--only-binary=:all:",
            "--no-warn-script-location",
            "--cache-dir", str(pip_cache),
            "--target", str(site_packages),
            "-r", str(filtered_lock_path),
        ]
    else:
        cmd = [
            str(bundled_py),
            "-m", "pip", "install",
            "--require-hashes",
            "--no-deps",
            "--only-binary=:all:",
            "--no-warn-script-location",
            "--cache-dir", str(pip_cache),
            "-r", str(filtered_lock_path),
        ]
    print("+ " + subprocess.list2cmdline(cmd), flush=True)
    try:
        res = runner(cmd, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        raise BuildError(f"Failed to invoke bundled pip install: {exc}") from exc
    if res.returncode != 0:
        detail = ((getattr(res, "stderr", "") or "") + "\n" + (getattr(res, "stdout", "") or "")).strip()
        suffix = f"\n{detail}" if detail else ""
        raise BuildError(f"Bundled pip install failed with exit code {res.returncode}{suffix}")


def write_python_sitecustomize(python_dir: Path) -> Path:
    """Write Strata's `_wmi` guard `sitecustomize.py` into `python_dir/Lib/site-packages`."""
    path = python_dir / "Lib" / "site-packages" / "sitecustomize.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(package_terminal.SITECUSTOMIZE, encoding="utf-8", newline="\n")
    return path


def verify_pe_arch_tree(
    root: Path,
    *,
    target_arch: str = DEFAULT_TARGET_ARCH,
    label: str = "python",
) -> None:
    """Verify every `.exe`, `.dll`, and `.pyd` under `root` is PE32+ matching `target_arch`."""
    arch = parse_target_arch(target_arch)
    expected_machine = PE_MACHINE_BY_ARCH[arch]
    wrong_arch: list[str] = []
    for entry in sorted(root.rglob("*")):
        if not entry.is_file() or entry.is_symlink():
            continue
        if entry.suffix.lower() not in PE_BINARY_SUFFIXES:
            continue
        if not is_pe_arch(entry, arch):
            wrong_arch.append(f"{label}/{entry.relative_to(root).as_posix()}")
    if wrong_arch:
        raise BuildError(
            f"Found non-{arch} PE binary (expected PE32+ {arch} 0x{expected_machine:04X}/0x20B): "
            + ", ".join(wrong_arch)
        )


def verify_pe_x64_tree(root: Path, *, label: str = "python") -> None:
    """Verify every `.exe`, `.dll`, and `.pyd` under `root` is PE32+ x64 (0x8664 / 0x20B)."""
    verify_pe_arch_tree(root, target_arch="x64", label=label)


def prune_bundled_python(
    python_dir: Path,
    *,
    target_arch: str = DEFAULT_TARGET_ARCH,
) -> list[str]:
    """Strip non-runtime and wrong-arch stub files from `python_dir` and verify all remaining PEs match `target_arch`."""
    arch = parse_target_arch(target_arch)
    if not python_dir.is_dir():
        raise BuildError(f"Bundled python directory does not exist: {python_dir}")

    pruned: list[str] = []

    def _remove(path: Path) -> None:
        if not path.exists() and not path.is_symlink():
            return
        pruned.append(path.relative_to(python_dir).as_posix())
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()

    # Upstream CPython ARM64 distributions include an x64-only vcruntime140_1.dll.
    if arch == "arm64":
        _remove(python_dir / "vcruntime140_1.dll")

    # Non-runtime directories & stub-bearing stdlib modules
    # (`Lib/site-packages/bin` holds host-arch console-script launchers like f2py.exe
    # generated by cross-target `pip install --target` on Windows ARM64 builds.)
    for rel in (
        "tcl",
        "Scripts",
        "include",
        "libs",
        "Lib/ensurepip",
        "Lib/venv",
        "Lib/test",
        "Lib/idlelib",
        "Lib/tkinter",
        "Lib/turtledemo",
        "Lib/lib2to3",
        "Lib/site-packages/bin",
    ):
        _remove(python_dir / rel)

    # Build-only site-packages (pip, setuptools, wheel and their dist-info/non-x64 stubs)
    site_packages = python_dir / "Lib" / "site-packages"
    if site_packages.is_dir():
        for entry in sorted(site_packages.iterdir()):
            low = entry.name.lower()
            if any(fnmatch.fnmatchcase(low, pat) for pat in ("pip*", "setuptools*", "wheel*")):
                _remove(entry)

    # Dangling Tcl/Tk native modules and DLLs
    dlls_dir = python_dir / "DLLs"
    if dlls_dir.is_dir():
        for entry in sorted(dlls_dir.iterdir()):
            low = entry.name.lower()
            if any(fnmatch.fnmatchcase(low, pat) for pat in ("_tkinter*.pyd", "tcl*.dll", "tk*.dll")):
                _remove(entry)

    # Remove all __pycache__ directories and *.pdb debug symbols
    for cache_dir in sorted(python_dir.rglob("__pycache__"), reverse=True):
        if cache_dir.is_dir():
            _remove(cache_dir)
    for file_path in sorted(python_dir.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() == ".pdb":
            _remove(file_path)

    verify_pe_arch_tree(python_dir, target_arch=arch, label="python")
    return sorted(pruned)


def stage_bundled_python(
    repo: Path,
    strata_stage: Path,
    python_cache_dir: Path,
    lock_tmp_dir: Path,
    *,
    target_arch: str = DEFAULT_TARGET_ARCH,
    pin: Mapping[str, str] | None = None,
    packages: Sequence[str] = SERVER_PYTHON_PACKAGES,
    runner: Callable[..., Any] = subprocess.run,
    urlopen_fn: Callable[..., Any] | None = None,
    base_env: Mapping[str, str] | None = None,
) -> tuple[Path, list[str], list[str]]:
    """Fetch, extract, install hash-locked server wheels, write sitecustomize, and prune `<strata_stage>/python/`."""
    arch = parse_target_arch(target_arch)
    lock_path = repo / (PYTHON_LOCK_REL if arch == "x64" else PYTHON_LOCK_REL_BY_ARCH[arch])
    filtered_lock_text = filter_requirements_lock(lock_path, packages)
    pkg_specs = parse_lock_package_specs(filtered_lock_text)

    effective_pin = (
        (BUNDLED_PYTHON_PIN if arch == "x64" else BUNDLED_PYTHON_PINS[arch])
        if pin is None
        else pin
    )
    archive = fetch_standalone_python(python_cache_dir, pin=effective_pin, urlopen_fn=urlopen_fn)
    bundled_py = extract_standalone_python(archive, strata_stage)

    filtered_lock_file = lock_tmp_dir / "server-requirements-lock.txt"
    filtered_lock_file.write_text(filtered_lock_text, encoding="utf-8")

    install_server_wheels(
        bundled_py,
        filtered_lock_file,
        python_cache_dir / "pip",
        target_arch=arch,
        runner=runner,
        base_env=base_env,
    )
    write_python_sitecustomize(strata_stage / "python")
    pruned = prune_bundled_python(strata_stage / "python", target_arch=arch)
    print(
        f"[python] staged CPython {BUNDLED_PYTHON_VERSION} ({arch}) with {len(pkg_specs)} wheel(s) "
        f"(pruned {len(pruned)} non-runtime path(s))",
        flush=True,
    )
    return bundled_py, pkg_specs, pruned


def audit_combined_dlls(
    strata_stage: Path,
    cudart_stage: Path,
    *,
    target_arch: str = DEFAULT_TARGET_ARCH,
) -> None:
    """Verify Strata staging carries zero CUDA DLLs, every staged PE binary (`.exe`/`.dll`/`.pyd`,
    including `python/`) matches `target_arch`, and combined imports have zero uncovered DLLs."""
    arch = parse_target_arch(target_arch)
    expected_machine = PE_MACHINE_BY_ARCH[arch]
    leaked_cuda = sorted(
        p.relative_to(strata_stage).as_posix()
        for p in strata_stage.rglob("*")
        if p.is_file() and not p.is_symlink() and is_cuda_dll(p.name)
    )
    if leaked_cuda:
        raise BuildError(
            "CUDA runtime DLL(s) must not be bundled into the Strata runtime archive: " + ", ".join(leaked_cuda)
        )

    wrong_arch: list[str] = []
    for label, src_dir in (("strata", strata_stage), ("cudart", cudart_stage)):
        if not src_dir.is_dir():
            continue
        for entry in sorted(src_dir.rglob("*")):
            if not entry.is_file() or entry.is_symlink():
                continue
            if entry.suffix.lower() not in PE_BINARY_SUFFIXES:
                continue
            if not is_pe_arch(entry, arch):
                wrong_arch.append(f"{label}/{entry.relative_to(src_dir).as_posix()}")

    if wrong_arch:
        raise BuildError(
            f"DLL audit failed: staged binary/DLL/PYD is not PE32+ {arch} (0x{expected_machine:04X}/0x20B): "
            + ", ".join(wrong_arch)
        )

    uncovered_pairs: list[tuple[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="strata-dll-audit-") as td:
        td_path = Path(td)

        # 1. Strict top-level engine + cudart audit (engine binaries must not rely on DLLs inside python/).
        combined_engine = td_path / "engine"
        combined_engine.mkdir()
        for src_dir in (strata_stage, cudart_stage):
            if not src_dir.is_dir():
                continue
            for entry in sorted(src_dir.rglob("*")):
                if not entry.is_file() or entry.is_symlink():
                    continue
                if entry.suffix.lower() not in PE_BINARY_SUFFIXES:
                    continue
                rel = entry.relative_to(src_dir)
                if src_dir == strata_stage and rel.parts and rel.parts[0].lower() == "python":
                    continue
                dst = combined_engine / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    _link_or_copy(entry, dst)
        uncovered_pairs.extend(binary_deps.uncovered(combined_engine))

        # 2. Bundled python/ audit (python/, python/DLLs/, and wheel companion DLL dirs in site-packages).
        python_stage = strata_stage / "python"
        if python_stage.is_dir():
            combined_py = td_path / "py"
            combined_py.mkdir()
            py_lib_dirs: set[str] = {"python"}
            if (python_stage / "DLLs").is_dir():
                py_lib_dirs.add("python/DLLs")

            for entry in sorted(python_stage.rglob("*")):
                if not entry.is_file() or entry.is_symlink():
                    continue
                if entry.suffix.lower() not in PE_BINARY_SUFFIXES:
                    continue
                rel = entry.relative_to(strata_stage)
                dst = combined_py / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                _link_or_copy(entry, dst)
                if entry.suffix.lower() == ".dll" and len(rel.parts) >= 4:
                    if rel.parts[1].lower() == "lib" and rel.parts[2].lower() == "site-packages":
                        py_lib_dirs.add(rel.parent.as_posix())

            (combined_py / "BUILD.json").write_text(
                json.dumps({"lib_dirs": sorted(py_lib_dirs)}, indent=2) + "\n",
                encoding="utf-8",
            )
            for rel, dll in binary_deps.uncovered(combined_py):
                if dll.lower() in PYTHON_EXTRA_WINDOWS_OS:
                    continue
                uncovered_pairs.append((rel, dll))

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


def stage_engine_notices(
    repo: Path,
    strata_stage: Path,
    *,
    include_vc_notice: bool = False,
) -> list[str]:
    """Copy `LICENSE` and engine-only third-party notices into `<strata_stage>/licenses/`."""
    staged: list[str] = []
    license_src = repo / "LICENSE"
    if not license_src.is_file():
        raise BuildError(f"Missing repository LICENSE file: {license_src}")
    shutil.copy2(license_src, strata_stage / "LICENSE")
    staged.append("LICENSE")

    licenses_dir = strata_stage / "licenses"
    licenses_dir.mkdir(parents=True, exist_ok=True)
    rel_list = list(ENGINE_NOTICE_FILES)
    if include_vc_notice:
        rel_list.append(VC_RUNTIME_NOTICE_REL)
    for rel in rel_list:
        src = repo / rel
        if not src.is_file():
            raise BuildError(f"Missing required engine notice file: {src}")
        dst = licenses_dir / src.name
        shutil.copy2(src, dst)
        staged.append(f"licenses/{src.name}")
    return staged


def stage_launcher_script(repo: Path, strata_stage: Path, filename: str) -> str:
    """Copy a top-level runtime launcher script (`run-strata.ps1` / `run-strata.sh`) into `<strata_stage>/`."""
    src = repo / "tools" / "junie" / filename
    if not src.is_file():
        raise BuildError(f"Missing runtime launcher script: {src}")
    shutil.copy2(src, strata_stage / filename)
    return filename


def stage_server_tree(repo: Path, server_stage: Path) -> list[str]:
    """Stage `server/` (`strata_server.py`, prepare/package scripts, `serve/`, `strata_control/`, `strata_cli/`, and curated `tools/`)."""
    server_stage.mkdir(parents=True, exist_ok=True)
    staged: list[str] = []

    for script_name in SERVER_JUNIE_SCRIPTS:
        script_src = repo / "tools" / "junie" / script_name
        if not script_src.is_file():
            raise BuildError(f"Missing server script: {script_src}")
        shutil.copy2(script_src, server_stage / script_name)
        staged.append(script_name)

    # `strata_cli` is a runtime dependency of the staged server, not just of the terminal app:
    # serve/server.py's /v1/telemetry handler does `from strata_cli.client import normalize_legacy`
    # (the endpoint `strata monitor` probes first), and strata_control/ lazily imports
    # strata_cli.{bench,cli,client,launch.*}. Omitting it made the handler raise
    # ModuleNotFoundError per request, dropping the connection (RemoteDisconnected) and
    # breaking `strata monitor` against every packaged runtime.
    for subdir in ("serve", "strata_control", "strata_cli"):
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

    # Bundle DFlash2/MTP draft vocabulary subsets (e.g. draft_vocab_en.bin) so
    # `--draft-vocab en` works out of the box in packaged runtime ZIPs.
    data_src = repo / "terminal" / "data"
    vocab_files = sorted(data_src.glob("draft_vocab*.bin")) if data_src.is_dir() else []
    if vocab_files:
        data_dst = server_stage / "data"
        data_dst.mkdir(parents=True, exist_ok=True)
        for src_file in vocab_files:
            shutil.copy2(src_file, data_dst / src_file.name)
            staged.append(f"data/{src_file.name}")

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
    target_arch: str = DEFAULT_TARGET_ARCH,
    bundled_python: str | None = None,
    bundled_python_packages: Sequence[str] = (),
) -> dict[str, Any]:
    """Write `build-info.json` compatible with `tools/junie/strata_server.py`."""
    arch = parse_target_arch(target_arch)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "version": build_id,
        "build_id": build_id,
        "engine_version": engine_version,
        "inkling_version": inkling_version,
        "backend": "cuda",
        "platform": f"win-{arch}",
        "arch": arch,
        "cuda_version": cuda_version,
        "cuda_archs": arch_spec.cmake_archs,
        "archs": "native" if arch_spec.is_native else list(arch_spec.numbers),
        "geometry": QWEN4_GEOMETRY,
        "git_sha": git_sha,
        "built_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "binaries": list(binaries),
        "bundled_dlls": sorted(bundled_dlls, key=str.lower),
        "cudart_dlls": list(cudart_dlls),
        "bundled_python": bundled_python,
        "bundled_python_packages": list(bundled_python_packages),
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
    python_exe: Path | None = None,
    skip_python: bool = False,
    cuda_root: Path | None = None,
    runner: Callable[..., Any] = subprocess.run,
    base_env: Mapping[str, str] | None = None,
) -> str:
    """Run staged `strata_server.py --version` and (when bundled Python is present) verify server imports.

    Uses `<strata_stage>/python/python.exe` unless `--skip-python` is set (in which case `sys.executable`),
    invoked with `-I -B` and isolated environment (`PYTHONNOUSERSITE=1`, `PYTHONUTF8=1`, `PYTHONDONTWRITEBYTECODE=1`).
    """
    env = _normalize_win_env(base_env)
    cleaned_path = _strip_cuda_from_path(env.get("PATH", ""), cuda_root)
    prefix = [str(strata_stage), str(cudart_stage)]
    env["PATH"] = os.pathsep.join(prefix + ([cleaned_path] if cleaned_path else []))
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)

    bundled_candidate = strata_stage / "python" / "python.exe"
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
            "import jinja2, numpy, regex, PIL, psutil, zstandard, strata_tokenizer, serve.server, strata_cli.client\n"
            "import prepare_qwen4_gguf, package_qwen4_hf, package_dflash2_hf\n"
            "import qwen4_split_gguf, iq_pack, dflash2_pack\n"
            "assert (srv / 'tools' / 'qwen4_neutral_profile.py').is_file()\n"
            "assert (srv / 'serve' / 'web' / 'index.html').is_file()\n"
            "assert (srv / 'strata_cli' / 'client.py').is_file()\n"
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
        description="Build and package Windows CUDA runtime artifacts (x64 and ARM64) for junie-local (Inkling-2-Mini + Qwen4-35B-A3B).",
    )
    ap.add_argument(
        "--arch",
        default=DEFAULT_TARGET_ARCH,
        choices=SUPPORTED_TARGET_ARCHS,
        help=f"Target Windows CPU architecture: x64 or arm64 (default: {DEFAULT_TARGET_ARCH}).",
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
) -> dict[str, Any]:
    """Execute (or dry-run) the Windows CUDA build and packaging workflow (x64 or arm64)."""
    target_arch = parse_target_arch(getattr(args, "arch", DEFAULT_TARGET_ARCH))
    cuda_version, cuda_major = parse_cuda_version(args.cuda)
    archs_raw = args.archs if args.archs is not None else DEFAULT_ARCHS_BY_TARGET[target_arch]
    arch_spec = parse_archs(archs_raw)
    if arch_spec.is_native:
        arch_spec = resolve_native_archs(runner=runner, which_fn=which_fn, env=environ)
    jobs = args.jobs if args.jobs is not None else _default_jobs(environ)
    if jobs < 1:
        raise BuildError(f"--jobs must be >= 1, got {jobs}")
    nvcc_threads: int | None = getattr(args, "nvcc_threads", None)
    if nvcc_threads is not None and nvcc_threads < 0:
        raise BuildError(f"--nvcc-threads must be >= 0, got {nvcc_threads}")

    build_id = resolve_build_id(repo, args.build_id, runner=runner)
    git_sha = read_git_sha(repo, runner=runner)
    engine_version = read_cmake_version(repo / "engine" / "CMakeLists.txt")
    inkling_version = read_cmake_version(repo / "engine" / "src" / "inkling2" / "CMakeLists.txt")

    default_build_name = (
        f"junie-win-cuda-{cuda_version}"
        if target_arch == "x64"
        else f"junie-win-cuda-{cuda_version}-{target_arch}"
    )
    build_root = (args.build_dir or (repo / "build" / default_build_name)).resolve()
    out_dir = (args.out or (repo / "dist")).resolve()
    python_cache_dir = (args.python_cache_dir or (build_root / "python-cache")).resolve()

    strata_build = build_root / "strata"
    inkling_build = build_root / "inkling"
    vision_build = build_root / "vision"

    strata_zip = out_dir / f"strata-{build_id}-bin-win-cuda-{cuda_version}-{target_arch}.zip"
    cudart_zip = out_dir / f"cudart-strata-bin-win-cuda-{cuda_version}-{target_arch}.zip"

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
            env = discover_msvc_env(target_arch=target_arch, environ=environ, runner=runner, which_fn=which_fn)
        except BuildError as exc:
            dry_notes.append(str(exc))
            env = _normalize_win_env(environ)
        cmake_exe = which_fn("cmake", path=env.get("PATH")) or "cmake"
        ccache_exe: str | None = None
        if args.use_ccache:
            ccache_exe = which_fn("ccache", path=env.get("PATH")) or "ccache"
    else:
        if not _is_windows_host():
            raise BuildError(f"build_windows_cuda.py builds Windows {target_arch} CUDA binaries and must run on Windows (use --dry-run elsewhere).")
        cuda = find_cuda(cuda_version, environ=environ, runner=runner)
        env = discover_msvc_env(target_arch=target_arch, environ=environ, runner=runner, which_fn=which_fn)
        env["CUDA_PATH"] = str(cuda.root)
        cuda_bin_sub = cuda.root / "bin" / target_arch
        cuda_bins = [str(d) for d in (cuda_bin_sub, cuda.root / "bin") if d.is_dir()]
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

    apply_nvcc_threads_env(env, nvcc_threads)

    commands: dict[str, list[str]] = {
        "strata_configure": strata_configure_cmd(
            cmake_exe, repo, strata_build, cuda, arch_spec, target_arch=target_arch, ccache_exe=ccache_exe
        ),
        "strata_build": build_target_cmd(cmake_exe, strata_build, "strata", jobs),
        "inkling_configure": inkling_configure_cmd(
            cmake_exe, repo, inkling_build, cuda, arch_spec, target_arch=target_arch, ccache_exe=ccache_exe
        ),
        "inkling_build": build_target_cmd(cmake_exe, inkling_build, "strata-inkling", jobs),
    }
    if not args.skip_vision:
        commands["vision_configure"] = vision_configure_cmd(
            cmake_exe, repo, vision_build, cuda, arch_spec, target_arch=target_arch, ccache_exe=ccache_exe
        )
        commands["vision_build"] = build_target_cmd(cmake_exe, vision_build, "strata-vision", jobs)

    planned_binaries = ["strata.exe", "strata-inkling.exe"] + ([] if args.skip_vision else ["strata-vision.exe"])
    planned_cudart_dlls = list(required_cuda_dlls(cuda_major))
    planned_python: str | None = None if args.skip_python else BUNDLED_PYTHON_VERSION
    python_pin = BUNDLED_PYTHON_PIN if target_arch == "x64" else BUNDLED_PYTHON_PINS[target_arch]
    python_lock_rel = PYTHON_LOCK_REL if target_arch == "x64" else PYTHON_LOCK_REL_BY_ARCH[target_arch]
    planned_python_packages: list[str] = (
        []
        if args.skip_python
        else parse_lock_package_specs(filter_requirements_lock(repo / python_lock_rel, SERVER_PYTHON_PACKAGES))
    )

    if args.dry_run:
        print(f"[dry-run] platform=win-{target_arch} build_id={build_id} git_sha={git_sha} engine={engine_version} inkling={inkling_version}")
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
            print(f"[dry-run] {step}: {subprocess.list2cmdline(cmd)}")
        print(f"[dry-run] strata archive: {strata_zip}")
        if not args.skip_cudart:
            print(f"[dry-run] cudart archive: {cudart_zip} ({', '.join(planned_cudart_dlls)})")
        summary: dict[str, Any] = {
            "schema_version": 1,
            "dry_run": True,
            "platform": f"win-{target_arch}",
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

    # Stage runtime + cudart + bundled Python, audit DLLs, smoke test, and write atomic archives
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

        cudart_dlls = collect_cuda_dlls(cuda.root, cuda.major, cudart_stage, target_arch=target_arch)
        redist_dirs = vc_redist_search_dirs(env, cuda_root=cuda.root, target_arch=target_arch)
        bundled_dlls = bundle_vc_redist_dlls(strata_stage, cudart_stage, redist_dirs, target_arch=target_arch)

        bundled_py_exe: Path | None = None
        bundled_python_ver: str | None = None
        bundled_python_pkgs: list[str] = []
        if not args.skip_python:
            bundled_py_exe, bundled_python_pkgs, _pruned = stage_bundled_python(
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

        stage_server_tree(repo, strata_stage / "server")
        stage_launcher_script(repo, strata_stage, "run-strata.ps1")
        stage_engine_notices(repo, strata_stage, include_vc_notice=bool(bundled_dlls))
        audit_combined_dlls(strata_stage, cudart_stage, target_arch=target_arch)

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
            target_arch=target_arch,
            bundled_python=bundled_python_ver,
            bundled_python_packages=bundled_python_pkgs,
        )

        smoke_output: str | None = None
        is_cross = _is_cross_compiling_windows(target_arch, env)
        if not args.skip_smoke_test and not is_cross:
            smoke_output = run_smoke_test(
                strata_stage,
                cudart_stage,
                python_exe=bundled_py_exe,
                skip_python=bool(args.skip_python),
                cuda_root=cuda.root,
                runner=runner,
                base_env=env,
            )
            print(f"[smoke-test] {smoke_output}", flush=True)
        elif not args.skip_smoke_test and is_cross:
            print(f"[smoke-test] skipped (cross-compiling win-{target_arch} on {_host_windows_arch(env)} host)", flush=True)

        strata_artifact = write_zip_atomic(strata_stage, strata_zip)
        print(f"packaged: {strata_artifact.path} ({strata_artifact.bytes} bytes, sha256={strata_artifact.sha256})", flush=True)

        cudart_artifact: ArtifactInfo | None = None
        if not args.skip_cudart:
            cudart_artifact = write_zip_atomic(cudart_stage, cudart_zip)
            print(f"packaged: {cudart_artifact.path} ({cudart_artifact.bytes} bytes, sha256={cudart_artifact.sha256})", flush=True)

    summary = {
        "schema_version": 1,
        "dry_run": False,
        "platform": f"win-{target_arch}",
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
        "skip_smoke_test": bool(args.skip_smoke_test or is_cross),
        "build_dir": str(build_root),
        "out_dir": str(out_dir),
        "python_cache_dir": None if args.skip_python else str(python_cache_dir),
        "bundled_python": bundled_python_ver,
        "bundled_python_packages": bundled_python_pkgs,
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
    urlopen_fn: Callable[..., Any] | None = None,
) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    try:
        run_build(args, repo=repo, environ=environ, runner=runner, which_fn=which_fn, urlopen_fn=urlopen_fn)
    except BuildError as exc:
        print(f"[build_windows_cuda] error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
