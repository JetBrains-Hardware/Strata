"""Standalone Strata OpenAI/Anthropic server launcher for Inkling-2-Mini and Qwen4-35B-A3B.

Works both:
- Packaged inside a Strata runtime bundle (`<runtime>/server/strata_server.py`, with `serve/`,
  `strata_control/`, `tools/` beside it and engine binaries + `build-info.json` in `<runtime>/`).
- Directly from a source checkout (`tools/junie/strata_server.py`, with `terminal/` as server root
  and optional `--bin-dir` override).
"""
from __future__ import annotations

import sys

if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation
    # in a worker thread when WMI refuses the account (0x80041003) and the caller has already gone
    # (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and environment.
    sys.modules["_wmi"] = None

import argparse
import copy
import dataclasses
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 19238

INKLING_ARCH = "inkling2_loop"
QWEN4_ARCH = "qwen4exp_q4_lite"
QWEN4_GEOMETRY = "q4_lite"
QWEN4_BUNDLE_MANIFEST = "qwen4-bundle.json"
PREPARE_QWEN4_HINT = "tools/junie/prepare_qwen4_gguf.py"

INKLING_GGUF_ARCHS = frozenset({"inkling2", "inkling2_loop"})
QWEN4_GGUF_ARCHS = frozenset({"qwen4exp", "qwen4_moe", "qwen4", "qwen4exp_q4_lite"})
QWEN4_RESERVED_STRATA_NAMES = frozenset({
    "qwen4-35b-a3b",
    "qwen4-35b-a3b-compact",
    "qwen4-35b-a3b-balanced",
    "qwen4-35b-a3b-ultra",
})

INKLING_VISION_FILES = ("Inkling-2-Mini-Vision-v2.strata", "Inkling-2-Mini-Vision.strata")
INKLING_DFLASH2_FILE = "dflash2.safetensors"
QWEN4_PROFILE_FILES = ("expert-profile-40x256.bin", "profile.bin")
QWEN4_MTP_DIRS = ("mtp-rt", "mtp-rt-blk40")
QWEN4_DEFAULT_SPEC_K = 3
QWEN4_VISION_MAX_TOKENS = 300
PRESET_CHOICES: tuple[str, ...] = ("off", "auto", "12gb", "16gb", "24gb", "32gb")
AUTO_PREPARE_SCHEMA = 1
_SHARD1_RE = re.compile(r"-00001-of-00002\.gguf$", re.IGNORECASE)
_SHARD2_RE = re.compile(r"-00002-of-00002\.gguf$", re.IGNORECASE)
_PREFERRED_MMPROJ_NAMES: tuple[str, ...] = ("mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf")
OPENAI_INPUT_TOKENS_PATH = "/v1/chat/completions/input_tokens"
OPENAI_INPUT_TOKENS_ALIASES = {
    "/v1/v1/chat/completions/input_tokens": OPENAI_INPUT_TOKENS_PATH,
}

# Canonical KV cache values verified against engine/src/inkling2/ink_main.cpp
# (auto, fp8, fp16, k8v8, k8v4, kvq) and engine/src/program/generate.cpp
# (fp16, int8, q4_0, k8v4, fp8).
INKLING_KV_MAP: dict[str, str] = {
    "auto": "auto",
    "kvq": "kvq",
    "fp16": "fp16",
    "f16": "fp16",
    "bf16": "fp16",
    "half": "fp16",
    "fp32": "fp16",
    "f32": "fp16",
    "fp8": "fp8",
    "fp8_e4m3": "fp8",
    "e4m3": "fp8",
    "k8v8": "k8v8",
    "int8": "k8v8",
    "i8": "k8v8",
    "q8": "k8v8",
    "q8_0": "k8v8",
    "q8_1": "k8v8",
    "k8v4": "k8v4",
    "q4": "k8v4",
    "q4_0": "k8v4",
    "q4_1": "k8v4",
    "q4_k": "k8v4",
    "q4_k_m": "k8v4",
}

QWEN4_KV_MAP: dict[str, str] = {
    "auto": "int8",
    "fp16": "fp16",
    "f16": "fp16",
    "bf16": "fp16",
    "half": "fp16",
    "fp32": "fp16",
    "f32": "fp16",
    "int8": "int8",
    "i8": "int8",
    "q8": "int8",
    "q8_0": "int8",
    "q8_1": "int8",
    "k8v8": "int8",
    "fp8": "fp8",
    "fp8_e4m3": "fp8",
    "e4m3": "fp8",
    "k8v4": "k8v4",
    "q4": "q4_0",
    "q4_0": "q4_0",
    "q4_1": "q4_0",
    "q4_k": "q4_0",
    "q4_k_m": "q4_0",
}


class ConfigError(ValueError):
    """User-facing configuration or validation error."""


class RawQwen4Error(ConfigError):
    """Raised when `detect_family` encounters an unprepared raw Qwen4 GGUF."""


@dataclasses.dataclass(frozen=True)
class Layout:
    mode: str  # "packaged" | "source" | "fallback"
    server_root: Path
    bin_dir: Path
    build_info_path: Path | None


@dataclasses.dataclass(frozen=True)
class DetectedModel:
    family: str  # "inkling" | "qwen4"
    model_path: Path
    bundle_dir: Path | None = None
    trunk_path: Path | None = None
    manifest: dict[str, Any] | None = None


def resolve_layout(
    script_path: Path | None = None,
    bin_dir: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Layout:
    """Resolve server root (`serve/`, `strata_control/`, `tools/`) and engine `bin_dir`."""
    env = os.environ if environ is None else environ
    here = (Path(script_path) if script_path is not None else Path(__file__)).resolve()
    script_dir = here.parent

    if (script_dir / "serve").is_dir():
        mode = "packaged"
        server_root = script_dir
        default_bin_dir = script_dir.parent
    elif len(script_dir.parents) >= 2 and (script_dir.parents[1] / "terminal" / "serve").is_dir():
        mode = "source"
        repo_root = script_dir.parents[1]
        server_root = repo_root / "terminal"
        env_bin = str(env.get("STRATA_BIN_DIR") or "").strip()
        if env_bin:
            default_bin_dir = Path(env_bin).resolve()
        else:
            candidates = (
                repo_root / "engine" / "build" / "Release",
                repo_root / "engine" / "build",
                repo_root / "build" / "Release",
                repo_root / "build",
                repo_root / "terminal" / "engine",
            )
            default_bin_dir = next((c for c in candidates if c.is_dir()), repo_root / "engine" / "build")
    else:
        mode = "fallback"
        server_root = script_dir.parent if (script_dir.parent / "serve").is_dir() else script_dir
        default_bin_dir = script_dir.parent

    resolved_bin = Path(bin_dir).resolve() if bin_dir else default_bin_dir
    build_info: Path | None = None
    for cand in (resolved_bin / "build-info.json", script_dir.parent / "build-info.json"):
        if cand.is_file():
            build_info = cand
            break

    return Layout(
        mode=mode,
        server_root=server_root,
        bin_dir=resolved_bin,
        build_info_path=build_info,
    )


def ensure_import_paths(server_root: Path) -> None:
    """Put `<server_root>/tools` and `<server_root>` on `sys.path` for lazy Strata imports."""
    for entry in (str(server_root), str(server_root / "tools")):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def find_binary(bin_dir: Path, stem: str) -> Path | None:
    """Locate an engine executable in `bin_dir`."""
    names = (f"{stem}.exe", stem) if os.name == "nt" else (stem,)
    for name in names:
        candidate = bin_dir / name
        if candidate.is_file():
            return candidate
    return None


def expected_binary_path(bin_dir: Path, stem: str) -> Path:
    """Return existing binary path if found, else the platform-default path inside `bin_dir`."""
    found = find_binary(bin_dir, stem)
    if found is not None:
        return found
    return bin_dir / (f"{stem}.exe" if os.name == "nt" else stem)


def library_dirs(bin_dir: Path) -> list[str]:
    """Return runtime library search directories associated with `bin_dir`."""
    dirs = [str(bin_dir)]
    rocm_bin = bin_dir / "rocm" / "bin"
    if rocm_bin.is_dir():
        dirs.append(str(rocm_bin))
    return dirs


def child_process_env(bin_dir: Path, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return environment with `bin_dir` prepended to the platform DLL/shared-library path."""
    env = dict(os.environ if base_env is None else base_env)
    var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
    dirs = library_dirs(bin_dir)
    existing = env.get(var)
    env[var] = os.pathsep.join(dirs + ([existing] if existing else []))
    return env


def read_build_info(layout: Layout) -> dict[str, Any] | None:
    """Read `build-info.json` if present in the layout."""
    if layout.build_info_path is None or not layout.build_info_path.is_file():
        return None
    try:
        data = json.loads(layout.build_info_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Failed to read {layout.build_info_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Invalid build-info.json at {layout.build_info_path}: expected JSON object")
    return data


def run_version_check(
    layout: Layout,
    *,
    skip_engine_check: bool = False,
    runner: Callable[..., Any] = subprocess.run,
    out=None,
    err=None,
    base_env: Mapping[str, str] | None = None,
) -> int:
    """Print build/version info and verify `strata-inkling` and `strata` (`q4_lite`) binaries."""
    stdout = sys.stdout if out is None else out
    stderr = sys.stderr if err is None else err

    try:
        info = read_build_info(layout)
    except ConfigError as exc:
        print(f"[strata_server] error: {exc}", file=stderr)
        return 1

    if info is not None:
        version = info.get("version") or info.get("strata_version") or info.get("engine_version") or "unknown"
        parts = [f"strata_server {version} ({layout.mode})"]
        for key in ("engine_version", "backend", "git_sha", "commit", "built_at"):
            val = info.get(key)
            if val and str(val) != str(version):
                parts.append(f"{key}={val}")
        print(" ".join(parts), file=stdout)
    else:
        print(f"strata_server ({layout.mode}; bin_dir={layout.bin_dir})", file=stdout)

    if skip_engine_check:
        return 0

    env = child_process_env(layout.bin_dir, base_env=base_env)
    errors: list[str] = []

    inkling_exe = find_binary(layout.bin_dir, "strata-inkling")
    if inkling_exe is None:
        errors.append(f"missing strata-inkling binary in {layout.bin_dir}")
    else:
        try:
            res = runner(
                [str(inkling_exe), "--version"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=15,
                env=env,
                cwd=str(layout.bin_dir),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append(f"failed to run {inkling_exe} --version: {exc}")
        else:
            ver_out = (res.stdout or "").strip()
            if res.returncode != 0 or not ver_out:
                detail = (res.stderr or res.stdout or "").strip()
                errors.append(
                    f"{inkling_exe} --version failed (exit {res.returncode})"
                    + (f": {detail}" if detail else "")
                )
            else:
                print(f"strata-inkling: {ver_out.splitlines()[0]}", file=stdout)

    strata_exe = find_binary(layout.bin_dir, "strata")
    if strata_exe is None:
        errors.append(f"missing strata binary in {layout.bin_dir}")
    else:
        try:
            res = runner(
                [str(strata_exe), "--geometry"],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=15,
                env=env,
                cwd=str(layout.bin_dir),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append(f"failed to run {strata_exe} --geometry: {exc}")
        else:
            geom_out = (res.stdout or "").strip()
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or "").strip()
                errors.append(
                    f"{strata_exe} --geometry failed (exit {res.returncode})"
                    + (f": {detail}" if detail else "")
                )
            elif geom_out != QWEN4_GEOMETRY:
                errors.append(
                    f"{strata_exe} --geometry returned {geom_out!r}, expected {QWEN4_GEOMETRY!r}"
                )
            else:
                print(f"strata geometry: {geom_out}", file=stdout)

    vision_exe = find_binary(layout.bin_dir, "strata-vision")
    if vision_exe is not None:
        print(f"strata-vision: {vision_exe}", file=stdout)
    else:
        print(f"strata-vision: not found in {layout.bin_dir} (optional)", file=stdout)

    if errors:
        for msg in errors:
            print(f"[strata_server] check failed: {msg}", file=stderr)
        return 1
    return 0


def read_gguf_architecture(path: Path, server_root: Path) -> str | None:
    """Read `general.architecture` from a GGUF v3 header via `gguf_reader`, or None if unreadable."""
    if not path.is_file():
        return None
    try:
        with path.open("rb") as fh:
            if fh.read(4) != b"GGUF":
                return None
    except OSError:
        return None
    ensure_import_paths(server_root)
    try:
        import gguf_reader
        gguf = gguf_reader.GGUFFile(path)
    except Exception:
        return None
    arch = gguf.metadata.get("general.architecture")
    return str(arch).strip().lower() if arch is not None else None


def _resolve_bundle_path(bundle_dir: Path, value: Any) -> Path | None:
    if not value:
        return None
    p = Path(str(value))
    return p if p.is_absolute() else (bundle_dir / p).resolve()


def _load_bundle_manifest(bundle_dir: Path) -> dict[str, Any] | None:
    manifest_path = bundle_dir / QWEN4_BUNDLE_MANIFEST
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Failed to parse {manifest_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Invalid {manifest_path}: expected JSON object")
    return data


def _find_qwen4_pack_dir(bundle_dir: Path, manifest: dict[str, Any] | None = None) -> Path | None:
    if manifest:
        for key in ("pack", "pack_dir"):
            p = _resolve_bundle_path(bundle_dir, manifest.get(key))
            if p is not None and p.is_dir():
                return p
    direct = bundle_dir / "pack"
    if direct.is_dir():
        return direct
    for entry in sorted(bundle_dir.iterdir()):
        if entry.is_dir() and entry.name.startswith("pack-"):
            return entry
    return None


def _find_qwen4_trunk(bundle_dir: Path, manifest: dict[str, Any] | None = None) -> Path | None:
    if manifest:
        for key in ("trunk", "trunk_gguf"):
            p = _resolve_bundle_path(bundle_dir, manifest.get(key))
            if p is not None and p.is_file():
                return p
    direct = bundle_dir / "trunk40.gguf"
    if direct.is_file():
        return direct
    for entry in sorted(bundle_dir.iterdir()):
        if entry.is_file() and entry.name.lower().startswith("trunk40") and entry.suffix.lower() == ".gguf":
            return entry
    return None


def _dir_has_raw_qwen4_gguf(directory: Path, server_root: Path) -> bool:
    for entry in sorted(directory.iterdir()):
        if not entry.is_file() or entry.suffix.lower() != ".gguf":
            continue
        arch = read_gguf_architecture(entry, server_root)
        if arch in QWEN4_GGUF_ARCHS:
            return True
        if "qwen4" in entry.name.lower():
            return True
    return False


def _raw_qwen4_error(target: Path, reason: str = "") -> RawQwen4Error:
    detail = f" ({reason})" if reason else ""
    return RawQwen4Error(
        f"{target} is an unprepared Qwen4 GGUF{detail}. "
        f"Prepare it into a bundle directory first by running: python {PREPARE_QWEN4_HINT}"
    )


def detect_family(
    model_path: str | Path,
    requested_family: str = "auto",
    *,
    server_root: Path,
) -> DetectedModel:
    """Detect whether `model_path` is an Inkling GGUF or a pre-prepared Qwen4 bundle."""
    req = str(requested_family or "auto").strip().lower()
    if req not in ("auto", "inkling", "qwen4"):
        raise ConfigError(f"Unsupported --family {requested_family!r}; expected auto, inkling, or qwen4")

    target = Path(model_path).resolve()
    if not target.exists():
        raise ConfigError(f"Model path does not exist: {target}")

    # Directory case: prepared Qwen4 bundle or unprepared Qwen4 folder
    if target.is_dir():
        manifest = _load_bundle_manifest(target)
        trunk = _find_qwen4_trunk(target, manifest)
        pack = _find_qwen4_pack_dir(target, manifest)
        if manifest is not None or (trunk is not None and pack is not None):
            if req == "inkling":
                raise ConfigError(f"--family inkling was requested, but {target} is a prepared Qwen4 bundle directory")
            return DetectedModel(
                family="qwen4",
                model_path=target,
                bundle_dir=target,
                trunk_path=trunk,
                manifest=manifest,
            )
        if _dir_has_raw_qwen4_gguf(target, server_root):
            raise _raw_qwen4_error(target, "directory contains raw Qwen4 GGUF without prepared trunk40.gguf + pack/")
        if req == "qwen4":
            raise _raw_qwen4_error(target, "missing qwen4-bundle.json or trunk40.gguf + pack/")
        raise ConfigError(
            f"Cannot detect model family for directory {target}: "
            f"expected a prepared Qwen4 bundle (qwen4-bundle.json or trunk40.gguf + pack/) or a GGUF file"
        )

    # File case: direct qwen4-bundle.json
    if target.name.lower() == QWEN4_BUNDLE_MANIFEST:
        if req == "inkling":
            raise ConfigError(f"--family inkling was requested, but {target} is a Qwen4 bundle manifest")
        bundle_dir = target.parent
        manifest = _load_bundle_manifest(bundle_dir)
        trunk = _find_qwen4_trunk(bundle_dir, manifest)
        return DetectedModel(
            family="qwen4",
            model_path=bundle_dir,
            bundle_dir=bundle_dir,
            trunk_path=trunk,
            manifest=manifest,
        )

    # File case: trunk40*.gguf inside a prepared Qwen4 bundle
    parent = target.parent
    parent_manifest = _load_bundle_manifest(parent)
    parent_pack = _find_qwen4_pack_dir(parent, parent_manifest)
    manifest_trunk = _find_qwen4_trunk(parent, parent_manifest) if parent_manifest is not None else None
    is_prepared_trunk = (
        (parent_manifest is not None and (manifest_trunk == target or target.name.lower().startswith("trunk40")))
        or (target.name.lower().startswith("trunk40") and target.suffix.lower() == ".gguf" and parent_pack is not None)
    )
    if is_prepared_trunk:
        if req == "inkling":
            raise ConfigError(f"--family inkling was requested, but {target} is inside a prepared Qwen4 bundle")
        return DetectedModel(
            family="qwen4",
            model_path=target,
            bundle_dir=parent,
            trunk_path=target,
            manifest=parent_manifest,
        )

    # File case: inspect GGUF metadata
    arch = read_gguf_architecture(target, server_root)
    if arch in INKLING_GGUF_ARCHS:
        if req == "qwen4":
            raise ConfigError(f"--family qwen4 was requested, but {target} is an Inkling GGUF (general.architecture={arch!r})")
        return DetectedModel(family="inkling", model_path=target)

    if arch in QWEN4_GGUF_ARCHS:
        if req == "inkling":
            raise ConfigError(f"--family inkling was requested, but {target} is a Qwen4 GGUF (general.architecture={arch!r})")
        raise _raw_qwen4_error(target, f"general.architecture={arch!r}")

    # Filename heuristics when GGUF metadata is absent or unreadable
    low_name = target.name.lower()
    if "inkling" in low_name:
        if req == "qwen4":
            raise ConfigError(f"--family qwen4 was requested, but {target.name} looks like an Inkling model")
        return DetectedModel(family="inkling", model_path=target)

    if "qwen4" in low_name or low_name.startswith("trunk40"):
        if req == "inkling":
            raise ConfigError(f"--family inkling was requested, but {target.name} looks like a Qwen4 model")
        raise _raw_qwen4_error(target, "missing prepared pack/ directory beside file")

    if req == "inkling":
        return DetectedModel(family="inkling", model_path=target)
    if req == "qwen4":
        raise _raw_qwen4_error(target, "expected a prepared Qwen4 bundle directory or trunk40.gguf beside pack/")

    raise ConfigError(
        f"Could not auto-detect model family for {target}"
        + (f" (general.architecture={arch!r})" if arch else "")
        + ". Pass --family inkling|qwen4 or provide a prepared Qwen4 bundle directory."
    )


def map_kv_cache(value: str | None, family: str) -> str | None:
    """Map Strata or llama.cpp/ggml KV cache names to what the target engine accepts."""
    if value is None or not str(value).strip():
        return None
    key = str(value).strip().lower()
    table = INKLING_KV_MAP if family == "inkling" else QWEN4_KV_MAP
    if key in table:
        return table[key]
    accepted = ", ".join(sorted(set(table.values())))
    raise ConfigError(
        f"Unsupported --kv-cache value {value!r} for {family} "
        f"(engine accepts: {accepted}; aliases like f16, bf16, q8_0, q4_0 are also mapped)"
    )


def _parse_gpu_value(gpu: str | None) -> int | str | None:
    if gpu is None or not str(gpu).strip():
        return None
    text = str(gpu).strip()
    return int(text) if text.isdigit() else text


def _is_dflash2_file(path: Path) -> bool:
    name = path.name.lower()
    return path.suffix.lower() == ".safetensors" and name != "mtp.safetensors"


def _find_inkling_vision(model_path: Path) -> Path | None:
    for name in INKLING_VISION_FILES:
        cand = model_path.parent / name
        if cand.is_file():
            return cand
    return None


def _find_inkling_tokenizer(model_path: Path, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    for cand in (model_path.parent / "tokenizer", model_path.parent / f".strata-tokenizer-{model_path.stem}"):
        if (cand / "vocab.json").is_file():
            return cand
    return model_path.parent / "tokenizer"


def _check_disallowed_family_flags(args: argparse.Namespace, family: str, flags: Sequence[tuple[str, str]]) -> None:
    for attr, cli_name in flags:
        val = getattr(args, attr, None)
        if val is not None and val is not False:
            raise ConfigError(f"{cli_name} is not supported for {family} models")


_QWEN4_ONLY_FLAGS: tuple[tuple[str, str], ...] = (
    ("kv_resident", "--kv-resident"),
    ("kv_early_pf", "--kv-early-pf"),
    ("kv_early_lead", "--kv-early-lead"),
    ("kv_early_max_miss", "--kv-early-max-miss"),
    ("kv_early_rows", "--kv-early-rows"),
    ("kv_early_hc", "--kv-early-hc"),
    ("resident_experts", "--resident-experts"),
    ("exchange_rotate", "--exchange-rotate"),
    ("resident_shadow_mb", "--resident-shadow-mb"),
    ("shadow_bg_d2h", "--shadow-bg-d2h"),
    ("ple_io", "--ple-io"),
    ("adapt_every", "--adapt-every"),
    ("adapt_decay", "--adapt-decay"),
    ("adapt_nowait", "--adapt-nowait"),
    ("draft_vocab", "--draft-vocab"),
    ("spec", "--spec"),
)

_INKLING_ONLY_FLAGS: tuple[tuple[str, str], ...] = (
    ("chunk", "--chunk"),
    ("kvq_rcap", "--kvq-rcap"),
    ("kvq_lead2", "--kvq-lead2"),
    ("kvq_score_m", "--kvq-score-m"),
    ("kvq_phase_sep", "--kvq-phase-sep"),
    ("kvq_exact", "--kvq-exact"),
    ("kvq_prof", "--kvq-prof"),
    ("dspark_kv_cap", "--dspark-kv-cap"),
    ("emulate_vram_mib", "--emulate-vram-mib"),
    ("tier_shadow_mb", "--tier-shadow-mb"),
    ("tier_bg_d2h", "--tier-bg-d2h"),
)


def build_inkling_config(
    args: argparse.Namespace,
    detected: DetectedModel,
    layout: Layout,
    *,
    environ: Mapping[str, str] | None = None,
    err=None,
) -> dict[str, Any]:
    """Synthesize a `serve.server` run-config dict for Inkling-2-Mini."""
    _check_disallowed_family_flags(args, "inkling", _QWEN4_ONLY_FLAGS)
    env = os.environ if environ is None else environ
    stderr = sys.stderr if err is None else err
    model_path = detected.model_path
    exe_path = expected_binary_path(layout.bin_dir, "strata-inkling")

    engine_args: list[str] = ["--native", str(model_path)]
    cfg_env: dict[str, str] = {}

    if args.ctx_size is not None:
        engine_args += ["--max-context", str(args.ctx_size)]

    kv = map_kv_cache(args.kv_cache, "inkling")
    if kv is not None:
        engine_args += ["--kv", kv]

    for attr, cli_name in (
        ("chunk", "--chunk"),
        ("vram_reserve_mib", "--vram-reserve-mib"),
        ("kvq_rcap", "--kvq-rcap"),
        ("kvq_lead2", "--kvq-lead2"),
        ("kvq_score_m", "--kvq-score-m"),
        ("kvq_phase_sep", "--kvq-phase-sep"),
        ("kvq_exact", "--kvq-exact"),
        ("kvq_prof", "--kvq-prof"),
        ("dspark_kv_cap", "--dspark-kv-cap"),
        ("emulate_vram_mib", "--emulate-vram-mib"),
        ("tier_shadow_mb", "--tier-shadow-mb"),
        ("tier_bg_d2h", "--tier-bg-d2h"),
    ):
        val = getattr(args, attr, None)
        if val is not None:
            engine_args += [cli_name, str(val)]

    if args.parallel is not None and args.parallel > 1:
        engine_args += ["--parallel", str(args.parallel)]

    # Drafting: auto | on | off + optional --draft-model
    draft_mode = str(args.drafting or "auto").strip().lower()
    draft_model = Path(args.draft_model).resolve() if args.draft_model else None
    if draft_model is not None and not draft_model.exists():
        raise ConfigError(f"--draft-model path does not exist: {draft_model}")

    if draft_mode == "off":
        cfg_drafting = "off"
        engine_args += ["--draft", "off"]
    elif draft_model is not None:
        if _is_dflash2_file(draft_model):
            cfg_env["STRATA_INK_DFLASH2"] = str(draft_model)
            cfg_drafting = "dflash2"
            engine_args += ["--draft", "on" if draft_mode == "on" else "dflash2"]
        else:
            cfg_env["STRATA_INK_DRAFTER"] = "dspark"
            engine_args += ["--dspark", str(draft_model)]
            cfg_drafting = "dspark"
            engine_args += ["--draft", "on" if draft_mode == "on" else "dspark"]
    elif draft_mode == "on":
        cfg_drafting = "dflash2"
        engine_args += ["--draft", "on"]
    else:
        sidecar = model_path.parent / INKLING_DFLASH2_FILE
        has_sidecar = sidecar.is_file() or bool(str(env.get("STRATA_INK_DFLASH2") or "").strip())
        if has_sidecar:
            cfg_drafting = "auto"
            engine_args += ["--draft", "auto"]
        else:
            cfg_drafting = "off"
            engine_args += ["--draft", "off"]

    # Vision
    ui_vision_enabled: bool | None = None
    if args.no_vision:
        ui_vision_enabled = False
    else:
        vision_path: Path | None = None
        if args.mmproj:
            vision_path = Path(args.mmproj).resolve()
            if not vision_path.exists():
                raise ConfigError(f"--mmproj path does not exist: {vision_path}")
            if vision_path.suffix.lower() == ".gguf":
                print(
                    f"[strata_server] warning: strata-inkling uses a .strata vision shard "
                    f"({INKLING_VISION_FILES[0]}), not a .gguf mmproj ({vision_path.name}); passing --vision anyway",
                    file=stderr,
                )
        else:
            vision_path = _find_inkling_vision(model_path)
        if vision_path is not None:
            engine_args += ["--vision", str(vision_path)]

    if args.extra_engine_arg:
        engine_args.extend(str(x) for x in args.extra_engine_arg)

    tokenizer_dir = _find_inkling_tokenizer(model_path, args.tokenizer)
    model_name = args.alias.strip() if args.alias and args.alias.strip() else model_path.stem

    cfg: dict[str, Any] = {
        "exe": str(exe_path),
        "args": engine_args,
        "cwd": str(layout.server_root),
        "tokenizer": str(tokenizer_dir),
        "model_name": model_name,
        "arch": INKLING_ARCH,
        "lib_dirs": library_dirs(layout.bin_dir),
        "host": args.host or DEFAULT_HOST,
        "port": args.port,
        "drafting": cfg_drafting,
    }
    if args.parallel is not None:
        cfg["parallel"] = args.parallel
    if cfg_env:
        cfg["env"] = cfg_env
    if ui_vision_enabled is False:
        cfg["ui_vision_enabled"] = False
    if args.reasoning == "off":
        cfg["reasoning_effort"] = "none"
    elif args.reasoning == "on":
        cfg["reasoning_effort"] = "high"

    gpu_val = _parse_gpu_value(args.gpu)
    if gpu_val is not None:
        cfg["gpu"] = gpu_val
    if args.slot_save_path:
        cfg["slot_save_path"] = str(Path(args.slot_save_path).resolve())
    if args.no_api_key:
        cfg["api_key"] = "none"

    return cfg


def _find_qwen4_ple(bundle_dir: Path, manifest: dict[str, Any] | None, explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit).resolve()
        if not p.is_file():
            raise ConfigError(f"--ple-gguf file does not exist: {p}")
        return p
    if manifest:
        for key in ("ple_gguf", "ple"):
            p = _resolve_bundle_path(bundle_dir, manifest.get(key))
            if p is not None and p.is_file():
                return p
    for entry in sorted(bundle_dir.iterdir()):
        if not entry.is_file() or entry.suffix.lower() != ".gguf":
            continue
        low = entry.name.lower()
        if low.startswith("trunk40") or low.startswith("mmproj"):
            continue
        if "00002-of-00002" in low or "ple" in low or "ngram" in low:
            return entry
    return None


def _find_qwen4_profile(bundle_dir: Path, manifest: dict[str, Any] | None) -> Path | None:
    if manifest:
        for key in ("expert_profile", "profile"):
            p = _resolve_bundle_path(bundle_dir, manifest.get(key))
            if p is not None and p.is_file():
                return p
    for name in QWEN4_PROFILE_FILES:
        cand = bundle_dir / name
        if cand.is_file():
            return cand
    return None


def _find_qwen4_dflash2(bundle_dir: Path, manifest: dict[str, Any] | None, explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit).resolve()
        if p.is_file() and p.suffix.lower() == ".pack":
            return p
        return None
    if manifest:
        for key in ("dflash2_pack", "dflash2"):
            val = manifest.get(key)
            if isinstance(val, dict):
                val = val.get("pack")
            p = _resolve_bundle_path(bundle_dir, val)
            if p is not None and p.is_file():
                return p
    for name in (
        "qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack",
        "qwen4-35b-a3b-dflash2.q4_0-selq4.pack",
        "qwen4-35b-a3b-dflash2.q4_0.pack",
    ):
        cand = bundle_dir / name
        if cand.is_file():
            return cand
    return None


def _find_qwen4_draft_vocab(bundle_dir: Path, layout: Layout, explicit: str | None = None) -> Path | None:
    if explicit:
        key = explicit.strip()
        named = {
            "default": "draft_vocab.bin",
            "en": "draft_vocab_en.bin",
            "latin": "draft_vocab_latin.bin",
            "cyrillic": "draft_vocab_cyrillic.bin",
            "fr": "draft_vocab_fr.bin",
            "arabic": "draft_vocab_arabic.bin",
        }
        if key.lower() in named:
            cand = layout.server_root / "data" / named[key.lower()]
            if cand.is_file():
                return cand
            raise ConfigError(f"--draft-vocab {explicit!r} not found at {cand}")
        p = Path(key).resolve()
        if not p.is_file():
            raise ConfigError(f"--draft-vocab file does not exist: {p}")
        return p
    for cand in (
        bundle_dir / "draft_vocab.bin",
        bundle_dir / "mtp-rt" / "draft_vocab.bin",
        layout.server_root / "data" / "draft_vocab.bin",
    ):
        if cand.is_file():
            return cand
    return None


def _find_qwen4_mtp(bundle_dir: Path, manifest: dict[str, Any] | None, explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit).resolve()
        if not p.exists():
            raise ConfigError(f"--draft-model path does not exist: {p}")
        return p
    if manifest:
        for key in ("mtp_rt", "mtp", "mtp_dir"):
            p = _resolve_bundle_path(bundle_dir, manifest.get(key))
            if p is not None and p.exists():
                return p
    for name in QWEN4_MTP_DIRS:
        cand = bundle_dir / name
        if cand.is_dir() and (cand / "dense.bin").is_file():
            return cand
    return None


def _find_qwen4_mmproj(bundle_dir: Path, manifest: dict[str, Any] | None, explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit).resolve()
        if not p.is_file():
            raise ConfigError(f"--mmproj file does not exist: {p}")
        return p
    if manifest:
        for key in ("mmproj", "vision_mmproj"):
            p = _resolve_bundle_path(bundle_dir, manifest.get(key))
            if p is not None and p.is_file():
                return p
    preferred = bundle_dir / "mmproj-BF16.gguf"
    if preferred.is_file():
        return preferred
    for entry in sorted(bundle_dir.iterdir()):
        if entry.is_file() and entry.name.lower().startswith("mmproj") and entry.suffix.lower() == ".gguf":
            return entry
    return None


def _find_qwen4_tokenizer(
    bundle_dir: Path,
    pack_dir: Path,
    manifest: dict[str, Any] | None,
    explicit: str | None,
) -> Path:
    if explicit:
        return Path(explicit).resolve()
    if manifest:
        for key in ("tokenizer", "tokenizer_dir"):
            p = _resolve_bundle_path(bundle_dir, manifest.get(key))
            if p is not None and p.is_dir():
                return p
    for cand in (bundle_dir / "tokenizer", pack_dir / "tokenizer"):
        if (cand / "vocab.json").is_file():
            return cand
    return pack_dir / "tokenizer"


def build_qwen4_config(
    args: argparse.Namespace,
    detected: DetectedModel,
    layout: Layout,
    *,
    err=None,
) -> dict[str, Any]:
    """Synthesize a `serve.server` run-config dict for a pre-prepared Qwen4 GGUF bundle."""
    _check_disallowed_family_flags(args, "qwen4", _INKLING_ONLY_FLAGS)
    stderr = sys.stderr if err is None else err
    bundle_dir = detected.bundle_dir or detected.model_path
    manifest = detected.manifest or {}

    trunk = detected.trunk_path or _find_qwen4_trunk(bundle_dir, manifest)
    if trunk is None or not trunk.is_file():
        raise _raw_qwen4_error(bundle_dir, "missing trunk40.gguf in bundle directory")

    pack_dir = _find_qwen4_pack_dir(bundle_dir, manifest)
    if pack_dir is None or not pack_dir.is_dir():
        raise _raw_qwen4_error(bundle_dir, "missing pack/ directory in bundle directory")

    ple_gguf = _find_qwen4_ple(bundle_dir, manifest, args.ple_gguf)
    if ple_gguf is None:
        raise ConfigError(
            f"Qwen4 bundle {bundle_dir} has no PLE GGUF shard; pass --ple-gguf PATH "
            f"(usually the *-00002-of-00002.gguf or PLE shard)"
        )

    profile = _find_qwen4_profile(bundle_dir, manifest)
    tokenizer_dir = _find_qwen4_tokenizer(bundle_dir, pack_dir, manifest, args.tokenizer)
    exe_path = expected_binary_path(layout.bin_dir, "strata")

    kv = map_kv_cache(args.kv_cache, "qwen4") or "int8"

    engine_args: list[str] = [
        "--pack", str(pack_dir),
        "--native", str(trunk),
        "--native-dense-gguf", str(trunk),
        "--ple-gguf", str(ple_gguf),
    ]
    if profile is not None:
        engine_args += ["--expert-profile", str(profile)]
    vram_reserve = getattr(args, "vram_reserve_mib", None)
    vram_reserve_str = str(512 if vram_reserve is None else vram_reserve)
    engine_args += [
        "--expert-cache", "auto",
        "--prefill", "4096",
        "--vram-reserve-mib", vram_reserve_str,
        "--kv", kv,
    ]
    if getattr(args, "resident_experts", False):
        engine_args.append("--resident-experts")
    for attr, cli_name in (
        ("kv_resident", "--kv-resident"),
        ("kv_early_pf", "--kv-early-pf"),
        ("kv_early_lead", "--kv-early-lead"),
        ("kv_early_max_miss", "--kv-early-max-miss"),
        ("kv_early_rows", "--kv-early-rows"),
        ("kv_early_hc", "--kv-early-hc"),
        ("exchange_rotate", "--exchange-rotate"),
        ("resident_shadow_mb", "--resident-shadow-mb"),
        ("shadow_bg_d2h", "--shadow-bg-d2h"),
        ("ple_io", "--ple-io"),
        ("adapt_every", "--adapt-every"),
        ("adapt_decay", "--adapt-decay"),
        ("adapt_nowait", "--adapt-nowait"),
    ):
        val = getattr(args, attr, None)
        if val is not None:
            engine_args += [cli_name, str(val)]

    # Vision: bare --vision flag + "vision" block pointing to strata-vision and mmproj
    vision_block: dict[str, Any] | None = None
    ui_vision_enabled: bool | None = None
    if args.no_vision:
        ui_vision_enabled = False
    else:
        mmproj = _find_qwen4_mmproj(bundle_dir, manifest, args.mmproj)
        if mmproj is not None:
            vision_exe = find_binary(layout.bin_dir, "strata-vision")
            if vision_exe is not None:
                engine_args.append("--vision")
                vision_block = {
                    "exe": str(vision_exe),
                    "mmproj": str(mmproj),
                    "model": str(trunk),
                    "gpu": False,
                    "max_tokens": QWEN4_VISION_MAX_TOKENS,
                }
            elif args.mmproj:
                print(
                    f"[strata_server] warning: strata-vision binary not found in {layout.bin_dir}; "
                    f"disabling vision despite --mmproj {mmproj}",
                    file=stderr,
                )

    # Plain decode on a native pack requires --spec 2; when qwen4_mtp is active,
    # serve/qwen4_kind.extra_args replaces --spec 2 with --mtp <rt> --spec <K> --spec-min-p 0.5.
    engine_args += ["--spec", "2"]

    if args.ctx_size is not None:
        engine_args += ["--max-context", str(args.ctx_size)]

    if isinstance(manifest.get("extra_args"), list):
        engine_args.extend(str(x) for x in manifest["extra_args"])
    if args.extra_engine_arg:
        engine_args.extend(str(x) for x in args.extra_engine_arg)

    raw_default_name = str(manifest.get("model_name") or bundle_dir.name or "qwen4-35b-a3b-gguf")
    if raw_default_name.lower() in QWEN4_RESERVED_STRATA_NAMES:
        # Avoid colliding with Qwen4 .strata tier names, which serve/qwen4_kind.is_strata_build()
        # routes to standalone strata-q4-lite instead of the GGUF `strata` engine.
        raw_default_name = "qwen4-35b-a3b-gguf"

    requested_alias = args.alias.strip() if args.alias and args.alias.strip() else None
    aliases: list[str] = []
    if requested_alias:
        if requested_alias.lower() in QWEN4_RESERVED_STRATA_NAMES:
            model_name = "qwen4-35b-a3b-gguf"
            aliases.append(requested_alias)
        else:
            model_name = requested_alias
    else:
        model_name = raw_default_name

    cfg: dict[str, Any] = {
        "exe": str(exe_path),
        "args": engine_args,
        "cwd": str(layout.server_root),
        "tokenizer": str(tokenizer_dir),
        "model_name": model_name,
        "arch": QWEN4_ARCH,
        "lib_dirs": library_dirs(layout.bin_dir),
        "host": args.host or DEFAULT_HOST,
        "port": args.port,
        "drafting": "off",
    }
    if aliases:
        cfg["aliases"] = aliases

    if isinstance(manifest.get("env"), dict) and manifest["env"]:
        cfg["env"] = {str(k): str(v) for k, v in manifest["env"].items()}

    if vision_block is not None:
        cfg["vision"] = vision_block
    if ui_vision_enabled is False:
        cfg["ui_vision_enabled"] = False

    # Drafting: prefer DFlash2 .pack when present (recommended: incoai/Qwen4-35B-A3B-DFlash2 q4_0-selq4),
    # otherwise fall back to MTP runtime directory.
    draft_mode = str(args.drafting or "auto").strip().lower()
    if draft_mode == "off":
        cfg["mtp"] = False
        cfg["qwen4_mtp_mode"] = "off"
    else:
        df2_pack = _find_qwen4_dflash2(bundle_dir, manifest, args.draft_model)
        spec_override = getattr(args, "spec", None)
        if spec_override is not None and spec_override < 1:
            raise ConfigError(f"--spec must be >= 1, got {spec_override}")
        if df2_pack is not None:
            # Note: do NOT set cfg["mtp"] = False or cfg["qwen4_mtp_mode"] = "off" here —
            # serve/qwen4_kind.draft_layer_off(cfg) treats either key as "disable all drafting"
            # and strips all --draft dflash2 flags back to plain --spec 2!
            cfg["drafting"] = "dflash2"
            cfg["dflash2"] = {"pack": str(df2_pack), "family": "qwen4", "tap": "block-input"}
            # Replace placeholder --spec 2 with direct DFlash2 flags so both server and direct engine configs match.
            if len(engine_args) >= 2 and engine_args[-2:] == ["--spec", "2"]:
                del engine_args[-2:]
            else:
                for i in range(len(engine_args) - 1):
                    if engine_args[i] == "--spec" and engine_args[i + 1] == "2":
                        del engine_args[i : i + 2]
                        break
            spec_k = 6 if spec_override is None else spec_override
            engine_args += [
                "--draft", "dflash2",
                "--draft-model", str(df2_pack),
                "--draft-tap", "block-input",
                "--draft-fallback", "none",
                "--spec", str(spec_k),
                "--draft-conf", "0.35",
            ]
            draft_vocab = _find_qwen4_draft_vocab(bundle_dir, layout, getattr(args, "draft_vocab", None))
            if draft_vocab is not None:
                engine_args += ["--mtp-draft-vocab", str(draft_vocab)]
        else:
            mtp_rt = _find_qwen4_mtp(bundle_dir, manifest, args.draft_model)
            if mtp_rt is not None:
                cfg["qwen4_mtp"] = str(mtp_rt)
                cfg["qwen4_mtp_mode"] = "on" if draft_mode == "on" else "auto"
                spec_k = spec_override if spec_override is not None else (manifest.get("mtp_spec") or manifest.get("spec_k") or QWEN4_DEFAULT_SPEC_K)
                try:
                    spec_k_int = int(spec_k)
                except (TypeError, ValueError):
                    spec_k_int = QWEN4_DEFAULT_SPEC_K
                cfg["qwen4_mtp_spec"] = spec_k_int if spec_k_int >= 2 else QWEN4_DEFAULT_SPEC_K
            elif draft_mode == "on":
                raise ConfigError(
                    f"--drafting on was requested for Qwen4 bundle {bundle_dir}, "
                    f"but no DFlash2 pack or MTP runtime (mtp-rt / mtp-rt-blk40) was found and no --draft-model was supplied"
                )

    if args.parallel is not None:
        cfg["parallel"] = args.parallel

    if args.reasoning == "off":
        cfg["reasoning_effort"] = "none"
        cfg["effort"] = "off"
        cfg["thinking"] = "off"
        cfg["ui_thinking_written"] = "off"
    elif args.reasoning == "on":
        cfg["reasoning_effort"] = "high"
        cfg["effort"] = "high"
        cfg["thinking"] = "on"
        cfg["ui_thinking_written"] = "on"

    gpu_val = _parse_gpu_value(args.gpu)
    if gpu_val is not None:
        cfg["gpu"] = gpu_val
    if args.slot_save_path:
        cfg["slot_save_path"] = str(Path(args.slot_save_path).resolve())
    if args.no_api_key:
        cfg["api_key"] = "none"

    return cfg


def resolve_api_key(
    args: argparse.Namespace,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[str | None, bool]:
    """Return `(api_key, no_api_key)` from CLI args and `STRATA_API_KEY` env."""
    if args.no_api_key:
        return None, True
    if args.api_key is not None:
        if not args.api_key.strip():
            raise ConfigError("--api-key was given but is empty: provide a key or use --no-api-key")
        return args.api_key.strip(), False
    env = os.environ if environ is None else environ
    if "STRATA_API_KEY" in env:
        val = str(env["STRATA_API_KEY"]).strip()
        if not val:
            raise ConfigError("STRATA_API_KEY is set but empty: provide a key or unset it")
        return val, False
    return None, False


def build_server_argv(
    config_path: Path,
    args: argparse.Namespace,
    *,
    environ: Mapping[str, str] | None = None,
) -> list[str]:
    """Build the argv list passed to `serve.server.main()`."""
    api_key, no_api_key = resolve_api_key(args, environ=environ)
    argv = ["--engine", "strata", "--config", str(config_path)]
    if args.host is not None:
        argv += ["--host", args.host]
    if args.port is not None:
        argv += ["--port", str(args.port)]
    if args.offline:
        argv.append("--offline")
    if no_api_key:
        argv += ["--api-key", "none", "--no-api-key"]
    elif api_key:
        argv += ["--api-key", api_key]
    if args.slot_save_path:
        argv += ["--slot-save-path", str(args.slot_save_path)]
    if args.gpu:
        argv += ["--gpu", str(args.gpu)]
    if args.parallel is not None:
        argv += ["--parallel", str(args.parallel)]
    return argv


def wrap_make_handler(
    orig_make_handler: Callable[[Any], type],
    serve_module: Any,
) -> Callable[[Any], type]:
    """Wrap `serve.server.make_handler(svc)` so the returned HTTP handler also serves
    `POST /v1/chat/completions/input_tokens` (and `/v1/v1/chat/completions/input_tokens`)
    without modifying `serve.server`."""
    def wrapped_make_handler(svc: Any):
        base_handler = orig_make_handler(svc)

        class StrataInputTokensHandler(base_handler):
            def do_POST(self):
                raw_path = self.path.split("?")[0].rstrip("/")
                v1_aliases = getattr(serve_module, "V1_V1_ALIASES", {})
                path = v1_aliases.get(raw_path, OPENAI_INPUT_TOKENS_ALIASES.get(raw_path, raw_path))
                if path != OPENAI_INPUT_TOKENS_PATH:
                    return super().do_POST()
                try:
                    self._post_openai_input_tokens()
                except serve_module.BadBody as exc:
                    self._json(exc.status, {"error": {"type": "invalid_request_error", "message": str(exc)}})

            def _post_openai_input_tokens(self):
                if not self._authorized():
                    return
                if self._foreign_page():
                    return
                try:
                    req = json.loads(self._body() or b"{}")
                    if not isinstance(req, dict):
                        raise ValueError("send a JSON object")
                    self._openai_input_tokens(req)
                except ValueError as exc:
                    print(f"[strata] 400 invalid request: {exc}", flush=True)
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(exc)}})
                except (TypeError, KeyError, AttributeError, IndexError, UnicodeError) as exc:
                    if getattr(self, "answer_started", False):
                        raise
                    import traceback
                    print(
                        f"[strata] 400 malformed request ({type(exc).__name__}: {exc}):\n"
                        + traceback.format_exc(),
                        flush=True,
                    )
                    self._json(
                        400,
                        {
                            "error": {
                                "type": "invalid_request_error",
                                "message": f"the request is malformed ({type(exc).__name__}: {exc})",
                            }
                        },
                    )
                except (ConnectionError, TimeoutError):
                    self._note(outcome="disconnected")
                    raise
                except serve_module.BadBody:
                    raise
                except Exception as exc:
                    if getattr(self, "answer_started", False):
                        raise
                    import traceback
                    print(
                        f"[strata] 500 internal error ({type(exc).__name__}: {exc}):\n"
                        + traceback.format_exc(),
                        flush=True,
                    )
                    self._note(error=f"{type(exc).__name__}: {exc}")
                    self._json(
                        500,
                        {
                            "error": {
                                "type": "server_error",
                                "message": f"internal server error ({type(exc).__name__}: {exc})",
                            }
                        },
                    )

            def _openai_input_tokens(self, req: dict[str, Any]) -> None:
                req = svc.with_shared(req, "openai")
                messages, tools, kw = serve_module.openai_to_messages(req)
                serve_module.require_messages(messages)
                self._no_local_images(messages)
                if serve_module.tool_choice_of(req.get("tool_choice"))[0] == "none":
                    tools = None
                messages, _validator = serve_module.prepare_format(
                    req.get("response_format"),
                    messages,
                    with_tools=bool(tools),
                )
                serve_module.stop_strings(req)
                serve_module.check_request_sampling(req)
                prompt_ids = svc.encode_prompt(messages, tools, kw, store=False)
                self._json(200, {"input_tokens": len(prompt_ids)})

        return StrataInputTokensHandler

    return wrapped_make_handler


def _invoke_server_main(
    server_main: Callable[[list[str]], int],
    server_argv: list[str],
    *,
    no_api_key: bool,
    serve_module: Any = None,
) -> int:
    """Invoke `serve.server.main`, temporarily wrapping `serve.server.make_handler` for
    `POST /v1/chat/completions/input_tokens` and clearing an empty `STRATA_API_KEY` env var
    when `--no-api-key` is active."""
    saved_empty_key: str | None = None
    if no_api_key and "STRATA_API_KEY" in os.environ and not os.environ["STRATA_API_KEY"].strip():
        saved_empty_key = os.environ.pop("STRATA_API_KEY")

    target_mod = serve_module if serve_module is not None else sys.modules.get("serve.server")
    orig_make_handler = getattr(target_mod, "make_handler", None) if target_mod is not None else None
    patched = orig_make_handler is not None
    if patched:
        target_mod.make_handler = wrap_make_handler(orig_make_handler, target_mod)

    try:
        return int(server_main(server_argv) or 0)
    finally:
        if patched:
            target_mod.make_handler = orig_make_handler
        if saved_empty_key is not None:
            os.environ["STRATA_API_KEY"] = saved_empty_key


def _maybe_extract_gguf_tokenizer(
    cfg: dict[str, Any],
    model_path: Path,
    server_root: Path,
) -> Path | None:
    """For an Inkling GGUF without an extracted `vocab.json`, try extracting its embedded GGUF
    tokenizer into a temporary directory so `serve.server` can load it offline.
    Returns the temp parent directory to clean up, or None."""
    tok_dir = Path(str(cfg.get("tokenizer") or ""))
    if (tok_dir / "vocab.json").is_file():
        return None
    if model_path.suffix.lower() != ".gguf":
        return None
    # If companion HF tokenizer files exist, serve.server._ensure_shape_tokenizer handles them.
    if (model_path.parent / "tokenizer.json").is_file() and (model_path.parent / "chat_template.jinja").is_file():
        return None
    ensure_import_paths(server_root)
    tmp_parent: Path | None = None
    try:
        import strata_tokenizer
        tmp_parent = Path(tempfile.mkdtemp(prefix="strata-tok-"))
        strata_tokenizer.extract(model_path, tmp_parent)
        extracted = tmp_parent / "tokenizer"
        if (extracted / "vocab.json").is_file():
            cfg["tokenizer"] = str(extracted)
            return tmp_parent
    except Exception:
        pass
    if tmp_parent is not None:
        shutil.rmtree(tmp_parent, ignore_errors=True)
    return None


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="strata_server.py",
        description="Launch Strata's OpenAI/Anthropic server for Inkling-2-Mini GGUF or prepared Qwen4-35B-A3B bundles.",
    )
    ap.add_argument("--version", action="store_true", help="Print build/version info and verify engine binaries.")
    ap.add_argument(
        "--skip-engine-check",
        action="store_true",
        help="With --version, skip executing strata-inkling and strata binaries.",
    )
    ap.add_argument("--bin-dir", default=None, metavar="DIR", help="Override engine binary directory.")
    ap.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help="Direct passthrough run-config JSON for serve.server (still forwards host/port/api-key/etc.).",
    )
    ap.add_argument(
        "--family",
        choices=("auto", "inkling", "qwen4"),
        default="auto",
        help="Model family (default: auto).",
    )
    ap.add_argument(
        "--model",
        default=None,
        metavar="PATH",
        help="Inkling GGUF file OR pre-prepared Qwen4 bundle directory (or trunk40.gguf inside it).",
    )
    ap.add_argument("--ple-gguf", default=None, metavar="PATH", help="Override Qwen4 PLE/n-gram GGUF shard path.")
    ap.add_argument("--mmproj", default=None, metavar="PATH", help="Vision projector / vision shard path.")
    ap.add_argument("--draft-model", default=None, metavar="PATH", help="Draft model / MTP runtime path.")
    ap.add_argument("--tokenizer", default=None, metavar="PATH", help="Override Strata tokenizer directory.")
    ap.add_argument("--alias", default=None, metavar="NAME", help="Model name / alias exposed on /v1/models.")
    ap.add_argument("--ctx-size", type=int, default=None, metavar="INT", help="Maximum context length.")
    ap.add_argument(
        "--kv-cache",
        default=None,
        metavar="STR",
        help="KV cache format (Strata names including kvq for Inkling, or llama.cpp aliases such as f16, bf16, q8_0, q4_0).",
    )
    ap.add_argument("--vram-reserve-mib", type=int, default=None, metavar="INT", help="VRAM reserve in MiB (both families; Qwen4 default 512).")
    ap.add_argument("--chunk", type=int, default=None, metavar="INT", help="(Inkling) Prefill chunk size (e.g. 1024 or 2048 with --kv-cache kvq).")
    ap.add_argument("--kvq-rcap", type=int, default=None, metavar="INT", help="(Inkling, with --kv-cache kvq) Exact FP8 resident LRU rows per global visit (default 4096).")
    ap.add_argument("--kvq-lead2", choices=("on", "off"), default=None, help="(Inkling, with --kv-cache kvq) Lead-2 async lookahead prefetch (default on).")
    ap.add_argument("--kvq-score-m", type=int, default=None, metavar="INT", help="(Inkling, with --kv-cache kvq) Cap lookahead score_topk rows on verify trees (default 2, 0=all).")
    ap.add_argument("--kvq-phase-sep", choices=("on", "off"), default=None, help="(Inkling, with --kv-cache kvq) PP/TG slab phase separation (default on).")
    ap.add_argument("--kvq-exact", choices=("on", "off"), default=None, help="(Inkling, with --kv-cache kvq) Host-exact FP8 diagnostic mode without K2V1 codes (default off).")
    ap.add_argument("--kvq-prof", choices=("on", "off"), default=None, help="(Inkling, with --kv-cache kvq) Per-op KVQ CUDA profiler (default off).")
    ap.add_argument("--dspark-kv-cap", type=int, default=None, metavar="INT", help="(Inkling) Sliding-ring token cap for DSpark global KV layer (0=uncapped).")
    ap.add_argument("--emulate-vram-mib", type=int, default=None, metavar="INT", help="(Inkling) Cap visible VRAM to N MiB for smaller-card testing.")
    ap.add_argument("--tier-shadow-mb", type=int, default=None, metavar="INT", help="(Inkling) Adaptive expert tier shadow RAM buffer in MiB (default 1024; 0=zero-shadow complement, -1=full RAM dup).")
    ap.add_argument("--tier-bg-d2h", type=int, default=None, metavar="INT", help="(Inkling) Max quiet-PCIe async D2H pre-shadows batched per tier round (default 6, 0=off).")
    ap.add_argument("--kv-resident", type=int, default=None, metavar="INT", help="(Qwen4) KV streaming resident cells/layer in VRAM (0=full VRAM, e.g. 16384).")
    ap.add_argument("--kv-early-pf", choices=("on", "off"), default=None, help="(Qwen4, with --kv-resident) Early speculative KV prefetch (default on when streaming).")
    ap.add_argument("--kv-early-lead", type=int, default=None, metavar="INT", help="(Qwen4, with --kv-resident) Layers ahead of QSA layer for speculative prefetch (default 1, range 1..3).")
    ap.add_argument("--kv-early-max-miss", type=int, default=None, metavar="INT", help="(Qwen4, with --kv-resident) Max KV blocks/slots prefetched per QSA call (default 512, e.g. 512 or 1024).")
    ap.add_argument("--kv-early-rows", type=int, default=None, metavar="INT", help="(Qwen4, with --kv-resident) Verify rows scored/prefetched per step (default 0=all).")
    ap.add_argument("--kv-early-hc", choices=("on", "off"), default=None, help="(Qwen4, with --kv-resident) Apply target QSA hc_attn read-only before speculative indexer (default on).")
    ap.add_argument("--resident-experts", action="store_true", default=False, help="(Qwen4) Keep only non-VRAM expert complement in pinned RAM (eliminates VRAM/RAM expert duplication).")
    ap.add_argument("--exchange-rotate", choices=("on", "off"), default=None, help="(Qwen4, with --resident-experts) Zero-memcpy exchange buffer rotation (default off).")
    ap.add_argument("--resident-shadow-mb", type=int, default=None, metavar="INT", help="(Qwen4, with --resident-experts) Rolling quiet-PCIe shadow RAM pool in MiB (default 1024 with rotation, 0=off).")
    ap.add_argument("--shadow-bg-d2h", type=int, default=None, metavar="INT", help="(Qwen4, with --resident-shadow-mb) Max quiet-PCIe async D2H pre-shadows per adaptive round (default 32, 0=off).")
    ap.add_argument("--ple-io", choices=("direct", "mmap", "ram"), default=None, help="(Qwen4) Per-Layer Embedding table I/O: direct (unbuffered NVMe, saves 10.7 GiB RAM), mmap, or ram (lock 10.7 GiB in RAM).")
    ap.add_argument("--adapt-every", type=int, default=None, metavar="INT", help="(Qwen4) Adaptive expert tier cadence in decode windows (e.g. 1 with rolling shadow pool).")
    ap.add_argument("--adapt-decay", type=float, default=None, metavar="FLOAT", help="(Qwen4) Adaptive expert tier EMA decay per round (e.g. 0.85 with --adapt-every 1).")
    ap.add_argument("--adapt-nowait", choices=("on", "off"), default=None, help="(Qwen4) Let the next verify window start before adaptive copies land (STRATA_ADAPT_NOWAIT=1|0).")
    ap.add_argument("--draft-vocab", default=None, metavar="NAME|PATH", help="(Qwen4, with DFlash2) Draft vocabulary subset: default, en (40k tokens, -107 MiB VRAM & faster draft), latin, cyrillic, fr, arabic, or file path.")
    ap.add_argument("--spec", type=int, default=None, metavar="INT", help="(Qwen4) Speculative draft window width (e.g. 6 on 12 GB, 8 on 16/32 GB; default 6 for DFlash2).")
    ap.add_argument("--parallel", type=int, default=None, metavar="INT", help="Concurrent request slots.")
    ap.add_argument("--reasoning", choices=("on", "off"), default=None, help="Default reasoning/thinking mode.")
    ap.add_argument("--no-vision", action="store_true", help="Disable image/vision support.")
    ap.add_argument(
        "--drafting",
        choices=("auto", "on", "off"),
        default="auto",
        help="Speculative drafting mode (default: auto).",
    )
    ap.add_argument(
        "--host",
        default=None,
        metavar="STR",
        help=f"Bind host (default: {DEFAULT_HOST} when synthesizing a config; omitted with --config to preserve config host).",
    )
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, metavar="INT", help=f"Bind port (default: {DEFAULT_PORT}).")
    ap.add_argument("--gpu", default=None, metavar="STR", help="GPU index or comma-separated indices (e.g. 0 or 0,1).")
    ap.add_argument("--slot-save-path", default=None, metavar="DIR", help="Directory for /slots save/restore.")
    ap.add_argument(
        "--api-key",
        default=None,
        metavar="STR",
        help="API key for /v1/* (falls back to STRATA_API_KEY env var).",
    )
    ap.add_argument("--no-api-key", action="store_true", help="Serve without an API key.")
    ap.add_argument(
        "--offline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Strict offline mode (default: --offline; pass --no-offline to disable).",
    )
    ap.add_argument(
        "--extra-engine-arg",
        action="append",
        default=[],
        metavar="ARG",
        help="Extra argument forwarded to the engine binary (repeatable; use --extra-engine-arg=--flag).",
    )
    ap.add_argument(
        "--preset",
        choices=PRESET_CHOICES,
        default="off",
        help=(
            "Apply recommended hardware defaults for unset flags: "
            "off (default), auto (detect GPU VRAM via nvidia-smi), 12gb, 16gb, 24gb, or 32gb."
        ),
    )
    ap.add_argument(
        "--auto-prepare",
        action="store_true",
        default=False,
        help=(
            "Automatically prepare raw Qwen4 GGUF shards (and raw DFlash2 safetensors folders) on first run, "
            "caching the prepared files beside the source or in --prepare-dir."
        ),
    )
    ap.add_argument(
        "--prepare-dir",
        default=None,
        metavar="DIR",
        help="Cache directory for --auto-prepare outputs (default: .strata-prepared beside the GGUF).",
    )
    ap.add_argument(
        "--print-config",
        action="store_true",
        help="Print synthesized run-config JSON to stdout and exit 0 without starting the server.",
    )
    return ap


def probe_gpu_vram_mib(
    gpu: str | None = None,
    *,
    runner: Callable[..., Any] = subprocess.run,
    which_fn: Callable[..., str | None] = shutil.which,
) -> int | None:
    """Return total GPU VRAM in MiB via `nvidia-smi`, or `None` when unavailable."""
    smi = which_fn("nvidia-smi")
    if not smi:
        return None
    try:
        res = runner(
            [smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if getattr(res, "returncode", 1) != 0:
        return None
    values: list[int] = []
    for line in (getattr(res, "stdout", "") or "").splitlines():
        token = line.strip().split(",")[0].strip()
        if not token:
            continue
        try:
            values.append(int(float(token)))
        except ValueError:
            continue
    if not values:
        return None
    if gpu is not None and str(gpu).strip():
        indices: list[int] = []
        for part in str(gpu).split(","):
            part = part.strip()
            if part.isdigit():
                idx = int(part)
                if 0 <= idx < len(values):
                    indices.append(idx)
        if indices:
            return min(values[i] for i in indices)
    return values[0]


def resolve_vram_preset(
    preset: str | None,
    *,
    gpu: str | None = None,
    runner: Callable[..., Any] = subprocess.run,
    which_fn: Callable[..., str | None] = shutil.which,
) -> tuple[str | None, int | None]:
    """Resolve `--preset` into a canonical tier (`12gb`, `16gb`, `24gb`, or `None`) and optional detected MiB."""
    raw = str(preset or "off").strip().lower()
    if raw == "off":
        return None, None
    if raw in ("12gb", "16gb"):
        return raw, None
    if raw in ("24gb", "32gb"):
        return "24gb", None
    if raw == "auto":
        vram_mib = probe_gpu_vram_mib(gpu, runner=runner, which_fn=which_fn)
        if vram_mib is None:
            return "16gb", None
        if vram_mib < 14336:
            return "12gb", vram_mib
        if vram_mib < 22528:
            return "16gb", vram_mib
        return "24gb", vram_mib
    raise ConfigError(f"Unsupported --preset {preset!r}; expected one of: {', '.join(PRESET_CHOICES)}")


def apply_preset_defaults(
    args: argparse.Namespace,
    family: str,
    tier: str,
    layout: Layout,
    *,
    has_dflash2: bool = False,
) -> argparse.Namespace:
    """Return a copy of `args` with recommended tier defaults filled in for unset flags only."""
    eff = copy.copy(args)
    if family == "qwen4":
        if eff.kv_cache is None:
            eff.kv_cache = "int8"
        if eff.ctx_size is None:
            eff.ctx_size = 311296
        if eff.ple_io is None:
            eff.ple_io = "direct"

        if tier in ("12gb", "16gb"):
            if eff.kv_resident is None:
                eff.kv_resident = 16384
                if eff.kv_early_pf is None:
                    eff.kv_early_pf = "on"
                if eff.kv_early_lead is None:
                    eff.kv_early_lead = 1
                if eff.kv_early_max_miss is None:
                    eff.kv_early_max_miss = 512
                if eff.kv_early_rows is None:
                    eff.kv_early_rows = 0
                if eff.kv_early_hc is None:
                    eff.kv_early_hc = "on"
            if not eff.resident_experts:
                eff.resident_experts = True
            if eff.exchange_rotate is None:
                eff.exchange_rotate = "on"
            if eff.resident_shadow_mb is None:
                eff.resident_shadow_mb = 1024
            if eff.shadow_bg_d2h is None:
                eff.shadow_bg_d2h = 32
            if eff.adapt_every is None:
                eff.adapt_every = 1
            if eff.adapt_decay is None:
                eff.adapt_decay = 0.85
            if eff.adapt_nowait is None:
                eff.adapt_nowait = "on"
        else:
            if eff.kv_resident is None:
                eff.kv_resident = 0

        if has_dflash2:
            if eff.spec is None:
                eff.spec = 6 if tier == "12gb" else 8
            if eff.draft_vocab is None and (layout.server_root / "data" / "draft_vocab_en.bin").is_file():
                eff.draft_vocab = "en"
    elif family == "inkling":
        if eff.chunk is None:
            eff.chunk = 4096
        if eff.ctx_size is None:
            eff.ctx_size = 131072
        if tier in ("12gb", "16gb"):
            if eff.kv_cache is None:
                eff.kv_cache = "kvq"
            if eff.tier_shadow_mb is None:
                eff.tier_shadow_mb = 1024
            if eff.tier_bg_d2h is None:
                eff.tier_bg_d2h = 6
        else:
            if eff.kv_cache is None:
                eff.kv_cache = "fp8"
    return eff


def _file_stamp(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    st = path.stat()
    return {
        "name": path.name,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }


def _find_raw_qwen4_shard1(target: Path, server_root: Path) -> Path:
    if target.is_file():
        return target.resolve()
    if not target.is_dir():
        raise ConfigError(f"Model path does not exist: {target}")
    ggufs = sorted(p for p in target.iterdir() if p.is_file() and p.suffix.lower() == ".gguf")
    shard1s = [p for p in ggufs if _SHARD1_RE.search(p.name)]
    if len(shard1s) == 1:
        return shard1s[0].resolve()
    if len(shard1s) > 1:
        names = ", ".join(p.name for p in shard1s)
        raise ConfigError(
            f"Multiple Qwen4 shard-1 GGUFs found in {target}: {names}. Pass the specific shard-1 .gguf path."
        )
    raw_cands = [
        p for p in ggufs
        if not p.name.lower().startswith("mmproj")
        and not _SHARD2_RE.search(p.name)
        and (read_gguf_architecture(p, server_root) in QWEN4_GGUF_ARCHS or "qwen4" in p.name.lower())
    ]
    if len(raw_cands) == 1:
        return raw_cands[0].resolve()
    raise ConfigError(f"Could not find a unique Qwen4 shard-1 GGUF inside {target}")


def _find_raw_qwen4_ple(shard1: Path, explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit).resolve()
        if not p.is_file():
            raise ConfigError(f"--ple-gguf file does not exist: {p}")
        return p
    if _SHARD1_RE.search(shard1.name):
        paired = shard1.with_name(_SHARD1_RE.sub("-00002-of-00002.gguf", shard1.name))
        if paired.is_file():
            return paired.resolve()
    cands = [
        p for p in sorted(shard1.parent.iterdir())
        if p.is_file()
        and p.resolve() != shard1.resolve()
        and p.suffix.lower() == ".gguf"
        and not p.name.lower().startswith("mmproj")
        and (_SHARD2_RE.search(p.name) or "ple" in p.name.lower() or "ngram" in p.name.lower())
    ]
    if len(cands) == 1:
        return cands[0].resolve()
    return None


def _find_raw_qwen4_mmproj(shard1: Path, explicit: str | None, no_vision: bool) -> Path | None:
    if no_vision:
        return None
    if explicit:
        p = Path(explicit).resolve()
        if not p.is_file():
            raise ConfigError(f"--mmproj file does not exist: {p}")
        return p
    search_dirs = [shard1.parent]
    if shard1.parent.parent != shard1.parent:
        search_dirs.append(shard1.parent.parent)
    for d in search_dirs:
        if not d.is_dir():
            continue
        for name in _PREFERRED_MMPROJ_NAMES:
            cand = d / name
            if cand.is_file():
                return cand.resolve()
    for p in sorted(shard1.parent.iterdir()):
        if p.is_file() and p.name.lower().startswith("mmproj") and p.suffix.lower() == ".gguf":
            return p.resolve()
    return None


def _qwen4_prepared_bundle_dir(shard1: Path, prepare_dir: str | None) -> Path:
    stem = _SHARD1_RE.sub("", shard1.name)
    if stem.lower().endswith(".gguf"):
        stem = stem[:-5]
    base = Path(prepare_dir).resolve() if prepare_dir else (shard1.parent / ".strata-prepared")
    return base / stem


def _is_prepared_bundle_current(bundle_dir: Path, expected_stamp: dict[str, Any]) -> bool:
    stamp_path = bundle_dir / ".strata-source.json"
    if not stamp_path.is_file():
        return False
    required = (
        bundle_dir / QWEN4_BUNDLE_MANIFEST,
        bundle_dir / "trunk40.gguf",
        bundle_dir / "ple.gguf",
        bundle_dir / "expert-profile-40x256.bin",
        bundle_dir / "pack" / "native_experts.txt",
    )
    if not all(p.is_file() for p in required):
        return False
    try:
        recorded = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return recorded == expected_stamp


def _resolve_companion_script(name: str, *, script_path: Path | None = None, layout: Layout | None = None) -> Path:
    here = (Path(script_path) if script_path is not None else Path(__file__)).resolve().parent
    cands = [here / name]
    if layout is not None:
        cands.append(layout.server_root / name)
    for cand in cands:
        if cand.is_file():
            return cand.resolve()
    raise ConfigError(
        f"Auto-prepare script {name!r} was not found beside strata_server.py ({here}). "
        f"Prepare the model manually first or use a runtime package that bundles {name}."
    )


def plan_auto_prepare_qwen4(
    model_path: str | Path,
    args: argparse.Namespace,
    layout: Layout,
) -> tuple[Path, Path | None, Path | None, Path, dict[str, Any], bool]:
    """Compute shard1, ple, mmproj, target bundle dir, source stamp, and whether cached bundle is ready."""
    target = Path(model_path).resolve()
    shard1 = _find_raw_qwen4_shard1(target, layout.server_root)
    ple = _find_raw_qwen4_ple(shard1, args.ple_gguf)
    mmproj = _find_raw_qwen4_mmproj(shard1, args.mmproj, bool(args.no_vision))
    bundle_dir = _qwen4_prepared_bundle_dir(shard1, getattr(args, "prepare_dir", None))
    stamp: dict[str, Any] = {
        "schema": AUTO_PREPARE_SCHEMA,
        "shard1": _file_stamp(shard1),
        "ple": _file_stamp(ple),
        "mmproj": _file_stamp(mmproj),
    }
    ready = _is_prepared_bundle_current(bundle_dir, stamp)
    return shard1, ple, mmproj, bundle_dir, stamp, ready


def auto_prepare_qwen4(
    model_path: str | Path,
    args: argparse.Namespace,
    layout: Layout,
    *,
    runner: Callable[..., Any] = subprocess.run,
    python_exe: str | None = None,
    script_path: Path | None = None,
    err=None,
) -> Path:
    """Prepare raw Qwen4 GGUF shard(s) once into a cached bundle directory and return its path."""
    stderr = sys.stderr if err is None else err
    shard1, ple, mmproj, bundle_dir, stamp, ready = plan_auto_prepare_qwen4(model_path, args, layout)
    if ready:
        print(f"[strata_server] reusing prepared Qwen4 bundle: {bundle_dir}", file=stderr, flush=True)
        return bundle_dir

    prep_script = _resolve_companion_script("prepare_qwen4_gguf.py", script_path=script_path, layout=layout)
    py = python_exe or sys.executable
    bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        py, str(prep_script),
        "--gguf", str(shard1),
        "--out", str(bundle_dir),
        "--link-ple",
        "--no-sha256",
        "--force",
    ]
    if ple is not None:
        cmd.extend(["--ple-gguf", str(ple)])
    if mmproj is not None:
        cmd.extend(["--mmproj", str(mmproj)])

    print(
        f"[strata_server] first-time Qwen4 GGUF preparation -> {bundle_dir} (this runs once and is cached)...",
        file=stderr,
        flush=True,
    )
    res = runner(cmd, check=False)
    rc = 0 if res is None else int(getattr(res, "returncode", 0))
    if rc != 0:
        raise ConfigError(f"Auto-preparation of Qwen4 GGUF failed (prepare_qwen4_gguf.py exit {rc})")

    (bundle_dir / ".strata-source.json").write_text(json.dumps(stamp, indent=2) + "\n", encoding="utf-8")
    return bundle_dir


def auto_prepare_dflash2(
    draft_model: str | None,
    args: argparse.Namespace,
    layout: Layout,
    *,
    runner: Callable[..., Any] = subprocess.run,
    python_exe: str | None = None,
    script_path: Path | None = None,
    err=None,
) -> str | None:
    """If `draft_model` is a raw DFlash2 safetensors folder/file, pack it once to q4_0-selq4 .pack."""
    if not draft_model:
        return None
    p = Path(draft_model).resolve()
    if p.is_file() and p.suffix.lower() == ".pack":
        return str(p)

    src_dir: Path | None = None
    st_file: Path | None = None
    cfg_file: Path | None = None
    if p.is_dir():
        cand_st = p / "model.safetensors"
        cand_cfg = p / "config.json"
        if cand_st.is_file() and cand_cfg.is_file():
            src_dir, st_file, cfg_file = p, cand_st, cand_cfg
    elif p.is_file() and p.suffix.lower() == ".safetensors":
        cand_cfg = p.parent / "config.json"
        if cand_cfg.is_file():
            src_dir, st_file, cfg_file = p.parent, p, cand_cfg

    if src_dir is None or st_file is None or cfg_file is None:
        return draft_model

    stderr = sys.stderr if err is None else err
    stem = re.sub(r"[^a-z0-9._-]+", "-", src_dir.name.lower()).strip("-.") or "dflash2"
    out_dir = Path(args.prepare_dir).resolve() if getattr(args, "prepare_dir", None) else src_dir
    out_pack = out_dir / f"{stem}.q4_0-selq4.pack"
    stamp_path = out_pack.with_name(out_pack.name + ".source.json")
    expected_stamp = {
        "schema": AUTO_PREPARE_SCHEMA,
        "format": "q4_0-selq4",
        "safetensors": _file_stamp(st_file),
        "config": _file_stamp(cfg_file),
    }

    if out_pack.is_file() and stamp_path.is_file():
        try:
            recorded = json.loads(stamp_path.read_text(encoding="utf-8"))
            if recorded == expected_stamp and out_pack.read_bytes()[:4] == b"DF2P":
                print(f"[strata_server] reusing packed DFlash2 drafter: {out_pack}", file=stderr, flush=True)
                return str(out_pack)
        except (OSError, ValueError):
            pass

    pkg_script = _resolve_companion_script("package_dflash2_hf.py", script_path=script_path, layout=layout)
    py = python_exe or sys.executable
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        py, str(pkg_script),
        "--local-dir", str(src_dir),
        "--safetensors-file", st_file.name,
        "--format", "q4_0-selq4",
        "--out", str(out_pack),
        "--no-sha256",
        "--force",
    ]
    print(
        f"[strata_server] first-time DFlash2 packing -> {out_pack} (this runs once and is cached)...",
        file=stderr,
        flush=True,
    )
    res = runner(cmd, check=False)
    rc = 0 if res is None else int(getattr(res, "returncode", 0))
    if rc != 0 or not out_pack.is_file():
        raise ConfigError(f"Auto-packing DFlash2 drafter failed (package_dflash2_hf.py exit {rc})")

    stamp_path.write_text(json.dumps(expected_stamp, indent=2) + "\n", encoding="utf-8")
    return str(out_pack)


def _validate_args(args: argparse.Namespace) -> None:
    if args.ctx_size is not None and args.ctx_size <= 0:
        raise ConfigError(f"--ctx-size must be a positive integer, got {args.ctx_size}")
    if args.parallel is not None and args.parallel < 1:
        raise ConfigError(f"--parallel must be >= 1, got {args.parallel}")
    if not (0 <= args.port <= 65535):
        raise ConfigError(f"--port must be in 0..65535, got {args.port}")


def main(
    argv: Sequence[str] | None = None,
    *,
    server_main: Callable[[list[str]], int] | None = None,
    runner: Callable[..., Any] = subprocess.run,
    environ: Mapping[str, str] | None = None,
    script_path: Path | None = None,
) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    layout = resolve_layout(script_path=script_path, bin_dir=args.bin_dir, environ=environ)

    if args.version:
        return run_version_check(
            layout,
            skip_engine_check=args.skip_engine_check,
            runner=runner,
            base_env=environ,
        )

    try:
        _validate_args(args)

        if args.config:
            if args.reasoning is not None:
                raise ConfigError("--reasoning cannot be used with --config passthrough; set reasoning_effort in the config file instead")
            cfg_path = Path(args.config).resolve()
            if not cfg_path.is_file():
                raise ConfigError(f"--config file does not exist: {cfg_path}")
            if args.print_config:
                data = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
                print(json.dumps(data, indent=2))
                return 0
            server_argv = build_server_argv(cfg_path, args, environ=environ)
            serve_server = None
            if server_main is None:
                ensure_import_paths(layout.server_root)
                from serve import server as serve_server
                server_main = serve_server.main
            return _invoke_server_main(
                server_main,
                server_argv,
                no_api_key=bool(args.no_api_key),
                serve_module=serve_server,
            )

        if not args.model:
            raise ConfigError("Either --model PATH or --config PATH is required (or pass --version)")

        try:
            detected = detect_family(args.model, args.family, server_root=layout.server_root)
        except RawQwen4Error:
            if not args.auto_prepare:
                raise
            shard1, ple, mmproj, bundle_dir, _stamp, ready = plan_auto_prepare_qwen4(args.model, args, layout)
            if args.print_config and not ready:
                tier, vram_mib = resolve_vram_preset(args.preset, gpu=args.gpu, runner=runner)
                plan_obj: dict[str, Any] = {
                    "auto_prepare_pending": True,
                    "family": "qwen4",
                    "shard1": str(shard1),
                    "ple_gguf": str(ple) if ple else None,
                    "mmproj": str(mmproj) if mmproj else None,
                    "prepared_bundle_dir": str(bundle_dir),
                    "preset": args.preset,
                    "resolved_tier": tier,
                    "detected_vram_mib": vram_mib,
                }
                print(json.dumps(plan_obj, indent=2))
                return 0
            prepared_dir = auto_prepare_qwen4(
                args.model,
                args,
                layout,
                runner=runner,
                script_path=script_path,
            )
            detected = detect_family(prepared_dir, "qwen4", server_root=layout.server_root)

        effective_args = args
        if detected.family == "qwen4" and args.auto_prepare and args.draft_model and not args.print_config:
            packed_draft = auto_prepare_dflash2(
                args.draft_model,
                args,
                layout,
                runner=runner,
                script_path=script_path,
            )
            if packed_draft != args.draft_model:
                effective_args = copy.copy(args)
                effective_args.draft_model = packed_draft

        tier, vram_mib = resolve_vram_preset(effective_args.preset, gpu=effective_args.gpu, runner=runner)
        if tier is not None:
            has_df2 = (
                detected.family == "qwen4"
                and str(effective_args.drafting or "auto").strip().lower() != "off"
                and detected.bundle_dir is not None
                and _find_qwen4_dflash2(detected.bundle_dir, detected.manifest, effective_args.draft_model) is not None
            )
            vram_note = f" (detected {vram_mib} MiB VRAM)" if vram_mib is not None else ""
            print(
                f"[strata_server] preset={effective_args.preset} -> {tier}{vram_note} for {detected.family}",
                file=sys.stderr,
                flush=True,
            )
            effective_args = apply_preset_defaults(
                effective_args,
                detected.family,
                tier,
                layout,
                has_dflash2=has_df2,
            )

        if detected.family == "inkling":
            cfg = build_inkling_config(effective_args, detected, layout, environ=environ)
        else:
            cfg = build_qwen4_config(effective_args, detected, layout)

        if args.print_config:
            print(json.dumps(cfg, indent=2))
            return 0

        # Validate API key before writing temporary files or touching tokenizer
        resolve_api_key(effective_args, environ=environ)

        tmp_tok_dir: Path | None = None
        tmp_cfg_path: Path | None = None
        try:
            if detected.family == "inkling" and not effective_args.tokenizer:
                tmp_tok_dir = _maybe_extract_gguf_tokenizer(cfg, detected.model_path, layout.server_root)

            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".json",
                prefix="strata-server-",
                encoding="utf-8",
                delete=False,
            ) as fh:
                tmp_cfg_path = Path(fh.name)
                json.dump(cfg, fh, indent=2)

            server_argv = build_server_argv(tmp_cfg_path, effective_args, environ=environ)
            serve_server = None
            if server_main is None:
                ensure_import_paths(layout.server_root)
                from serve import server as serve_server
                server_main = serve_server.main
            return _invoke_server_main(
                server_main,
                server_argv,
                no_api_key=bool(args.no_api_key),
                serve_module=serve_server,
            )
        finally:
            if tmp_cfg_path is not None:
                shared_settings_path = Path(str(tmp_cfg_path.with_suffix("")) + ".shared-settings.json")
                for p in (tmp_cfg_path, shared_settings_path):
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
            if tmp_tok_dir is not None:
                shutil.rmtree(tmp_tok_dir, ignore_errors=True)
    except ConfigError as exc:
        print(f"[strata_server] error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
