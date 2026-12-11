"""Prepare and verify self-contained, publish-ready Qwen4-35B-A3B GGUF bundles for Strata.

Produces a path-, OS-, and GPU-independent bundle directory consumable directly by
`tools/junie/strata_server.py --model <bundle_dir>`:

    <out>/
      trunk40.gguf              (40-layer trunk via terminal/tools/qwen4_split_gguf.py)
      ple.gguf                  (copied or linked shard 2 / PLE n-gram GGUF)
      pack/                     (native pack + tokenizer via terminal/tools/iq_pack.py)
      expert-profile-40x256.bin (STRP v1 neutral 40x256 profile via terminal/tools/qwen4_neutral_profile.py)
      mtp-rt/                   (optional; via terminal/tools/qwen4_mtp_rt.py)
      <mmproj>.gguf             (optional; copied vision projector GGUF)
      qwen4-bundle.json         (manifest with relative POSIX paths, sizes, and optional SHA-256 digests)

Also supports `--verify DIR` to validate an existing bundle manifest, path safety, file sizes/hashes,
and compatibility with `tools/junie/strata_server.py`.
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
import hashlib
import json
import ntpath
import os
import posixpath
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable, Sequence

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

SCHEMA_VERSION = 1
BUNDLE_MANIFEST_NAME = "qwen4-bundle.json"
TRUNK_FILENAME = "trunk40.gguf"
PLE_FILENAME = "ple.gguf"
PACK_DIRNAME = "pack"
TOKENIZER_RELPATH = "pack/tokenizer"
PROFILE_FILENAME = "expert-profile-40x256.bin"
MTP_DIRNAME = "mtp-rt"

QWEN4_FAMILY = "qwen4"
QWEN4_ARCH = "qwen4exp_q4_lite"
QWEN4_GEOMETRY = "q4_lite"
DEFAULT_MTP_SPEC = 3
MTP_EXPERTS_CHOICES = ("native", "iq4_nl", "q4_0", "q8_0")
DEFAULT_MTP_EXPERTS_GGUF = "iq4_nl"
DEFAULT_MTP_EXPERTS_SHARD1 = "native"
DRAFT_VOCAB_FILENAME = "draft_vocab.bin"
DEFAULT_DRAFT_VOCAB = "cjk"

# Shipped draft-head vocabulary subsets in terminal/data/ (matching terminal/setup.py DRAFT_VOCABS).
DRAFT_VOCABS: dict[str, str] = {
    "cjk": "draft_vocab.bin",
    "en": "draft_vocab_en.bin",
    "cyrillic": "draft_vocab_cyrillic.bin",
    "fr": "draft_vocab_fr.bin",
    "latin": "draft_vocab_latin.bin",
    "arabic": "draft_vocab_arabic.bin",
}
DRAFT_VOCAB_CHOICES: tuple[str, ...] = (*DRAFT_VOCABS.keys(), "none")
REQUIRED_MTP_FILES: tuple[str, ...] = ("dense.bin", "dense.txt", "experts.bin", "experts.txt")

SHA256_CHUNK_BYTES = 1 << 23  # 8 MiB streaming buffer

# Known Qwen4 GGUF quant identifiers (from terminal/strata_control/qwen4_family.py).
KNOWN_QUANTS: tuple[str, ...] = (
    "UD-Q3_K_XL",
    "UD-Q4_K_XL",
    "UD-IQ4_XS",
    "UD-IQ3_XXS",
    "UD-Q5_K_XL",
    "UD-Q6_K_XL",
    "UD-Q8_K_XL",
    "GSQ-RCO-IQ2_S",
    "GSQ-RCO-IQ3_XXS",
    "GSQ-RCO-IQ3_S",
)

# Per-quant recommended engine environment overrides matching qwen4_family.GGUF_QUANTS[*]["run_env"].
QUANT_RUN_ENV: dict[str, dict[str, str]] = {
    "GSQ-RCO-IQ2_S": {"STRATA_SPEC_COST": "1"},
    "GSQ-RCO-IQ3_S": {"STRATA_SPEC_COST": "1"},
}
_QUANT_RUN_ENV_UPPER: dict[str, dict[str, str]] = {k.upper(): v for k, v in QUANT_RUN_ENV.items()}

# Reserved .strata tier names that strata_server/serve route to standalone strata-q4-lite.
QWEN4_RESERVED_STRATA_NAMES = frozenset({
    "qwen4-35b-a3b",
    "qwen4-35b-a3b-compact",
    "qwen4-35b-a3b-balanced",
    "qwen4-35b-a3b-ultra",
})

RESERVED_BUNDLE_FILENAMES = frozenset({
    BUNDLE_MANIFEST_NAME,
    TRUNK_FILENAME,
    PLE_FILENAME,
    PROFILE_FILENAME,
    PACK_DIRNAME,
    MTP_DIRNAME,
})

_SHARD1_RE = re.compile(r"^(?P<stem>.+)-00001-of-00002(?P<ext>\.gguf)$", re.IGNORECASE)
_SHARD2_RE = re.compile(r"-00002-of-00002\.gguf$", re.IGNORECASE)
_SHARD_ANY_RE = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
_WIN_ABS_RE = re.compile(r"^[A-Za-z]:[/\\]")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class PrepareError(ValueError):
    """User-facing validation, preparation, or verification error."""


@dataclasses.dataclass(frozen=True)
class PreparePlan:
    shard1: Path
    ple_src: Path
    ple_mode: str  # "copy" | "link"
    out_dir: Path
    tools_dir: Path
    compat_bf16: bool
    iq1s_as_iq1m: bool
    mtp_source: str | None  # "gguf" | "shard1" | None
    mtp_src_path: Path | None
    mtp_experts: str | None
    mtp_spec: int | None
    draft_vocab: str | None
    draft_vocab_src: Path | None
    mmproj_src: Path | None
    quant: str | None
    model_name: str
    run_env: dict[str, str]
    compute_sha256: bool
    force: bool
    split_cmd: list[str]
    pack_cmd: list[str]
    profile_cmd: list[str]
    mtp_cmd: list[str] | None

    @property
    def trunk_out(self) -> Path:
        return self.out_dir / TRUNK_FILENAME

    @property
    def ple_out(self) -> Path:
        return self.out_dir / PLE_FILENAME

    @property
    def pack_out(self) -> Path:
        return self.out_dir / PACK_DIRNAME

    @property
    def profile_out(self) -> Path:
        return self.out_dir / PROFILE_FILENAME

    @property
    def mtp_out(self) -> Path | None:
        return (self.out_dir / MTP_DIRNAME) if self.mtp_source else None

    @property
    def mmproj_out(self) -> Path | None:
        return (self.out_dir / self.mmproj_src.name) if self.mmproj_src is not None else None

    def subprocess_commands(self) -> list[list[str]]:
        cmds = [self.split_cmd, self.pack_cmd, self.profile_cmd]
        if self.mtp_cmd is not None:
            cmds.append(self.mtp_cmd)
        return cmds


def _import_strata_server():
    try:
        from . import strata_server as mod  # type: ignore[no-redef]
        return mod
    except ImportError:
        here_str = str(HERE)
        if here_str not in sys.path:
            sys.path.insert(0, here_str)
        import strata_server as mod
        return mod


def default_tools_dir(script_path: Path | None = None) -> Path:
    here = (Path(script_path) if script_path is not None else Path(__file__)).resolve().parent
    candidates = [
        here / "tools",
        *( [here.parents[1] / "terminal" / "tools"] if len(here.parents) >= 2 else [] ),
        here.parent / "tools",
    ]
    for cand in candidates:
        if cand.is_dir() and (cand / "qwen4_split_gguf.py").is_file():
            return cand
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[-1]


def default_data_dir(tools_dir: Path, script_path: Path | None = None) -> Path:
    here = (Path(script_path) if script_path is not None else Path(__file__)).resolve().parent
    candidates = (
        tools_dir.parent / "data",
        here.parents[1] / "terminal" / "data" if len(here.parents) >= 2 else here / "data",
        here / "data",
        here.parent / "data",
    )
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


def is_safe_relative_posix_path(value: Any) -> bool:
    """Return True iff `value` is a clean, relative POSIX path with no traversal or drive prefix."""
    if not isinstance(value, str) or not value or value.strip() != value:
        return False
    if "\\" in value:
        return False
    if value.startswith("/") or value.startswith("~"):
        return False
    if len(value) >= 2 and value[1] == ":" and value[0].isalpha():
        return False
    if posixpath.isabs(value) or ntpath.isabs(value):
        return False
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    return True


def looks_like_absolute_path(value: str) -> bool:
    """Heuristic check for any OS absolute path embedded in manifest metadata."""
    if not value:
        return False
    if value.startswith("/") or value.startswith("\\\\") or value.startswith("~/") or value.startswith("~\\"):
        return True
    if _WIN_ABS_RE.match(value):
        return True
    return False


def _find_absolute_paths(obj: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            loc = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(k, str) and looks_like_absolute_path(k):
                found.append(f"key {loc!r}")
            found.extend(_find_absolute_paths(v, loc))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(_find_absolute_paths(item, f"{prefix}[{idx}]"))
    elif isinstance(obj, str):
        if looks_like_absolute_path(obj):
            found.append(f"{prefix}={obj!r}")
    return found


def format_cmd(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in cmd)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(SHA256_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonicalize_quant(value: str | None) -> str | None:
    """Return canonical known Qwen4 quant spelling (case-insensitive) or stripped value."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    low = stripped.lower()
    for quant in KNOWN_QUANTS:
        if quant.lower() == low:
            return quant
    return stripped


def infer_quant(shard1_name: str) -> str | None:
    """Infer a canonical Qwen4 quant tag (e.g. `UD-Q4_K_XL`, `GSQ-RCO-IQ2_S`) from shard 1's filename."""
    low = shard1_name.lower()
    for quant in sorted(KNOWN_QUANTS, key=len, reverse=True):
        if quant.lower() in low:
            return quant
    stem = Path(shard1_name).stem
    stem = _SHARD_ANY_RE.sub("", stem)
    stripped = re.sub(r"^qwen4-35b-a3b[-_]", "", stem, flags=re.IGNORECASE)
    if stripped and stripped.lower() != stem.lower():
        return canonicalize_quant(stripped)
    return None


def infer_model_name(shard1_name: str, quant: str | None) -> str:
    """Derive a safe default `model_name` that does not collide with `.strata` tier names."""
    if quant:
        cand = f"qwen4-35b-a3b-{quant.lower()}"
    else:
        stem = _SHARD_ANY_RE.sub("", Path(shard1_name).stem).strip("-_ ")
        cand = re.sub(r"[^a-zA-Z0-9._-]+", "-", stem).lower() or "qwen4-35b-a3b-gguf"
    if cand.lower() in QWEN4_RESERVED_STRATA_NAMES:
        return "qwen4-35b-a3b-gguf"
    return cand


def detect_ple_gguf(shard1: Path, explicit: str | Path | None = None) -> Path:
    """Locate the shard 2 / PLE GGUF explicitly or beside `shard1`."""
    if explicit is not None:
        ple = Path(explicit).resolve()
        if not ple.is_file():
            raise PrepareError(f"--ple-gguf file does not exist: {ple}")
        return ple

    parent = shard1.parent
    shard1_resolved = shard1.resolve()

    # 1. Exact matching pair: <prefix>-00001-of-00002.gguf -> <prefix>-00002-of-00002.gguf
    m = _SHARD1_RE.match(shard1.name)
    if m:
        exact_name = f"{m.group('stem')}-00002-of-00002{m.group('ext')}"
        exact_cand = parent / exact_name
        if exact_cand.is_file():
            return exact_cand.resolve()
        # Case-insensitive fallback on case-sensitive filesystems
        low_exact = exact_name.lower()
        for entry in sorted(parent.iterdir()):
            if entry.is_file() and entry.name.lower() == low_exact:
                return entry.resolve()

    # 2. Single shared *-00002-of-00002.gguf beside shard 1 (e.g. GSQ-RCO sharing Unsloth's shard 2)
    shard2_matches = [
        entry.resolve()
        for entry in sorted(parent.iterdir())
        if entry.is_file()
        and entry.resolve() != shard1_resolved
        and _SHARD2_RE.search(entry.name)
    ]
    if len(shard2_matches) == 1:
        return shard2_matches[0]
    if len(shard2_matches) > 1:
        names = ", ".join(p.name for p in shard2_matches)
        raise PrepareError(
            f"Multiple shard-2 GGUF candidates found beside {shard1.name} ({names}); "
            f"pass --ple-gguf PATH explicitly"
        )

    # 3. Single PLE/n-gram GGUF beside shard 1 (e.g. Qwen4-35B-A3B-ngram-Q8_0.gguf or ple.gguf)
    ple_matches = []
    for entry in sorted(parent.iterdir()):
        if not entry.is_file() or entry.suffix.lower() != ".gguf":
            continue
        if entry.resolve() == shard1_resolved:
            continue
        low = entry.name.lower()
        if low.startswith("trunk40") or low.startswith("mmproj") or low.startswith("mtp"):
            continue
        if "ple" in low or "ngram" in low:
            ple_matches.append(entry.resolve())
    if len(ple_matches) == 1:
        return ple_matches[0]
    if len(ple_matches) > 1:
        names = ", ".join(p.name for p in ple_matches)
        raise PrepareError(
            f"Multiple PLE/n-gram GGUF candidates found beside {shard1.name} ({names}); "
            f"pass --ple-gguf PATH explicitly"
        )

    raise PrepareError(
        f"Could not auto-detect shard 2 / PLE GGUF beside {shard1}. "
        f"Pass --ple-gguf PATH explicitly."
    )


def _check_out_dir_writable(out_dir: Path, *, force: bool) -> None:
    if out_dir.exists():
        if not out_dir.is_dir():
            raise PrepareError(f"--out path exists and is not a directory: {out_dir}")
        if any(out_dir.iterdir()) and not force:
            raise PrepareError(
                f"--out directory already exists and is not empty: {out_dir}. "
                f"Pass --force to overwrite an existing bundle."
            )


def _resolve_tool(tools_dir: Path, filename: str) -> Path:
    path = tools_dir / filename
    if not path.is_file():
        raise PrepareError(f"Required Strata tool script not found: {path}")
    return path


def build_prepare_plan(
    args: argparse.Namespace,
    *,
    python_exe: str | None = None,
    script_path: Path | None = None,
) -> PreparePlan:
    """Validate arguments and build the deterministic preparation plan."""
    if not args.gguf:
        raise PrepareError("--gguf PATH is required (or pass --verify DIR)")
    if not args.out:
        raise PrepareError("--out DIR is required (or pass --verify DIR)")

    shard1 = Path(args.gguf).resolve()
    if not shard1.is_file():
        raise PrepareError(f"--gguf file does not exist: {shard1}")

    out_dir = Path(args.out).resolve()
    _check_out_dir_writable(out_dir, force=bool(args.force))

    tools_dir = Path(args.tools_dir).resolve() if args.tools_dir else default_tools_dir(script_path)
    if not tools_dir.is_dir():
        raise PrepareError(f"Tools directory does not exist: {tools_dir}")

    ple_src = detect_ple_gguf(shard1, args.ple_gguf)
    ple_mode = "link" if args.link_ple else "copy"

    mtp_source: str | None = None
    mtp_src_path: Path | None = None
    mtp_experts: str | None = None
    mtp_spec: int | None = None
    draft_vocab: str | None = None
    draft_vocab_src: Path | None = None

    if args.mtp_gguf:
        mtp_src_path = Path(args.mtp_gguf).resolve()
        if not mtp_src_path.is_file():
            raise PrepareError(f"--mtp-gguf file does not exist: {mtp_src_path}")
        mtp_source = "gguf"
        mtp_experts = args.mtp_experts or DEFAULT_MTP_EXPERTS_GGUF
    elif args.mtp_from_shard1:
        mtp_src_path = shard1
        mtp_source = "shard1"
        mtp_experts = args.mtp_experts or DEFAULT_MTP_EXPERTS_SHARD1
    elif args.mtp_experts is not None:
        raise PrepareError("--mtp-experts requires either --mtp-gguf PATH or --mtp-from-shard1")

    if mtp_source is not None:
        spec_val = DEFAULT_MTP_SPEC if args.mtp_spec is None else int(args.mtp_spec)
        if spec_val < 2:
            raise PrepareError(f"--mtp-spec must be >= 2, got {spec_val}")
        mtp_spec = spec_val
        draft_vocab = (args.draft_vocab or DEFAULT_DRAFT_VOCAB).strip().lower()
        if draft_vocab != "none":
            vocab_filename = DRAFT_VOCABS.get(draft_vocab)
            if vocab_filename is None:
                raise PrepareError(f"Unsupported --draft-vocab {draft_vocab!r}")
            data_dir = default_data_dir(tools_dir, script_path=script_path)
            draft_vocab_src = (data_dir / vocab_filename).resolve()
            if not draft_vocab_src.is_file():
                raise PrepareError(
                    f"Required draft vocabulary file for --draft-vocab {draft_vocab!r} not found: {draft_vocab_src}"
                )
    elif args.mtp_spec is not None:
        raise PrepareError("--mtp-spec requires either --mtp-gguf PATH or --mtp-from-shard1")

    mmproj_src: Path | None = None
    if args.mmproj:
        mmproj_src = Path(args.mmproj).resolve()
        if not mmproj_src.is_file():
            raise PrepareError(f"--mmproj file does not exist: {mmproj_src}")
        if mmproj_src.name.lower() in {n.lower() for n in RESERVED_BUNDLE_FILENAMES}:
            raise PrepareError(f"--mmproj filename collides with reserved bundle entry: {mmproj_src.name}")

    # Guard against --out overwriting any source input file in place.
    trunk_out = (out_dir / TRUNK_FILENAME).resolve()
    ple_out = (out_dir / PLE_FILENAME).resolve()
    profile_out = (out_dir / PROFILE_FILENAME).resolve()
    source_inputs: list[tuple[str, Path]] = [("--gguf", shard1), ("PLE GGUF", ple_src)]
    if mtp_src_path is not None and mtp_src_path != shard1:
        source_inputs.append(("--mtp-gguf", mtp_src_path))
    if mmproj_src is not None:
        source_inputs.append(("--mmproj", mmproj_src))
    managed_file_targets: list[tuple[str, Path]] = [
        (TRUNK_FILENAME, trunk_out),
        (PLE_FILENAME, ple_out),
        (PROFILE_FILENAME, profile_out),
    ]
    if mmproj_src is not None:
        managed_file_targets.append((mmproj_src.name, (out_dir / mmproj_src.name).resolve()))
    for target_name, target_path in managed_file_targets:
        for src_label, src_path in source_inputs:
            if target_path == src_path:
                raise PrepareError(
                    f"--out/{target_name} collides with input {src_label} ({src_path}); "
                    f"choose a separate --out directory"
                )

    quant = canonicalize_quant(args.quant) if (args.quant and args.quant.strip()) else infer_quant(shard1.name)
    if args.model_name and args.model_name.strip():
        model_name = args.model_name.strip()
        if model_name.lower() in QWEN4_RESERVED_STRATA_NAMES:
            raise PrepareError(
                f"--model-name {model_name!r} collides with a reserved .strata tier name; "
                f"choose a GGUF-specific name such as 'qwen4-35b-a3b-gguf'"
            )
    else:
        model_name = infer_model_name(shard1.name, quant)

    run_env = dict(_QUANT_RUN_ENV_UPPER.get((quant or "").upper(), {}))

    py = python_exe or sys.executable
    split_tool = _resolve_tool(tools_dir, "qwen4_split_gguf.py")
    pack_tool = _resolve_tool(tools_dir, "iq_pack.py")
    profile_tool = _resolve_tool(tools_dir, "qwen4_neutral_profile.py")
    mtp_tool = _resolve_tool(tools_dir, "qwen4_mtp_rt.py") if mtp_source is not None else None

    pack_out = out_dir / PACK_DIRNAME

    split_cmd = [py, str(split_tool), "--gguf", str(shard1), "--out", str(trunk_out)]
    if args.iq1s_as_iq1m:
        split_cmd.append("--iq1s-as-iq1m")

    pack_cmd = [py, str(pack_tool), "--gguf", str(trunk_out), "--out", str(pack_out)]
    if args.compat_bf16:
        pack_cmd.append("--compat-bf16")

    profile_cmd = [py, str(profile_tool), str(profile_out)]

    mtp_cmd: list[str] | None = None
    if mtp_tool is not None and mtp_src_path is not None and mtp_experts is not None:
        mtp_cmd = [
            py,
            str(mtp_tool),
            "--gguf",
            str(mtp_src_path),
            "--out",
            str(out_dir / MTP_DIRNAME),
            "--experts",
            mtp_experts,
        ]

    return PreparePlan(
        shard1=shard1,
        ple_src=ple_src,
        ple_mode=ple_mode,
        out_dir=out_dir,
        tools_dir=tools_dir,
        compat_bf16=bool(args.compat_bf16),
        iq1s_as_iq1m=bool(args.iq1s_as_iq1m),
        mtp_source=mtp_source,
        mtp_src_path=mtp_src_path,
        mtp_experts=mtp_experts,
        mtp_spec=mtp_spec,
        draft_vocab=draft_vocab,
        draft_vocab_src=draft_vocab_src,
        mmproj_src=mmproj_src,
        quant=quant,
        model_name=model_name,
        run_env=run_env,
        compute_sha256=bool(args.sha256),
        force=bool(args.force),
        split_cmd=split_cmd,
        pack_cmd=pack_cmd,
        profile_cmd=profile_cmd,
        mtp_cmd=mtp_cmd,
    )


def print_plan(plan: PreparePlan, *, out=None) -> None:
    stdout = sys.stdout if out is None else out
    print(f"[prepare_qwen4_gguf] dry-run plan for {plan.out_dir}", file=stdout)
    print(f"  model_name : {plan.model_name}", file=stdout)
    if plan.quant:
        print(f"  quant      : {plan.quant}", file=stdout)
    print(f"  sha256     : {'on' if plan.compute_sha256 else 'off'}", file=stdout)
    if plan.force and plan.out_dir.is_dir() and any(plan.out_dir.iterdir()):
        print(f"  overwrite  : yes (--force)", file=stdout)

    step = 1
    print(f"  [{step}] split trunk40.gguf: {format_cmd(plan.split_cmd)}", file=stdout)
    step += 1
    print(f"  [{step}] {plan.ple_mode} PLE GGUF: {plan.ple_src} -> {plan.ple_out}", file=stdout)
    step += 1
    print(f"  [{step}] build native pack + tokenizer: {format_cmd(plan.pack_cmd)}", file=stdout)
    step += 1
    print(f"  [{step}] write neutral 40x256 profile: {format_cmd(plan.profile_cmd)}", file=stdout)
    step += 1
    if plan.mtp_cmd is not None:
        print(f"  [{step}] build MTP runtime ({plan.mtp_source}, experts={plan.mtp_experts}): {format_cmd(plan.mtp_cmd)}", file=stdout)
        step += 1
        if plan.draft_vocab_src is not None and plan.mtp_out is not None:
            print(
                f"  [{step}] copy draft vocab ({plan.draft_vocab}): {plan.draft_vocab_src} -> {plan.mtp_out / DRAFT_VOCAB_FILENAME}",
                file=stdout,
            )
            step += 1
    if plan.mmproj_src is not None and plan.mmproj_out is not None:
        print(f"  [{step}] copy mmproj: {plan.mmproj_src} -> {plan.mmproj_out}", file=stdout)
        step += 1
    print(f"  [{step}] write manifest: {plan.out_dir / BUNDLE_MANIFEST_NAME}", file=stdout)


def _clean_existing_managed_artifacts(plan: PreparePlan) -> None:
    """Remove previously prepared bundle outputs when `--force` is active, without touching source inputs."""
    old_manifest_path = plan.out_dir / BUNDLE_MANIFEST_NAME
    old_mmproj: Path | None = None
    if old_manifest_path.is_file():
        try:
            old_data = json.loads(old_manifest_path.read_text(encoding="utf-8-sig"))
            if isinstance(old_data, dict):
                mm = old_data.get("mmproj")
                if is_safe_relative_posix_path(mm):
                    old_mmproj = plan.out_dir / mm
        except (OSError, ValueError):
            pass

    protected = {plan.shard1.resolve(), plan.ple_src.resolve()}
    if plan.mtp_src_path is not None:
        protected.add(plan.mtp_src_path.resolve())
    if plan.mmproj_src is not None:
        protected.add(plan.mmproj_src.resolve())

    for file_target in (old_manifest_path, plan.trunk_out, plan.ple_out, plan.profile_out, old_mmproj, plan.mmproj_out):
        if file_target is None or not (file_target.exists() or file_target.is_symlink()):
            continue
        if not file_target.is_symlink() and file_target.resolve() in protected:
            continue
        if file_target.is_file() or file_target.is_symlink():
            file_target.unlink()

    for dir_target in (plan.pack_out, plan.out_dir / MTP_DIRNAME):
        if dir_target.is_dir():
            shutil.rmtree(dir_target)


def _place_file(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        if not dst.is_symlink() and dst.resolve() == src.resolve():
            return
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copyfile(src, dst)
        return
    if mode == "link":
        try:
            os.link(src, dst)
            return
        except OSError as link_exc:
            try:
                os.symlink(src, dst)
                return
            except OSError as sym_exc:
                raise PrepareError(
                    f"Failed to hardlink ({link_exc}) or symlink ({sym_exc}) {src} -> {dst}; "
                    f"use --copy-ple instead"
                ) from sym_exc
    raise PrepareError(f"Unsupported file placement mode: {mode!r}")


def _sanitize_compat_bf16_json(pack_dir: Path) -> None:
    """Replace host-specific absolute `"source"` in `pack/compat-bf16.json` with relative `"trunk40.gguf"`."""
    compat_path = pack_dir / "compat-bf16.json"
    if not compat_path.is_file():
        return
    try:
        data = json.loads(compat_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return
    if not isinstance(data, dict) or data.get("source") == TRUNK_FILENAME:
        return
    data["source"] = TRUNK_FILENAME
    tmp = compat_path.with_name(compat_path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(compat_path)


def _run_step(cmd: list[str], runner: Callable[..., Any], label: str, *, out=None) -> None:
    stdout = sys.stdout if out is None else out
    print(f"[prepare_qwen4_gguf] {label}: {format_cmd(cmd)}", file=stdout, flush=True)
    res = runner(cmd, check=False)
    rc = 0 if res is None else int(getattr(res, "returncode", 0))
    if rc != 0:
        raise PrepareError(f"{label} failed (exit {rc}): {format_cmd(cmd)}")


def _collect_bundle_files(plan: PreparePlan) -> dict[str, dict[str, Any]]:
    """Collect sizes (and optional SHA-256) strictly for managed bundle artifacts."""
    bundle_dir = plan.out_dir
    entries: dict[str, dict[str, Any]] = {}
    all_paths: list[tuple[str, Path]] = []

    managed_files: list[Path] = [plan.trunk_out, plan.ple_out, plan.profile_out]
    if plan.mmproj_out is not None:
        managed_files.append(plan.mmproj_out)
    for full in managed_files:
        if full.is_file():
            all_paths.append((full.relative_to(bundle_dir).as_posix(), full))

    managed_dirs: list[Path] = [plan.pack_out]
    if plan.mtp_out is not None:
        managed_dirs.append(plan.mtp_out)
    for mdir in managed_dirs:
        if not mdir.is_dir():
            continue
        for root, dirs, files in os.walk(mdir):
            dirs.sort()
            files.sort()
            root_path = Path(root)
            for fname in files:
                if fname.endswith(".tmp"):
                    continue
                full = root_path / fname
                rel = full.relative_to(bundle_dir).as_posix()
                all_paths.append((rel, full))

    for rel, full in sorted(all_paths, key=lambda item: item[0]):
        if not is_safe_relative_posix_path(rel):
            raise PrepareError(f"Unsafe relative path encountered inside bundle: {rel!r}")
        entry: dict[str, Any] = {"size": full.stat().st_size}
        if plan.compute_sha256:
            entry["sha256"] = sha256_file(full)
        entries[rel] = entry
    return entries


def build_manifest(plan: PreparePlan) -> dict[str, Any]:
    """Construct the `qwen4-bundle.json` manifest dictionary with strictly relative POSIX paths."""
    files_table = _collect_bundle_files(plan)

    source_meta: dict[str, str | None] = {
        "shard1": plan.shard1.name,
        "ple_gguf": plan.ple_src.name,
        "mtp": plan.mtp_src_path.name if plan.mtp_src_path is not None else None,
        "mmproj": plan.mmproj_src.name if plan.mmproj_src is not None else None,
    }

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "family": QWEN4_FAMILY,
        "arch": QWEN4_ARCH,
        "geometry": QWEN4_GEOMETRY,
        "model_name": plan.model_name,
        "quant": plan.quant,
        "source": source_meta,
        "trunk": TRUNK_FILENAME,
        "ple_gguf": PLE_FILENAME,
        "pack": PACK_DIRNAME,
        "tokenizer": TOKENIZER_RELPATH,
        "expert_profile": PROFILE_FILENAME,
    }
    if plan.mtp_source is not None:
        manifest["mtp_rt"] = MTP_DIRNAME
        manifest["mtp_spec"] = plan.mtp_spec or DEFAULT_MTP_SPEC
    if plan.mmproj_src is not None:
        manifest["mmproj"] = plan.mmproj_src.name
    if plan.run_env:
        manifest["env"] = dict(plan.run_env)

    manifest["prepare_options"] = {
        "compat_bf16": plan.compat_bf16,
        "iq1s_as_iq1m": plan.iq1s_as_iq1m,
        "ple_mode": plan.ple_mode,
        "mtp_source": plan.mtp_source,
        "mtp_experts": plan.mtp_experts,
        "draft_vocab": plan.draft_vocab,
        "sha256": plan.compute_sha256,
    }
    manifest["files"] = files_table
    return manifest


def execute_plan(
    plan: PreparePlan,
    *,
    runner: Callable[..., Any] = subprocess.run,
    out=None,
) -> dict[str, Any]:
    """Execute a `PreparePlan` and write `qwen4-bundle.json`, rolling back partial outputs on error."""
    stdout = sys.stdout if out is None else out
    created_out_dir = not plan.out_dir.exists()
    manifest_path = plan.out_dir / BUNDLE_MANIFEST_NAME
    manifest_tmp = plan.out_dir / (BUNDLE_MANIFEST_NAME + ".tmp")

    written_files: list[Path] = []
    written_dirs: list[Path] = []

    try:
        plan.out_dir.mkdir(parents=True, exist_ok=True)
        if plan.force:
            _clean_existing_managed_artifacts(plan)

        written_files.append(plan.trunk_out)
        _run_step(plan.split_cmd, runner, "splitting trunk40.gguf", out=stdout)
        if not plan.trunk_out.is_file():
            raise PrepareError(f"Expected trunk GGUF was not created: {plan.trunk_out}")

        print(f"[prepare_qwen4_gguf] placing PLE GGUF ({plan.ple_mode}): {plan.ple_src.name} -> {plan.ple_out.name}", file=stdout, flush=True)
        written_files.append(plan.ple_out)
        _place_file(plan.ple_src, plan.ple_out, plan.ple_mode)

        written_dirs.append(plan.pack_out)
        _run_step(plan.pack_cmd, runner, "building native pack + tokenizer", out=stdout)
        if not (plan.pack_out / "native_experts.txt").is_file():
            raise PrepareError(f"Pack did not complete (missing {plan.pack_out / 'native_experts.txt'})")
        _sanitize_compat_bf16_json(plan.pack_out)

        written_files.append(plan.profile_out)
        _run_step(plan.profile_cmd, runner, "writing neutral 40x256 expert profile", out=stdout)
        if not plan.profile_out.is_file():
            raise PrepareError(f"Expected expert profile was not created: {plan.profile_out}")

        if plan.mtp_cmd is not None and plan.mtp_out is not None:
            written_dirs.append(plan.mtp_out)
            _run_step(plan.mtp_cmd, runner, f"building MTP runtime ({plan.mtp_source})", out=stdout)
            missing_mtp = [name for name in REQUIRED_MTP_FILES if not (plan.mtp_out / name).is_file()]
            if missing_mtp:
                raise PrepareError(
                    f"MTP runtime did not complete inside {plan.mtp_out} (missing: {', '.join(missing_mtp)})"
                )
            if plan.draft_vocab_src is not None:
                draft_vocab_dst = plan.mtp_out / DRAFT_VOCAB_FILENAME
                print(
                    f"[prepare_qwen4_gguf] copying draft vocab ({plan.draft_vocab}): "
                    f"{plan.draft_vocab_src.name} -> {MTP_DIRNAME}/{DRAFT_VOCAB_FILENAME}",
                    file=stdout,
                    flush=True,
                )
                _place_file(plan.draft_vocab_src, draft_vocab_dst, "copy")
                if not draft_vocab_dst.is_file():
                    raise PrepareError(f"Expected draft vocab was not copied: {draft_vocab_dst}")

        if plan.mmproj_src is not None and plan.mmproj_out is not None:
            print(f"[prepare_qwen4_gguf] copying mmproj: {plan.mmproj_src.name} -> {plan.mmproj_out.name}", file=stdout, flush=True)
            written_files.append(plan.mmproj_out)
            _place_file(plan.mmproj_src, plan.mmproj_out, "copy")

        print(
            f"[prepare_qwen4_gguf] writing {BUNDLE_MANIFEST_NAME}"
            + (" (computing SHA-256 digests...)" if plan.compute_sha256 else " (without SHA-256)"),
            file=stdout,
            flush=True,
        )
        manifest = build_manifest(plan)
        written_files.extend([manifest_tmp, manifest_path])
        manifest_tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        manifest_tmp.replace(manifest_path)

        print(f"[prepare_qwen4_gguf] ready: {plan.out_dir}", file=stdout, flush=True)
        return manifest
    except BaseException:
        if created_out_dir:
            shutil.rmtree(plan.out_dir, ignore_errors=True)
        else:
            for fpath in (*written_files, manifest_tmp, manifest_path):
                try:
                    if fpath.is_file() or fpath.is_symlink():
                        fpath.unlink(missing_ok=True)
                except OSError:
                    pass
            for dpath in written_dirs:
                shutil.rmtree(dpath, ignore_errors=True)
        raise


def verify_bundle(
    bundle_dir: str | Path,
    *,
    check_sha256: bool = True,
    out=None,
) -> tuple[bool, list[str]]:
    """Verify an existing Qwen4 bundle directory. Returns `(ok, errors)`."""
    stdout = sys.stdout if out is None else out
    errors: list[str] = []
    root = Path(bundle_dir).resolve()

    if not root.exists():
        return False, [f"Bundle directory does not exist: {root}"]
    if not root.is_dir():
        return False, [f"Bundle path is not a directory: {root}"]

    manifest_path = root / BUNDLE_MANIFEST_NAME
    if not manifest_path.is_file():
        return False, [f"Missing manifest file: {manifest_path}"]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        return False, [f"Failed to parse {manifest_path}: {exc}"]

    if not isinstance(manifest, dict):
        return False, [f"Invalid {manifest_path}: expected JSON object"]

    # 1. Schema & metadata checks
    schema_version = manifest.get("schema_version")
    if type(schema_version) is not int or schema_version < 1:
        errors.append(f"Invalid or missing schema_version: {schema_version!r} (expected integer >= 1)")

    if manifest.get("family") != QWEN4_FAMILY:
        errors.append(f"Invalid manifest family: {manifest.get('family')!r} (expected {QWEN4_FAMILY!r})")

    model_name = manifest.get("model_name")
    if not isinstance(model_name, str) or not model_name.strip():
        errors.append("Missing or empty manifest model_name")
    elif model_name.strip().lower() in QWEN4_RESERVED_STRATA_NAMES:
        errors.append(f"Manifest model_name {model_name!r} collides with a reserved .strata tier name")

    if "mtp_spec" in manifest and manifest["mtp_spec"] is not None:
        mtp_spec = manifest["mtp_spec"]
        if type(mtp_spec) is not int or mtp_spec < 2:
            errors.append(f"Invalid manifest mtp_spec: {mtp_spec!r} (expected integer >= 2)")

    if "env" in manifest and manifest["env"] is not None:
        env_obj = manifest["env"]
        if not isinstance(env_obj, dict):
            errors.append(f"Invalid manifest env: expected JSON object of str->str, got {type(env_obj).__name__}")
        else:
            for ek, ev in env_obj.items():
                if not isinstance(ek, str) or not ek.strip() or not isinstance(ev, str):
                    errors.append(f"Invalid manifest env entry {ek!r}: {ev!r} (expected non-empty str key and str value)")

    # 2. Absolute path scan across the entire manifest
    abs_hits = _find_absolute_paths(manifest)
    for hit in abs_hits:
        errors.append(f"Absolute path forbidden in {BUNDLE_MANIFEST_NAME}: {hit}")

    # Validate source basenames if present
    source = manifest.get("source")
    if source is not None:
        if not isinstance(source, dict):
            errors.append("Invalid manifest source field: expected object")
        else:
            for sk, sv in source.items():
                if sv is None:
                    continue
                if not isinstance(sv, str) or "/" in sv or "\\" in sv or ":" in sv:
                    errors.append(f"Manifest source.{sk} must be a plain filename, got {sv!r}")

    # 3. Validate required and optional relative POSIX path fields
    required_path_fields = ("trunk", "ple_gguf", "pack", "tokenizer", "expert_profile")
    optional_path_fields = ("mtp_rt", "mmproj")
    resolved: dict[str, Path] = {}

    for field in required_path_fields:
        val = manifest.get(field)
        if not is_safe_relative_posix_path(val):
            errors.append(f"Manifest {field!r} must be a safe relative POSIX path, got {val!r}")
        else:
            resolved[field] = root / val

    for field in optional_path_fields:
        if field in manifest and manifest[field] is not None:
            val = manifest[field]
            if not is_safe_relative_posix_path(val):
                errors.append(f"Manifest {field!r} must be a safe relative POSIX path, got {val!r}")
            else:
                resolved[field] = root / val

    # 4. Verify referenced artifacts exist on disk
    expected_file_rels: list[str] = []

    if "trunk" in resolved:
        trunk_p = resolved["trunk"]
        if not trunk_p.is_file():
            errors.append(f"Missing trunk GGUF: {manifest['trunk']}")
        else:
            expected_file_rels.append(manifest["trunk"])
            try:
                with trunk_p.open("rb") as fh:
                    if fh.read(4) != b"GGUF":
                        errors.append(f"Trunk file does not start with GGUF magic: {manifest['trunk']}")
            except OSError as exc:
                errors.append(f"Unreadable trunk GGUF {manifest['trunk']}: {exc}")

    if "ple_gguf" in resolved:
        if not resolved["ple_gguf"].is_file():
            errors.append(f"Missing PLE GGUF: {manifest['ple_gguf']}")
        else:
            expected_file_rels.append(manifest["ple_gguf"])

    if "expert_profile" in resolved:
        if not resolved["expert_profile"].is_file():
            errors.append(f"Missing expert profile: {manifest['expert_profile']}")
        else:
            expected_file_rels.append(manifest["expert_profile"])

    if "pack" in resolved:
        pack_p = resolved["pack"]
        if not pack_p.is_dir():
            errors.append(f"Missing pack directory: {manifest['pack']}")
        else:
            for req_name in ("index.txt", "dense.bin", "native_experts.txt"):
                req_file = pack_p / req_name
                rel = f"{manifest['pack']}/{req_name}"
                if not req_file.is_file():
                    errors.append(f"Missing required pack file: {rel}")
                else:
                    expected_file_rels.append(rel)
            compat_path = pack_p / "compat-bf16.json"
            if compat_path.is_file():
                try:
                    compat_data = json.loads(compat_path.read_text(encoding="utf-8-sig"))
                except (OSError, ValueError) as exc:
                    errors.append(f"Failed to parse {manifest['pack']}/compat-bf16.json: {exc}")
                else:
                    if isinstance(compat_data, dict) and "source" in compat_data and compat_data["source"] is not None:
                        compat_src = compat_data["source"]
                        if (
                            not isinstance(compat_src, str)
                            or looks_like_absolute_path(compat_src)
                            or not is_safe_relative_posix_path(compat_src)
                        ):
                            errors.append(
                                f"{manifest['pack']}/compat-bf16.json has unsafe or absolute source path: {compat_src!r}"
                            )

    if "tokenizer" in resolved:
        tok_p = resolved["tokenizer"]
        if not tok_p.is_dir():
            errors.append(f"Missing tokenizer directory: {manifest['tokenizer']}")
        else:
            vocab = tok_p / "vocab.json"
            rel = f"{manifest['tokenizer']}/vocab.json"
            if not vocab.is_file():
                errors.append(f"Missing tokenizer vocab.json: {rel}")
            else:
                expected_file_rels.append(rel)

    if "mtp_rt" in resolved:
        mtp_p = resolved["mtp_rt"]
        if not mtp_p.is_dir():
            errors.append(f"Missing MTP runtime directory: {manifest['mtp_rt']}")
        else:
            for req_name in REQUIRED_MTP_FILES:
                req_file = mtp_p / req_name
                rel = f"{manifest['mtp_rt']}/{req_name}"
                if not req_file.is_file():
                    errors.append(f"Missing required MTP runtime file: {rel}")
                else:
                    expected_file_rels.append(rel)
            prep_opts = manifest.get("prepare_options")
            if isinstance(prep_opts, dict) and prep_opts.get("draft_vocab") not in (None, "none"):
                dv_file = mtp_p / DRAFT_VOCAB_FILENAME
                dv_rel = f"{manifest['mtp_rt']}/{DRAFT_VOCAB_FILENAME}"
                if not dv_file.is_file():
                    errors.append(f"Missing required MTP draft vocabulary file: {dv_rel}")
                else:
                    expected_file_rels.append(dv_rel)

    if "mmproj" in resolved:
        if not resolved["mmproj"].is_file():
            errors.append(f"Missing mmproj file: {manifest['mmproj']}")
        else:
            expected_file_rels.append(manifest["mmproj"])

    # 5. Validate `files` inventory, sizes, and optional SHA-256 digests
    files_obj = manifest.get("files")
    checked_hashes = 0
    if not isinstance(files_obj, dict) or not files_obj:
        errors.append("Manifest 'files' must be a non-empty JSON object mapping relative paths to file metadata")
    else:
        for rel in expected_file_rels:
            if rel not in files_obj:
                errors.append(f"Required bundle file missing from manifest 'files' table: {rel}")

        for rel, meta in files_obj.items():
            if not is_safe_relative_posix_path(rel):
                errors.append(f"Manifest files entry key is not a safe relative POSIX path: {rel!r}")
                continue
            if not isinstance(meta, dict):
                errors.append(f"Manifest files[{rel!r}] must be a JSON object")
                continue
            fpath = root / rel
            if not fpath.is_file():
                errors.append(f"Manifest file does not exist: {rel}")
                continue
            expected_size = meta.get("size")
            if type(expected_size) is not int or expected_size < 0:
                errors.append(f"Manifest files[{rel!r}].size must be a non-negative integer, got {expected_size!r}")
            else:
                actual_size = fpath.stat().st_size
                if actual_size != expected_size:
                    errors.append(f"Size mismatch for {rel}: manifest={expected_size}, actual={actual_size}")

            if "sha256" in meta and meta["sha256"] is not None:
                expected_sha = meta["sha256"]
                if not isinstance(expected_sha, str) or not _SHA256_HEX_RE.match(expected_sha):
                    errors.append(f"Invalid SHA-256 hex digest in manifest for {rel}: {expected_sha!r}")
                elif check_sha256:
                    actual_sha = sha256_file(fpath)
                    checked_hashes += 1
                    if actual_sha != expected_sha:
                        errors.append(f"SHA-256 mismatch for {rel}: manifest={expected_sha}, actual={actual_sha}")

    # 6. Verify compatibility with tools/junie/strata_server.py
    if not errors:
        try:
            strata_server = _import_strata_server()
            layout = strata_server.resolve_layout(script_path=Path(strata_server.__file__))
            detected = strata_server.detect_family(root, "qwen4", server_root=layout.server_root)
            if detected.family != "qwen4":
                errors.append(f"strata_server.detect_family returned {detected.family!r}, expected 'qwen4'")
            else:
                srv_args = strata_server.build_parser().parse_args(["--model", str(root)])
                cfg = strata_server.build_qwen4_config(srv_args, detected, layout)
                if cfg.get("arch") != strata_server.QWEN4_ARCH:
                    errors.append(f"strata_server.build_qwen4_config returned unexpected arch {cfg.get('arch')!r}")
                if "mtp_rt" in resolved and cfg.get("qwen4_mtp") != str(resolved["mtp_rt"].resolve()):
                    errors.append(
                        f"strata_server.build_qwen4_config did not pick up manifest mtp_rt "
                        f"(got {cfg.get('qwen4_mtp')!r}, expected {str(resolved['mtp_rt'].resolve())!r})"
                    )
        except Exception as exc:
            errors.append(f"strata_server compatibility check failed: {exc}")

    if not errors:
        hash_note = f", {checked_hashes} SHA-256 verified" if check_sha256 and checked_hashes else (
            ", SHA-256 skipped" if not check_sha256 else ", no SHA-256 digests recorded"
        )
        print(
            f"[prepare_qwen4_gguf] OK: {root} (model={model_name}, files={len(files_obj)}{hash_note}, "
            f"strata_server.build_qwen4_config accepted)",
            file=stdout,
        )
        return True, []

    return False, errors


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="prepare_qwen4_gguf.py",
        description="Prepare or verify a self-contained Qwen4-35B-A3B GGUF bundle for Strata.",
    )
    ap.add_argument(
        "--verify",
        default=None,
        metavar="DIR",
        help="Verify an existing prepared Qwen4 bundle directory (manifest, files, optional SHA-256, strata_server check).",
    )
    ap.add_argument(
        "--gguf",
        default=None,
        metavar="PATH",
        help="Path to Qwen4-35B-A3B shard 1 GGUF (Unsloth UD-* or ISTA GSQ-RCO).",
    )
    ap.add_argument(
        "--out",
        default=None,
        metavar="DIR",
        help="Output directory for the prepared self-contained Qwen4 bundle.",
    )
    ap.add_argument(
        "--ple-gguf",
        default=None,
        metavar="PATH",
        help="Path to shard 2 / PLE n-gram GGUF (auto-detected beside --gguf when omitted).",
    )
    ple_group = ap.add_mutually_exclusive_group()
    ple_group.add_argument(
        "--copy-ple",
        action="store_true",
        help="Copy the PLE GGUF into <out>/ple.gguf (default; makes the bundle self-contained and publish-ready).",
    )
    ple_group.add_argument(
        "--link-ple",
        action="store_true",
        help="Hardlink (or symlink fallback) the PLE GGUF into <out>/ple.gguf instead of copying.",
    )

    mtp_group = ap.add_mutually_exclusive_group()
    mtp_group.add_argument(
        "--mtp-gguf",
        default=None,
        metavar="PATH",
        help="Optional standalone Qwen4 MTP GGUF (e.g. mtp-Qwen4-35B-A3B-Q8_0.gguf) to pack into <out>/mtp-rt/.",
    )
    mtp_group.add_argument(
        "--mtp-from-shard1",
        action="store_true",
        help="Optional: extract the in-file MTP block (blk.40) from --gguf shard 1 into <out>/mtp-rt/.",
    )
    ap.add_argument(
        "--mtp-experts",
        choices=MTP_EXPERTS_CHOICES,
        default=None,
        help="Routed-expert format for qwen4_mtp_rt.py (default: 'native' with --mtp-from-shard1, 'iq4_nl' with --mtp-gguf).",
    )
    ap.add_argument(
        "--mtp-spec",
        type=int,
        default=None,
        metavar="INT",
        help=f"Speculative draft count K recorded in qwen4-bundle.json when MTP is enabled (default: {DEFAULT_MTP_SPEC}).",
    )
    ap.add_argument(
        "--draft-vocab",
        choices=DRAFT_VOCAB_CHOICES,
        default=DEFAULT_DRAFT_VOCAB,
        help=(
            f"Draft-head token vocabulary subset copied to <out>/mtp-rt/{DRAFT_VOCAB_FILENAME} when MTP is enabled "
            f"(default: {DEFAULT_DRAFT_VOCAB!r}; pass 'none' to skip)."
        ),
    )
    ap.add_argument(
        "--mmproj",
        default=None,
        metavar="PATH",
        help="Optional vision projector GGUF (e.g. mmproj-BF16.gguf) to copy into <out>/.",
    )
    ap.add_argument(
        "--iq1s-as-iq1m",
        action="store_true",
        help="Pass --iq1s-as-iq1m to qwen4_split_gguf.py (writes IQ1_S routed experts as bit-exact IQ1_M).",
    )
    ap.add_argument(
        "--compat-bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pass --compat-bf16 to iq_pack.py (default: --compat-bf16; pass --no-compat-bf16 to omit).",
    )
    ap.add_argument(
        "--model-name",
        default=None,
        metavar="NAME",
        help="Override model_name written to qwen4-bundle.json.",
    )
    ap.add_argument(
        "--quant",
        default=None,
        metavar="NAME",
        help="Override quant label written to qwen4-bundle.json (auto-detected from --gguf name when omitted).",
    )
    ap.add_argument(
        "--sha256",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute SHA-256 digests in qwen4-bundle.json and check them in --verify (default: --sha256; use --no-sha256 for speed).",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting an existing non-empty --out directory.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned commands and file operations without executing or writing anything.",
    )
    ap.add_argument(
        "--tools-dir",
        default=None,
        metavar="DIR",
        help="Override path to terminal/tools directory containing Strata preparation scripts.",
    )
    return ap


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: Callable[..., Any] = subprocess.run,
    python_exe: str | None = None,
    script_path: Path | None = None,
) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)

    try:
        if args.verify:
            if args.gguf or args.out:
                raise PrepareError("--verify cannot be combined with --gguf or --out")
            ok, errors = verify_bundle(args.verify, check_sha256=bool(args.sha256))
            if not ok:
                for msg in errors:
                    print(f"[prepare_qwen4_gguf] verify failed: {msg}", file=sys.stderr)
                return 1
            return 0

        plan = build_prepare_plan(args, python_exe=python_exe, script_path=script_path)
        if args.dry_run:
            print_plan(plan)
            return 0

        execute_plan(plan, runner=runner)
        return 0
    except PrepareError as exc:
        print(f"[prepare_qwen4_gguf] error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
