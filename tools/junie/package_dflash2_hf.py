"""Download a DFlash2 drafter from Hugging Face and pack it into a verified Strata DF2P ``.pack`` file.

End-to-end ahead-of-time builder for Qwen4-35B-A3B / Qwen3.8-Flash-Next DFlash2 drafters
consumable by Strata and Junie Local:

    python tools/junie/package_dflash2_hf.py \\
        --hf https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2 \\
        --out-dir dist

    python tools/junie/package_dflash2_hf.py \\
        --hf incoai/Qwen4-35B-A3B-DFlash2 --format q4_0-selq4 \\
        --out dist/qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack

Requires only Python 3.10+ and ``numpy`` (CPU-only; no PyTorch, safetensors, GPU, or compiled
Strata binaries needed).
"""
from __future__ import annotations

import sys

if sys.platform == "win32":
    sys.modules["_wmi"] = None

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_HF_REPO = "incoai/Qwen4-35B-A3B-DFlash2"
DEFAULT_FORMAT = "q4_0-selq4"
FORMAT_CHOICES: tuple[str, ...] = ("q4_0-selq4", "q4_0", "q8_0")

HF_BASE_URL = "https://huggingface.co"
HF_API_BASE = "https://huggingface.co/api/models"
DOWNLOAD_CHUNK_BYTES = 1 << 22  # 4 MiB
PROGRESS_STEP_BYTES = 64 * 1024 * 1024  # Log every 64 MiB
SHA256_CHUNK_BYTES = 1 << 23  # 8 MiB

DF2P_MAGIC = b"DF2P"
DF2P_VERSION = 1
DF2P_INDEX_MAX = 4 << 20  # 4 MiB sanity bound
DF2P_REQUIRED_CFG_KEYS: tuple[str, ...] = ("hidden", "layers", "vocab", "taps", "block")
DF2P_SELECTOR_TENSORS: tuple[str, ...] = (
    "candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook",
)

PREFERRED_LICENSE_NAMES: tuple[str, ...] = (
    "LICENSE",
    "LICENSE.txt",
    "LICENSE.md",
)

_HF_URL_RE = re.compile(
    r"^https?://(?:www\.)?huggingface\.co/"
    r"(?P<owner>[^/?#]+)/(?P<repo>[^/?#]+)"
    r"(?:/(?:tree|blob)/(?P<revision>[^/?#]+)(?:/(?P<subpath>[^?#]*))?)?"
    r"/?$",
    re.IGNORECASE,
)
_SLUG_BAD_RE = re.compile(r"[^a-z0-9._-]+")


class PackageError(ValueError):
    """User-facing input, download, packing, verification, or packaging error."""


@dataclasses.dataclass(frozen=True)
class HFSpec:
    repo_id: str
    revision: str
    subpath: str | None


@dataclasses.dataclass(frozen=True)
class HFFile:
    path: str
    size: int | None
    sha256: str | None

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    def download_url(self, repo_id: str, revision: str) -> str:
        encoded_path = "/".join(urllib.parse.quote(part, safe="") for part in self.path.split("/"))
        encoded_rev = urllib.parse.quote(revision, safe="")
        return f"{HF_BASE_URL}/{repo_id}/resolve/{encoded_rev}/{encoded_path}?download=true"


@dataclasses.dataclass(frozen=True)
class ResolvedDFlash2Inputs:
    spec: HFSpec
    safetensors: HFFile
    config: HFFile
    license_file: HFFile | None
    pack_stem: str
    pack_name: str
    fmt: str


@dataclasses.dataclass(frozen=True)
class VerifiedPackInfo:
    version: int
    index_len: int
    file_size: int
    cfg: dict[str, str]
    tensor_count: int
    matrix_dtypes: frozenset[str]
    selector_dtypes: dict[str, str]


def _format_bytes(num_bytes: int | None) -> str:
    if num_bytes is None:
        return "unknown size"
    if num_bytes >= 1024**3:
        return f"{num_bytes / (1024**3):.2f} GiB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / (1024**2):.1f} MiB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KiB"
    return f"{num_bytes} B"


def _slugify(text: str) -> str:
    cleaned = _SLUG_BAD_RE.sub("-", text.strip().lower()).strip("-.")
    return cleaned or "dflash2"


def infer_pack_stem(repo_id: str, subpath: str | None = None) -> str:
    """Derive the canonical pack filename stem from ``owner/repo`` (and optional subpath).

    Examples:
        ``incoai/Qwen4-35B-A3B-DFlash2`` -> ``qwen4-35b-a3b-dflash2-incoai``
        ``RadixArk/Qwen4-35B-A3B-Dflash2`` -> ``qwen4-35b-a3b-dflash2-radixark``
    """
    parts = [p for p in repo_id.strip("/").split("/") if p]
    if len(parts) < 2:
        stem = _slugify(repo_id)
    else:
        owner = _slugify(parts[0])
        repo = _slugify(parts[1])
        repo_tokens = set(re.split(r"[-_.]+", repo))
        stem = repo if owner in repo_tokens else f"{repo}-{owner}"
    if subpath:
        leaf = _slugify(subpath.strip("/").rsplit("/", 1)[-1])
        if leaf and leaf not in set(re.split(r"[-_.]+", stem)):
            stem = f"{stem}-{leaf}"
    return stem


def parse_hf_spec(hf: str, *, revision: str | None = None) -> HFSpec:
    """Parse a Hugging Face repo ID, repo/subpath, or full tree/blob URL into an ``HFSpec``."""
    raw = hf.strip()
    if not raw:
        raise PackageError("--hf must not be empty")

    url_match = _HF_URL_RE.match(raw)
    if url_match:
        repo_id = f"{url_match.group('owner')}/{url_match.group('repo')}"
        url_rev = url_match.group("revision")
        url_sub = (url_match.group("subpath") or "").strip("/") or None
        if url_sub and url_sub.lower().endswith((".safetensors", ".json")):
            url_sub = url_sub.rsplit("/", 1)[0] if "/" in url_sub else None
        return HFSpec(
            repo_id=repo_id,
            revision=revision or url_rev or "main",
            subpath=url_sub,
        )

    if raw.startswith(("http://", "https://")):
        raise PackageError(f"Unrecognized Hugging Face URL: {raw!r}")

    parts = [p for p in raw.strip("/").split("/") if p]
    if len(parts) < 2:
        raise PackageError(
            f"Expected Hugging Face repo ID 'owner/repo' (or full huggingface.co URL), got: {raw!r}"
        )
    repo_id = f"{parts[0]}/{parts[1]}"
    inline_sub = "/".join(parts[2:]) if len(parts) > 2 else None
    if inline_sub and inline_sub.lower().endswith((".safetensors", ".json")):
        inline_sub = inline_sub.rsplit("/", 1)[0] if "/" in inline_sub else None
    return HFSpec(repo_id=repo_id, revision=revision or "main", subpath=inline_sub)


def hf_auth_headers(token: str | None = None) -> dict[str, str]:
    """Build optional Authorization headers from explicit token or standard HF env vars."""
    tok = (
        token
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or ""
    ).strip()
    headers = {"User-Agent": "strata-package-dflash2-hf/1.0"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def fetch_hf_tree(
    repo_id: str,
    revision: str,
    subpath: str | None = None,
    *,
    token: str | None = None,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """List files and subdirectories in a Hugging Face model repo path via the REST API."""
    encoded_rev = urllib.parse.quote(revision, safe="")
    url = f"{HF_API_BASE}/{repo_id}/tree/{encoded_rev}"
    if subpath:
        encoded_sub = "/".join(urllib.parse.quote(p, safe="") for p in subpath.strip("/").split("/"))
        url = f"{url}/{encoded_sub}"
    request = urllib.request.Request(url, headers=hf_auth_headers(token))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise PackageError(
            f"Hugging Face API request failed (HTTP {exc.code}) for {url}"
        ) from exc
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise PackageError(f"Failed to query Hugging Face API {url}: {exc}") from exc
    if not isinstance(data, list):
        raise PackageError(f"Unexpected Hugging Face API response for {url}: expected JSON list")
    return data


def _to_hf_file(entry: dict[str, Any]) -> HFFile:
    lfs = entry.get("lfs")
    sha = None
    size = entry.get("size")
    if isinstance(lfs, dict):
        oid = lfs.get("oid")
        if isinstance(oid, str) and len(oid) == 64:
            sha = oid.lower()
        if type(lfs.get("size")) is int:
            size = lfs["size"]
    return HFFile(
        path=str(entry["path"]),
        size=int(size) if type(size) is int else None,
        sha256=sha,
    )


def _find_in_tree(entries: list[dict[str, Any]], rel_path: str) -> HFFile | None:
    target = rel_path.strip("/").lower()
    for entry in entries:
        if entry.get("type") != "file":
            continue
        p = str(entry.get("path", "")).strip("/")
        if p.lower() == target or p.rsplit("/", 1)[-1].lower() == target:
            return _to_hf_file(entry)
    return None


def _resolve_explicit_repo_file(
    spec: HFSpec,
    rel_path: str,
    sub_entries: list[dict[str, Any]],
    root_entries: list[dict[str, Any]],
    tree_fetcher: Callable[..., list[dict[str, Any]]],
    *,
    token: str | None,
    label: str,
) -> HFFile:
    cleaned = rel_path.strip("/")
    found = _find_in_tree(sub_entries, cleaned) or _find_in_tree(root_entries, cleaned)
    if found is not None:
        return found
    if "/" in cleaned:
        parent = cleaned.rsplit("/", 1)[0]
        parent_entries = tree_fetcher(spec.repo_id, spec.revision, parent, token=token)
        found = _find_in_tree(parent_entries, cleaned)
        if found is not None:
            return found
    raise PackageError(f"{label} {rel_path!r} was not found in {spec.repo_id}@{spec.revision}")


def resolve_hf_inputs(
    spec: HFSpec,
    *,
    tree_fetcher: Callable[..., list[dict[str, Any]]] = fetch_hf_tree,
    fmt: str = DEFAULT_FORMAT,
    safetensors_file: str | None = None,
    config_file: str | None = None,
    name: str | None = None,
    token: str | None = None,
) -> ResolvedDFlash2Inputs:
    """Resolve ``model.safetensors``, ``config.json``, and optional ``LICENSE`` from Hugging Face."""
    if fmt not in FORMAT_CHOICES:
        raise PackageError(f"Unsupported format {fmt!r}; expected one of: {', '.join(FORMAT_CHOICES)}")

    root_entries = tree_fetcher(spec.repo_id, spec.revision, None, token=token)
    if spec.subpath:
        sub_entries = tree_fetcher(spec.repo_id, spec.revision, spec.subpath, token=token)
    else:
        sub_entries = root_entries

    sub_files = [_to_hf_file(e) for e in sub_entries if e.get("type") == "file"]

    # 1. Weights (.safetensors)
    if safetensors_file:
        safetensors = _resolve_explicit_repo_file(
            spec, safetensors_file, sub_entries, root_entries, tree_fetcher,
            token=token, label="--safetensors-file",
        )
    else:
        safetensors = _find_in_tree(sub_entries, "model.safetensors")
        if safetensors is None:
            st_cands = [f for f in sub_files if f.name.lower().endswith(".safetensors")]
            if len(st_cands) == 1:
                safetensors = st_cands[0]
            else:
                dirs = [e["path"] for e in root_entries if e.get("type") == "directory"]
                hint = f" Available subdirectories: {', '.join(dirs[:12])}." if dirs and not spec.subpath else ""
                raise PackageError(
                    f"Expected 'model.safetensors' (or a single '*.safetensors' file) in "
                    f"{spec.repo_id}/{spec.subpath or ''}, found {len(st_cands)}.{hint}"
                )

    # 2. Config (config.json)
    if config_file:
        config = _resolve_explicit_repo_file(
            spec, config_file, sub_entries, root_entries, tree_fetcher,
            token=token, label="--config-file",
        )
    else:
        config = _find_in_tree(sub_entries, "config.json") or _find_in_tree(root_entries, "config.json")
        if config is None:
            raise PackageError(
                f"Could not find 'config.json' in {spec.repo_id}/{spec.subpath or ''}; "
                f"pass --config-file <repo-relative-path> explicitly."
            )

    # 3. Optional LICENSE (included when creating a ZIP archive)
    license_file: HFFile | None = None
    for lic_name in PREFERRED_LICENSE_NAMES:
        cand = _find_in_tree(sub_entries, lic_name) or _find_in_tree(root_entries, lic_name)
        if cand is not None:
            license_file = cand
            break

    pack_stem = name.strip() if name and name.strip() else infer_pack_stem(spec.repo_id, spec.subpath)
    if pack_stem.lower().endswith(".pack"):
        pack_stem = pack_stem[:-5]
    pack_name = f"{pack_stem}.{fmt}.pack"

    return ResolvedDFlash2Inputs(
        spec=spec,
        safetensors=safetensors,
        config=config,
        license_file=license_file,
        pack_stem=pack_stem,
        pack_name=pack_name,
        fmt=fmt,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(SHA256_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_sha256_sidecar(path: Path, *, out=None) -> tuple[Path, str]:
    stdout = sys.stdout if out is None else out
    print(f"[package_dflash2_hf] Computing SHA-256 of {path.name}...", file=stdout, flush=True)
    digest = sha256_file(path)
    sha_path = path.with_name(path.name + ".sha256")
    sha_path.write_text(f"{digest}  {path.name}\n", encoding="utf-8", newline="\n")
    print(f"[package_dflash2_hf] SHA-256: {digest} ({sha_path.name})", file=stdout, flush=True)
    return sha_path, digest


def download_hf_file(
    repo_id: str,
    revision: str,
    hf_file: HFFile,
    destination: Path,
    *,
    token: str | None = None,
    verify_sha256: bool = True,
    out=None,
) -> Path:
    """Download a file from Hugging Face with resume support and optional LFS SHA-256 verification."""
    stdout = sys.stdout if out is None else out
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.is_file():
        size_ok = hf_file.size is None or destination.stat().st_size == hf_file.size
        if size_ok:
            if verify_sha256 and hf_file.sha256:
                actual = sha256_file(destination)
                if actual == hf_file.sha256:
                    print(f"[package_dflash2_hf] Reusing verified download: {destination}", file=stdout, flush=True)
                    return destination
                print(
                    f"[package_dflash2_hf] Cached file SHA-256 mismatch, re-downloading: {destination}",
                    file=stdout, flush=True,
                )
            else:
                print(f"[package_dflash2_hf] Reusing cached download: {destination}", file=stdout, flush=True)
                return destination

    url = hf_file.download_url(repo_id, revision)
    partial = destination.with_name(destination.name + ".part")

    for attempt in range(2):
        prev = partial.stat().st_size if partial.is_file() else 0
        headers = hf_auth_headers(token)
        if prev > 0:
            headers["Range"] = f"bytes={prev}-"
        req = urllib.request.Request(url, headers=headers)
        action = f"Resuming from {_format_bytes(prev)}" if prev else "Downloading"
        print(
            f"[package_dflash2_hf] {action} {hf_file.path} ({_format_bytes(hf_file.size)})",
            file=stdout, flush=True,
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                resumed = prev > 0 and getattr(resp, "status", 200) == 206
                written = prev if resumed else 0
                next_log = ((written // PROGRESS_STEP_BYTES) + 1) * PROGRESS_STEP_BYTES
                started = time.monotonic()
                with partial.open("ab" if resumed else "wb") as fh:
                    while True:
                        buf = resp.read(DOWNLOAD_CHUNK_BYTES)
                        if not buf:
                            break
                        fh.write(buf)
                        written += len(buf)
                        if written >= next_log:
                            elapsed = max(0.001, time.monotonic() - started)
                            speed_mib = (written - (prev if resumed else 0)) / (1024**2) / elapsed
                            pct = f" ({100.0 * written / hf_file.size:.1f}%)" if hf_file.size else ""
                            print(
                                f"  {hf_file.name}: {_format_bytes(written)}{pct} @ {speed_mib:.1f} MiB/s",
                                file=stdout, flush=True,
                            )
                            next_log += PROGRESS_STEP_BYTES
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and prev > 0 and attempt == 0:
                partial.unlink(missing_ok=True)
                continue
            raise PackageError(f"Download failed (HTTP {exc.code}) for {url}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise PackageError(f"Download failed for {url}: {exc}") from exc

    if hf_file.size is not None and partial.stat().st_size != hf_file.size:
        raise PackageError(
            f"Size mismatch for {hf_file.name}: expected {hf_file.size}, got {partial.stat().st_size}"
        )
    if verify_sha256 and hf_file.sha256:
        print(f"[package_dflash2_hf] Verifying SHA-256 of {hf_file.name}...", file=stdout, flush=True)
        actual = sha256_file(partial)
        if actual != hf_file.sha256:
            partial.unlink(missing_ok=True)
            raise PackageError(
                f"SHA-256 mismatch for {hf_file.name}: expected {hf_file.sha256}, got {actual}"
            )
    partial.replace(destination)
    return destination


def pack_cli_flags(fmt: str) -> list[str]:
    """Map a format name to ``terminal/tools/dflash2_pack.py`` CLI flags."""
    if fmt == "q4_0-selq4":
        return ["--q4_0", "--q4_0-selector"]
    if fmt == "q4_0":
        return ["--q4_0"]
    if fmt == "q8_0":
        return []
    raise PackageError(f"Unsupported format {fmt!r}; expected one of: {', '.join(FORMAT_CHOICES)}")


def verify_df2p_pack(pack_path: Path, *, expected_format: str | None = None) -> VerifiedPackInfo:
    """Validate DF2P v1 header, alignment, index entries, tensor bounds, and expected dtypes."""
    if not pack_path.is_file():
        raise PackageError(f"Pack file does not exist: {pack_path}")

    file_size = pack_path.stat().st_size
    if file_size < 4096:
        raise PackageError(f"Pack file is too small ({file_size} bytes): {pack_path}")

    with pack_path.open("rb") as fh:
        head = fh.read(12)
        if len(head) != 12 or head[:4] != DF2P_MAGIC:
            raise PackageError(f"Invalid DF2P magic in {pack_path}: expected {DF2P_MAGIC!r}")
        version, index_len = struct.unpack_from("<II", head, 4)
        if version != DF2P_VERSION:
            raise PackageError(f"Unsupported DF2P version {version} in {pack_path} (expected {DF2P_VERSION})")
        if index_len <= 0 or index_len > DF2P_INDEX_MAX:
            raise PackageError(f"Invalid DF2P index length {index_len} in {pack_path}")
        if (12 + index_len) % 4096 != 0:
            raise PackageError(
                f"DF2P data section is not 4096-byte aligned (header+index={12 + index_len}) in {pack_path}"
            )
        if 12 + index_len > file_size:
            raise PackageError(f"DF2P index extends past EOF in {pack_path}")
        index_text = fh.read(index_len).decode("utf-8", errors="strict")

    cfg: dict[str, str] = {}
    tensor_count = 0
    seen_end = False
    max_end = 0
    matrix_dtypes: set[str] = set()
    selector_dtypes: dict[str, str] = {}

    for line in index_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        tag = parts[0]
        if tag == "end":
            seen_end = True
            break
        if tag == "cfg":
            if len(parts) < 3:
                raise PackageError(f"Malformed DF2P cfg line in {pack_path}: {line!r}")
            cfg[parts[1]] = parts[2]
        elif tag == "t":
            if len(parts) != 7:
                raise PackageError(f"Malformed DF2P tensor line in {pack_path}: {line!r}")
            t_name, t_dtype = parts[1], parts[2]
            try:
                t_rows = int(parts[3])
                t_cols = int(parts[4])
                t_offset = int(parts[5])
                t_bytes = int(parts[6])
            except ValueError as exc:
                raise PackageError(f"Non-integer DF2P tensor metadata in {pack_path}: {line!r}") from exc
            if t_rows <= 0 or t_cols <= 0 or t_offset < 0 or t_bytes <= 0:
                raise PackageError(f"Invalid DF2P tensor geometry/bounds for {t_name!r} in {pack_path}")
            if t_offset % 256 != 0:
                raise PackageError(f"DF2P tensor {t_name!r} offset {t_offset} is not 256-byte aligned")
            end = t_offset + t_bytes
            if 12 + index_len + end > file_size:
                raise PackageError(
                    f"DF2P tensor {t_name!r} extends past EOF ({12 + index_len + end} > {file_size})"
                )
            max_end = max(max_end, end)
            tensor_count += 1
            if t_name in DF2P_SELECTOR_TENSORS:
                selector_dtypes[t_name] = t_dtype
            elif t_dtype in ("q4_0", "q8_0"):
                matrix_dtypes.add(t_dtype)
        else:
            raise PackageError(f"Unknown DF2P index entry in {pack_path}: {line!r}")

    if not seen_end:
        raise PackageError(f"DF2P index missing 'end' marker in {pack_path}")
    if tensor_count == 0 or max_end <= 0:
        raise PackageError(f"DF2P pack contains no tensors: {pack_path}")

    missing_cfg = [k for k in DF2P_REQUIRED_CFG_KEYS if k not in cfg]
    if missing_cfg:
        raise PackageError(f"DF2P pack missing required cfg keys {missing_cfg}: {pack_path}")

    missing_sel = [k for k in DF2P_SELECTOR_TENSORS if k not in selector_dtypes]
    if missing_sel:
        raise PackageError(f"DF2P pack missing selector codebook tensor(s) {missing_sel}: {pack_path}")

    if expected_format is not None:
        exp_mat = "q8_0" if expected_format == "q8_0" else "q4_0"
        exp_sel = "q4_0" if expected_format == "q4_0-selq4" else "bf16"
        if matrix_dtypes != {exp_mat}:
            raise PackageError(
                f"DF2P matrix dtype mismatch for format {expected_format!r}: "
                f"expected {{{exp_mat!r}}}, found {sorted(matrix_dtypes)}"
            )
        bad_sel = {k: v for k, v in selector_dtypes.items() if v != exp_sel}
        if bad_sel:
            raise PackageError(
                f"DF2P selector codebook dtype mismatch for format {expected_format!r}: "
                f"expected {exp_sel!r}, found {bad_sel}"
            )

    return VerifiedPackInfo(
        version=version,
        index_len=index_len,
        file_size=file_size,
        cfg=cfg,
        tensor_count=tensor_count,
        matrix_dtypes=frozenset(matrix_dtypes),
        selector_dtypes=selector_dtypes,
    )


def create_pack_zip(
    pack_path: Path,
    out_zip: Path,
    *,
    license_path: Path | None = None,
    zip_root: str = "",
    compress: bool = False,
    write_sha256: bool = True,
    out=None,
) -> tuple[Path, str | None]:
    """Package a verified DF2P ``.pack`` file (and optional ``LICENSE``) into a ZIP archive."""
    stdout = sys.stdout if out is None else out
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_name(out_zip.name + ".part")
    compression = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED

    entries: list[tuple[str, Path]] = []
    prefix = f"{zip_root.strip('/')}/" if zip_root.strip("/") else ""
    entries.append((f"{prefix}{pack_path.name}", pack_path))
    if license_path is not None and license_path.is_file():
        entries.append((f"{prefix}{license_path.name}", license_path))

    mode_label = "DEFLATED" if compress else "STORED"
    print(
        f"[package_dflash2_hf] Creating ZIP ({mode_label}, {len(entries)} file(s)): {out_zip}",
        file=stdout, flush=True,
    )
    started = time.monotonic()
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=compression, allowZip64=True) as zf:
            for arcname, full in entries:
                zf.write(full, arcname=arcname)
        tmp_zip.replace(out_zip)
    except BaseException:
        tmp_zip.unlink(missing_ok=True)
        raise

    elapsed = time.monotonic() - started
    print(
        f"[package_dflash2_hf] ZIP ready: {out_zip} ({_format_bytes(out_zip.stat().st_size)} in {elapsed:.1f}s)",
        file=stdout, flush=True,
    )

    digest: str | None = None
    if write_sha256:
        _, digest = write_sha256_sidecar(out_zip, out=stdout)
    return out_zip, digest


def default_pack_script(script_path: Path | None = None) -> Path:
    here = (Path(script_path) if script_path is not None else Path(__file__)).resolve().parent
    candidates = [
        here / "tools" / "dflash2_pack.py",
        *( [here.parents[1] / "terminal" / "tools" / "dflash2_pack.py"] if len(here.parents) >= 2 else [] ),
        here.parent / "tools" / "dflash2_pack.py",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[-1]


def check_pack_dependencies() -> None:
    """Fail fast before downloading ~750 MiB of weights if numpy is missing."""
    if importlib.util.find_spec("numpy") is None:
        raise PackageError(
            "Missing required Python package 'numpy' for DFlash2 packing. "
            "Install with `pip install numpy` or run via `uv run --with numpy`."
        )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="package_dflash2_hf.py",
        description=(
            "Download a DFlash2 drafter from Hugging Face (default: incoai/Qwen4-35B-A3B-DFlash2), "
            "pack it into a verified Strata DF2P .pack file, and write its .sha256 sidecar."
        ),
    )
    ap.add_argument(
        "--hf",
        default=DEFAULT_HF_REPO,
        metavar="REPO_OR_URL",
        help=(
            f"Hugging Face model ID or URL (default: {DEFAULT_HF_REPO}). "
            "Supports 'owner/repo', 'owner/repo/subdir', tree URLs, or blob URLs."
        ),
    )
    ap.add_argument(
        "--local-dir",
        default=None,
        metavar="DIR",
        help="Pack directly from a local directory containing model.safetensors and config.json (skip HF download).",
    )
    ap.add_argument(
        "--verify",
        default=None,
        metavar="PACK_PATH",
        help="Verify an existing DF2P .pack file and exit.",
    )
    ap.add_argument(
        "--revision",
        default=None,
        metavar="REV",
        help="Hugging Face branch/tag/commit (default: revision from URL or 'main').",
    )
    ap.add_argument(
        "--format",
        choices=FORMAT_CHOICES,
        default=DEFAULT_FORMAT,
        help=(
            "Target DF2P quantization format (default: q4_0-selq4 = 222.7 MB, recommended for 12/16/32 GB; "
            "q4_0 = 405.4 MB with BF16 selector; q8_0 = 539 MB with Q8_0 matrices + BF16 selector)."
        ),
    )
    ap.add_argument(
        "--out",
        default=None,
        metavar="PATH",
        help=(
            "Output .pack (or .zip) path (default: <out-dir>/<stem>.<format>.pack, "
            "or .zip when --zip is passed)."
        ),
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        metavar="DIR",
        help="Output directory when --out is omitted (default: ./dist).",
    )
    ap.add_argument(
        "--cache-dir",
        default=None,
        metavar="DIR",
        help="Directory to cache downloaded Hugging Face files (default: temp dir unless specified).",
    )
    ap.add_argument(
        "--name",
        "--model-name",
        dest="name",
        default=None,
        metavar="STEM",
        help="Override base filename stem (default: derived from HF owner/repo, e.g. qwen4-35b-a3b-dflash2-incoai).",
    )
    ap.add_argument(
        "--safetensors-file",
        default=None,
        metavar="REPO_PATH",
        help="Explicit repo-relative path to the weights .safetensors file (default: model.safetensors).",
    )
    ap.add_argument(
        "--config-file",
        default=None,
        metavar="REPO_PATH",
        help="Explicit repo-relative path to config.json (default: config.json).",
    )
    ap.add_argument(
        "--zip",
        action="store_true",
        help="Also package the prepared .pack (and LICENSE if present) into a .zip archive + .zip.sha256.",
    )
    ap.add_argument(
        "--keep-work",
        "--keep-pack",
        dest="keep_pack",
        action="store_true",
        help="When writing a .zip archive, keep the unpacked .pack file beside it.",
    )
    ap.add_argument(
        "--zip-root",
        default="",
        metavar="DIRNAME",
        help="Optional top-level folder name inside the ZIP when --zip is used (default: flat root).",
    )
    ap.add_argument(
        "--compress",
        action="store_true",
        help="Use ZIP_DEFLATED instead of ZIP_STORED when creating a ZIP archive.",
    )
    ap.add_argument(
        "--sha256",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify HF LFS SHA-256 downloads and write <output>.sha256 sidecar (default: on).",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing output file.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve inputs and print the plan without downloading or writing files.",
    )
    ap.add_argument(
        "--token",
        default=None,
        metavar="TOKEN",
        help="Optional Hugging Face access token (defaults to HF_TOKEN / HUGGING_FACE_HUB_TOKEN).",
    )
    return ap


def _resolve_local_inputs(
    local_dir: Path,
    *,
    fmt: str,
    safetensors_file: str | None,
    config_file: str | None,
    name: str | None,
) -> tuple[Path, Path, Path | None, str, str]:
    if not local_dir.is_dir():
        raise PackageError(f"--local-dir does not exist or is not a directory: {local_dir}")

    if safetensors_file:
        st_path = (local_dir / safetensors_file).resolve()
    else:
        default_st = local_dir / "model.safetensors"
        if default_st.is_file():
            st_path = default_st.resolve()
        else:
            st_cands = sorted(local_dir.glob("*.safetensors"))
            if len(st_cands) != 1:
                raise PackageError(
                    f"Expected 'model.safetensors' (or a single '*.safetensors') in {local_dir}, "
                    f"found {len(st_cands)}."
                )
            st_path = st_cands[0].resolve()
    if not st_path.is_file():
        raise PackageError(f"Safetensors file not found: {st_path}")

    cfg_path = (local_dir / (config_file or "config.json")).resolve()
    if not cfg_path.is_file():
        raise PackageError(f"Config file not found: {cfg_path}")

    lic_path: Path | None = None
    for lic_name in PREFERRED_LICENSE_NAMES:
        cand = local_dir / lic_name
        if cand.is_file():
            lic_path = cand.resolve()
            break

    pack_stem = name.strip() if name and name.strip() else _slugify(local_dir.resolve().name)
    if pack_stem.lower().endswith(".pack"):
        pack_stem = pack_stem[:-5]
    pack_name = f"{pack_stem}.{fmt}.pack"
    return st_path, cfg_path, lic_path, pack_stem, pack_name


def run_package(
    args: argparse.Namespace,
    *,
    tree_fetcher: Callable[..., list[dict[str, Any]]] = fetch_hf_tree,
    downloader: Callable[..., Path] = download_hf_file,
    runner: Callable[..., Any] = subprocess.run,
    python_exe: str | None = None,
    pack_script: Path | None = None,
    check_deps: bool = True,
    out=None,
) -> int:
    stdout = sys.stdout if out is None else out

    if args.verify:
        pack_path = Path(args.verify).resolve()
        info = verify_df2p_pack(pack_path)
        print(
            f"[package_dflash2_hf] Verified DF2P v{info.version}: {pack_path} "
            f"({info.tensor_count} tensors, {_format_bytes(info.file_size)}, "
            f"hidden={info.cfg.get('hidden')}, layers={info.cfg.get('layers')}, "
            f"taps={info.cfg.get('taps')}, matrices={','.join(sorted(info.matrix_dtypes))}, "
            f"selector={','.join(sorted(set(info.selector_dtypes.values())))})",
            file=stdout,
            flush=True,
        )
        return 0

    fmt = str(args.format)
    pack_flags = pack_cli_flags(fmt)
    packer = (pack_script or default_pack_script()).resolve()
    if not packer.is_file():
        raise PackageError(f"DFlash2 packer script not found: {packer}")
    py = python_exe or sys.executable

    out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "dist").resolve()
    explicit_out = Path(args.out).resolve() if args.out else None
    want_zip = bool(args.zip) or (explicit_out is not None and explicit_out.suffix.lower() == ".zip")

    resolved_hf: ResolvedDFlash2Inputs | None = None
    local_st: Path | None = None
    local_cfg: Path | None = None
    local_lic: Path | None = None

    if args.local_dir:
        local_st, local_cfg, local_lic, pack_stem, pack_name = _resolve_local_inputs(
            Path(args.local_dir).resolve(),
            fmt=fmt,
            safetensors_file=args.safetensors_file,
            config_file=args.config_file,
            name=args.name,
        )
    else:
        spec = parse_hf_spec(args.hf, revision=args.revision)
        resolved_hf = resolve_hf_inputs(
            spec,
            tree_fetcher=tree_fetcher,
            fmt=fmt,
            safetensors_file=args.safetensors_file,
            config_file=args.config_file,
            name=args.name,
            token=args.token,
        )
        pack_stem = resolved_hf.pack_stem
        pack_name = resolved_hf.pack_name

    if want_zip:
        out_zip = explicit_out if (explicit_out and explicit_out.suffix.lower() == ".zip") else (
            out_dir / f"{pack_stem}.{fmt}.zip"
        ).resolve()
        out_pack = (
            explicit_out.with_name(pack_name)
            if explicit_out and explicit_out.suffix.lower() == ".zip"
            else (explicit_out or (out_dir / pack_name).resolve())
        )
        primary_output = out_zip
    else:
        out_zip = None
        out_pack = explicit_out if explicit_out is not None else (out_dir / pack_name).resolve()
        primary_output = out_pack

    if not args.dry_run and not args.force:
        if primary_output.exists():
            raise PackageError(f"Output already exists: {primary_output}. Pass --force to overwrite.")
        if want_zip and args.keep_pack and out_pack.exists():
            raise PackageError(f"Output pack already exists: {out_pack}. Pass --force to overwrite.")

    if args.dry_run:
        if resolved_hf is not None:
            spec = resolved_hf.spec
            src = f"{spec.repo_id}@{spec.revision}" + (f"/{spec.subpath}" if spec.subpath else "")
            print(f"Hugging Face source: {src}", file=stdout)
            print(
                f"Weights safetensors: {resolved_hf.safetensors.path} "
                f"({_format_bytes(resolved_hf.safetensors.size)})",
                file=stdout,
            )
            print(
                f"Config JSON:         {resolved_hf.config.path} "
                f"({_format_bytes(resolved_hf.config.size)})",
                file=stdout,
            )
            print(
                f"License file:        {resolved_hf.license_file.path if resolved_hf.license_file else 'none'}",
                file=stdout,
            )
        else:
            print(f"Local source dir:    {Path(args.local_dir).resolve()}", file=stdout)
            print(f"Weights safetensors: {local_st}", file=stdout)
            print(f"Config JSON:         {local_cfg}", file=stdout)
            print(f"License file:        {local_lic if local_lic else 'none'}", file=stdout)
        print(f"Pack format:         {fmt} (flags: {' '.join(pack_flags) or 'none'})", file=stdout)
        if want_zip:
            assert out_zip is not None
            print(f"Output ZIP:          {out_zip} (compress={bool(args.compress)})", file=stdout)
            if args.keep_pack:
                print(f"Kept pack file:      {out_pack}", file=stdout)
        else:
            print(f"Output pack:         {out_pack}", file=stdout)
        return 0

    if check_deps:
        check_pack_dependencies()

    with tempfile.TemporaryDirectory(prefix="strata-dflash2-hf-") as tmp_root_str:
        tmp_root = Path(tmp_root_str)

        if resolved_hf is not None:
            spec = resolved_hf.spec
            cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (tmp_root / "downloads")
            dl_root = cache_dir / spec.repo_id.replace("/", "__") / spec.revision
            st_local = downloader(
                spec.repo_id, spec.revision, resolved_hf.safetensors, dl_root / resolved_hf.safetensors.path,
                token=args.token, verify_sha256=bool(args.sha256), out=stdout,
            )
            cfg_local = downloader(
                spec.repo_id, spec.revision, resolved_hf.config, dl_root / resolved_hf.config.path,
                token=args.token, verify_sha256=bool(args.sha256), out=stdout,
            )
            lic_local: Path | None = None
            if want_zip and resolved_hf.license_file is not None:
                lic_local = downloader(
                    spec.repo_id, spec.revision, resolved_hf.license_file, dl_root / resolved_hf.license_file.path,
                    token=args.token, verify_sha256=bool(args.sha256), out=stdout,
                )
        else:
            assert local_st is not None and local_cfg is not None
            st_local = local_st
            cfg_local = local_cfg
            lic_local = local_lic

        if want_zip and not args.keep_pack:
            pack_target = tmp_root / pack_name
        else:
            pack_target = out_pack
            pack_target.parent.mkdir(parents=True, exist_ok=True)

        tmp_pack = pack_target.with_name(pack_target.name + ".part")
        pack_cmd = [py, str(packer), str(st_local), str(cfg_local), str(tmp_pack), *pack_flags]

        print(
            f"[package_dflash2_hf] Packing DFlash2 ({fmt}) -> {pack_target.name}",
            file=stdout, flush=True,
        )
        started = time.monotonic()
        try:
            res = runner(pack_cmd, check=False)
            rc = 0 if res is None else int(getattr(res, "returncode", 0))
            if rc != 0:
                raise PackageError(f"dflash2_pack.py failed (exit {rc})")
            if not tmp_pack.is_file():
                raise PackageError(f"dflash2_pack.py did not create expected output: {tmp_pack}")

            info = verify_df2p_pack(tmp_pack, expected_format=fmt)
            tmp_pack.replace(pack_target)
        except BaseException:
            tmp_pack.unlink(missing_ok=True)
            raise

        elapsed = time.monotonic() - started
        print(
            f"[package_dflash2_hf] Verified DF2P v{info.version}: {pack_target} "
            f"({info.tensor_count} tensors, {_format_bytes(info.file_size)} in {elapsed:.1f}s)",
            file=stdout, flush=True,
        )

        if want_zip:
            assert out_zip is not None
            create_pack_zip(
                pack_target,
                out_zip,
                license_path=lic_local,
                zip_root=str(args.zip_root or ""),
                compress=bool(args.compress),
                write_sha256=bool(args.sha256),
                out=stdout,
            )
            if args.keep_pack and args.sha256:
                write_sha256_sidecar(pack_target, out=stdout)
        else:
            if args.sha256:
                write_sha256_sidecar(pack_target, out=stdout)

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    try:
        return run_package(args)
    except PackageError as exc:
        print(f"[package_dflash2_hf] error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
