"""Download a Qwen4-35B-A3B GGUF from Hugging Face, prepare a Strata bundle, and package it as a ZIP.

End-to-end ahead-of-time builder for Qwen4-35B-A3B bundles consumable by Strata and Junie Local:

    python tools/junie/package_qwen4_hf.py \\
        --hf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL \\
        --out dist/Qwen4-35B-A3B-UD-Q3_K_XL.zip

    python tools/junie/package_qwen4_hf.py \\
        --hf unsloth/Qwen4-35B-A3B-GGUF --quant UD-Q3_K_XL \\
        --out dist/Qwen4-35B-A3B-UD-Q3_K_XL.zip

Requires only Python 3.10+, ``numpy``, and ``regex`` (CPU-only; no GPU or compiled Strata binaries needed).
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
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    from . import prepare_qwen4_gguf as prep
except ImportError:
    _here = str(Path(__file__).resolve().parent)
    if _here not in sys.path:
        sys.path.insert(0, _here)
    import prepare_qwen4_gguf as prep

HF_BASE_URL = "https://huggingface.co"
HF_API_BASE = "https://huggingface.co/api/models"
DOWNLOAD_CHUNK_BYTES = 1 << 22  # 4 MiB
PROGRESS_STEP_BYTES = 256 * 1024 * 1024  # Log every 256 MiB
SHA256_CHUNK_BYTES = 1 << 23  # 8 MiB

PREFERRED_MMPROJ_NAMES: tuple[str, ...] = (
    "mmproj-BF16.gguf",
    "mmproj-F16.gguf",
    "mmproj-F32.gguf",
)

_SHARD1_RE = re.compile(r"-00001-of-00002\.gguf$", re.IGNORECASE)
_SHARD2_RE = re.compile(r"-00002-of-00002\.gguf$", re.IGNORECASE)
_HF_URL_RE = re.compile(
    r"^https?://(?:www\.)?huggingface\.co/"
    r"(?P<owner>[^/?#]+)/(?P<repo>[^/?#]+)"
    r"(?:/(?:tree|blob)/(?P<revision>[^/?#]+)(?:/(?P<subpath>[^?#]*))?)?"
    r"/?$",
    re.IGNORECASE,
)


class PackageError(ValueError):
    """User-facing input, download, preparation, or packaging error."""


@dataclasses.dataclass(frozen=True)
class HFSpec:
    repo_id: str
    revision: str
    subpath: str | None  # Quant folder inside the repo, e.g. "UD-Q3_K_XL"


@dataclasses.dataclass(frozen=True)
class HFFile:
    path: str  # Repo-relative POSIX path, e.g. "UD-Q3_K_XL/Qwen4-...-00001-of-00002.gguf"
    size: int | None
    sha256: str | None  # LFS oid when available

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    def download_url(self, repo_id: str, revision: str) -> str:
        encoded_path = "/".join(urllib.parse.quote(part, safe="") for part in self.path.split("/"))
        encoded_rev = urllib.parse.quote(revision, safe="")
        return f"{HF_BASE_URL}/{repo_id}/resolve/{encoded_rev}/{encoded_path}?download=true"


@dataclasses.dataclass(frozen=True)
class ResolvedHFInputs:
    spec: HFSpec
    shard1: HFFile
    ple: HFFile
    mmproj: HFFile | None
    mtp: HFFile | None
    quant: str | None
    model_name: str


def parse_hf_spec(hf: str, *, quant: str | None = None, revision: str | None = None) -> HFSpec:
    """Parse a Hugging Face repo ID, repo/subpath, or full tree URL into an ``HFSpec``."""
    raw = hf.strip()
    if not raw:
        raise PackageError("--hf must not be empty")

    url_match = _HF_URL_RE.match(raw)
    if url_match:
        repo_id = f"{url_match.group('owner')}/{url_match.group('repo')}"
        url_rev = url_match.group("revision")
        url_sub = (url_match.group("subpath") or "").strip("/") or None
        if url_sub and url_sub.lower().endswith(".gguf"):
            # Allow pasting a direct blob URL to shard 1 by using its parent directory.
            url_sub = url_sub.rsplit("/", 1)[0] if "/" in url_sub else None
        if quant and url_sub and quant.strip("/").lower() != url_sub.lower():
            raise PackageError(
                f"Conflicting quant folder: --hf specifies {url_sub!r} while --quant specifies {quant!r}"
            )
        final_rev = revision or url_rev or "main"
        final_sub = quant.strip("/") if quant else url_sub
        return HFSpec(repo_id=repo_id, revision=final_rev, subpath=final_sub)

    if raw.startswith(("http://", "https://")):
        raise PackageError(f"Unrecognized Hugging Face URL: {raw!r}")

    parts = [p for p in raw.strip("/").split("/") if p]
    if len(parts) < 2:
        raise PackageError(
            f"Expected Hugging Face repo ID 'owner/repo' (or full huggingface.co URL), got: {raw!r}"
        )
    repo_id = f"{parts[0]}/{parts[1]}"
    inline_sub = "/".join(parts[2:]) if len(parts) > 2 else None
    if quant and inline_sub and quant.strip("/").lower() != inline_sub.lower():
        raise PackageError(
            f"Conflicting quant folder: --hf specifies {inline_sub!r} while --quant specifies {quant!r}"
        )
    final_sub = quant.strip("/") if quant else inline_sub
    return HFSpec(repo_id=repo_id, revision=revision or "main", subpath=final_sub)


def hf_auth_headers(token: str | None = None) -> dict[str, str]:
    """Build optional Authorization headers from explicit token or standard HF env vars."""
    tok = (
        token
        or os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or ""
    ).strip()
    headers = {"User-Agent": "strata-package-qwen4-hf/1.0"}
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


def resolve_hf_inputs(
    spec: HFSpec,
    *,
    tree_fetcher: Callable[..., list[dict[str, Any]]] = fetch_hf_tree,
    ple_file: str | None = None,
    mmproj_file: str | None = None,
    no_mmproj: bool = False,
    mtp_file: str | None = None,
    model_name: str | None = None,
    token: str | None = None,
) -> ResolvedHFInputs:
    """Resolve shard 1, PLE/shard 2, optional mmproj, and optional MTP file from Hugging Face."""
    root_entries = tree_fetcher(spec.repo_id, spec.revision, None, token=token)
    if spec.subpath:
        sub_entries = tree_fetcher(spec.repo_id, spec.revision, spec.subpath, token=token)
    else:
        sub_entries = root_entries

    sub_files = [_to_hf_file(e) for e in sub_entries if e.get("type") == "file"]
    root_files = [_to_hf_file(e) for e in root_entries if e.get("type") == "file"]

    # 1. Shard 1
    shard1_cands = [f for f in sub_files if _SHARD1_RE.search(f.name)]
    if len(shard1_cands) != 1:
        dirs = [e["path"] for e in root_entries if e.get("type") == "directory"]
        hint = f" Available subdirectories: {', '.join(dirs[:12])}." if dirs and not spec.subpath else ""
        raise PackageError(
            f"Expected exactly 1 '*-00001-of-00002.gguf' file in "
            f"{spec.repo_id}/{spec.subpath or ''}, found {len(shard1_cands)}.{hint}"
        )
    shard1 = shard1_cands[0]

    # 2. PLE / Shard 2
    ple: HFFile | None = None
    if ple_file:
        ple = _resolve_explicit_repo_file(
            spec, ple_file, sub_entries, root_entries, tree_fetcher, token=token, label="--ple-file"
        )
    else:
        shard2_cands = [f for f in sub_files if _SHARD2_RE.search(f.name)]
        if len(shard2_cands) == 1:
            ple = shard2_cands[0]
        else:
            ple_cands = [
                f for f in sub_files
                if f.path != shard1.path
                and f.name.lower().endswith(".gguf")
                and ("ple" in f.name.lower() or "ngram" in f.name.lower())
            ]
            if len(ple_cands) == 1:
                ple = ple_cands[0]
        if ple is None:
            raise PackageError(
                f"Could not auto-detect shard 2 / PLE GGUF in {spec.repo_id}/{spec.subpath or ''}; "
                f"pass --ple-file <repo-relative-path> explicitly."
            )

    # 3. Optional mmproj (root or quant subdir)
    mmproj: HFFile | None = None
    if not no_mmproj:
        if mmproj_file:
            mmproj = _resolve_explicit_repo_file(
                spec, mmproj_file, sub_entries, root_entries, tree_fetcher,
                token=token, label="--mmproj-file",
            )
        else:
            for preferred in PREFERRED_MMPROJ_NAMES:
                cand = _find_in_tree(sub_entries, preferred) or _find_in_tree(root_entries, preferred)
                if cand is not None:
                    mmproj = cand
                    break
            if mmproj is None:
                fallback = [
                    f for f in (*sub_files, *root_files)
                    if f.name.lower().startswith("mmproj") and f.name.lower().endswith(".gguf")
                ]
                if fallback:
                    mmproj = fallback[0]

    # 4. Optional standalone MTP GGUF
    mtp: HFFile | None = None
    if mtp_file:
        mtp = _resolve_explicit_repo_file(
            spec, mtp_file, sub_entries, root_entries, tree_fetcher,
            token=token, label="--mtp-file",
        )

    quant = (
        prep.canonicalize_quant(spec.subpath.rsplit("/", 1)[-1])
        if spec.subpath
        else prep.infer_quant(shard1.name)
    )
    if model_name and model_name.strip():
        resolved_name = model_name.strip()
    elif quant:
        resolved_name = f"Qwen4-35B-A3B-{quant}"
    else:
        resolved_name = prep.infer_model_name(shard1.name, quant)

    return ResolvedHFInputs(
        spec=spec,
        shard1=shard1,
        ple=ple,
        mmproj=mmproj,
        mtp=mtp,
        quant=quant,
        model_name=resolved_name,
    )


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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(SHA256_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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
                    print(f"[package_qwen4_hf] Reusing verified download: {destination}", file=stdout, flush=True)
                    return destination
                print(
                    f"[package_qwen4_hf] Cached file SHA-256 mismatch, re-downloading: {destination}",
                    file=stdout, flush=True,
                )
            else:
                print(f"[package_qwen4_hf] Reusing cached download: {destination}", file=stdout, flush=True)
                return destination

    url = hf_file.download_url(repo_id, revision)
    partial = destination.with_name(destination.name + ".part")

    for attempt in range(2):
        prev = partial.stat().st_size if partial.is_file() else 0
        headers = hf_auth_headers(token)
        if prev > 0:
            headers["Range"] = f"bytes={prev}-"
        req = urllib.request.Request(url, headers=headers)
        total_gib = f"{hf_file.size / (1024**3):.2f} GiB" if hf_file.size else "unknown size"
        action = f"Resuming from {prev / (1024**3):.2f} GiB" if prev else "Downloading"
        print(f"[package_qwen4_hf] {action} {hf_file.path} ({total_gib})", file=stdout, flush=True)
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
                                f"  {hf_file.name}: {written / (1024**3):.2f} GiB{pct} @ {speed_mib:.1f} MiB/s",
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
        print(f"[package_qwen4_hf] Verifying SHA-256 of {hf_file.name}...", file=stdout, flush=True)
        actual = sha256_file(partial)
        if actual != hf_file.sha256:
            partial.unlink(missing_ok=True)
            raise PackageError(
                f"SHA-256 mismatch for {hf_file.name}: expected {hf_file.sha256}, got {actual}"
            )
    partial.replace(destination)
    return destination


def create_bundle_zip(
    bundle_dir: Path,
    out_zip: Path,
    *,
    zip_root: str,
    compress: bool = False,
    write_sha256: bool = True,
    out=None,
) -> tuple[Path, str | None]:
    """Package a verified Qwen4 bundle directory into a ZIP archive and optional ``.sha256``."""
    stdout = sys.stdout if out is None else out
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_name(out_zip.name + ".part")
    compression = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED

    files: list[tuple[str, Path]] = []
    for root, dirs, names in os.walk(bundle_dir):
        dirs.sort()
        names.sort()
        root_p = Path(root)
        for name in names:
            if name.endswith(".tmp"):
                continue
            full = root_p / name
            rel = full.relative_to(bundle_dir).as_posix()
            arcname = f"{zip_root}/{rel}" if zip_root else rel
            files.append((arcname, full))
    files.sort(key=lambda item: item[0])

    mode_label = "DEFLATED" if compress else "STORED"
    print(
        f"[package_qwen4_hf] Creating ZIP ({mode_label}, {len(files)} files): {out_zip}",
        file=stdout, flush=True,
    )
    started = time.monotonic()
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=compression, allowZip64=True) as zf:
            for arcname, full in files:
                zf.write(full, arcname=arcname)
        tmp_zip.replace(out_zip)
    except BaseException:
        tmp_zip.unlink(missing_ok=True)
        raise

    zip_bytes = out_zip.stat().st_size
    elapsed = time.monotonic() - started
    print(
        f"[package_qwen4_hf] ZIP ready: {out_zip} ({zip_bytes / (1024**3):.2f} GiB in {elapsed:.1f}s)",
        file=stdout, flush=True,
    )

    digest: str | None = None
    if write_sha256:
        print(f"[package_qwen4_hf] Computing SHA-256 of {out_zip.name}...", file=stdout, flush=True)
        digest = sha256_file(out_zip)
        sha_path = out_zip.with_name(out_zip.name + ".sha256")
        sha_path.write_text(f"{digest}  {out_zip.name}\n", encoding="utf-8", newline="\n")
        print(f"[package_qwen4_hf] SHA-256: {digest} ({sha_path.name})", file=stdout, flush=True)

    return out_zip, digest


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="package_qwen4_hf.py",
        description=(
            "Download a Qwen4-35B-A3B GGUF from Hugging Face, prepare a self-contained Strata "
            "bundle, verify it, and package it as a ZIP archive."
        ),
    )
    ap.add_argument(
        "--hf",
        required=True,
        metavar="REPO_OR_URL",
        help=(
            "Hugging Face model ID ('unsloth/Qwen4-35B-A3B-GGUF'), repo/quant "
            "('unsloth/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL'), or tree URL "
            "('https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL')."
        ),
    )
    ap.add_argument(
        "--quant",
        default=None,
        metavar="SUBDIR",
        help="Quant subdirectory inside the Hugging Face repo (e.g. UD-Q3_K_XL) when not in --hf.",
    )
    ap.add_argument(
        "--revision",
        default=None,
        metavar="REV",
        help="Hugging Face branch/tag/commit (default: revision from URL or 'main').",
    )
    ap.add_argument(
        "--out",
        default=None,
        metavar="ZIP_PATH",
        help="Output ZIP path (default: <out-dir>/<model_name>.zip).",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        metavar="DIR",
        help="Output directory when --out is omitted (default: ./dist).",
    )
    ap.add_argument(
        "--zip-root",
        default=None,
        metavar="DIRNAME",
        help=(
            "Top-level folder name inside the ZIP (default: <model_name>; pass '' for flat root)."
        ),
    )
    ap.add_argument(
        "--cache-dir",
        default=None,
        metavar="DIR",
        help="Directory to cache downloaded Hugging Face GGUF files (default: temp dir unless specified).",
    )
    ap.add_argument(
        "--work-dir",
        default=None,
        metavar="DIR",
        help="Directory for the staged prepared bundle (kept if --keep-work is passed).",
    )
    ap.add_argument(
        "--keep-work",
        action="store_true",
        help="Keep the unpacked prepared bundle directory after zipping.",
    )
    ap.add_argument(
        "--ple-file",
        default=None,
        metavar="REPO_PATH",
        help="Explicit repo-relative path to shard 2 / PLE GGUF when not beside shard 1.",
    )
    ap.add_argument(
        "--mmproj-file",
        default=None,
        metavar="REPO_PATH",
        help="Explicit repo-relative path to vision projector GGUF (default: auto-detect mmproj-BF16.gguf).",
    )
    ap.add_argument(
        "--no-mmproj",
        action="store_true",
        help="Do not download or bundle a vision projector GGUF.",
    )
    mtp_group = ap.add_mutually_exclusive_group()
    mtp_group.add_argument(
        "--mtp-file",
        default=None,
        metavar="REPO_PATH",
        help="Optional repo-relative path to standalone MTP GGUF (e.g. MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf).",
    )
    mtp_group.add_argument(
        "--mtp-from-shard1",
        action="store_true",
        help="Optional: extract the in-file MTP block (blk.40) from shard 1 into mtp-rt/.",
    )
    ap.add_argument(
        "--mtp-experts",
        choices=prep.MTP_EXPERTS_CHOICES,
        default=None,
        help="Routed-expert format for MTP packing (passed through to prepare_qwen4_gguf.py).",
    )
    ap.add_argument(
        "--mtp-spec",
        type=int,
        default=None,
        metavar="INT",
        help="Speculative draft count K recorded in qwen4-bundle.json when MTP is enabled.",
    )
    ap.add_argument(
        "--draft-vocab",
        choices=prep.DRAFT_VOCAB_CHOICES,
        default=prep.DEFAULT_DRAFT_VOCAB,
        help="Draft-head vocabulary subset when MTP is enabled (default: cjk; 'none' to skip).",
    )
    ap.add_argument(
        "--model-name",
        default=None,
        metavar="NAME",
        help="Override model_name in qwen4-bundle.json and default ZIP name.",
    )
    ap.add_argument(
        "--iq1s-as-iq1m",
        action="store_true",
        help="Pass --iq1s-as-iq1m to prepare_qwen4_gguf.py.",
    )
    ap.add_argument(
        "--compat-bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pass --compat-bf16 to prepare_qwen4_gguf.py (default: on).",
    )
    ap.add_argument(
        "--sha256",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify HF downloads, record bundle file SHA-256 digests, and write <out>.sha256 (default: on).",
    )
    ap.add_argument(
        "--compress",
        action="store_true",
        help="Use ZIP_DEFLATED instead of ZIP_STORED (much slower on ~31 GiB quantized GGUFs).",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing output ZIP or non-empty --work-dir.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve Hugging Face files and print the full plan without downloading or writing.",
    )
    ap.add_argument(
        "--token",
        default=None,
        metavar="TOKEN",
        help="Optional Hugging Face access token (defaults to HF_TOKEN / HUGGING_FACE_HUB_TOKEN).",
    )
    return ap


def check_prepare_dependencies() -> None:
    """Fail fast before downloading multi-GB GGUFs if numpy or regex is missing."""
    missing = [pkg for pkg in ("numpy", "regex") if importlib.util.find_spec(pkg) is None]
    if missing:
        joined = " ".join(missing)
        raise PackageError(
            f"Missing required Python package(s) for Qwen4 preparation: {', '.join(missing)}. "
            f"Install with `pip install {joined}` or run via `uv run --with numpy --with regex`."
        )


def run_package(
    args: argparse.Namespace,
    *,
    tree_fetcher: Callable[..., list[dict[str, Any]]] = fetch_hf_tree,
    downloader: Callable[..., Path] = download_hf_file,
    runner: Callable[..., Any] = subprocess.run,
    python_exe: str | None = None,
    prepare_script: Path | None = None,
    check_deps: bool = True,
    out=None,
) -> int:
    stdout = sys.stdout if out is None else out
    spec = parse_hf_spec(args.hf, quant=args.quant, revision=args.revision)
    resolved = resolve_hf_inputs(
        spec,
        tree_fetcher=tree_fetcher,
        ple_file=args.ple_file,
        mmproj_file=args.mmproj_file,
        no_mmproj=bool(args.no_mmproj),
        mtp_file=args.mtp_file,
        model_name=args.model_name,
        token=args.token,
    )

    out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "dist").resolve()
    out_zip = (
        Path(args.out).resolve()
        if args.out
        else (out_dir / f"{resolved.model_name}.zip").resolve()
    )
    if out_zip.exists() and not args.force and not args.dry_run:
        raise PackageError(f"Output ZIP already exists: {out_zip}. Pass --force to overwrite.")
    if not args.dry_run and check_deps:
        check_prepare_dependencies()

    zip_root = resolved.model_name if args.zip_root is None else args.zip_root.strip("/")
    prep_script = (prepare_script or (Path(__file__).resolve().parent / "prepare_qwen4_gguf.py")).resolve()
    py = python_exe or sys.executable

    if args.dry_run:
        print(f"Hugging Face source: {spec.repo_id}@{spec.revision}" + (f"/{spec.subpath}" if spec.subpath else ""), file=stdout)
        print(f"Model name:          {resolved.model_name} (quant={resolved.quant})", file=stdout)
        print(f"Shard 1:             {resolved.shard1.path} ({resolved.shard1.size} bytes)", file=stdout)
        print(f"PLE / Shard 2:       {resolved.ple.path} ({resolved.ple.size} bytes)", file=stdout)
        print(f"Vision mmproj:       {resolved.mmproj.path if resolved.mmproj else 'none'}", file=stdout)
        if resolved.mtp:
            print(f"MTP source:          {resolved.mtp.path}", file=stdout)
        elif args.mtp_from_shard1:
            print("MTP source:          in-file blk.40 from shard 1", file=stdout)
        else:
            print("MTP source:          none", file=stdout)
        print(f"Output ZIP:          {out_zip} (zip_root={zip_root!r}, compress={bool(args.compress)})", file=stdout)
        return 0

    with tempfile.TemporaryDirectory(prefix="strata-qwen4-hf-") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else (tmp_root / "downloads")
        bundle_dir = (
            Path(args.work_dir).resolve()
            if args.work_dir
            else (tmp_root / "bundle" / resolved.model_name)
        )

        # 1. Download source GGUFs from Hugging Face
        dl_root = cache_dir / spec.repo_id.replace("/", "__") / spec.revision
        shard1_local = downloader(
            spec.repo_id, spec.revision, resolved.shard1, dl_root / resolved.shard1.path,
            token=args.token, verify_sha256=bool(args.sha256), out=stdout,
        )
        ple_local = downloader(
            spec.repo_id, spec.revision, resolved.ple, dl_root / resolved.ple.path,
            token=args.token, verify_sha256=bool(args.sha256), out=stdout,
        )
        mmproj_local: Path | None = None
        if resolved.mmproj is not None:
            mmproj_local = downloader(
                spec.repo_id, spec.revision, resolved.mmproj, dl_root / resolved.mmproj.path,
                token=args.token, verify_sha256=bool(args.sha256), out=stdout,
            )
        mtp_local: Path | None = None
        if resolved.mtp is not None:
            mtp_local = downloader(
                spec.repo_id, spec.revision, resolved.mtp, dl_root / resolved.mtp.path,
                token=args.token, verify_sha256=bool(args.sha256), out=stdout,
            )

        # 2. Prepare bundle via prepare_qwen4_gguf.py
        prep_cmd: list[str] = [
            py, str(prep_script),
            "--gguf", str(shard1_local),
            "--ple-gguf", str(ple_local),
            "--out", str(bundle_dir),
            "--model-name", resolved.model_name,
            # Use hardlink inside temporary staging (zip dereferences to real bytes); copy if keeping work dir.
            "--copy-ple" if args.keep_work else "--link-ple",
            "--compat-bf16" if args.compat_bf16 else "--no-compat-bf16",
            "--sha256" if args.sha256 else "--no-sha256",
        ]
        if resolved.quant:
            prep_cmd.extend(["--quant", resolved.quant])
        if mmproj_local is not None:
            prep_cmd.extend(["--mmproj", str(mmproj_local)])
        if mtp_local is not None:
            prep_cmd.extend(["--mtp-gguf", str(mtp_local)])
        elif args.mtp_from_shard1:
            prep_cmd.append("--mtp-from-shard1")
        if args.mtp_experts:
            prep_cmd.extend(["--mtp-experts", args.mtp_experts])
        if args.mtp_spec is not None:
            prep_cmd.extend(["--mtp-spec", str(args.mtp_spec)])
        if mtp_local is not None or args.mtp_from_shard1:
            prep_cmd.extend(["--draft-vocab", args.draft_vocab])
        if args.iq1s_as_iq1m:
            prep_cmd.append("--iq1s-as-iq1m")
        if args.force:
            prep_cmd.append("--force")

        print(f"[package_qwen4_hf] Preparing bundle in {bundle_dir}", file=stdout, flush=True)
        res = runner(prep_cmd, check=False)
        rc = 0 if res is None else int(getattr(res, "returncode", 0))
        if rc != 0:
            raise PackageError(f"prepare_qwen4_gguf.py failed (exit {rc})")

        # 3. Verify prepared bundle
        verify_cmd = [
            py, str(prep_script),
            "--verify", str(bundle_dir),
            "--sha256" if args.sha256 else "--no-sha256",
        ]
        print(f"[package_qwen4_hf] Verifying prepared bundle {bundle_dir}", file=stdout, flush=True)
        res_v = runner(verify_cmd, check=False)
        rc_v = 0 if res_v is None else int(getattr(res_v, "returncode", 0))
        if rc_v != 0:
            raise PackageError(f"Bundle verification failed (exit {rc_v})")

        # 4. Package into ZIP (+ .sha256)
        create_bundle_zip(
            bundle_dir,
            out_zip,
            zip_root=zip_root,
            compress=bool(args.compress),
            write_sha256=bool(args.sha256),
            out=stdout,
        )

        if args.keep_work and not args.work_dir:
            kept = out_zip.with_suffix("")
            if kept.exists():
                shutil.rmtree(kept)
            shutil.copytree(bundle_dir, kept)
            print(f"[package_qwen4_hf] Kept prepared bundle at: {kept}", file=stdout, flush=True)

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    try:
        return run_package(args)
    except PackageError as exc:
        print(f"[package_qwen4_hf] error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
