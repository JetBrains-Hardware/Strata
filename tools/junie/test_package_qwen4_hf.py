"""Unit tests for tools/junie/package_qwen4_hf.py."""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import package_qwen4_hf as pkg  # noqa: E402


def _fake_tree_factory() -> dict[tuple[str, str, str | None], list[dict]]:
    return {
        ("unsloth/Qwen4-35B-A3B-GGUF", "main", None): [
            {"type": "directory", "path": "UD-Q3_K_XL"},
            {"type": "directory", "path": "MTP"},
            {
                "type": "file",
                "path": "mmproj-BF16.gguf",
                "size": 902822144,
                "lfs": {"oid": "a" * 64, "size": 902822144},
            },
            {
                "type": "file",
                "path": "mmproj-F16.gguf",
                "size": 899283200,
                "lfs": {"oid": "b" * 64, "size": 899283200},
            },
        ],
        ("unsloth/Qwen4-35B-A3B-GGUF", "main", "UD-Q3_K_XL"): [
            {
                "type": "file",
                "path": "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
                "size": 19360743520,
                "lfs": {"oid": "1" * 64, "size": 19360743520},
            },
            {
                "type": "file",
                "path": "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf",
                "size": 11520258240,
                "lfs": {"oid": "2" * 64, "size": 11520258240},
            },
        ],
        ("unsloth/Qwen4-35B-A3B-GGUF", "main", "MTP"): [
            {
                "type": "file",
                "path": "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
                "size": 2006805984,
                "lfs": {"oid": "3" * 64, "size": 2006805984},
            },
        ],
    }


class TestParseHFSpec(unittest.TestCase):
    def test_tree_url(self) -> None:
        spec = pkg.parse_hf_spec(
            "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL"
        )
        self.assertEqual(spec, pkg.HFSpec("unsloth/Qwen4-35B-A3B-GGUF", "main", "UD-Q3_K_XL"))

    def test_blob_url_uses_parent_folder(self) -> None:
        spec = pkg.parse_hf_spec(
            "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/rev1/UD-Q3_K_XL/foo-00001-of-00002.gguf"
        )
        self.assertEqual(spec, pkg.HFSpec("unsloth/Qwen4-35B-A3B-GGUF", "rev1", "UD-Q3_K_XL"))

    def test_repo_id_with_quant(self) -> None:
        spec = pkg.parse_hf_spec("unsloth/Qwen4-35B-A3B-GGUF", quant="UD-Q3_K_XL")
        self.assertEqual(spec, pkg.HFSpec("unsloth/Qwen4-35B-A3B-GGUF", "main", "UD-Q3_K_XL"))

    def test_inline_repo_quant(self) -> None:
        spec = pkg.parse_hf_spec("unsloth/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL")
        self.assertEqual(spec, pkg.HFSpec("unsloth/Qwen4-35B-A3B-GGUF", "main", "UD-Q3_K_XL"))

    def test_conflicting_quant_rejected(self) -> None:
        with self.assertRaises(pkg.PackageError):
            pkg.parse_hf_spec(
                "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL",
                quant="UD-Q4_K_XL",
            )

    def test_invalid_spec_rejected(self) -> None:
        with self.assertRaises(pkg.PackageError):
            pkg.parse_hf_spec("just-one-part")
        with self.assertRaises(pkg.PackageError):
            pkg.parse_hf_spec("https://example.com/unsloth/Qwen4")


class TestResolveAndPackage(unittest.TestCase):
    def _fetcher(self, repo_id: str, revision: str, subpath: str | None = None, *, token=None):
        trees = _fake_tree_factory()
        key = (repo_id, revision, subpath)
        if key not in trees:
            raise pkg.PackageError(f"Missing fake tree {key}")
        return trees[key]

    def test_resolve_auto_discovers_shards_and_bf16_mmproj(self) -> None:
        spec = pkg.parse_hf_spec(
            "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL"
        )
        resolved = pkg.resolve_hf_inputs(spec, tree_fetcher=self._fetcher)
        self.assertEqual(resolved.shard1.name, "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf")
        self.assertEqual(resolved.ple.name, "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf")
        self.assertIsNotNone(resolved.mmproj)
        assert resolved.mmproj is not None
        self.assertEqual(resolved.mmproj.name, "mmproj-BF16.gguf")
        self.assertIsNone(resolved.mtp)
        self.assertEqual(resolved.quant, "UD-Q3_K_XL")
        self.assertEqual(resolved.model_name, "Qwen4-35B-A3B-UD-Q3_K_XL")

    def test_resolve_supports_no_mmproj_and_mtp_file(self) -> None:
        spec = pkg.parse_hf_spec("unsloth/Qwen4-35B-A3B-GGUF", quant="UD-Q3_K_XL")
        resolved = pkg.resolve_hf_inputs(
            spec,
            tree_fetcher=self._fetcher,
            no_mmproj=True,
            mtp_file="MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
        )
        self.assertIsNone(resolved.mmproj)
        self.assertIsNotNone(resolved.mtp)
        assert resolved.mtp is not None
        self.assertEqual(resolved.mtp.path, "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf")

    def test_dry_run_prints_plan_without_downloading(self) -> None:
        buf = io.StringIO()
        args = pkg.build_parser().parse_args([
            "--hf", "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL",
            "--out", "out.zip",
            "--dry-run",
        ])
        rc = pkg.run_package(
            args,
            tree_fetcher=self._fetcher,
            downloader=lambda *a, **kw: self.fail("downloader must not run in --dry-run"),
            runner=lambda *a, **kw: self.fail("runner must not run in --dry-run"),
            out=buf,
        )
        self.assertEqual(rc, 0)
        text = buf.getvalue()
        self.assertIn("UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf", text)
        self.assertIn("mmproj-BF16.gguf", text)

    def test_end_to_end_mock_download_prepare_verify_and_zip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_zip = root / "dist" / "Qwen4-35B-A3B-UD-Q3_K_XL.zip"
            recorded_cmds: list[list[str]] = []

            def fake_download(repo_id, revision, hf_file, dest: Path, **kw) -> Path:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(f"fixture:{hf_file.name}".encode("utf-8"))
                return dest

            def fake_runner(cmd: list[str], check: bool = False):
                recorded_cmds.append(cmd)
                if "--verify" in cmd:
                    return subprocess.CompletedProcess(cmd, 0)
                bundle_dir = Path(cmd[cmd.index("--out") + 1])
                (bundle_dir / "pack" / "tokenizer").mkdir(parents=True, exist_ok=True)
                (bundle_dir / "trunk40.gguf").write_bytes(b"trunk")
                (bundle_dir / "ple.gguf").write_bytes(b"ple")
                (bundle_dir / "pack" / "dense.bin").write_bytes(b"dense")
                (bundle_dir / "expert-profile-40x256.bin").write_bytes(b"profile")
                (bundle_dir / "mmproj-BF16.gguf").write_bytes(b"mmproj")
                (bundle_dir / "qwen4-bundle.json").write_text(
                    json.dumps({"schema_version": 1, "model_name": "Qwen4-35B-A3B-UD-Q3_K_XL"}),
                    encoding="utf-8",
                )
                return subprocess.CompletedProcess(cmd, 0)

            args = pkg.build_parser().parse_args([
                "--hf", "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL",
                "--out", str(out_zip),
                "--cache-dir", str(root / "cache"),
            ])
            buf = io.StringIO()
            rc = pkg.run_package(
                args,
                tree_fetcher=self._fetcher,
                downloader=fake_download,
                runner=fake_runner,
                check_deps=False,
                out=buf,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(recorded_cmds), 2)
            self.assertIn("--gguf", recorded_cmds[0])
            self.assertIn("--mmproj", recorded_cmds[0])
            self.assertIn("--verify", recorded_cmds[1])

            self.assertTrue(out_zip.is_file())
            sha_file = out_zip.with_name(out_zip.name + ".sha256")
            self.assertTrue(sha_file.is_file())
            expected_sha = hashlib.sha256(out_zip.read_bytes()).hexdigest()
            self.assertEqual(
                sha_file.read_text(encoding="utf-8").strip(),
                f"{expected_sha}  {out_zip.name}",
            )

            with zipfile.ZipFile(out_zip) as zf:
                names = set(zf.namelist())
                self.assertIn("Qwen4-35B-A3B-UD-Q3_K_XL/qwen4-bundle.json", names)
                self.assertIn("Qwen4-35B-A3B-UD-Q3_K_XL/trunk40.gguf", names)
                self.assertIn("Qwen4-35B-A3B-UD-Q3_K_XL/ple.gguf", names)
                self.assertIn("Qwen4-35B-A3B-UD-Q3_K_XL/pack/dense.bin", names)
                self.assertIn("Qwen4-35B-A3B-UD-Q3_K_XL/mmproj-BF16.gguf", names)
                # Default is ZIP_STORED for large GGUFs
                info = zf.getinfo("Qwen4-35B-A3B-UD-Q3_K_XL/trunk40.gguf")
                self.assertEqual(info.compress_type, zipfile.ZIP_STORED)


if __name__ == "__main__":
    unittest.main()
