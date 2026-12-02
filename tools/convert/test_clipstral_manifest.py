"""Merging the Clipstral vision section into the mistral-multimodal-embed manifest, with filesystem-only fixtures."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import clipstral_vision
import manifest

SIGNATURES = {"image_256": {"inputs": [{"name": "patches", "shape": [1, 256, 588], "dtype": "float16"}],
                            "outputs": [{"name": "embedding", "shape": [1, 1024], "dtype": "float32"}]}}


def dist_fixture(root):
    package = root / "ClipstralVision.mlpackage"
    (package / "Data/com.apple.CoreML/weights").mkdir(parents=True)
    (package / "Manifest.json").write_text("{}")
    (package / "Data/com.apple.CoreML/model.mlmodel").write_bytes(b"model")
    (package / "Data/com.apple.CoreML/weights/weight.bin").write_bytes(b"weights")
    (root / "vision-selftest.json").write_text("{}")
    (root / "vision-selftest.bin").write_bytes(b"\0" * 8)
    files = sorted(p for p in package.rglob("*") if p.is_file()) + [root / "vision-selftest.json", root / "vision-selftest.bin"]
    section = {
        "package": "ClipstralVision", "source": {"revision": clipstral_vision.REVISION}, "functions": SIGNATURES,
        "selftest": {"files": ["vision-selftest.json", "vision-selftest.bin"]},
        "files": [{"path": p.relative_to(root).as_posix(), "size": p.stat().st_size, "sha256": manifest.sha256(p)}
                  for p in files],
    }
    (root / "vision-manifest.json").write_text(json.dumps(section))
    return files


class MergedSectionTests(unittest.TestCase):
    def test_section_drops_its_file_list_and_returns_the_files(self):
        with TemporaryDirectory() as tmp, patch.object(manifest, "signatures", return_value=SIGNATURES):
            root = Path(tmp)
            files = dist_fixture(root)
            section, paths = clipstral_vision.merged_section(root)
            self.assertNotIn("files", section)
            self.assertEqual(section["functions"], SIGNATURES)
            self.assertEqual(paths, files)
            # A compiled copy, when present, is listed like the text build lists its own.
            (root / "ClipstralVision.mlmodelc").mkdir()
            (root / "ClipstralVision.mlmodelc/model.mil").write_text("mil")
            _, compiled = clipstral_vision.merged_section(root)
            self.assertEqual(compiled[-1], root / "ClipstralVision.mlmodelc/model.mil")

    def test_a_stale_section_is_refused(self):
        with TemporaryDirectory() as tmp, patch.object(manifest, "signatures", return_value=SIGNATURES):
            root = Path(tmp)
            dist_fixture(root)
            (root / "vision-selftest.bin").write_bytes(b"\1" * 8)
            with self.assertRaises(ValueError):
                clipstral_vision.merged_section(root)
        with TemporaryDirectory() as tmp, patch.object(manifest, "signatures", return_value=SIGNATURES):
            root = Path(tmp)
            dist_fixture(root)
            (root / "ClipstralVision.mlpackage/extra.bin").write_bytes(b"x")
            with self.assertRaises(ValueError):
                clipstral_vision.merged_section(root)
        with TemporaryDirectory() as tmp, patch.object(manifest, "signatures", return_value={}):
            root = Path(tmp)
            dist_fixture(root)
            with self.assertRaises(ValueError):
                clipstral_vision.merged_section(root)


if __name__ == "__main__":
    unittest.main()
