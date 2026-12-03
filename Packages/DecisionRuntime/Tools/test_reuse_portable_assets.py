"""Unchanged graphs keep the previous package's bytes; changed graphs keep the new export."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from reuse_portable_assets import reuse


def package(root, assets, vision=None):
    root.mkdir(parents=True)
    manifest = {"assets": [], "embedding_lookup": {"assets": []}}
    for name, (functions, data) in assets.items():
        (root / name).mkdir()
        (root / name / "main.mlirb").write_bytes(data)
        record = {"asset": name, "functions": functions, "source_hash": hashlib.sha256(data).hexdigest()}
        (manifest["embedding_lookup"]["assets"] if name.startswith("lookup") else manifest["assets"]).append(record)
    if vision:
        name, functions, data = vision
        (root / name).mkdir()
        (root / name / "main.mlirb").write_bytes(data)
        manifest.update(vision_asset=name, vision_functions=functions,
                        vision_source_hash=hashlib.sha256(data).hexdigest())
    (root / "model.json").write_text(json.dumps(manifest))
    return root


class ReuseTest(unittest.TestCase):
    def test_reuses_unchanged_graphs_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = package(Path(tmp) / "old", {
                "stage0.aimodel": (["scan0_aaaa"], b"old stage"),
                "lookup0.aimodel": (["lookup0"], b"old bank"),
                "mixer.aimodel": (["valenMixer_1234"], b"old mixer"),
            }, vision=("vision.aimodel", ["p1024"], b"old vision"))
            new = package(Path(tmp) / "new", {
                "stage0.aimodel": (["scan0_bbbb"], b"new stage"),
                "lookup0.aimodel": (["lookup0"], b"new bank bytes"),
                "mixer.aimodel": (["valenMixer_1234"], b"new mixer bytes"),
            }, vision=("vision.aimodel", ["p1024"], b"new vision bytes"))
            self.assertEqual(sorted(reuse(new, old)), ["lookup0.aimodel", "mixer.aimodel", "vision.aimodel"])
            self.assertEqual((new / "stage0.aimodel" / "main.mlirb").read_bytes(), b"new stage")
            self.assertEqual((new / "mixer.aimodel" / "main.mlirb").read_bytes(), b"old mixer")
            manifest = json.loads((new / "model.json").read_text())
            self.assertEqual(manifest["embedding_lookup"]["assets"][0]["source_hash"],
                             hashlib.sha256(b"old bank").hexdigest())
            self.assertEqual(manifest["vision_source_hash"], hashlib.sha256(b"old vision").hexdigest())
            self.assertEqual(manifest["assets"][0]["source_hash"], hashlib.sha256(b"new stage").hexdigest())

    def test_rejects_a_previous_package_that_does_not_match_its_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = package(Path(tmp) / "old", {"mixer.aimodel": (["valenMixer_1234"], b"old mixer")})
            (old / "mixer.aimodel" / "main.mlirb").write_bytes(b"tampered")
            new = package(Path(tmp) / "new", {"mixer.aimodel": (["valenMixer_1234"], b"new mixer")})
            with self.assertRaisesRegex(ValueError, "Previous source bytes differ"):
                reuse(new, old)


if __name__ == "__main__":
    unittest.main()
