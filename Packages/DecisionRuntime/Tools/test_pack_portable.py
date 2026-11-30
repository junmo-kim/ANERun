"""Portable assembly keeps exported graphs, prepared sidecars and an architecture-free manifest."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from pack_portable import assemble


class PackPortableTest(unittest.TestCase):
    def fixture(self, root, graph=b"graph"):
        prepared, source = root / "prepared", root / "source"
        (prepared / "stage0.h16g.aimodelc").mkdir(parents=True)
        (prepared / "licenses").mkdir()
        (prepared / "licenses" / "Qwen.txt").write_text("q")
        for name in ("bpe.bin", "tokens.json", "readout.safetensors", "LICENSE"):
            (prepared / name).write_text(name)
        (source / "stage0.aimodel").mkdir(parents=True)
        (source / "stage0.aimodel" / "main.mlirb").write_bytes(graph)
        (source / "stage0.aimodel" / "main.hash").write_bytes(hashlib.sha256(b"graph").digest())
        (source / "checkpoint").mkdir()
        manifest = {"architecture": "h16g", "assets": [
            {"asset": "stage0.h16g.aimodelc", "functions": ["scan0_0123456789abcdef"],
             "source_hash": hashlib.sha256(b"graph").hexdigest()}]}
        (prepared / "model.json").write_text(json.dumps(manifest))
        return prepared, source

    def test_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared, source = self.fixture(root)
            assemble(prepared, source, root / "out")
            out = root / "out"
            self.assertEqual(sorted(p.name for p in out.iterdir()), [
                "LICENSE", "bpe.bin", "licenses", "model.json", "readout.safetensors", "stage0.aimodel", "tokens.json"])
            manifest = json.loads((out / "model.json").read_text())
            self.assertNotIn("architecture", manifest)
            self.assertEqual(manifest["assets"][0]["asset"], "stage0.aimodel")
            self.assertEqual((out / "licenses" / "Qwen.txt").read_text(), "q")

    def test_rejects_changed_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared, source = self.fixture(root, graph=b"other")
            with self.assertRaisesRegex(ValueError, "Source bytes differ"):
                assemble(prepared, source, root / "out")
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
