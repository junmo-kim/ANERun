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

    def test_operator_groups(self):
        # GLiDE-9B keeps lookup banks and its head outside the stage list.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared, source = self.fixture(root)
            manifest = json.loads((prepared / "model.json").read_text())
            stage = manifest["assets"][0]
            for name in ("lookup0", "head"):
                (prepared / f"{name}.h16g.aimodelc").mkdir()
                (source / f"{name}.aimodel").mkdir()
                (source / f"{name}.aimodel" / "main.mlirb").write_bytes(b"graph")
            manifest["embedding_lookup"] = {"bank_size": 4096, "assets": [
                dict(stage, asset="lookup0.h16g.aimodelc", functions=["lookup0"])]}
            manifest["decision_head"] = dict(stage, asset="head.h16g.aimodelc", functions=["readout"])
            (prepared / "vision.h16g.aimodelc").mkdir()
            (source / "vision.aimodel").mkdir()
            (source / "vision.aimodel" / "main.mlirb").write_bytes(b"graph")
            manifest["vision_asset"] = "vision.h16g.aimodelc"
            manifest["vision_source_hash"] = stage["source_hash"]
            manifest["vision_functions"] = ["p1024_01234567"]
            (prepared / "model.json").write_text(json.dumps(manifest))
            assemble(prepared, source, root / "out")
            out = json.loads((root / "out" / "model.json").read_text())
            self.assertEqual(out["embedding_lookup"]["assets"][0]["asset"], "lookup0.aimodel")
            self.assertEqual(out["decision_head"]["asset"], "head.aimodel")
            self.assertEqual(out["vision_asset"], "vision.aimodel")
            self.assertTrue((root / "out" / "head.aimodel" / "main.mlirb").is_file())
            self.assertTrue((root / "out" / "vision.aimodel" / "main.mlirb").is_file())

    def test_rejects_changed_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared, source = self.fixture(root, graph=b"other")
            with self.assertRaisesRegex(ValueError, "Source bytes differ"):
                assemble(prepared, source, root / "out")
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
