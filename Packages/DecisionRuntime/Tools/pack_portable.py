"""Assemble a portable-v1 source directory from an export and the bundle prepared from it.

The output holds the exported .aimodel graphs, the prepared bundle's final-form
sidecars (tokenizer tables, configuration, runtime weights, notices) and an
architecture-free model.json. Index it with tools/decision_manifest.py --portable.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepared_assets(node):
    """Every compiled asset entry, including GLiDE-9B's operator groups."""
    if isinstance(node, dict):
        if "asset" in node:
            yield node
        else:
            for value in node.values():
                yield from prepared_assets(value)
    elif isinstance(node, list):
        for value in node:
            yield from prepared_assets(value)


def assemble(prepared, source, output):
    manifest = json.loads((prepared / "model.json").read_text())
    arch = manifest.pop("architecture")
    suffix = f".{arch}.aimodelc"
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "portable"
        stage.mkdir()
        for item in prepared_assets(manifest):
            if not item["asset"].endswith(suffix):
                raise ValueError(f"Expected a prepared asset: {item['asset']}")
            name = item["asset"].removesuffix(suffix) + ".aimodel"
            graph = source / name
            if graph.is_symlink() or any(p.is_symlink() for p in graph.rglob("*")):
                raise ValueError(f"Unexpected link in {name}")
            if digest(graph / "main.mlirb") != item["source_hash"]:
                raise ValueError(f"Source bytes differ from the prepared manifest: {name}")
            shutil.copytree(graph, stage / name)
            item["asset"] = name
        if manifest.get("vision_asset"):
            if not manifest["vision_asset"].endswith(suffix):
                raise ValueError(f"Expected a prepared asset: {manifest['vision_asset']}")
            name = manifest["vision_asset"].removesuffix(suffix) + ".aimodel"
            graph = source / name
            if graph.is_symlink() or any(p.is_symlink() for p in graph.rglob("*")):
                raise ValueError(f"Unexpected link in {name}")
            if digest(graph / "main.mlirb") != manifest["vision_source_hash"]:
                raise ValueError(f"Source bytes differ from the prepared manifest: {name}")
            shutil.copytree(graph, stage / name)
            manifest["vision_asset"] = name
        for path in prepared.iterdir():
            if path.name == "model.json" or path.name.endswith(".aimodelc") or path.name.startswith("."):
                continue
            if path.is_symlink():
                raise ValueError(f"Unexpected link: {path.name}")
            (shutil.copytree if path.is_dir() else shutil.copyfile)(path, stage / path.name)
        (stage / "model.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path, help="bundle written by prepare.py")
    parser.add_argument("source", type=Path, help="export written by export_base.py")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    assemble(args.prepared, args.source, args.output)
