"""Carry unchanged graphs over from the previously published portable package.

Core AI keys a device specialization by the function name. An asset whose function
names did not change keeps its key, but a fresh export writes different bytes, so a
Mac that installed the previous package rejects the new one ("native resources
differ"). Copying the previous bytes for those assets keeps both packages identical
where their graphs are identical. Run decision_manifest.py again afterwards.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

FIELDS = (("asset", "functions", "source_hash"),
          ("vision_asset", "vision_functions", "vision_source_hash"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records(node):
    """Every (dict, field names) pair that names a graph asset."""
    if isinstance(node, dict):
        for names in FIELDS:
            if names[0] in node:
                yield node, names
        for value in node.values():
            yield from records(value)
    elif isinstance(node, list):
        for value in node:
            yield from records(value)


def reuse(new, old):
    manifest = json.loads((new / "model.json").read_text())
    previous = {r[n[0]]: (r[n[1]], r[n[2]]) for r, n in records(json.loads((old / "model.json").read_text()))}
    reused = []
    for record, (asset, functions, source_hash) in records(manifest):
        name = record[asset]
        if name not in previous or previous[name][0] != record[functions]:
            continue
        old_hash = previous[name][1]
        if digest(old / name / "main.mlirb") != old_hash:
            raise ValueError(f"Previous source bytes differ from its manifest: {name}")
        if record[source_hash] != old_hash:
            shutil.rmtree(new / name)
            shutil.copytree(old / name, new / name)
            record[source_hash] = old_hash
            reused.append(name)
    (new / "model.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return reused


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new", type=Path, help="portable source written by pack_portable.py (changed in place)")
    parser.add_argument("previous", type=Path, help="the previously published portable source")
    args = parser.parse_args()
    names = reuse(args.new, args.previous)
    print(f"reused {len(names)} assets: {', '.join(sorted(names)[:8])}{' …' if len(names) > 8 else ''}")
