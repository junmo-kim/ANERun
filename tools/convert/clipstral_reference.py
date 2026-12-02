"""Independent CPU/FP32 references from the pinned Mistral-Multimodal-Embed-1B text tower.

The model runs through its own modeling code (transformers, trust_remote_code) on the CPU in float32.
Causal attention of long inputs is evaluated in query chunks with the same SDPA math, so memory stays
bounded at 131,072 tokens.

    python -I clipstral_reference.py --hf-dir DIR --out DIR             # selftest.json + selftest.bin
    python -I clipstral_reference.py --hf-dir DIR --ids ids.json --vectors out.json   # vectors for given ids
"""
import argparse
import json
from pathlib import Path
import sys

DIM = 1024
BOS, EOS = 1, 2
FORMAT = "anerun-mistral-selftest/1"
SHORT_CASES = {
    "english": "The capital of China is Beijing.",
    "korean": "서울에서 부산까지 기차로 얼마나 걸리나요?",
    "code": "def clamp(x, lo, hi):\n    return min(max(x, lo), hi)\n",
}
LONG_LINE = (
    "{i:05d} | 서울에서 부산까지 | 北京与東京 | Café ☕️ | العربية | 👩🏽‍💻\n"
    "    results[{i}] = min(max(value, 0), 4096)  # bounded result\n"
)
TILED_LINES = 12


def tokenizer(hf_dir):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(hf_dir) / "tokenizer.json"))


def encode(tok, text):
    ids = tok.encode(text, add_special_tokens=True).ids
    if ids[:1] != [BOS] or ids[-1:] != [EOS] or EOS in ids[:-1]:
        raise ValueError("expected <s> text </s> from the Hugging Face tokenizer")
    return ids


def model_for(hf_dir):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel

    model = AutoModel.from_pretrained(hf_dir, local_files_only=True, trust_remote_code=True,
                                      dtype=torch.float32).eval()
    module = sys.modules[type(model).__module__]
    sdpa = F.scaled_dot_product_attention

    def chunked(q, k, v, attn_mask=None, is_causal=False, **kwargs):
        if attn_mask is not None or not is_causal or q.shape[-2] <= 4096:
            return sdpa(q, k, v, attn_mask=attn_mask, is_causal=is_causal, **kwargs)
        n = q.shape[-2]
        out = torch.empty_like(q)
        positions = torch.arange(n)
        for start in range(0, n, 1024):
            stop = min(start + 1024, n)
            mask = positions[:stop][None, :] <= positions[start:stop, None]
            out[..., start:stop, :] = sdpa(q[..., start:stop, :], k[..., :stop, :], v[..., :stop, :], attn_mask=mask)
        return out

    namespace = {name: getattr(F, name) for name in dir(F) if not name.startswith("__")}
    namespace["scaled_dot_product_attention"] = staticmethod(chunked)
    module.F = type("ChunkedFunctional", (), namespace)
    return model


def embed(model, ids):
    import numpy as np
    import torch

    with torch.inference_mode():
        vector = model.get_text_features(torch.tensor([ids], dtype=torch.long))[0].float().numpy().copy()
    if vector.shape != (DIM,) or not np.isfinite(vector).all():
        raise ValueError("invalid reference embedding")
    return vector


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def generate(hf_dir, out):
    """Write selftest.json and packed raw little-endian f32 normalized embeddings."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tok = tokenizer(hf_dir)
    model = model_for(hf_dir)
    def lines(start, count):
        return encode(tok, "".join(LONG_LINE.format(i=i) for i in range(start, start + count)))

    short = [encode(tok, SHORT_CASES[name]) for name in ("english", "korean", "code")]
    # Each packed route fills more rows than the next smaller bucket, with several texts per call.
    routes = {
        "embed_64": short,
        "embed_256": [lines(100, 3), short[0], short[2]],
        "embed_512": [lines(200, 6), short[1]],
        "embed_1024": [lines(0, TILED_LINES)] + short,
        "embed_2048": [lines(300, 23), lines(400, 6), short[0]],
        "tiled": [lines(0, TILED_LINES)],
    }
    previous = 0
    for function, sequences in routes.items():
        if function == "tiled":
            continue
        length = int(function.split("_")[1])
        rows = sum(map(len, sequences))
        if not previous < rows <= length or len(sequences) > max(8, length // 32):
            raise ValueError(f"{function} self-test rows {rows} do not fill ({previous}, {length}]")
        previous = length
    if len(routes["tiled"][0]) <= 64:
        raise ValueError("the tiled self-test must exceed the smallest bucket")
    cases = []
    with (out / "selftest.bin").open("wb") as vectors:
        for function, sequences in routes.items():
            cases.append({"function": function, "kind": "route", "sequences": sequences, "offset": vectors.tell()})
            for ids in sequences:
                vectors.write(embed(model, ids).astype("<f4").tobytes())
    write_json(out / "selftest.json", {"format": FORMAT, "cases": cases})
    print(f"[selftest] {len(cases)} routes, tiled {len(routes['tiled'][0])} tokens", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--out", help="write selftest.json and selftest.bin here")
    ap.add_argument("--ids", help="JSON list of {id, ids} cases to embed (ids include <s> and </s>)")
    ap.add_argument("--vectors", help="output JSON list of {id, ids, embedding} for --ids (MistralHardwareTests input)")
    a = ap.parse_args()
    if a.ids:
        model = model_for(a.hf_dir)
        cases = json.loads(Path(a.ids).read_text())
        for case in cases:
            case["embedding"] = embed(model, case["ids"]).tolist()
        Path(a.vectors).write_text(json.dumps(cases))
    else:
        generate(a.hf_dir, a.out)


if __name__ == "__main__":
    main()
