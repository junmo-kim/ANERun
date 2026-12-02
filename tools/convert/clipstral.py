"""Mistral-Multimodal-Embed-1B ("Clipstral") text tower for Core ML on the Neural Engine.

The host runs the tower as fixed-shape functions, so the text length is bounded only by the
configured token cap:
  pre{L}   h (1,T,D) fp16 -> q, k, v (1,T,D): projections of the input RMSNorm output, which the
           host computes in FP32 from its residual. A per-row norm scale rounded to FP16 inside the
           graph scales q and k of the row coherently and shifts its attention logits; on the ANE
           that alone lowered a 4,000-token case to cosine 0.99984. The q/k rows of each head are
           reordered from interleaved RoPE pairs to [even | odd], so the host rotates contiguous
           halves in FP32. q.k is unchanged because both sides use the same order.
  window   q (1,H,T,Dh), k/v (nb,H,B,Dh) consecutive key blocks, qpos (1,1,T,1), kpos (1,1,1,nb*B)
           -> out (1,H,T,Dh) normalized inside the window, peak and mass (1,H,T,1). A key is
           visible when kpos <= qpos, so the causal and padding mask is an input. The host merges
           windows with the log-sum-exp rule in FP32.
  post{L}  xs, o (1,T,D) -> a = o_proj(o), d = mlp(norm(xs + a)). The host keeps the residual
           in FP32: x += a + d.
  embed_64 the whole tower over 64 packed rows with a block-diagonal causal bias, pooling the raw
           residual at each text's EOS row. The host applies the final norm and the projection.

FP16 guards, sized from FP32 activation ranges (residual max ~890 at the BOS row):
  * RMSNorm divides each row by max|x|/16 and sums squares with a matmul (no overflow, matmul
    accumulation precision).
  * Projections scale both operands by powers of two so small products are not flushed on the
    Neural Engine; the sum is scaled back exactly.
  * SiLU uses only nonpositive exponents.
  * Attention weights are normalized inside the window and multiplied by 64 before @V.
"""
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

HIDDEN, HEADS, HEAD_DIM, INTERMEDIATE, LAYERS = 1792, 14, 128, 4864, 14
VOCAB, PROJECTION = 131072, 1024
BOS, EOS = 1, 2
EPS = 1e-5
THETA = 1_000_000.0
TILE = 2048          # query rows per pre/post/window call, and keys per stored block
QUERY_BLOCK = 256    # query rows per in-graph score tensor (1,H,256,2048)
WINDOW_BLOCKS = (1, 4)  # key blocks per window function
PACKED = 64
PACKED_SLOTS = 8
PROB_SCALE = 64.0
MASKED = -30000.0
GUARD = {"qkv": (32.0, 2.0), "o": (32.0, 2.0), "inner": (32.0, 4.0), "down": (16.0, 4.0)}
PREFIX = "text_model."


def half_split(w, heads=HEADS, dh=HEAD_DIM):
    """Reorder each head's output rows from interleaved pairs to [even | odd]."""
    order = torch.cat((torch.arange(0, dh, 2), torch.arange(1, dh, 2)))
    return w.reshape(heads, dh, -1)[:, order].reshape(heads * dh, -1)


class Weights:
    """The text tower in float32, with q/k rows already in rotate-half order."""

    def __init__(self, hf_dir):
        with open(f"{hf_dir}/config.json") as source:
            cfg = json.load(source)
        expected = {"text_dim": HIDDEN, "text_num_attention_heads": HEADS, "text_head_dim": HEAD_DIM,
                    "text_intermediate_size": INTERMEDIATE, "text_num_hidden_layers": LAYERS,
                    "text_vocab_size": VOCAB, "projection_dim": PROJECTION, "eos_token_id": EOS,
                    "text_norm_eps": EPS, "text_rope_theta": THETA}
        for key, value in expected.items():
            if cfg.get(key) != value:
                raise ValueError(f"config {key} is {cfg.get(key)!r}, expected {value!r}")
        f = safe_open(f"{hf_dir}/model.safetensors", "pt")

        def g(name):
            return f.get_tensor(PREFIX + name).float()

        self.norm = g("norm.weight")
        self.layers = []
        for i in range(LAYERS):
            p = f"layers.{i}."
            a, m = p + "self_attn.", p + "mlp."
            self.layers.append({
                "input_norm": g(p + "input_layernorm.weight"),
                "post_norm": g(p + "post_attention_layernorm.weight"),
                "q": half_split(g(a + "q_proj.weight")),
                "k": half_split(g(a + "k_proj.weight")),
                "v": g(a + "v_proj.weight"),
                "o": g(a + "o_proj.weight"),
                "gate": g(m + "gate_proj.weight"),
                "up": g(m + "up_proj.weight"),
                "down": g(m + "down_proj.weight"),
            })


class Linear(nn.Module):
    """x @ w.T with power-of-two operand scales: (x * s_x) @ (w * s_w).T / (s_x * s_w)."""

    def __init__(self, w, scales=None):
        super().__init__()
        weight_scale, input_scale = scales or (1.0, 1.0)
        self.input_scale = input_scale
        self.output_scale = 1.0 / (weight_scale * input_scale)
        self.weight = nn.Parameter(w * weight_scale, requires_grad=False)

    def forward(self, x):
        if self.input_scale != 1.0:
            x = x * self.input_scale
        y = F.linear(x, self.weight)
        return y * self.output_scale if self.output_scale != 1.0 else y


def silu(x, guard=True):
    if not guard:
        return F.silu(x)
    # Sigmoid from nonpositive exponents so small negative gates survive in FP16.
    return x * torch.exp(torch.clamp(x, max=0.0)) / (1 + torch.exp(-x.abs()))


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * w over the last axis, bounded for FP16."""

    def __init__(self, w, eps=EPS):
        super().__init__()
        self.weight = nn.Parameter(w.clone(), requires_grad=False)
        self.root = math.sqrt(eps)
        self.dot = 8 / math.sqrt(w.numel())
        self.register_buffer("ones", torch.ones(w.numel(), 1), persistent=False)

    def forward(self, x):
        scale = torch.clamp(x.abs().amax(-1, keepdim=True) / 16, min=self.root)
        y = x / scale
        t = y * self.dot
        e = (8 * self.root) / scale
        energy = torch.matmul(t * t, self.ones) + e * e
        return y * (8 * torch.rsqrt(energy)) * self.weight


def scales(guard, key):
    return GUARD[key] if guard else None


class Pre(nn.Module):
    """q, k, v projections. With norm=False the input is the normalized hidden state."""

    def __init__(self, layer, guard=True, norm=False):
        super().__init__()
        self.norm = RMSNorm(layer["input_norm"]) if norm else None
        self.q = Linear(layer["q"], scales(guard, "qkv"))
        self.k = Linear(layer["k"], scales(guard, "qkv"))
        self.v = Linear(layer["v"], scales(guard, "qkv"))

    def forward(self, h):
        if self.norm is not None:
            h = self.norm(h)
        return self.q(h), self.k(h), self.v(h)


class Post(nn.Module):
    def __init__(self, layer, guard=True):
        super().__init__()
        self.guard = guard
        self.o = Linear(layer["o"], scales(guard, "o"))
        self.norm = RMSNorm(layer["post_norm"])
        self.gate = Linear(layer["gate"], scales(guard, "inner"))
        self.up = Linear(layer["up"], scales(guard, "inner"))
        self.down = Linear(layer["down"], scales(guard, "down"))

    def mlp(self, x):
        h = self.norm(x)
        return self.down(silu(self.gate(h), self.guard) * self.up(h))

    def forward(self, xs, o):
        a = self.o(o)
        return a, self.mlp(xs + a)


def attend(q, keys, values, masks, prob_scale=PROB_SCALE):
    """Softmax attention of q (1,H,R,Dh) over key blocks. Returns the output normalized over all
    blocks, the row peak and the row mass sum(exp(s - peak))."""
    scores = [torch.matmul(q, k.transpose(-1, -2)) + m for k, m in zip(keys, masks)]
    peak = scores[0].amax(-1, keepdim=True)
    for s in scores[1:]:
        peak = torch.maximum(peak, s.amax(-1, keepdim=True))
    exps = [torch.exp(s - peak) for s in scores]
    ones = torch.ones(int(keys[0].shape[-2]), 1, dtype=q.dtype)
    mass = torch.matmul(exps[0], ones)
    for e in exps[1:]:
        mass = mass + torch.matmul(e, ones)
    weight = prob_scale / mass
    out = torch.matmul(exps[0] * weight, values[0])
    for e, v in zip(exps[1:], values[1:]):
        out = out + torch.matmul(e * weight, v)
    return out * (1.0 / prob_scale), peak, mass


class Window(nn.Module):
    """Attention of one query tile over `blocks` consecutive key blocks."""

    def __init__(self, blocks, rows=TILE, block=TILE, query_block=QUERY_BLOCK):
        super().__init__()
        self.blocks, self.rows, self.block, self.query_block = blocks, rows, block, query_block

    def forward(self, q, k, v, qpos, kpos):
        outs, peaks, masses = [], [], []
        for start in range(0, self.rows, self.query_block):
            rows = slice(start, start + self.query_block)
            masks = []
            for b in range(self.blocks):
                hidden = kpos[..., b * self.block:(b + 1) * self.block] > qpos[:, :, rows]
                masks.append(hidden.to(q.dtype) * MASKED)
            o, p, m = attend(q[:, :, rows], [k[b:b + 1] for b in range(self.blocks)],
                             [v[b:b + 1] for b in range(self.blocks)], masks)
            outs.append(o)
            peaks.append(p)
            masses.append(m)
        return torch.cat(outs, 2), torch.cat(peaks, 2), torch.cat(masses, 2)


def rotary_tables(rows):
    """cos/sin (rows, Dh/2) in the source model's float32 convention."""
    inverse = 1.0 / (THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    phase = torch.outer(torch.arange(rows, dtype=torch.float32), inverse)
    return phase.cos(), phase.sin()


class Packed(nn.Module):
    """The whole tower over packed rows. bias (1,1,S,S) is additive (0 or MASKED). pool (K,S)
    selects each text's EOS row; the output is the raw residual there (fp32)."""

    def __init__(self, weights, rows=PACKED, guard=True):
        super().__init__()
        self.rows = rows
        self.pre = nn.ModuleList(Pre(layer, guard, norm=True) for layer in weights.layers)
        self.post = nn.ModuleList(Post(layer, guard) for layer in weights.layers)
        cos, sin = rotary_tables(rows)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def heads(self, x):
        return x.reshape(1, self.rows, HEADS, HEAD_DIM).transpose(1, 2)

    def rotate(self, x):
        half = HEAD_DIM // 2
        a, b = x[..., :half], x[..., half:]
        return torch.cat((a * self.cos - b * self.sin, b * self.cos + a * self.sin), -1)

    def forward(self, inputs_embeds, bias, pool):
        x = inputs_embeds
        for pre, post in zip(self.pre, self.post):
            q, k, v = pre(x)
            q = self.rotate(self.heads(q)) * (HEAD_DIM ** -0.5)
            o, _, _ = attend(q, [self.rotate(self.heads(k))], [self.heads(v)], [bias])
            a, d = post(x, o.transpose(1, 2).reshape(1, self.rows, HIDDEN))
            x = x + a + d
        return torch.matmul(pool, x[0])


def tensor(name, shape, dtype="fp16"):
    return {"name": name, "shape": list(shape), "dtype": dtype}


def window_name(blocks):
    return f"attn_Q{TILE}_K{blocks * TILE}"


def function_specs():
    """The fixed ABI mirrored by PPLXPackageContract.swift (clipstralGroups)."""
    yield dict(role="packed", package="embed_64", function="embed_64", length=PACKED, inputs=[
        tensor("inputs_embeds", (1, PACKED, HIDDEN)),
        tensor("bias", (1, 1, PACKED, PACKED)),
        tensor("pool", (PACKED_SLOTS, PACKED)),
    ], outputs=[tensor("pooled", (PACKED_SLOTS, HIDDEN), "fp32")])
    hidden = (1, TILE, HIDDEN)
    for layer in range(LAYERS):
        xs = tensor("xs", hidden)
        yield dict(role="pre", package=f"pre{layer}", function=f"pre{layer}", layer=layer,
                   inputs=[tensor("h", hidden)], outputs=[tensor("q", hidden), tensor("k", hidden), tensor("v", hidden)])
        yield dict(role="post", package=f"post{layer}", function=f"post{layer}", layer=layer,
                   inputs=[xs, tensor("o", hidden)], outputs=[tensor("a", hidden), tensor("d", hidden)])
    heads = (1, HEADS, TILE, HEAD_DIM)
    rows = (1, HEADS, TILE, 1)
    for blocks in WINDOW_BLOCKS:
        keys = (blocks, HEADS, TILE, HEAD_DIM)
        name = window_name(blocks)
        yield dict(role="window", package=name, function=name, length=blocks * TILE, inputs=[
            tensor("q", heads), tensor("k", keys), tensor("v", keys),
            tensor("qpos", (1, 1, TILE, 1)), tensor("kpos", (1, 1, 1, blocks * TILE)),
        ], outputs=[tensor("out", heads), tensor("peak", rows), tensor("mass", rows)])


def module(weights, spec, guard=True):
    role = spec["role"]
    if role == "packed":
        return Packed(weights, guard=guard)
    if role == "window":
        return Window(spec["length"] // TILE)
    layer = weights.layers[spec["layer"]]
    return Pre(layer, guard) if role == "pre" else Post(layer, guard)
