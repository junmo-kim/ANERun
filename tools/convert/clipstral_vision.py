"""Clipstral (mistralai/Mistral-Multimodal-Embed-1B) image and video towers as fixed-shape Core ML functions.

One multifunction package, ClipstralVision.mlpackage (fp16 ML Program, macOS 15), with three kinds of function:

  image_{N}   one image of at most N patches (N in IMAGE_BUCKETS; 448 px keep_ratio images have 64..1024 patches)
              patches [1,N,588], rope_cos/rope_sin [N,128], key_bias [1,1,1,N], pool_bias [1,N/4,1]
              -> embedding [1,1024] fp32 (visual_projection of the amax-pooled tokens; the host L2-normalizes)
  frames16    16 video frames of at most 256 patches each (224 px keep_ratio frames)
              patches [16,256,588], rope_cos/rope_sin [256,128], key_bias [1,1,1,256]
              -> tokens [16,64,1024] fp16 (patch-merger output of every frame, the temporal encoder's input)
  temporal    the 4-layer temporal encoder over all frames' tokens, then amax and projection
              tokens [1,1024,1024], rope_cos/rope_sin [1024,128], key_bias [1,1,1,1024], pool_bias [1,1024,1]
              -> embedding [1,1024] fp32

Host contract (host_* below; Swift mirrors it in ClipstralVision.swift):
  * patches: 14 x 14 patches of the normalized [3,H,W] image, each flattened [channel][row][column] (588 values,
    the patch_conv weight order), ordered by 2x2 merge group: merged row i, merged column j (row-major over the
    merged grid), then (0,0), (0,1), (1,0), (1,1) inside the group. Padding patches (after the valid ones) are 0.
    In this order the patch merger is a reshape [N/4, 4*1024] and one matmul (its weight is permuted to match).
  * rope_cos/rope_sin: rotate-half tables. The vision tower's interleaved-pair 2D RoPE is turned into rotate-half by
    permuting the q/k projection rows of every head to [even dims | odd dims] (q.k is unchanged). Row p holds
    cos/sin of the patch's 64 angles twice: angle a < 32 = row * f[2a], a >= 32 = column * f[2(a-32)+1],
    f[i] = 10000^(-2i/128). The temporal encoder already uses rotate-half: angles = frame * g22, merged row * g21,
    merged column * g21 with gK[i] = 10000^(-i/K).
  * key_bias: 0 for a valid key, -10000 for padding (an input: graph-constant masks miscompile on the ANE).
  * pool_bias: 0 for a valid merged token, -10000 for padding; amax runs over the merged tokens plus this bias.

The graph is written for fp16 on the Neural Engine: RMSNorm divides by the row's max |x| before squaring (the
last vision layer's residual reaches 1.4e4 in fp32), 1/sqrt(128) is folded into the q projection.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PATCH = 14
MERGE = 2
GRID_UNIT = PATCH * MERGE
DIM = 1024
HEADS = 8
HEAD_DIM = 128
PATCH_VALUES = 3 * PATCH * PATCH  # 588
IMAGE_SIZE = 448
FRAME_SIZE = 224
FRAMES = 16
FRAME_PATCHES = (FRAME_SIZE // PATCH) ** 2  # 256
FRAME_TOKENS = FRAME_PATCHES // 4  # 64
IMAGE_BUCKETS = (1024, 768, 512, 256)
MASK = -10000.0
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
PACKAGE = "ClipstralVision"
CONVERTER = "tools/convert/clipstral_vision.py"


# ------------------------------------------------------------------------------------------------ reference


def load_reference(hf_dir):
    """The publisher's model (trust_remote_code from the pinned snapshot), fp32 on the CPU."""
    from transformers import AutoModel
    torch.set_num_threads(16)
    return AutoModel.from_pretrained(hf_dir, trust_remote_code=True, dtype=torch.float32, local_files_only=True).eval()


def load_processor(hf_dir, size=IMAGE_SIZE):
    from transformers import AutoImageProcessor
    return AutoImageProcessor.from_pretrained(hf_dir, trust_remote_code=True, local_files_only=True, size=size)


# ------------------------------------------------------------------------------------------------ host contract


def keep_ratio_size(h, w, size=IMAGE_SIZE):
    """image_transforms._KeepRatioResize: (new_h, new_w)"""
    scale = size / max(h, w)
    nh, nw = max(round(h * scale), 1), max(round(w * scale), 1)
    return ((nh - 1) // GRID_UNIT + 1) * GRID_UNIT, ((nw - 1) // GRID_UNIT + 1) * GRID_UNIT


def host_patches(pixels, n):
    """pixels [3,H,W] float -> [n,588] float32 in merge-group order, zero padded."""
    c, h, w = pixels.shape
    gh, gw = h // PATCH, w // PATCH
    assert gh % 2 == 0 and gw % 2 == 0 and gh * gw <= n, (h, w, n)
    p = np.asarray(pixels, np.float32).reshape(3, gh, PATCH, gw, PATCH).transpose(1, 3, 0, 2, 4)  # gh,gw,3,14,14
    p = p.reshape(gh // 2, 2, gw // 2, 2, PATCH_VALUES).transpose(0, 2, 1, 3, 4).reshape(gh * gw, PATCH_VALUES)
    out = np.zeros((n, PATCH_VALUES), np.float32)
    out[:gh * gw] = p
    return out


def vision_angles(gh, gw):
    """[gh*gw, 64] float32 angles of each patch in merge-group order (precompute_freqs_cis_2d, fp32 like torch)."""
    freqs = (1.0 / (torch.tensor(10000.0) ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))).numpy()
    rows, cols = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    rows = rows.reshape(gh // 2, 2, gw // 2, 2).transpose(0, 2, 1, 3).reshape(-1).astype(np.float32)
    cols = cols.reshape(gh // 2, 2, gw // 2, 2).transpose(0, 2, 1, 3).reshape(-1).astype(np.float32)
    return np.concatenate([rows[:, None] * freqs[None, ::2], cols[:, None] * freqs[None, 1::2]], axis=1)


def temporal_angles(frames, gh2, gw2):
    """[frames*64, 64] angles for frames of a gh2 x gw2 merged grid laid out in 64-slot frames (padding: 0)."""
    half = HEAD_DIM // 2
    n_h = n_w = half // 3
    n_t = half - n_h - n_w

    def freqs(n):
        return (torch.tensor(10000.0) ** (-torch.arange(n, dtype=torch.float32) / max(n, 1))).numpy()

    out = np.zeros((frames, FRAME_TOKENS, half), np.float32)
    s = np.arange(gh2 * gw2)
    for t in range(frames):
        out[t, :len(s)] = np.concatenate([
            np.float32(t) * freqs(n_t)[None, :].repeat(len(s), 0),
            (s // gw2).astype(np.float32)[:, None] * freqs(n_h)[None, :],
            (s % gw2).astype(np.float32)[:, None] * freqs(n_w)[None, :]], axis=1)
    return out.reshape(frames * FRAME_TOKENS, half)


def rope_tables(angles, n):
    """cos/sin [n,128] float32 (duplicated halves), rows past len(angles) are cos 1 / sin 0."""
    cos = np.ones((n, HEAD_DIM), np.float32)
    sin = np.zeros((n, HEAD_DIM), np.float32)
    c, s = np.cos(angles), np.sin(angles)
    cos[:len(angles)] = np.concatenate([c, c], 1)
    sin[:len(angles)] = np.concatenate([s, s], 1)
    return cos, sin


def bias(valid, n):
    b = np.full(n, MASK, np.float32)
    b[:valid] = 0
    return b


def image_inputs(pixels, n):
    """Inputs of image_{n} for one normalized [3,H,W] image."""
    _, h, w = pixels.shape
    gh, gw = h // PATCH, w // PATCH
    cos, sin = rope_tables(vision_angles(gh, gw), n)
    return {"patches": host_patches(pixels, n)[None], "rope_cos": cos, "rope_sin": sin,
            "key_bias": bias(gh * gw, n).reshape(1, 1, 1, n), "pool_bias": bias(gh * gw // 4, n // 4).reshape(1, n // 4, 1)}


def image_bucket(h, w):
    n = (h // PATCH) * (w // PATCH)
    return min(b for b in IMAGE_BUCKETS if b >= n)


def frames_inputs(frames):
    """Inputs of frames16 for [16,3,H,W] normalized frames (all the same size, at most 224 x 224)."""
    t, _, h, w = frames.shape
    assert t == FRAMES
    gh, gw = h // PATCH, w // PATCH
    cos, sin = rope_tables(vision_angles(gh, gw), FRAME_PATCHES)
    return {"patches": np.stack([host_patches(f, FRAME_PATCHES) for f in frames]), "rope_cos": cos, "rope_sin": sin,
            "key_bias": bias(gh * gw, FRAME_PATCHES).reshape(1, 1, 1, FRAME_PATCHES)}


def temporal_inputs(tokens, h, w):
    """Inputs of temporal for the frames16 output tokens [16,64,1024] of frames of H x W pixels."""
    gh2, gw2 = h // GRID_UNIT, w // GRID_UNIT
    cos, sin = rope_tables(temporal_angles(FRAMES, gh2, gw2), FRAMES * FRAME_TOKENS)
    valid = np.zeros((FRAMES, FRAME_TOKENS), bool)
    valid[:, :gh2 * gw2] = True
    b = np.where(valid.reshape(-1), 0, MASK).astype(np.float32)
    return {"tokens": np.asarray(tokens, np.float32).reshape(1, FRAMES * FRAME_TOKENS, DIM), "rope_cos": cos,
            "rope_sin": sin, "key_bias": b.reshape(1, 1, 1, -1), "pool_bias": b.reshape(1, -1, 1)}


# ------------------------------------------------------------------------------------------------ graphs


# |output| maxima of the vision layers' projections in fp32 (the publisher's model on the 13 evaluation images at
# 448 px and as 224 px frames, plus three fixtures; q before the 1/sqrt(128) scale). They set the operand scales.
OUT_MAX = {
    "q": [3.2, 2.8, 4.2, 3.7, 14.9, 10.7, 11.6, 11.2, 15.3, 12.2, 9.6, 10.8, 11.3, 9.9, 25.9, 11.5, 11.2, 18.0, 9.4,
          15.7, 9.3, 13.9, 10.5, 20.0],
    "k": [4.1, 3.2, 5.4, 3.8, 9.7, 12.3, 11.3, 12.4, 9.7, 12.6, 8.6, 8.5, 11.5, 9.4, 20.0, 10.6, 10.8, 11.3, 12.8,
          14.8, 14.6, 14.7, 18.4, 24.5],
    "v": [1.1, 1.4, 1.7, 1.1, 1.6, 2.2, 2.9, 2.6, 4.3, 3.4, 4.3, 4.8, 6.1, 7.4, 8.8, 8.1, 9.5, 6.1, 6.2, 7.7, 6.0, 6.8,
          9.5, 17.4],
    "o": [0.4, 0.9, 1.0, 1.4, 0.8, 0.5, 0.7, 0.8, 1.1, 1.7, 2.2, 2.6, 2.4, 2.3, 4.0, 6.5, 6.5, 12.9, 7.5, 10.9, 9.5,
          12.5, 21.6, 79.4],
    "gate": [3.1, 14.5, 7.9, 3.6, 3.7, 2.6, 4.0, 4.8, 4.3, 4.8, 6.2, 6.7, 8.7, 11.9, 10.8, 9.4, 10.6, 39.8, 10.0, 11.9,
             14.0, 18.5, 17.0, 97.6],
    "up": [3.0, 4.7, 2.4, 2.1, 3.0, 3.0, 3.4, 4.8, 4.9, 4.5, 4.7, 4.8, 6.8, 7.3, 6.8, 7.2, 19.8, 89.4, 18.6, 11.1,
           12.5, 12.9, 24.7, 135.7],
    "down": [3.1, 1.8, 2.9, 2.6, 1.6, 1.6, 3.1, 2.0, 2.0, 1.8, 3.5, 2.6, 6.5, 11.0, 8.2, 13.4, 109.1, 3261.2, 51.0,
             15.8, 17.1, 20.7, 36.6, 13542.2],
    "patch": 8.8, "merge": 11.8, "projection": 18.3, "scores": 167.1,
}
HEADROOM = 16384.0  # scaled outputs stay below 1/4 of the fp16 maximum
MAX_SCALE = 256.0
PROB_SCALE = 64.0  # attention weights times 64 before the value matmul


def operand_scale(max_out):
    """Power of two s (1 ... 256) with s * max_out <= HEADROOM."""
    return 2.0 ** min(math.log2(MAX_SCALE), max(0, math.floor(math.log2(HEADROOM / max_out))))


class Scaled(torch.nn.Module):
    """x @ W^T with the weight times a power of two s and the result times 1/s. The Neural Engine flushes fp16
    products below 6.1e-5 to zero; the larger operand keeps small weight x activation products (as in the text
    tower PoC)."""

    def __init__(self, weight, max_out):
        super().__init__()
        self.s = operand_scale(max_out)
        self.weight = torch.nn.Parameter(weight.detach().clone().float() * self.s, requires_grad=False)

    def forward(self, x):
        return F.linear(x, self.weight) * (1.0 / self.s)


def rms_norm(x, weight, eps):
    """RMSNorm safe in fp16: the row is divided by max|x| / 16 (|y| <= 16) and the squared length of y / 4 is a
    matmul with a ones column (sum <= 16 * DIM), so it neither overflows nor loses the small squares the ANE
    flushes in an elementwise product; epsilon is scaled to match."""
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1.0) * (1.0 / 16)
    y = x / scale
    quarter = y * 0.25
    mean = ((quarter * quarter) @ torch.ones(DIM, 1)) * (16.0 / DIM)  # every normalized row here is DIM wide
    return y * torch.rsqrt(mean + (eps / scale) / scale) * weight


def silu(x):
    """x * sigmoid(x) from nonpositive exponents only (no cancellation for negative x, no overflow)."""
    return (x * torch.exp(torch.clamp(x, max=0.0))) / (1 + torch.exp(-x.abs()))


def rotate(x, cos, sin):
    half = HEAD_DIM // 2
    return x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin


def attend(q, k, v, key_bias, q_scale=1.0):
    """softmax(q k^T + key_bias) v. `q` may come scaled by q_scale (undone on the scores); the weights are scaled
    by PROB_SCALE for the value matmul so small weight x value products are not flushed."""
    scores = (q @ k.transpose(-1, -2)) * (1.0 / q_scale) + key_bias
    return ((torch.softmax(scores, dim=-1) * PROB_SCALE) @ v) * (1.0 / PROB_SCALE)


def rope_permutation():
    """Per head: [even dims | odd dims] (interleaved complex pairs -> rotate-half halves)."""
    per_head = torch.cat([torch.arange(0, HEAD_DIM, 2), torch.arange(1, HEAD_DIM, 2)])
    return torch.cat([h * HEAD_DIM + per_head for h in range(HEADS)])


class VisionTower(torch.nn.Module):
    """patch_conv .. patch_merger of MistralContrastiveVisionModel on merge-group ordered patch rows."""

    def __init__(self, model):
        super().__init__()
        vm = model.vision_model
        self.eps = vm.config.vision_norm_eps
        param = lambda w: torch.nn.Parameter(w.detach().clone().float(), requires_grad=False)  # noqa: E731
        self.patch = Scaled(vm.patch_conv.weight.reshape(DIM, PATCH_VALUES), OUT_MAX["patch"])
        self.ln_pre = param(vm.ln_pre.weight)
        perm = rope_permutation()
        self.q_scale = operand_scale(OUT_MAX["scores"])
        self.layers = torch.nn.ModuleList()
        for i, layer in enumerate(vm.layers):
            a, m = layer.self_attn, layer.mlp
            block = torch.nn.Module()
            block.in_norm, block.post_norm = param(layer.input_layernorm.weight), param(layer.post_attention_layernorm.weight)
            block.q = Scaled(a.q_proj.weight[perm] / math.sqrt(HEAD_DIM), OUT_MAX["q"][i] / math.sqrt(HEAD_DIM))
            block.k = Scaled(a.k_proj.weight[perm], OUT_MAX["k"][i])
            for name in ("v", "o"):
                setattr(block, name, Scaled(getattr(a, f"{name}_proj").weight, OUT_MAX[name][i]))
            for name in ("gate", "up", "down"):
                setattr(block, name, Scaled(getattr(m, f"{name}_proj").weight, OUT_MAX[name][i]))
            self.layers.append(block)
        self.pre_mm = param(vm.pre_mm_projector_norm.weight)
        w = vm.patch_merger.merging_layer.weight  # [1024, 4096], input index d*4 + k
        self.merge = Scaled(w.reshape(DIM, DIM, 4).permute(0, 2, 1).reshape(DIM, 4 * DIM), OUT_MAX["merge"])

    def forward(self, patches, cos, sin, key_bias):
        b, n = self.shape  # python ints: traced shapes must be constants for coremltools
        x = rms_norm(self.patch(patches), self.ln_pre, self.eps)

        def heads(t):
            return t.reshape(b, n, HEADS, HEAD_DIM).transpose(1, 2)

        for p in self.layers:
            h = rms_norm(x, p.in_norm, self.eps)
            q = rotate(heads(p.q(h)), cos, sin) * self.q_scale
            k = rotate(heads(p.k(h)), cos, sin)
            mix = attend(q, k, heads(p.v(h)), key_bias, self.q_scale).transpose(1, 2).reshape(b, n, DIM)
            x = x + p.o(mix)
            h = rms_norm(x, p.post_norm, self.eps)
            x = x + p.down(silu(p.gate(h)) * p.up(h))
        x = rms_norm(x, self.pre_mm, self.eps)
        return self.merge(x.reshape(b, n // 4, 4 * DIM))


class Pool(torch.nn.Module):
    """contrastive_pre_norm, amax over valid merged tokens, visual_projection."""

    def __init__(self, model):
        super().__init__()
        vm = model.vision_model
        self.eps = vm.config.vision_norm_eps
        self.norm = torch.nn.Parameter(vm.contrastive_pre_norm.weight.detach().clone().float(), requires_grad=False)
        self.projection = Scaled(vm.visual_projection.weight, OUT_MAX["projection"])

    def forward(self, tokens, pool_bias):
        pooled = (rms_norm(tokens, self.norm, self.eps) + pool_bias).amax(dim=1)
        return self.projection(pooled)


class ImageGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.tower = VisionTower(model)
        self.pool = Pool(model)

    def set_shape(self, shape):
        self.tower.shape = tuple(int(v) for v in shape)

    def forward(self, patches, rope_cos, rope_sin, key_bias, pool_bias):
        return self.pool(self.tower(patches, rope_cos, rope_sin, key_bias), pool_bias)


class FramesGraph(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.tower = VisionTower(model)

    def set_shape(self, shape):
        self.tower.shape = tuple(int(v) for v in shape)

    def forward(self, patches, rope_cos, rope_sin, key_bias):
        return self.tower(patches, rope_cos, rope_sin, key_bias)


class TemporalGraph(torch.nn.Module):
    """TemporalTokenEncoder (LayerNorm blocks with biases, rotate-half 3D RoPE, GELU MLP) + Pool."""

    def __init__(self, model):
        super().__init__()
        te = model.temporal_encoder
        self.blocks = te.blocks
        self.norm = te.norm
        self.pool = Pool(model)
        for p in self.parameters():
            p.requires_grad_(False)

    def set_shape(self, shape):
        self.shape = tuple(int(v) for v in shape)

    def forward(self, tokens, rope_cos, rope_sin, key_bias, pool_bias):
        b, n = self.shape
        x = tokens
        for blk in self.blocks:
            h = blk.norm1(x)

            def heads(proj):
                return proj(h).reshape(b, n, HEADS, HEAD_DIM).transpose(1, 2)

            q = rotate(heads(blk.q_proj) * (1 / math.sqrt(HEAD_DIM)), rope_cos, rope_sin)
            k = rotate(heads(blk.k_proj), rope_cos, rope_sin)
            mix = attend(q, k, heads(blk.v_proj), key_bias).transpose(1, 2).reshape(b, n, DIM)
            x = x + blk.out_proj(mix)
            x = x + blk.mlp(blk.norm2(x))
        return self.pool(self.norm(x), pool_bias)


def function_specs():
    """(name, graph class, inputs [(name, shape)], output (name, dtype))"""
    specs = []
    for n in IMAGE_BUCKETS:
        specs.append((f"image_{n}", ImageGraph, [("patches", (1, n, PATCH_VALUES)), ("rope_cos", (n, HEAD_DIM)),
                                                 ("rope_sin", (n, HEAD_DIM)), ("key_bias", (1, 1, 1, n)),
                                                 ("pool_bias", (1, n // 4, 1))], ("embedding", np.float32)))
    specs.append(("frames16", FramesGraph, [("patches", (FRAMES, FRAME_PATCHES, PATCH_VALUES)),
                                            ("rope_cos", (FRAME_PATCHES, HEAD_DIM)), ("rope_sin", (FRAME_PATCHES, HEAD_DIM)),
                                            ("key_bias", (1, 1, 1, FRAME_PATCHES))], ("tokens", np.float16)))
    m = FRAMES * FRAME_TOKENS
    specs.append(("temporal", TemporalGraph, [("tokens", (1, m, DIM)), ("rope_cos", (m, HEAD_DIM)),
                                              ("rope_sin", (m, HEAD_DIM)), ("key_bias", (1, 1, 1, m)),
                                              ("pool_bias", (1, m, 1))], ("embedding", np.float32)))
    return specs


def run_graph(graph, inputs):
    graph.set_shape(next(iter(inputs.values())).shape[:2])
    with torch.no_grad():
        return graph(*(torch.from_numpy(np.asarray(v, np.float32)) for v in inputs.values())).numpy()


# ------------------------------------------------------------------------------------------------ conversion


def convert(hf_dir, work, names=None):
    """One .mlpackage per function in <work>/fn, merged into <work>/ClipstralVision.mlpackage."""
    import coremltools as ct
    work = Path(work)
    (work / "fn").mkdir(parents=True, exist_ok=True)
    model = load_reference(hf_dir)
    graphs = {}
    functions = ct.utils.MultiFunctionDescriptor()
    added = []
    for name, cls, ins, (out, dtype) in function_specs():
        target = work / "fn" / f"{name}.mlpackage"
        if (names is None or name in names) and not target.exists():
            graph = graphs.setdefault(cls, cls(model).eval())
            graph.set_shape(ins[0][1][:2])
            with torch.no_grad():
                traced = torch.jit.trace(graph, tuple(torch.zeros(s) for _, s in ins), check_trace=False)
            ml = ct.convert(traced, inputs=[ct.TensorType(name=k, shape=s, dtype=np.float16) for k, s in ins],
                            outputs=[ct.TensorType(name=out, dtype=dtype)], convert_to="mlprogram",
                            compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS15,
                            compute_units=ct.ComputeUnit.CPU_ONLY, skip_model_load=True)
            ml.save(str(target))
            print(f"[convert] {name}", flush=True)
        if target.exists():
            functions.add_function(str(target), "main", name)
            added.append(name)
    functions.default_function_name = added[0]
    merged = work / "merged.mlpackage"
    ct.utils.save_multifunction(functions, str(merged))
    ml = ct.models.MLModel(str(merged), compute_units=ct.ComputeUnit.CPU_ONLY, skip_model_load=True)
    ml.user_defined_metadata["anerun.converter"] = CONVERTER
    ml.save(str(work / f"{PACKAGE}.mlpackage"))
    print(f"[convert] {work / (PACKAGE + '.mlpackage')}", flush=True)


def compile_package(work, out):
    """<work>/ClipstralVision.mlpackage -> <out>/ (copied) and <out>/ClipstralVision.mlmodelc (xcrun coremlcompiler)"""
    import shutil
    import subprocess
    import tempfile
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    source = Path(work) / f"{PACKAGE}.mlpackage"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(source), tmp], check=True, stdout=subprocess.DEVNULL)
        for name, staged in ((f"{PACKAGE}.mlmodelc", Path(tmp) / f"{PACKAGE}.mlmodelc"),
                             (f"{PACKAGE}.mlpackage", Path(tmp) / "copy.mlpackage")):
            if name.endswith("mlpackage"):
                shutil.copytree(source, staged)
            if (out / name).exists():
                shutil.rmtree(out / name)
            shutil.move(str(staged), out / name)
    print(f"[compile] {out / (PACKAGE + '.mlmodelc')}", flush=True)


class Package:
    """The compiled functions through coremltools (CPU + Neural Engine by default)."""

    def __init__(self, compiled, cpu=False):
        import coremltools as ct
        self.ct, self.compiled = ct, str(compiled)
        self.units = ct.ComputeUnit.CPU_ONLY if cpu else ct.ComputeUnit.CPU_AND_NE
        self.models = {}

    def __call__(self, name, inputs):
        if name not in self.models:
            self.models[name] = self.ct.models.CompiledMLModel(self.compiled, self.units, function_name=name)
        feed = {k: np.ascontiguousarray(v, np.float16) for k, v in inputs.items()}
        out = self.models[name].predict(feed)
        return np.asarray(next(iter(out.values())), np.float32)

    def image(self, pixels):
        n = image_bucket(pixels.shape[1], pixels.shape[2])
        return self(f"image_{n}", image_inputs(pixels, n))[0]

    def video(self, frames):
        tokens = self("frames16", frames_inputs(frames))
        return self("temporal", temporal_inputs(tokens, frames.shape[2], frames.shape[3]))[0]


# ------------------------------------------------------------------------------------------------ references


def read_frames(path, num_frames=FRAMES):
    """The model card's reader (README "Videos"): OpenCV, 16 evenly spaced frames, BGR -> RGB."""
    import cv2
    from PIL import Image
    capture = cv2.VideoCapture(str(path))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    assert frame_count > 0, f"could not read the frame count of {path}"
    frames = []
    for index in np.linspace(0, frame_count - 1, num_frames).round().astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, bgr = capture.read()
        assert ok, f"could not decode frame {index} of {path}"
        frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    capture.release()
    return frames


def reference(hf_dir, out, images, videos):
    """fp32 vectors of the publisher's pipeline: images with PIL (EXIF orientation applied, as anerun does) and the
    keep_ratio processor at 448; videos with read_frames and the processor at 224. Writes <out> (JSON)."""
    import hashlib
    from PIL import Image, ImageOps
    model, proc, proc224 = load_reference(hf_dir), load_processor(hf_dir), load_processor(hf_dir, FRAME_SIZE)
    cases = []
    for path in images:
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        pv = proc([img])["pixel_values"][0]
        with torch.no_grad():
            vector = model.get_image_features([pv])[0].numpy()
        cases.append({"kind": "image", "file": str(Path(path).resolve()), "name": Path(path).name,
                      "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "source": list(img.size),
                      "size": [int(pv.shape[2]), int(pv.shape[1])], "vector": vector.tolist()})
        print(f"[reference] {Path(path).name} {img.size} -> {tuple(pv.shape[1:])}", flush=True)
    for path in videos:
        frames = read_frames(path)
        fv = torch.stack(proc224(frames)["pixel_values"])
        with torch.no_grad():
            vector = model.get_video_features([fv])[0].numpy()
        cases.append({"kind": "video", "file": str(Path(path).resolve()), "name": Path(path).name,
                      "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "source": list(frames[0].size),
                      "size": [int(fv.shape[3]), int(fv.shape[2])], "vector": vector.tolist()})
        print(f"[reference] {Path(path).name} {frames[0].size} -> {tuple(fv.shape[2:])}", flush=True)
    json.dump({"model": "mistralai/Mistral-Multimodal-Embed-1B", "precision": "fp32 (CPU)", "cases": cases},
              open(out, "w"))


def decoded_reference(hf_dir, cases_path, dump):
    """For each video case, the fp32 vector of the frames anerun decoded (<dump>/<name>.<w>x<h>.rgb: 16 RGB
    frames) and their pixel difference to OpenCV's frames; adds vector_decoded and decode_diff to the cases."""
    from PIL import Image
    meta = json.load(open(cases_path))
    model, proc224 = load_reference(hf_dir), load_processor(hf_dir, FRAME_SIZE)
    for case in meta["cases"]:
        found = sorted(Path(dump).glob(case["name"] + ".*.rgb")) if case["kind"] == "video" else []
        if not found:
            continue
        w, h = (int(v) for v in found[0].name.split(".")[-2].split("x"))
        ours = np.fromfile(found[0], np.uint8).reshape(FRAMES, h, w, 3)
        theirs = np.stack([np.asarray(f) for f in read_frames(case["file"])])
        if theirs.shape == ours.shape:
            d = np.abs(theirs.astype(np.int16) - ours.astype(np.int16))
            case["decode_diff"] = {"max": int(d.max()), "mean": float(d.mean()), "p99": float(np.percentile(d, 99))}
        else:
            case["decode_diff"] = {"shape": [list(theirs.shape), list(ours.shape)]}
        fv = torch.stack(proc224([Image.fromarray(f) for f in ours])["pixel_values"])
        with torch.no_grad():
            case["vector_decoded"] = model.get_video_features([fv])[0].numpy().tolist()
        print(f"[decoded] {case['name']} {case['decode_diff']}", flush=True)
    json.dump(meta, open(cases_path, "w"))


# ------------------------------------------------------------------------------------------------ self-test

SELFTEST_IMAGES = {1024: (448, 420), 768: (448, 308), 512: (448, 196), 256: (112, 448)}  # (width, height)
SELFTEST_FRAME = (224, 168)
SELFTEST_MIN_COS = 0.999


def pattern(width, height, shift=0):
    """Procedural normalized image [3,H,W] float32, exact in any language: u8(c, y, x) = (5X + 3y + 70c +
    90 * ((X // 24 + y // 24) % 2)) % 256 with X = x + shift, then (u8 / 255 - mean[c]) / std[c] in float32."""
    y, x, c = np.meshgrid(np.arange(height), np.arange(width) + shift, np.arange(3), indexing="ij")
    u8 = (5 * x + 3 * y + 70 * c + 90 * ((x // 24 + y // 24) % 2)) % 256
    unit = u8.astype(np.float32) / np.float32(255)
    return ((unit - np.asarray(MEAN, np.float32)) / np.asarray(STD, np.float32)).transpose(2, 0, 1).copy()


def selftest(hf_dir, out):
    """vision-selftest.json + vision-selftest.bin (little-endian float32): one case per image function and one for
    the video chain (frames16 then temporal, frame t = pattern shifted by 7t), expected = the publisher's fp32
    vector."""
    model = load_reference(hf_dir)
    blob, tests = bytearray(), []

    def put(vector):
        entry = {"offset": len(blob), "shape": [DIM]}
        blob.extend(np.asarray(vector, "<f4").tobytes())
        return entry

    for n, (w, h) in SELFTEST_IMAGES.items():
        assert image_bucket(h, w) == n
        with torch.no_grad():
            vector = model.get_image_features([torch.from_numpy(pattern(w, h))])[0].numpy()
        tests.append({"function": f"image_{n}", "kind": "image", "width": w, "height": h, "expected": put(vector)})
    w, h = SELFTEST_FRAME
    frames = torch.from_numpy(np.stack([pattern(w, h, 7 * t) for t in range(FRAMES)]))
    with torch.no_grad():
        vector = model.get_video_features([frames])[0].numpy()
    tests.append({"function": "frames16+temporal", "kind": "video", "width": w, "height": h, "frame_shift": 7,
                  "expected": put(vector)})
    meta = {"format": "anerun-clipstral-vision-selftest/1", "bin": "vision-selftest.bin", "dtype": "float32",
            "byte_order": "little", "procedure": pattern.__doc__ + " " + selftest.__doc__,
            "tolerance": {"min_cos": SELFTEST_MIN_COS}, "tests": tests}
    Path(out, "vision-selftest.bin").write_bytes(bytes(blob))
    json.dump(meta, open(Path(out, "vision-selftest.json"), "w"), indent=1)
    print(f"[selftest] {len(tests)} tests", flush=True)


def selftest_run(dist, cpu=False):
    meta = json.load(open(Path(dist, "vision-selftest.json")))
    blob = Path(dist, meta["bin"]).read_bytes()
    pkg = Package(Path(dist, f"{PACKAGE}.mlmodelc"), cpu=cpu)
    ok = True
    for t in meta["tests"]:
        want = np.frombuffer(blob, "<f4", DIM, t["expected"]["offset"])
        if t["kind"] == "image":
            got = pkg.image(pattern(t["width"], t["height"]))
        else:
            got = pkg.video(np.stack([pattern(t["width"], t["height"], t["frame_shift"] * i) for i in range(FRAMES)]))
        c = cosine(got, want)
        ok &= c >= meta["tolerance"]["min_cos"]
        print(f"[selftest] {t['function']:18s} cos {c:.6f} {'PASS' if c >= meta['tolerance']['min_cos'] else 'FAIL'}")
    return ok


# ------------------------------------------------------------------------------------------------ manifest

REVISION = "4d0e936674cff0439f1727058fcf98fc15066090"


def manifest_section(dist):
    """The "vision" section of the package manifest (the text build merges it into manifest.json), written to
    <dist>/vision-manifest.json: function signatures, host contract, preprocessing, self-test, provenance, files."""
    import importlib.metadata as md
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import manifest
    pkg = Path(dist, f"{PACKAGE}.mlpackage")
    sigs = manifest.signatures(str(pkg))
    st = json.load(open(Path(dist, "vision-selftest.json")))
    files = []
    for root in (pkg, Path(dist, "vision-selftest.json"), Path(dist, "vision-selftest.bin")):
        paths = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root]
        files += [{"path": os.path.relpath(p, dist), "size": p.stat().st_size, "sha256": manifest.sha256(p)} for p in paths]
    section = {
        "package": PACKAGE, "converter": CONVERTER,
        "source": {"id": "mistralai/Mistral-Multimodal-Embed-1B", "revision": REVISION, "license": "Apache-2.0"},
        "functions": sigs,
        "image_buckets": list(IMAGE_BUCKETS), "frames": FRAMES, "frame_patches": FRAME_PATCHES,
        "frame_tokens": FRAME_TOKENS, "dimensions": DIM,
        "preprocessing": {
            "image": "keep_ratio at 448: scale = 448 / max(h, w); each side round(side * scale) (ties to even), at "
                     "least 1, rounded up to a multiple of 28; uint8 / 255 -> cv2.resize INTER_AREA on float32 -> "
                     f"(x - mean) / std, mean {list(MEAN)}, std {list(STD)}; EXIF orientation applied",
            "video": "16 frames at np.linspace(0, frame_count - 1, 16).round(); each frame keep_ratio at 224",
        },
        "host_contract": __doc__.split("Host contract")[1].split("The graph is written")[0].strip(),
        "output": "embedding [1,1024] fp32 = visual_projection(amax over valid tokens); L2-normalize on the host",
        "selftest": {"files": ["vision-selftest.json", "vision-selftest.bin"], "tests": len(st["tests"]),
                     "tolerance": st["tolerance"], "runner": f"{CONVERTER} selftest-run <dir>"},
        "packages": {p: md.version(p) for p in ("coremltools", "torch", "numpy", "transformers", "pillow",
                                                "opencv-python-headless")},
        "files": files,
    }
    json.dump(section, open(Path(dist, "vision-manifest.json"), "w"), indent=1)
    print(f"[manifest] {len(files)} files", flush=True)


def merged_section(dist):
    """(section, files) for the text build's manifest.json: <dist>/vision-manifest.json without its file list, after
    checking that the listed files and the package's signatures are still the ones it describes, and the paths of
    the vision files (the package, its compiled copy if present, the self-test) for the manifest's file list."""
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import manifest
    dist = Path(dist)
    section = json.load(open(dist / "vision-manifest.json"))
    if section.get("package") != PACKAGE or section.get("source", {}).get("revision") != REVISION:
        raise ValueError("vision-manifest.json is not this converter's ClipstralVision package")
    if section["functions"] != manifest.signatures(str(dist / f"{PACKAGE}.mlpackage")):
        raise ValueError("ClipstralVision.mlpackage differs from vision-manifest.json; rerun clipstral_vision.py manifest")
    listed = {entry["path"]: entry for entry in section.pop("files")}
    paths = sorted(p for p in (dist / f"{PACKAGE}.mlpackage").rglob("*") if p.is_file() and not p.name.startswith("."))
    paths += [dist / name for name in section["selftest"]["files"]]
    if {p.relative_to(dist).as_posix() for p in paths} != set(listed):
        raise ValueError("the vision files differ from vision-manifest.json; rerun clipstral_vision.py manifest")
    for p in paths:
        entry = listed[p.relative_to(dist).as_posix()]
        if p.stat().st_size != entry["size"] or manifest.sha256(p) != entry["sha256"]:
            raise ValueError(f"{p} differs from vision-manifest.json; rerun clipstral_vision.py manifest")
    compiled = dist / f"{PACKAGE}.mlmodelc"
    paths += sorted(p for p in compiled.rglob("*") if p.is_file() and not p.name.startswith("."))
    return section, paths


def cosine(a, b):
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


if __name__ == "__main__":
    if sys.argv[1] == "convert":
        convert(sys.argv[2], sys.argv[3], set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None)
    elif sys.argv[1] == "compile":
        compile_package(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "reference":  # reference <hf> <out.json> <files...> (.mp4/.mov/.m4v are videos)
        files = sys.argv[4:]
        videos = [f for f in files if Path(f).suffix.lower() in (".mp4", ".mov", ".m4v")]
        reference(sys.argv[2], sys.argv[3], [f for f in files if f not in videos], videos)
    elif sys.argv[1] == "decoded-reference":  # decoded-reference <hf> <cases.json> <dump dir>
        decoded_reference(sys.argv[2], sys.argv[3], sys.argv[4])
    elif sys.argv[1] == "selftest":  # selftest <hf> <dist>
        selftest(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "manifest":  # manifest <dist> (after compile and selftest; <dist> holds the .mlpackage)
        manifest_section(sys.argv[2])
    elif sys.argv[1] == "selftest-run":  # selftest-run <dist> [--cpu]
        sys.exit(0 if selftest_run(sys.argv[2], "--cpu" in sys.argv) else 1)
