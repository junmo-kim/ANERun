"""Qwen3.5 text stages for DecisionRuntime's fixed-width scan/cache ABI.

The runtime supplies embeddings in units of 1/64 and constructs rotary tables
and visibility masks. Only the final stage returns normalized, unscaled rows.
Checkpoint tensors are loaded on demand so export needs only one stage in RAM.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from text_norm import BoundedRMSNorm

CHUNK = 128
RESIDUAL_SCALE = 64
TILE = 16
RECURRENCE_SCALE = 64


def precise_silu(x):
    # Evaluate sigmoid using nonpositive exponents so small negative gates survive in FP16.
    return (x * x.clamp_max(0).exp()) / (1 + (-x.abs()).exp())


class CheckpointReader:
    def __init__(self, path):
        self.path = Path(path)
        index = self.path / "model.safetensors.index.json"
        if index.exists():
            self.files = json.loads(index.read_text())["weight_map"]
            if any(Path(name).name != name for name in self.files.values()):
                raise ValueError("Expected local checkpoint shard names")
        else:
            name = "model.safetensors"
            with safe_open(self.path / name, framework="pt") as tensors:
                self.files = dict.fromkeys(tensors.keys(), name)

    def get_tensor(self, name):
        with safe_open(self.path / self.files[name], framework="pt") as tensors:
            return tensors.get_tensor(name)


@dataclass(frozen=True)
class Config:
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    rotary_dim: int
    key_heads: int
    value_heads: int
    key_dim: int
    value_dim: int
    taps: int
    eps: float
    layer_types: tuple


@dataclass
class Backbone:
    cfg: Config
    reader: CheckpointReader
    prefix: str
    dtype: torch.dtype
    scaled_recurrence: bool
    valen_recurrence: bool = False
    # Power-of-two operand scaling and a Schur-complement block solve (GLiDE-2B).
    subnormal_guard: bool = False
    # Input scale of the guarded MLP down projections (weights stay x32).
    guard_down_scale: float = 8.0
    # Row-sum RMS norms and one memory read per recurrence tile (Valen-0.8B).
    fast_graph: bool = False

    def weight(self, name, shape, *, offset=0):
        tensor = self.reader.get_tensor(self.prefix + name)
        if tuple(tensor.shape) != tuple(shape):
            raise ValueError(f"{name}: expected {shape}, found {tuple(tensor.shape)}")
        if offset:
            tensor = tensor.float() + offset
        return tensor.to(self.dtype)


def load_weights(path, *, dtype=torch.float16, scaled_recurrence=False, valen_recurrence=False,
                 subnormal_guard=False, guard_down_scale=8.0, fast_graph=False):
    path = Path(path)
    root = json.loads((path / "config.json").read_text())
    t = root.get("text_config", root)
    rope = t["rope_parameters"]
    if (t.get("hidden_act", "silu") != "silu" or t.get("attention_bias", False)
            or not t.get("attn_output_gate", True) or rope.get("rope_type", "default") != "default"
            or rope["rope_theta"] != 10_000_000):
        raise ValueError("Unsupported activation, projection or rotary configuration")
    reader = CheckpointReader(path)
    prefix, = (p for p in ("model.language_model.", "backbone.language_model.", "model.")
               if p + "norm.weight" in reader.files)
    decision = path / "decision_config.json"
    if decision.is_file():
        loop = json.loads(decision.read_text()).get("midloop")
        if loop:
            if loop["blocks"] != [[12, 17], [18, 23]] or loop["passes"] != 2:
                raise ValueError("Unsupported GLiDE execution schedule")
    cfg = Config(t["hidden_size"], t["intermediate_size"], t["num_attention_heads"],
                 t["num_key_value_heads"], t["head_dim"],
                 int(t["head_dim"] * rope.get("partial_rotary_factor", t.get("partial_rotary_factor", 1))),
                 t["linear_num_key_heads"], t["linear_num_value_heads"], t["linear_key_head_dim"],
                 t["linear_value_head_dim"], t["linear_conv_kernel_dim"], t["rms_norm_eps"],
                 tuple(t["layer_types"]))
    if (cfg.heads % cfg.kv_heads or cfg.value_heads % cfg.key_heads or cfg.rotary_dim % 2
            or not 0 < cfg.rotary_dim <= cfg.head_dim or not 1 < cfg.taps <= CHUNK
            or set(cfg.layer_types) - {"linear_attention", "full_attention"}
            or len(cfg.layer_types) != t["num_hidden_layers"] or cfg.layer_types[-1] != "full_attention"):
        raise ValueError("Unsupported Qwen3.5 text dimensions or layer order")
    return Backbone(cfg, reader, prefix, dtype, scaled_recurrence, valen_recurrence, subnormal_guard,
                    guard_down_scale, fast_graph)


def stage_ranges(cfg, *, pair_before_attention=False, whole_blocks=False):
    """Limit recurrent scans to one layer per physical Core AI source asset, or with `whole_blocks`
    run every linear layer up to the next full-attention query in one scan."""
    ranges = []
    start = 0
    for i, kind in enumerate(cfg.layer_types):
        if whole_blocks and kind == "linear_attention" and i + 1 < len(cfg.layer_types):
            continue
        if (pair_before_attention and kind == "linear_attention"
                and cfg.layer_types[i + 1:i + 2] == ("full_attention",)):
            continue
        ranges.append((start, i))
        start = i + 1
    return ranges


def execution_schedule(ranges, loop):
    """Group complete stages between the checkpoint's inclusive midloop boundaries."""
    groups = []
    repeats = {start: end for start, end in loop["blocks"]} if loop else {}
    i = 0
    while i < len(ranges):
        start = ranges[i][0]
        end = repeats.pop(start, None)
        first = i
        if end is not None:
            while i < len(ranges) and ranges[i][1] < end:
                i += 1
            if i == len(ranges) or ranges[i][1] != end:
                raise ValueError("Recurrent block ends inside an exported stage")
        groups.append({"stages": list(range(first, i + 1)), "passes": loop["passes"] if end is not None else 1})
        i += 1
    if repeats:
        raise ValueError("Recurrent block starts inside an exported stage")
    return groups


def projection(bb, name, n_in, n_out):
    w = bb.weight(name + ".weight", (n_out, n_in))
    return ScaledPointwise(w, 32.0, 2.0) if bb.subnormal_guard else pointwise(w)


def pointwise(w):
    n_out, n_in = w.shape
    layer = nn.Conv2d(n_in, n_out, 1, bias=False, device="meta")
    layer.weight = nn.Parameter(w[:, :, None, None], requires_grad=False)
    return layer


class ScaledPointwise(nn.Module):
    """1x1 projection whose weights and inputs are scaled by powers of two.

    The Neural Engine flushes FP16 products below the normal range (6.1e-5)
    to zero. Weights of order 0.01 times small activations fall there, so both
    operands are enlarged and the sum is scaled back exactly.
    """
    def __init__(self, w, weight_scale, input_scale):
        super().__init__()
        self.input_scale = input_scale
        self.output_scale = 1.0 / (weight_scale * input_scale)
        self.conv = pointwise((w.float() * weight_scale).to(w.dtype))

    def forward(self, x):
        return self.conv(x * self.input_scale) * self.output_scale


def norm(bb, name, dim, axis, *, offset=1, input_scale=1.0):
    layer = BoundedRMSNorm(dim, bb.cfg.eps, axis, input_scale=input_scale, row_sum=bb.fast_graph,
                           dtype=bb.dtype if bb.fast_graph else None)
    layer.weight = nn.Parameter(bb.weight(name + ".weight", (dim,), offset=offset), requires_grad=False)
    return layer


def heads(x, count):
    # [1,C,1,W] -> [1,H,W,D]
    return x.reshape(1, count, -1, CHUNK).transpose(2, 3)


def channels(x):
    return x.transpose(2, 3).reshape(1, -1, 1, CHUNK)


class FeedForward(nn.Module):
    def __init__(self, bb, prefix):
        super().__init__()
        cfg = bb.cfg
        self.silu = precise_silu if bb.scaled_recurrence else F.silu
        self.norm = norm(bb, prefix + "post_attention_layernorm", cfg.hidden, 1)
        p = prefix + "mlp."
        # Large feed-forward projections exceed the ANE convolution channel
        # limit. Partition the intermediate dimension and add partial outputs.
        width = cfg.intermediate if cfg.intermediate <= 8192 else 4096
        shape = (cfg.intermediate, cfg.hidden)
        if bb.subnormal_guard:
            # The last layer's down projection feeds the final norm; smaller
            # factors there keep its large outputs inside the FP16 range.
            last = prefix.endswith(f"layers.{len(cfg.layer_types) - 1}.")
            inner, down = (lambda w: ScaledPointwise(w, 32.0, 4.0)), (
                (lambda w: ScaledPointwise(w, 8.0, 2.0)) if last
                else (lambda w: ScaledPointwise(w, 32.0, bb.guard_down_scale)))
        else:
            inner = down = pointwise
        self.gate = nn.ModuleList(inner(w) for w in bb.weight(p + "gate_proj.weight", shape).split(width))
        self.up = nn.ModuleList(inner(w) for w in bb.weight(p + "up_proj.weight", shape).split(width))
        self.down = nn.ModuleList(down(w.contiguous()) for w in
                                  bb.weight(p + "down_proj.weight", shape[::-1]).split(width, dim=1))

    def forward(self, residual):
        x = self.norm(residual)
        parts = [down(self.silu(gate(x)) * up(x)) for gate, up, down in zip(self.gate, self.up, self.down)]
        return residual + sum(parts)



class FullQuery(nn.Module):
    def __init__(self, bb, prefix):
        super().__init__()
        c = bb.cfg
        self.cfg = c
        self.input_norm = norm(bb, prefix + "input_layernorm", c.hidden, 1)
        p = prefix + "self_attn."
        self.q = projection(bb, p + "q_proj", c.hidden, 2 * c.heads * c.head_dim)
        self.k = projection(bb, p + "k_proj", c.hidden, c.kv_heads * c.head_dim)
        self.v = projection(bb, p + "v_proj", c.hidden, c.kv_heads * c.head_dim)
        self.q_norm = norm(bb, p + "q_norm", c.head_dim, 3)
        self.k_norm = norm(bb, p + "k_norm", c.head_dim, 3)

    def rotate(self, x, cos, sin):
        half = self.cfg.rotary_dim // 2
        a, b = x[..., :half], x[..., half:2 * half]
        return torch.cat((a * cos - b * sin, b * cos + a * sin, x[..., 2 * half:]), -1)

    def forward(self, residual, cos, sin):
        x = self.input_norm(residual)
        q, gate = heads(self.q(x), self.cfg.heads).chunk(2, -1)
        k = heads(self.k(x), self.cfg.kv_heads)
        cos, sin = cos.transpose(2, 3), sin.transpose(2, 3)
        return (self.rotate(self.q_norm(q), cos, sin), gate,
                self.rotate(self.k_norm(k), cos, sin), heads(self.v(x), self.cfg.kv_heads))


class DeltaLayer(nn.Module):
    """Block solution of the causal gated delta recurrence with carried K x V memory."""
    def __init__(self, bb, prefix, *, recurrence_scale=RECURRENCE_SCALE):
        super().__init__()
        c = bb.cfg
        self.cfg = c
        self.input_norm = norm(bb, prefix + "input_layernorm", c.hidden, 1)
        self.ff = FeedForward(bb, prefix)
        p = prefix + "linear_attn."
        self.mix = 2 * c.key_heads * c.key_dim + c.value_heads * c.value_dim
        self.qkv = projection(bb, p + "in_proj_qkv", c.hidden, self.mix)
        self.z = projection(bb, p + "in_proj_z", c.hidden, c.value_heads * c.value_dim)
        self.rate = projection(bb, p + "in_proj_a", c.hidden, c.value_heads)
        self.beta = projection(bb, p + "in_proj_b", c.hidden, c.value_heads)
        self.out = projection(bb, p + "out_proj", c.value_heads * c.value_dim, c.hidden)
        # L2 normalization is RMS normalization scaled by 1/sqrt(D):
        # sum(x^2) + eps = D * (mean(x^2) + eps/D).
        self.unit_norm = BoundedRMSNorm(c.key_dim, 1e-6 / c.key_dim, axis=3, row_sum=bb.fast_graph,
                                        dtype=bb.dtype if bb.fast_graph else None)
        self.unit_norm.weight = nn.Parameter(torch.full((c.key_dim,), c.key_dim ** -0.5,
                                                        dtype=bb.dtype), requires_grad=False)
        self.scaled_recurrence = bb.scaled_recurrence
        self.recurrence_scale = recurrence_scale
        self.valen_recurrence = bb.valen_recurrence
        self.gate_norm = norm(bb, p + "norm", c.value_dim, 3, offset=0,
                              input_scale=recurrence_scale if self.scaled_recurrence else 1)
        self.register_buffer("kernel", bb.weight(p + "conv1d.weight", (self.mix, 1, c.taps)))
        self.register_buffer("bias", bb.weight(p + "dt_bias", (c.value_heads,)).reshape(1,-1,1,1))
        self.register_buffer("rate_scale", -bb.weight(p + "A_log", (c.value_heads,)).float().exp()
                             .to(bb.dtype).reshape(1,-1,1,1))
        eye = torch.eye(TILE, dtype=bb.dtype)
        self.register_buffer("eye", eye)
        self.register_buffer("lower", torch.ones_like(eye).tril())
        self.register_buffer("strict_lower", self.lower - eye)
        self.subnormal_guard = bb.subnormal_guard
        self.fused_memory = bb.fast_graph
        if self.subnormal_guard:
            row, col = torch.arange(TILE)[:, None], torch.arange(TILE)[None, :]
            # Strictly lower entries inside 2x2 diagonal blocks, then the
            # lower-left block of each 4x4, 8x8 and 16x16 diagonal block.
            self.register_buffer("pairs", ((row > col) & (row // 2 == col // 2)).to(bb.dtype))
            for w in (2, 4, 8):
                self.register_buffer(f"join{w}", ((row // (2 * w) == col // (2 * w))
                                                  & (row // w > col // w)).to(bb.dtype))
        self.history_size = self.mix * (c.taps - 1)
        self.memory_size = c.value_heads * c.key_dim * c.value_dim
        self.history_channels = math.ceil(self.history_size / CHUNK)
        self.state_channels = self.history_channels + math.ceil(self.memory_size / CHUNK)

    def tiles(self, x):
        # [1,H,W,D] -> [W/T,H,T,D]
        return x.reshape(x.shape[1], CHUNK // TILE, TILE, -1).transpose(0, 1)

    def unit_heads(self, x):
        c = self.cfg
        y = self.unit_norm(heads(x, c.key_heads))
        groups = c.value_heads // c.key_heads
        if groups > 1:
            # Replicate whole heads within their group using rank-four ops.
            y = torch.cat([y.transpose(2, 3)] * groups, dim=2)
            y = y.reshape(1, c.value_heads, c.key_dim, CHUNK).transpose(2, 3)
        return self.tiles(y)

    def delta(self, q, k, v, beta, rate, memory):
        if self.subnormal_guard:
            return self.guarded_delta(q, k, v, beta, rate, memory)
        # innovations U_i = beta_i (V_i - K_i M_{i-1} exp(g_i)).
        # Within a tile the cross-token terms form a strictly lower triangular
        # L. (I-L)^-1 is the finite product of (I+L^(2^j)).
        log_prefix = self.lower @ rate
        decay = (log_prefix - log_prefix.transpose(2, 3)).clamp_max(0).exp() * self.lower
        weighted_k = beta * k
        power = -(weighted_k @ k.transpose(2, 3)) * decay * self.strict_lower
        solve = self.eye + power
        for _ in range(1, int(math.log2(TILE))):
            # Core AI's ANE lowering requires distinct matmul SSA operands.
            right = torch.cat(power.chunk(2, dim=-1), dim=-1)
            power = power @ right
            solve = solve + power @ solve
        prefix = log_prefix.exp()
        innovations = solve @ (beta * v)
        incoming = solve @ (weighted_k * prefix)
        q = q * (self.cfg.key_dim ** -0.5)
        scores = (q @ k.transpose(2, 3)) * decay
        end_keys = (k * decay[:, :, -1:, :].transpose(2, 3)).transpose(2, 3)
        outputs = []
        for i in range(CHUNK // TILE):
            sl = slice(i, i + 1)
            update = innovations[sl] - incoming[sl] @ memory
            outputs.append((q[sl] * prefix[sl]) @ memory + scores[sl] @ update)
            memory = prefix[sl, :, -1:, :] * memory + end_keys[sl] @ update
        return torch.cat(outputs, dim=2), memory

    def guarded_delta(self, q, k, v, beta, rate, memory):
        """The block solve of `delta` for FP16 hardware that flushes subnormal products.

        (I-P)^-1 is built by Schur complements over 2x2, 4x4, 8x8 and 16x16
        diagonal blocks. Every intermediate is a block of the bounded inverse,
        unlike the Neumann factors whose P^8 reaches thousands before cancelling.
        Matmul operands are scaled by powers of two and the products scaled back.
        `rate` arrives in x64 units so slow-head decay rates survive `lower @ rate`.
        """
        lp64 = self.lower @ rate
        log_prefix = lp64 * (1.0 / 64.0)
        decay = (log_prefix - log_prefix.transpose(2, 3)).clamp_max(0).exp() * self.lower
        weighted_k = beta * k
        power = -(((weighted_k * 16.0) @ (k.transpose(2, 3) * 16.0)) * (1.0 / 256.0)) * decay * self.strict_lower
        solve = self.eye + power * self.pairs
        for join in (self.join2, self.join4, self.join8):
            lower_left = ((solve * 16.0) @ (power * join * 16.0)) * (1.0 / 256.0)
            solve = solve + ((lower_left * 16.0) @ (solve * 16.0)) * (1.0 / 256.0)
        prefix = log_prefix.exp()
        innovations = ((solve * 8.0) @ (beta * v)) * (1.0 / 8.0)
        q_scale = self.cfg.key_dim ** -0.5
        if self.fused_memory:
            return self.fused_guarded_tail(q, k, solve, weighted_k, prefix, innovations, decay,
                                           log_prefix, lp64, q_scale, memory)
        incoming = ((solve * 16.0) @ (weighted_k * prefix * 16.0)) * (1.0 / 256.0)
        scores = (((q * 16.0) @ (k.transpose(2, 3) * 16.0)) * (q_scale / 256.0)) * decay
        end_keys = (k * decay[:, :, -1:, :].transpose(2, 3)).transpose(2, 3)
        # Branchless split lp = lp_fast + lp_slow at -0.125 so
        # exp(lp) = exp(lp_fast) * (1 + expm1(lp_slow)).
        # Keeping 64*expm1(lp_slow) in [-7.52, 0] avoids ANE tanh bias (-0.2%),
        # 2^-11 rounding near 1, subnormal flush on slow heads, and FP16 overflow.
        # Grouping the decay increment with the tile update prevents FP16 addition
        # from absorbing tiny slow-head decay back into memory on every tile.
        # Evaluate both factors on the whole prefix, take the tile-end row and
        # widen it to the value width. The h17d DMA validator rejects the drop
        # cache hint the compiler assigns to sources with a stride of 63 bytes or
        # less, such as sliced [tiles,H,1,1] rows broadcast into the memory tile.
        lp_s = log_prefix.clamp_min(-0.125)
        e_fast = (log_prefix + 0.125).clamp_max(0.0).exp()[:, :, -1:, :].expand(-1, -1, 1, self.cfg.value_dim)
        expm1_s64 = (lp64.clamp_min(-8.0) * (
            1.0 + lp_s * (0.5 + lp_s * ((1.0 / 6.0) + lp_s * ((1.0 / 24.0) + lp_s * (1.0 / 120.0))))
        ))[:, :, -1:, :].expand(-1, -1, 1, self.cfg.value_dim)
        outputs = []
        for i in range(CHUNK // TILE):
            sl = slice(i, i + 1)
            update = innovations[sl] - ((incoming[sl] * 8.0) @ memory) * (1.0 / 8.0)
            outputs.append(
                (((q[sl] * 8.0) * prefix[sl]) @ memory) * (q_scale / 8.0)
                + ((scores[sl] * 8.0) @ update) * (1.0 / 8.0)
            )
            decayed = e_fast[sl] * memory
            memory = decayed + ((expm1_s64[sl] * decayed) * (1.0 / 64.0) + ((end_keys[sl] * 8.0) @ update) * (1.0 / 8.0))
        return torch.cat(outputs, dim=2), memory

    def decay_factors(self, log_prefix, lp64):
        lp_s = log_prefix.clamp_min(-0.125)
        e_fast = (log_prefix + 0.125).clamp_max(0.0).exp()[:, :, -1:, :].expand(-1, -1, 1, self.cfg.value_dim)
        expm1_s64 = (lp64.clamp_min(-8.0) * (
            1.0 + lp_s * (0.5 + lp_s * ((1.0 / 6.0) + lp_s * ((1.0 / 24.0) + lp_s * (1.0 / 120.0))))
        ))[:, :, -1:, :].expand(-1, -1, 1, self.cfg.value_dim)
        return e_fast, expm1_s64

    def fused_guarded_tail(self, q, k, solve, weighted_k, prefix, innovations, decay, log_prefix, lp64,
                           q_scale, memory):
        """`guarded_delta`'s tile loop with one read of the memory tile per step.

        incoming and q*prefix are concatenated so `[1,H,2T,K] @ memory` serves both,
        and the tile-invariant operand scales are applied once outside the loop.
        """
        incoming8 = ((solve * 16.0) @ (weighted_k * prefix * 16.0)) * (1.0 / 32.0)
        iq8 = torch.cat((incoming8, (q * 8.0) * prefix), dim=2)
        scores8 = (((q * 16.0) @ (k.transpose(2, 3) * 16.0)) * (q_scale / 32.0)) * decay
        end_keys8 = (k * decay[:, :, -1:, :].transpose(2, 3)).transpose(2, 3) * 8.0
        e_fast, expm1_s64 = self.decay_factors(log_prefix, lp64)
        q_outs, s_outs = [], []
        for i in range(CHUNK // TILE):
            sl = slice(i, i + 1)
            inc_mem, q_mem = (iq8[sl] @ memory).split(TILE, dim=2)
            update = innovations[sl] - inc_mem * (1.0 / 8.0)
            q_outs.append(q_mem)
            s_outs.append(scores8[sl] @ update)
            decayed = e_fast[sl] * memory
            memory = decayed + ((expm1_s64[sl] * decayed) * (1.0 / 64.0) + (end_keys8[sl] @ update) * (1.0 / 8.0))
        return torch.cat(q_outs, dim=2) * (q_scale / 8.0) + torch.cat(s_outs, dim=2) * (1.0 / 8.0), memory

    @staticmethod
    def unpack(state, shape):
        size = math.prod(shape)
        if size % CHUNK:
            state = state.reshape(-1)[:size]
        return state.reshape(shape)

    @staticmethod
    def pack(tensor):
        extra = -tensor.numel() % CHUNK
        if extra:
            tensor = F.pad(tensor.reshape(-1), (0, extra))
        return tensor.reshape(1, -1, 1, CHUNK)

    def forward(self, residual, state):
        c = self.cfg
        # Slice channel planes directly. Flattening a full-size matrix into one
        # dimension exceeds the ANE slice limit even when the final shape fits.
        history = self.unpack(state[:, :self.history_channels], (1, self.mix, 1, c.taps - 1))
        memory = self.unpack(state[:, self.history_channels:], (1, c.value_heads, c.key_dim, c.value_dim))
        x = self.input_norm(residual)
        extended = torch.cat((history, self.qkv(x)), dim=3)
        conv = sum(extended[..., tap:tap+CHUNK] * self.kernel[:, :, tap].reshape(1,-1,1,1)
                   for tap in range(c.taps))
        kd = c.key_heads * c.key_dim
        q, k, v = self.ff.silu(conv).split((kd, kd, c.value_heads * c.value_dim), dim=1)
        beta = self.beta(x).sigmoid().transpose(2, 3)
        a = self.rate(x).transpose(2, 3) + self.bias
        if self.subnormal_guard:
            # CoreAI lowers log1p(u) to FP16 log(1 + u), which vanishes for
            # u < 2^-11 (|a| > 7.62) and wipes out slow-head decay. Shift the
            # exponent by +5 so exp(-|a|) stays normal down to |a| = 14.7, then
            # compute log(1 + u) = 2*atanh(u/(2+u)) via series in x64 rate units.
            w = (5.0 - a.abs()).exp()
            u = w * math.exp(-5.0)
            z = u / (2.0 + u)
            z2 = z * z
            log1p_e5 = ((2.0 * w) / (2.0 + u)) * (
                1.0 + z2 * ((1.0 / 3.0) + z2 * ((1.0 / 5.0) + z2 * ((1.0 / 7.0) + z2 * (1.0 / 9.0))))
            )
            rate = (a.clamp_min(0) * 64.0 + log1p_e5 * (64.0 * math.exp(-5.0))) * self.rate_scale
        else:
            # Stable softplus uses only exponentials of nonpositive values.
            rate = (a.clamp_min(0) + torch.log1p((-a.abs()).exp())) * self.rate_scale
        # Delta is linear in both values and incoming memory. Keep the small
        # context in scaled units through gate normalization, then restore state units.
        scale = self.recurrence_scale
        if self.valen_recurrence and not self.subnormal_guard:
            # Preserve operand evaluation order in the qualified Valen graph.
            out, memory = self.delta(
                self.unit_heads(q), self.unit_heads(k), self.tiles(heads(v * scale, c.value_heads)),
                self.tiles(beta), self.tiles(rate), memory * scale,
            )
        else:
            if self.scaled_recurrence:
                v = v * scale
                if not self.subnormal_guard:
                    memory = memory * scale
            out, memory = self.delta(self.unit_heads(q), self.unit_heads(k), self.tiles(heads(v, c.value_heads)),
                                     self.tiles(beta), self.tiles(rate), memory)
        out = self.gate_norm(out) * self.ff.silu(heads(self.z(x), c.value_heads))
        # With the guard the carried memory stays in scaled units: in state
        # units many entries are FP16 subnormals, which the ANE flushes to zero
        # on every chunk boundary.
        if self.scaled_recurrence and not self.valen_recurrence and not self.subnormal_guard:
            memory = memory / scale
        history = self.pack(extended[..., 1 - c.taps:])
        packed = torch.cat((history, self.pack(
            memory / scale if self.valen_recurrence and not self.subnormal_guard else memory)), dim=1)
        return self.ff(residual + self.out(channels(out))), packed


class ScanStage(nn.Module):
    def __init__(self, backbone, start, end):
        super().__init__()
        cfg = backbone.cfg
        full = cfg.layer_types[end] == "full_attention"
        self.layers = nn.ModuleList(
            DeltaLayer(backbone, f"layers.{i}.", recurrence_scale=(
                256 if backbone.valen_recurrence and i == 0 else RECURRENCE_SCALE))
            for i in range(start, end + int(not full))
        )
        self.channels = max(1, sum(layer.state_channels for layer in self.layers))
        self.query = FullQuery(backbone, f"layers.{end}.") if full else None

    def forward(self, hidden_in, *args):
        state = args[-1]
        residual = hidden_in / RESIDUAL_SCALE
        states = []
        offset = 0
        for layer in self.layers:
            residual, updated = layer(residual, state[:, offset:offset+layer.state_channels])
            states.append(updated)
            offset += layer.state_channels
        if states:
            packed = torch.cat(states, dim=1)
            hidden_out = residual * RESIDUAL_SCALE
        else:
            # A projection-only scan has two identity results. Materialize both
            # inside the ANE region; passthrough buffers bypass its entry point.
            hidden_out = hidden_in.clamp_min(0) + hidden_in.clamp_max(0)
            packed = state.clamp_min(0) + state.clamp_max(0)
        if self.query is None:
            return hidden_out, packed
        return hidden_out, *self.query(residual, args[0], args[1]), packed


class AttendStage(nn.Module):
    def __init__(self, backbone, end, capacity):
        super().__init__()
        c = backbone.cfg
        p = f"layers.{end}."
        self.cfg = c
        self.capacity = capacity
        self.out = projection(backbone, p + "self_attn.o_proj", c.heads * c.head_dim, c.hidden)
        self.ff = FeedForward(backbone, p)
        self.final = norm(backbone, "norm", c.hidden, 1) if end == len(c.layer_types)-1 else None
        self.subnormal_guard = backbone.subnormal_guard

    def forward(self, hidden_in, query, gate, key, value, mask):
        c = self.cfg
        grouped = query.reshape(1, c.kv_heads, -1, c.head_dim)
        if self.subnormal_guard:
            scores = (grouped @ key.transpose(2, 3)) * (c.head_dim ** -0.5)
        else:
            scores = (grouped * (c.head_dim ** -0.5)) @ key.transpose(2, 3)
        probs = (scores.reshape(1, c.heads, CHUNK, self.capacity) + mask).softmax(dim=3)
        if self.subnormal_guard:
            attended = ((probs.reshape_as(scores) * 16.0) @ value) * (1.0 / 16.0)
        else:
            attended = probs.reshape_as(scores) @ value
        x = hidden_in / RESIDUAL_SCALE + self.out(channels(attended.reshape_as(query) * gate.sigmoid()))
        x = self.ff(x)
        return self.final(x) if self.final is not None else x * RESIDUAL_SCALE
