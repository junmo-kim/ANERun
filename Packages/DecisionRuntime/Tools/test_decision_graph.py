"""Two-chunk CPU parity against the installed Transformers Qwen3.5 model."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

from decision_graph import CHUNK, AttendStage, ScanStage, load_weights, stage_ranges
from text_norm import BoundedRMSNorm


def tiny_checkpoint(path):
    cfg = Qwen3_5TextConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, layer_types=["linear_attention", "full_attention"],
        linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, vocab_size=100,
        rope_parameters=dict(rope_theta=10_000_000, rope_type="default", partial_rotary_factor=0.5,
                             mrope_section=[1, 1, 2], mrope_interleaved=True),
    )
    cfg._attn_implementation = "eager"
    model = Qwen3_5TextModel(cfg).eval()
    model.layers[0].linear_attn.A_log.uniform_(-1, 1)
    model.layers[0].linear_attn.dt_bias.uniform_(-3, 0)
    cfg.save_pretrained(path)
    save_file({"model." + k: v for k, v in model.state_dict().items()}, Path(path) / "model.safetensors")
    return cfg, model


class TextStageTest(unittest.TestCase):
    def test_first_layer_scale_does_not_follow_stage_boundaries(self):
        cfg = SimpleNamespace(layer_types=("linear_attention",) * 3)
        backbone = SimpleNamespace(cfg=cfg, valen_recurrence=True)

        def layer(*args, **kwargs):
            node = torch.nn.Identity()
            node.state_channels = 1
            return node

        with patch("decision_graph.DeltaLayer", side_effect=layer) as delta:
            ScanStage(backbone, 0, 1)
            ScanStage(backbone, 2, 2)
        self.assertEqual(
            [(call.args[1], call.kwargs["recurrence_scale"]) for call in delta.call_args_list],
            [("layers.0.", 256), ("layers.1.", 64), ("layers.2.", 64)],
        )

    def test_fp16_norm_range(self):
        # Uniform near-limit input and a single large channel have opposite
        # effects on the mean absolute scale. Check both along with tiny rows.
        x = torch.zeros(1, 4096, 1, 4, dtype=torch.float16)
        x[..., 0] = 65504
        x[:, 17, :, 1] = -65504
        x[..., 2] = 0.0002
        expected = x.float() * torch.rsqrt(x.float().square().mean(1, keepdim=True) + 1e-6)
        for row_sum in (False, True):
            with self.subTest(row_sum=row_sum):
                actual = BoundedRMSNorm(4096, 1e-6, row_sum=row_sum).half()(x)
                torch.testing.assert_close(actual.float(), expected, rtol=0.003, atol=1e-6)

    def test_weighted_head_norm_with_scaled_epsilon(self):
        # Each (head, token) owns a reduction, including at state boundaries.
        dim = 128
        rng = torch.Generator().manual_seed(72)
        rows = torch.randn(1, 3, 4, dim, generator=rng).half()
        rows[:, :, 0] = 0
        rows[:, :, 1] *= 0.0005
        rows[:, :, 2] *= 1000
        for row_sum in (False, True):
            with self.subTest(row_sum=row_sum):
                module = BoundedRMSNorm(dim, 1e-6 / dim, axis=-1, input_scale=2, row_sum=row_sum).half()
                module.weight.copy_(torch.linspace(-1, 1, dim))
                gold = torch.nn.functional.rms_norm(
                    rows.double(), (dim,), module.weight.double(), eps=4e-6 / dim)
                exported = torch.export.export(module, (rows,)).module()
                torch.testing.assert_close(exported(rows).double(), gold, rtol=0.003, atol=0.0005)

    @torch.inference_mode()
    def test_guarded_scan_has_no_pointwise_chain_on_tile_end_rows(self):
        # On h17d the large-model ANE compiler aborts ("Invalid TD exists") when
        # exp or clamp runs on rows sliced to one tile end ([tiles,H,1,1]).
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(314)
            tiny_checkpoint(tmp)
            graphs = {}
            for fast in (False, True):
                scan = ScanStage(load_weights(tmp, scaled_recurrence=True, subnormal_guard=True,
                                              fast_graph=fast), 0, 0)
                inputs = (torch.zeros(1, 64, 1, CHUNK, dtype=torch.float16),
                          torch.zeros(1, scan.channels, 1, CHUNK, dtype=torch.float16))
                graphs[fast] = torch.export.export(scan, inputs).graph
        for fast, graph in graphs.items():
            with self.subTest(fast_graph=fast):
                self.check_guarded_scan_graph(graph, fast)

    def check_guarded_scan_graph(self, graph, fast):
        ops = {torch.ops.aten.exp.default, torch.ops.aten.clamp.default,
               torch.ops.aten.clamp_min.default, torch.ops.aten.clamp_max.default}
        sliced = [n.name for n in graph.nodes if n.target in ops and n.meta["val"].shape[-2:] == (1, 1)]
        self.assertEqual(sliced, [])
        # A [tiles,H,1,1] factor broadcast into the memory tile is the same short-stride DMA source.
        def shape(arg):
            return tuple(arg.meta["val"].shape) if isinstance(arg, torch.fx.Node) and "val" in arg.meta else ()
        broadcast = [n.name for n in graph.nodes if n.target == torch.ops.aten.mul.Tensor
                     and any(shape(a)[-2:] == (1, 1) for a in n.args)
                     and any(shape(a)[-2:] == (16, 16) for a in n.args)]
        self.assertEqual(broadcast, [])
        if not fast:
            return
        # Norms must not reduce each row with its own [1,C,1,D]@[1,C,D,1] batch.
        per_row_dots = [n.name for n in graph.nodes if n.target == torch.ops.aten.matmul.default
                        and shape(n.args[0])[-2:-1] == (1,) and shape(n.args[1])[-1:] == (1,)
                        and shape(n.args[0])[1:2] > (1,)]
        self.assertEqual(per_row_dots, [])
        # incoming and q*prefix share one [1,H,2T,K]@memory read per tile.
        reads = [n.name for n in graph.nodes if n.target == torch.ops.aten.matmul.default
                 and shape(n.args[1])[-2:] == (16, 16) and shape(n.args[0])[-2:] == (32, 16)]
        self.assertEqual(len(reads), CHUNK // 16)

    @torch.inference_mode()
    def test_cached_chunks(self):
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(314)
            cfg, model = tiny_checkpoint(tmp)
            length = 2 * CHUNK
            ids = torch.randint(0, cfg.vocab_size, (1, length))
            expected = model(input_ids=ids, use_cache=False).last_hidden_state
            embedding = model.embed_tokens(ids).transpose(1, 2).unsqueeze(2) * 64
            angles = torch.arange(length)[:, None] * 10_000_000 ** (-torch.arange(0, 8, 2) / 8)
            mask = torch.ones(length, length).triu(1) * -30000
            for dtype, scaled, valen, guard, atol in [
                    (torch.float32, False, False, False, 2e-5), (torch.float16, False, False, False, 0.012),
                    (torch.float32, True, False, False, 2e-5), (torch.float16, True, False, False, 0.012),
                    (torch.float32, True, False, True, 2e-5), (torch.float16, True, False, True, 0.012),
                    (torch.float32, True, True, False, 2e-5), (torch.float16, True, True, False, 0.012),
                    (torch.float32, True, True, True, 2e-5), (torch.float16, True, True, True, 0.012)]:
              for fast in ((False, True) if guard else (False,)):
                with self.subTest(dtype=dtype, scaled=scaled, valen=valen, guard=guard, fast=fast):
                    backbone = load_weights(tmp, dtype=dtype, scaled_recurrence=scaled,
                                            valen_recurrence=valen, subnormal_guard=guard, fast_graph=fast)
                    self.assertEqual(stage_ranges(backbone.cfg), [(0, 0), (1, 1)])
                    self.assertEqual(stage_ranges(backbone.cfg, pair_before_attention=True), [(0, 1)])
                    self.assertEqual(stage_ranges(backbone.cfg, whole_blocks=True), [(0, 1)])
                    scan = ScanStage(backbone, 0, 0)
                    if guard:
                        # The Schur masks partition the strictly lower triangle.
                        delta = scan.layers[0]
                        torch.testing.assert_close(delta.pairs + delta.join2 + delta.join4 + delta.join8, delta.strict_lower)
                    query = ScanStage(backbone, 1, 1)
                    attend = AttendStage(backbone, 1, length)
                    state = torch.zeros(1, scan.channels, 1, CHUNK, dtype=dtype)
                    rows = []
                    for i in range(0, length, CHUNK):
                        positions = angles[i:i + CHUNK].T[None, None]
                        hidden, state = scan(embedding[..., i:i + CHUNK].to(dtype), state)
                        empty = torch.zeros(1, query.channels, 1, CHUNK, dtype=dtype)
                        *row, _ = query(hidden, positions.cos().to(dtype), positions.sin().to(dtype), empty)
                        rows.append(row)
                    keys = torch.cat([r[3] for r in rows], dim=2)
                    values = torch.cat([r[4] for r in rows], dim=2)
                    chunks = [attend(*row[:3], keys, values, local_mask[None, None].to(dtype))
                              for row, local_mask in zip(rows, mask.split(CHUNK))]
                    actual = torch.cat(chunks, dim=3).squeeze(2).transpose(1, 2)
                    torch.testing.assert_close(actual.float(), expected, rtol=0, atol=atol)


if __name__ == "__main__":
    unittest.main()
