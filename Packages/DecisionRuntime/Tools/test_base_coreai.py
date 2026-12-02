"""Entry names of bound stages follow their content."""
import unittest

import torch

from base_coreai import add_entry


class Scale(torch.nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor
        self.register_buffer("weight", torch.ones(4, dtype=torch.float16))

    def forward(self, x):
        return x * self.factor + self.weight


class Recorder:
    def __init__(self):
        self.names = []

    def add_exported_program(self, program, *, input_names, output_names, entrypoint_name):
        self.names.append(entrypoint_name)


class BindTest(unittest.TestCase):
    def names(self, bind):
        recorder = Recorder()
        for factor in (4.0, 8.0):
            add_entry(recorder, "scan0", Scale(factor), {"x": (1, 4)}, ["y"], bind_weights=bind)
        return recorder.names

    def test_unbound_names_stay_plain(self):
        self.assertEqual(self.names(False), ["scan0", "scan0"])

    def test_weight_binding_ignores_literals(self):
        # The qualified Elephant names: identical weights give identical names.
        first, second = self.names(True)
        self.assertEqual(first, second)

    def test_content_binding_separates_literals(self):
        first, second = self.names("content")
        self.assertNotEqual(first, second)
        self.assertTrue(first.startswith("scan0_") and len(first) == len("scan0_") + 16)

    def test_vision8_binding_uses_eight_hex_digits(self):
        first, second = self.names("vision8")
        self.assertNotEqual(first, second)
        self.assertTrue(first.startswith("scan0_") and len(first) == len("scan0_") + 8)


if __name__ == "__main__":
    unittest.main()
