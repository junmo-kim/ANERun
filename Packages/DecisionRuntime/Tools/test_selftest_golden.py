"""Check how the self-test data builder joins references with device answers and when it refuses them."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest

import selftest_golden


def response(yes):
    return {"answers": {"ok": {"type": "noul", "noul": yes}}}


class BuildTests(unittest.TestCase):
    def build(self, reference, devices):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "requests.json").write_text(json.dumps({"c1": {"state": "s", "questions": []}}))
            (root / "ref.jsonl").write_text(json.dumps({"id": "c1", "result": response(reference)}) + "\n")
            paths = []
            for architecture, answers in devices.items():
                path = root / f"{architecture}.jsonl"
                path.write_text("".join(json.dumps({"id": "c1", "repeat": i, "ms": 1, "result": response(yes)}) + "\n"
                                        for i, yes in enumerate(answers)))
                paths.append(f"{architecture}={path}")
            args = SimpleNamespace(requests=root / "requests.json", reference=[root / "ref.jsonl"], device=paths,
                                   model="m", manifest="0" * 64, reference_tolerance=0.01, device_tolerance=0.000001,
                                   out=root / "golden.json")
            selftest_golden.build(args)
            return json.loads((root / "golden.json").read_text())

    def test_joins_the_reference_and_the_verified_answers(self):
        golden = self.build(0.80, {"h16g": [0.805, 0.805], "h17d": [0.805, 0.805]})
        self.assertEqual(golden["verified"], ["h16g", "h17d"])
        case = golden["cases"][0]
        self.assertEqual(case["reference"], {"ok": {"yes": 0.80}})
        self.assertEqual(case["verified"], {"ok": {"yes": 0.805}})
        self.assertEqual(json.loads(case["request"]), {"state": "s", "questions": []})

    def test_refuses_architectures_or_repeats_that_disagree(self):
        with self.assertRaises(SystemExit):
            self.build(0.80, {"h16g": [0.805, 0.805], "h17d": [0.805, 0.806]})

    def test_refuses_answers_far_from_the_reference(self):
        with self.assertRaises(SystemExit):
            self.build(0.80, {"h17d": [0.82, 0.82]})

    def test_refuses_a_different_answer(self):
        with self.assertRaises(SystemExit):
            self.build(0.501, {"h17d": [0.499, 0.499]})


class CompareTests(unittest.TestCase):
    def test_difference_and_answer(self):
        self.assertAlmostEqual(selftest_golden.difference({"q": {"a": 0.6, "b": 0.4}}, {"q": {"a": 0.5, "b": 0.5}}), 0.1)
        self.assertEqual(selftest_golden.difference({"q": {"a": 1.0}}, {"q": {"b": 1.0}}), 1.0)
        self.assertEqual(selftest_golden.answer({"0": 0.2, "1": 0.5, "2": 0.3}), "1")
        self.assertEqual(selftest_golden.answer({"yes": 0.5}), "yes")


if __name__ == "__main__":
    unittest.main()
