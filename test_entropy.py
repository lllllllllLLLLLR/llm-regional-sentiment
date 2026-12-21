import math
import unittest
from entropy_audit import audit, entropy, summarize


class EntropyChecks(unittest.TestCase):
    def test_bounds(self):
        self.assertEqual(entropy([5, 0, 0]), 0)
        self.assertAlmostEqual(entropy([1, 1, 1]), math.log(3))
        with self.assertRaises(ValueError):
            entropy([0, 0, 0])

    def test_multiplicity(self):
        rows = [dict(model="m", region="r", positive=1, negative=0, neutral=0, entities=3),
                dict(model="m", region="r", positive=1, negative=1, neutral=0, entities=1)]
        h, n = summarize(rows)["m", "r"]
        self.assertEqual(n, 4)
        self.assertAlmostEqual(h, math.log(2) / 4)

    def test_snapshot(self):
        result = audit()
        self.assertEqual(len(result), 46)
        self.assertEqual(sum(n for _, n in result.values()), 1909)
        self.assertNotIn(("llama-3-1-8b", "Asia"), result)
