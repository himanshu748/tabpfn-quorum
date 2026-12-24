"""Fast audit. No network or model weights required."""

import unittest

import numpy as np
import pandas as pd

from quorum import encode
from report import score


class Evidence(unittest.TestCase):
    def test_report(self):
        expected = pd.read_csv("scores.csv")
        actual = score(pd.read_csv("predictions.csv"))
        pd.testing.assert_frame_equal(expected, actual, atol=1e-7, rtol=0)

    def test_inputs(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(114, 5))
        docs = np.array(
            [f"Book {i % 3} | Printed item sample {i % 14}" for i in range(114)],
            dtype=object,
        )
        y = np.arange(100) % 2
        a = encode(docs, x, y)
        # Another query cannot change any fitted transform or any other output.
        docs[-1] = ""
        b = encode(docs, x, y)
        self.assertEqual(a["full"].shape, (114, 8))
        self.assertTrue(np.isfinite(b["full"]).all())
        np.testing.assert_allclose(a["full"][:-1], b["full"][:-1])
        y[0] = 1 - y[0]
        c = encode(docs, x, y)
        # An encoded context row must not get to read its own label.
        np.testing.assert_allclose(b["full"][0], c["full"][0])
        from field import encode as hybrid

        field_docs = np.array(
            [f"Product item{i % 18} ␞ Paper form{i % 6}" for i in range(114)]
        )
        u = hybrid(field_docs, x, y)["hybrid"]
        y[0] = 1 - y[0]
        v = hybrid(field_docs, x, y)["hybrid"]
        np.testing.assert_allclose(u[0], v[0])


if __name__ == "__main__":
    unittest.main()
