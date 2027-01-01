"""Check probability mass and consistency between tuning and evaluation."""

import math
import unittest
from collections import Counter

from build_interpolated_provo_model import (
    build_probability_components,
    evaluation_rows,
    interpolation_components,
    tune_weights,
)


class TestInterpolation(unittest.TestCase):
    def test_total_mass_and_zeros(self):
        for n2, n3 in [(5, 2), (5, 0), (0, 0)]:
            with self.subTest(bigram_history=n2, trigram_history=n3):
                total = 0.0
                for p1, p2, p3 in [(0.3, 0.4, 1), (0.7, 0.6, 0)]:
                    m2, m3 = interpolation_components(
                        p1, p2 if n2 else 0, p3 if n3 else 0, n2, n3
                    )
                    total += 0.42 * p1 + 0.39 * m2 + 0.19 * m3
                    self.assertEqual(m2, p2 if n2 else p1)
                    self.assertEqual(m3, p3 if n3 else m2)
                self.assertAlmostEqual(total, 1.0)

    def test_unseen_history_is_distinct_from_unseen_continuation(self):
        # Train on two single-word sentences. Test on "a b".
        counts = {
            1: Counter({("a",): 1, ("b",): 1, ("</s>",): 2}),
            2: Counter({("<s>", "a"): 1, ("<s>", "b"): 1,
                        ("a", "</s>"): 1, ("b", "</s>"): 1}),
            3: Counter({("<s>", "<s>", "a"): 1, ("<s>", "<s>", "b"): 1,
                        ("<s>", "a", "</s>"): 1, ("<s>", "b", "</s>"): 1}),
        }
        contexts = {2: {("<s>",): 2, ("a",): 1, ("b",): 1},
                    3: {("<s>", "<s>"): 2, ("<s>", "a"): 1, ("<s>", "b"): 1}}
        components = build_probability_components(
            [["a", "b"]], {"a": 1, "b": 1}, counts, contexts, 4
        )
        # "b" after "<s> a" is unseen, but the context exists.
        # EOS after "a b" has no trigram history, so it uses P(EOS|b).
        self.assertEqual(components["p3"].tolist(), [0.5, 0.0, 0.0])
        self.assertEqual(components["mix3"].tolist(), [0.5, 0.0, 1.0])
        weights, trials = tune_weights(components)
        rows = evaluation_rows("validation", components, weights)
        self.assertTrue(math.isinf(rows[2]["Perplexity"]))
        self.assertAlmostEqual(rows[-1]["Perplexity"], trials[0]["Validation_Perplexity"])
        score = evaluation_rows("toy", components, (0.4, 0.3, 0.3))[-1]
        self.assertAlmostEqual(score["Perplexity"], (0.4 * 0.1 * 0.8) ** (-1 / 3))


if __name__ == "__main__":
    unittest.main()
