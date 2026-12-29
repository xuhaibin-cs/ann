import unittest

import numpy as np

from miniann_transformer.data import make_next_token_batch


class NextTokenBatchTests(unittest.TestCase):
    def test_every_window_including_the_last_is_sampled(self) -> None:
        x, y = make_next_token_batch(list(range(10)), 500, 4, rng=np.random.default_rng(0))
        np.testing.assert_array_equal(y, x + 1)
        self.assertEqual(set(x[:, 0]), set(range(6)))
        self.assertEqual(y.max(), 9)

    def test_shortest_valid_corpus(self) -> None:
        x, y = make_next_token_batch([5, 6, 7], 2, 2)
        np.testing.assert_array_equal(x, [[5, 6], [5, 6]])
        np.testing.assert_array_equal(y, [[6, 7], [6, 7]])


if __name__ == "__main__":
    unittest.main()
