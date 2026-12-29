"""Check every hand-written backward pass against finite differences.

The other tests check shapes and that parameters move. Only these check that
the derivatives are right.
"""

import unittest

import numpy as np

from miniann_transformer.accelerator import cpu_only
from miniann_transformer.activations import GELU, ReLU, Sigmoid, Tanh
from miniann_transformer.attention import MultiHeadSelfAttention
from miniann_transformer.gradcheck import check_loss, check_module, relative_error
from miniann_transformer.layers import FeedForward, Linear
from miniann_transformer.losses import CrossEntropyLoss
from miniann_transformer.mlp import MLP, MLPConfig, MeanSquaredError
from miniann_transformer.norms import LayerNorm

# Loose by design. A wrong derivative -- a sign error, a missing transpose --
# gives a relative error of order 1, not 1e-5. Tightening this below the
# floor set by finite-difference round-off only produces false alarms:
# LayerNorm over 64 features lands at ~9e-5 with a correct implementation.
TOLERANCE = 1e-4


class GradientCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(0)
        # float32 rounding is far larger than the tolerances used here.
        float64 = cpu_only()
        float64.__enter__()
        self.addCleanup(float64.__exit__, None, None, None)

    def assert_gradients(self, label: str, module, x: np.ndarray, params=None) -> None:
        for name, error in check_module(module, x, params=params).items():
            with self.subTest(module=label, tensor=name):
                self.assertLess(error, TOLERANCE, f"{label}.{name} relative error {error:.2e}")

    def test_numerical_gradient_matches_a_known_derivative(self) -> None:
        """d/dx of x^3 is 3x^2 -- check the checker itself before trusting it."""
        from miniann_transformer.gradcheck import numerical_gradient

        x = np.array([[-2.0, 0.5, 3.0]])
        numeric = numerical_gradient(lambda: float(np.sum(x**3)), x)
        np.testing.assert_allclose(numeric, 3.0 * x**2, rtol=1e-6, atol=1e-6)

    def test_linear(self) -> None:
        self.assert_gradients("Linear", Linear(3, 2), self.rng.standard_normal((4, 3)))

    def test_linear_without_bias(self) -> None:
        self.assert_gradients("Linear(bias=False)", Linear(3, 2, bias=False), self.rng.standard_normal((4, 3)))

    def test_activations(self) -> None:
        for factory in (ReLU, GELU, Sigmoid, Tanh):
            x = self.rng.standard_normal((3, 4))
            # Keep away from 0, where ReLU has no derivative.
            x = x + np.sign(x) * 0.3
            self.assert_gradients(factory.__name__, factory(), x, params=[])

    def test_layer_norm(self) -> None:
        for features in (5, 64):
            self.assert_gradients(
                f"LayerNorm({features})", LayerNorm(features), self.rng.standard_normal((3, features))
            )

    def test_multi_head_self_attention(self) -> None:
        self.assert_gradients("MHA", MultiHeadSelfAttention(8, 2), self.rng.standard_normal((2, 4, 8)))

    def test_key_projection_bias_has_no_effect(self) -> None:
        """softmax ignores a constant added to a whole row, so k_proj.bias is dead.

        scores[i, j] = q_i . k_j / sqrt(d). Adding b to every k_j adds q_i . b
        to every score in row i, which softmax removes. The bias therefore
        cannot change the output and its gradient is exactly zero.
        """
        attention = MultiHeadSelfAttention(8, 2)
        x = self.rng.standard_normal((2, 4, 8))
        before = attention.forward(x).copy()
        attention.k_proj.bias.data[:] = 100.0
        np.testing.assert_allclose(attention.forward(x), before, atol=1e-12)

        attention.k_proj.bias.data[:] = 0.0
        attention.zero_grad()
        attention.forward(x)
        attention.backward(self.rng.standard_normal((2, 4, 8)))
        self.assertLess(np.abs(attention.k_proj.bias.grad).max(), 1e-12)
        self.assertGreater(np.abs(attention.q_proj.bias.grad).max(), 1e-6)

    def test_feed_forward(self) -> None:
        self.assert_gradients("FeedForward", FeedForward(4, 8), self.rng.standard_normal((2, 3, 4)))

    def test_mlp(self) -> None:
        self.assert_gradients("MLP", MLP(MLPConfig()), self.rng.standard_normal((4, 2)))

    def test_mean_squared_error(self) -> None:
        prediction = self.rng.standard_normal((4, 1))
        target = self.rng.integers(0, 2, (4, 1)).astype(float)
        self.assertLess(check_loss(MeanSquaredError(), prediction, target), TOLERANCE)

    def test_cross_entropy(self) -> None:
        logits = self.rng.standard_normal((2, 3, 5))
        targets = self.rng.integers(0, 5, (2, 3))
        self.assertLess(check_loss(CrossEntropyLoss(), logits, targets), TOLERANCE)

    def test_cross_entropy_gradient_is_probs_minus_one_hot(self) -> None:
        """The reason the backward pass is so short: dL/dlogits = (p - y) / n."""
        from miniann_transformer.activations import softmax
        from miniann_transformer.tensor import one_hot

        logits = self.rng.standard_normal((2, 3, 5))
        targets = self.rng.integers(0, 5, (2, 3))
        loss_fn = CrossEntropyLoss()
        loss_fn.forward(logits, targets)
        expected = (softmax(logits) - one_hot(targets, 5)) / targets.size
        self.assertLess(relative_error(loss_fn.backward(), expected), 1e-12)


if __name__ == "__main__":
    unittest.main()
