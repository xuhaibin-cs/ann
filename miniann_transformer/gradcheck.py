"""Verify hand-written backward passes against finite differences.

Every module in this project computes its own gradients by hand. A sign error
or a missing transpose still trains, just badly, so shape tests cannot catch
it. This module compares each analytic gradient with a numerical one.

The numerical gradient uses the central difference

    dL/dw  =  (L(w + eps) - L(w - eps)) / (2 eps)  +  O(eps^2)

rather than the forward difference, whose error is O(eps). At eps = 1e-6 that
is the difference between ~1e-12 and ~1e-6 of truncation error.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .accelerator import cpu_only
from .tensor import Array, Parameter

Loss = Callable[[], float]


def numerical_gradient(loss: Loss, array: Array, eps: float = 1e-5) -> Array:
    """Perturb each entry of `array` in place and measure the loss response."""
    grad = np.zeros_like(array)
    it = np.nditer(array, flags=["multi_index"])
    while not it.finished:
        index = it.multi_index
        original = array[index]
        array[index] = original + eps
        plus = loss()
        array[index] = original - eps
        minus = loss()
        array[index] = original
        grad[index] = (plus - minus) / (2.0 * eps)
        it.iternext()
    return grad


def relative_error(analytic: Array, numeric: Array, zero: float = 1e-9) -> float:
    """max|a - n| measured against the scale of the whole gradient tensor.

    Returns 0.0 when both gradients are zero everywhere. That is not a
    special case to paper over a failure: some parameters genuinely have no
    effect on the output, and the key projection's bias is one of them,
    because softmax ignores a constant added to a whole row of scores. For
    such a parameter both gradients are floating-point dust and their ratio
    is meaningless.

    Relative rather than absolute, because gradients inside one network span
    many orders of magnitude and a single absolute threshold would be either
    too strict or meaningless.

    The denominator is the largest entry of the tensor, not the entry being
    compared. Dividing entry by entry looks more precise but is not usable:
    a single entry can sit near zero through cancellation -- LayerNorm's input
    gradient sums to zero along the feature axis, so this happens routinely --
    and then ordinary finite-difference noise of ~1e-9 divided by ~1e-6 reads
    as a relative error of 1e-3 and fails a correct implementation.
    """
    scale = max(float(np.max(np.abs(analytic))), float(np.max(np.abs(numeric))))
    if scale <= zero:
        return 0.0
    return float(np.max(np.abs(analytic - numeric)) / scale)


@cpu_only()
def check_module(
    module,
    x: Array,
    *,
    seed: int = 0,
    eps: float = 1e-5,
    params: Optional[list[Parameter]] = None,
) -> dict[str, float]:
    """Gradient-check one module that has forward(x) and backward(grad).

    The scalar loss is sum(w * module.forward(x)) for a fixed random w, so the
    upstream gradient reaching `backward` is w itself. A random w is used
    instead of ones so that a bug cannot cancel out across the output.

    Returns the relative error for the input and for every parameter.
    """
    rng = np.random.default_rng(seed)
    weights = rng.standard_normal(np.shape(module.forward(x)))

    def loss() -> float:
        return float(np.sum(weights * module.forward(x)))

    loss()
    if params is None:
        params = module.parameters() if hasattr(module, "parameters") else []
    for param in params:
        param.zero_grad()
    analytic_input = module.backward(weights)

    errors = {"input": relative_error(analytic_input, numerical_gradient(loss, x, eps))}
    for param in params:
        name = param.name or f"param{len(errors)}"
        errors[name] = relative_error(param.grad, numerical_gradient(loss, param.data, eps))
    return errors


@cpu_only()
def check_loss(loss_fn, prediction: Array, target: Array, *, eps: float = 1e-5) -> float:
    """Gradient-check a loss object that has forward(prediction, target)."""

    def loss() -> float:
        return float(loss_fn.forward(prediction, target))

    loss()
    analytic = loss_fn.backward()
    return relative_error(analytic, numerical_gradient(loss, prediction, eps))


def report(errors: dict[str, float], tolerance: float = 1e-4) -> str:
    lines = []
    for name, error in errors.items():
        lines.append(f"  {'ok ' if error < tolerance else 'BAD'} {name:<28} {error:.2e}")
    return "\n".join(lines)
