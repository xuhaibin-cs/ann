import os
import unittest
from unittest import mock

import numpy as np

from miniann_transformer.accelerator import accelerator_info, cpu_only, matmul, uses_gpu


class AcceleratorTests(unittest.TestCase):
    def use_device(self, device: str) -> None:
        patcher = mock.patch.dict(os.environ, {"RESEARCH_DEVICE": device})
        patcher.start()
        accelerator_info.cache_clear()
        self.addCleanup(accelerator_info.cache_clear)
        self.addCleanup(patcher.stop)

    def setUp(self) -> None:
        self.matrix = np.random.default_rng(0).normal(size=(40, 40))

    def test_reports_a_supported_backend(self) -> None:
        self.assertIn(accelerator_info()["device"], {"cpu", "mps", "cuda"})

    def test_auto_mode_keeps_small_products_in_float64(self) -> None:
        self.use_device("auto")
        self.assertFalse(uses_gpu(self.matrix, self.matrix))
        np.testing.assert_array_equal(matmul(self.matrix, self.matrix), self.matrix @ self.matrix)

    def test_forced_gpu_matches_numpy(self) -> None:
        # Exercises the GPU when one is available, otherwise the NumPy fallback.
        self.use_device("mps")
        np.testing.assert_allclose(matmul(self.matrix, self.matrix), self.matrix @ self.matrix, atol=1e-4)

    def test_cpu_only_overrides_a_forced_gpu(self) -> None:
        self.use_device("mps")
        with cpu_only():
            self.assertFalse(uses_gpu(self.matrix, self.matrix))


if __name__ == "__main__":
    unittest.main()
