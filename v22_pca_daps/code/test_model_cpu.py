import unittest

import torch

from model import _node_highpass, _orthogonalize, kernel_moments, moment_regularizer


class FieldModuleTest(unittest.TestCase):
    def test_orthogonal_projection_removes_span(self):
        basis = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        residual = torch.tensor([[[[2.0, -3.0, 5.0]]]])
        projected = _orthogonalize(residual, basis)
        self.assertAlmostEqual(float(projected[..., 0]), 0.0)
        self.assertAlmostEqual(float(projected[..., 1]), 0.0)
        self.assertAlmostEqual(float(projected[..., 2]), 5.0)

    def test_highpass_removes_constant_node_field(self):
        residual = torch.ones(1, 8, 8, 3, 3)
        high = _node_highpass(residual)
        self.assertLess(float(high.abs().max()), 1e-6)

    def test_moments_of_centered_kernel(self):
        kernel = torch.zeros(1, 8, 8, 5, 5)
        kernel[..., 2, 2] = 1.0
        moments = kernel_moments(kernel)
        for value in moments.values():
            self.assertLess(float(value.abs().max()), 1e-6)
        self.assertLess(float(moment_regularizer(kernel)), 0.01)


if __name__ == "__main__":
    unittest.main()

