import unittest

import torch

from pca_daps_sampler import (
    diffusion_to_effective_kernel,
    pca_field_to_diffusion,
)


class PCASamplerMappingTest(unittest.TestCase):
    def test_effective_to_legacy_field_roundtrip(self):
        kernels = torch.zeros(1, 8, 8, 31, 31)
        kernels[..., 15, 15] = 1.0
        legacy = pca_field_to_diffusion(kernels)
        recovered = diffusion_to_effective_kernel(legacy)
        self.assertEqual(tuple(legacy.shape), (1, 3, 256, 256))
        self.assertTrue(torch.allclose(kernels, recovered, atol=1e-6))

    def test_constant_legacy_field_is_normalized(self):
        legacy = torch.zeros(1, 3, 256, 256)
        recovered = diffusion_to_effective_kernel(legacy)
        mass = recovered.sum((-2, -1))
        self.assertLess(float((mass - 1.0).abs().max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
