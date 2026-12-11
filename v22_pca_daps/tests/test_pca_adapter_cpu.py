import importlib.util
import math
import sys
import unittest
from pathlib import Path

import torch


SOURCE = Path(__file__).resolve().parents[1] / "code/pca_adapter.py"
SPEC = importlib.util.spec_from_file_location("pca_adapter", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class DummyPredictor(torch.nn.Module):
    def forward(self, observation):
        kernel = torch.full(
            (observation.shape[0], 8, 8, 31, 31),
            1.0 / 961.0,
            dtype=observation.dtype,
            device=observation.device,
        )
        return {"kernel": kernel}


class PCAGuidedKernelModelTest(unittest.TestCase):
    def test_31_to_32_field_geometry(self):
        kernel = torch.rand(2, 8, 8, 31, 31)
        kernel = kernel / kernel.sum((-2, -1), keepdim=True)
        field = MODULE.kernel_field_31_to_db_daps(kernel)
        self.assertEqual(tuple(field.shape), (2, 3, 256, 256))
        tiles = field[0, 0].reshape(8, 32, 8, 32).permute(0, 2, 1, 3)
        self.assertTrue(torch.allclose(tiles.sum((-2, -1)), torch.ones(8, 8), atol=1e-5))
        self.assertTrue(torch.equal(tiles[..., 0, :], torch.zeros_like(tiles[..., 0, :])))
        self.assertTrue(torch.equal(tiles[..., :, 0], torch.zeros_like(tiles[..., :, 0])))

    def test_adapter_returns_predicted_center(self):
        sys.path.insert(0, str(SOURCE.parent))
        model = MODULE.PCAGuidedKernelModel(DummyPredictor())
        observation = torch.rand(2, 3, 256, 256)
        model.reset(observation)
        x = torch.randn(2, 3, 256, 256)
        t = torch.tensor([200, 100])
        eps = model(x, t)
        alpha = model._alpha_bar[t.long()].float().reshape(-1, 1, 1, 1)
        reconstructed = (x - (1.0 - alpha).sqrt() * eps) / alpha.sqrt()
        self.assertTrue(torch.allclose(reconstructed, model._center, atol=2e-5))

    def test_guide_strength_validated(self):
        with self.assertRaises(ValueError):
            MODULE.PCAGuidedKernelModel(DummyPredictor(), guide_strength=0.0)
        with self.assertRaises(ValueError):
            MODULE.PCAGuidedKernelModel(DummyPredictor(), guide_strength=1.1)


if __name__ == "__main__":
    unittest.main()
