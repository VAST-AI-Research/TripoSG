import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from triposg.flashvdm import flash_extract_geometry


class SphereVAE:
    decoder = SimpleNamespace(set_topk=lambda enabled: None)

    def decode(self, latents, points):
        return SimpleNamespace(
            sample=torch.linalg.vector_norm(points, dim=-1, keepdim=True) - 0.5
        )


class SurfaceExtractorTest(unittest.TestCase):
    def test_callback_without_diso(self):
        def extract(field):
            self.assertEqual(field.dtype, torch.float32)
            self.assertTrue(field.is_contiguous())
            self.assertGreater(field.max().item(), 0)
            self.assertLess(field.min().item(), 0)
            return torch.tensor([[0., 0., 0.], [8., 0., 0.], [0., 8., 0.]]), torch.tensor([[0, 1, 2]])

        with patch.dict(sys.modules, {"diso": None}):
            [(vertices, faces)] = flash_extract_geometry(
                torch.zeros((1, 2, 3)), SphereVAE(), bounds=1.0,
                octree_depth=5, surface_extractor=extract,
            )
            with self.assertRaisesRegex(ImportError, "requires `diso`"):
                flash_extract_geometry(torch.zeros((1, 2, 3)), SphereVAE())

        np.testing.assert_allclose(vertices, [[-1, -1, -1], [-0.5, -1, -1], [-1, -0.5, -1]])
        np.testing.assert_array_equal(faces, [[2, 1, 0]])
