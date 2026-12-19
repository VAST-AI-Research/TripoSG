"""CPU tests for non-Flash mesh extraction, without weights."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

with patch.dict(sys.modules, {"diso": SimpleNamespace(DiffDMC=None)}):
    from triposg import inference_utils as mesh


class NonFlashGeometryTest(unittest.TestCase):
    def extract(self, field, depth=5, batch=1):
        def decode(z, sampled_points):
            self.assertGreater(sampled_points.shape[1], 0)
            self.calls.append(sampled_points.shape[1])
            return SimpleNamespace(sample=field(sampled_points[..., :1]))

        self.calls = []
        return mesh.extract_vae_geometry(
            SimpleNamespace(decode=decode), torch.zeros(batch, 1, 1), torch.device("cpu"),
            bounds=1.0, dense_octree_depth=4, hierarchical_octree_depth=depth,
        )[0]

    def test_saturated_plane_keeps_refining_without_empty_queries(self):
        vertices, faces = self.extract(lambda x: x.sign() * 10, depth=6)
        self.assertEqual(self.calls, [16**3])
        self.assertEqual(len(vertices), 64**2)
        self.assertTrue(np.isfinite(vertices).all())
        self.assertGreater(len(faces), 0)

    def test_boundary_can_reenter_band_after_an_empty_level(self):
        self.extract(lambda x: torch.where(x == -1, 0.0, 256 * x), depth=6)
        self.assertEqual(self.calls[0], 16**3)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[1], 32**3)

    def test_regular_plane_queries_both_levels(self):
        self.extract(lambda x: 64 * x)
        self.assertEqual(len(self.calls), 2)
        self.assertLess(self.calls[1], 32**3)

    def test_invalid_logits_and_vertices_raise(self):
        for value in (float("inf"), float("nan"), 1e6):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "logits"):
                self.extract(lambda x: x.float().sign() * value)
        with self.assertRaisesRegex(ValueError, "logits"):
            self.extract(lambda x: x if len(self.calls) == 1 else x * float("inf"))
        with patch.object(mesh.measure, "marching_cubes", return_value=(
            np.full((3, 3), np.nan), np.array([[0, 1, 2]]), None, None
        )), self.assertRaisesRegex(ValueError, "vertices"):
            self.extract(lambda x: x)

    def test_missing_surface_and_multiple_latents_raise(self):
        with self.assertRaisesRegex(RuntimeError, "no surface"):
            self.extract(lambda x: torch.full_like(x, 10))
        with self.assertRaisesRegex(ValueError, "batch size"):
            self.extract(lambda x: x, batch=2)
        self.assertEqual(self.calls, [])
