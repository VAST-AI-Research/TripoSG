"""CPU regressions for marching cubes on analytic fields, without model weights."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

# The separate Flash decoder imports a CUDA extension at module scope.
with patch.dict(sys.modules, {"diso": SimpleNamespace(DiffDMC=None)}):
    from triposg.inference_utils import hierarchical_extract_geometry


class HierarchicalGeometryTest(unittest.TestCase):
    def extract(self, field, bounds, depth, final_depth):
        vertices, faces = hierarchical_extract_geometry(
            field, torch.device("cpu"), bounds, depth, final_depth
        )[0]
        self.assertIsNotNone(vertices)
        self.assertGreater(len(faces), 0)
        return vertices

    def test_dense_plane_uses_both_grid_endpoints(self):
        vertices = self.extract(lambda p: p[..., :1] - 0.25, 1.0, 4, 4)
        np.testing.assert_allclose(vertices.min(0), [0.25, -1, -1], atol=1e-3)
        np.testing.assert_allclose(vertices.max(0), [0.25, 1, 1], atol=1e-3)

    def test_refined_gap_matches_dense_sampling_on_translated_bounds(self):
        bounds = (1.0, -2.0, 0.0, 3.0, 2.0, 1.0)

        def gap(p):
            return (p[..., :1] - 2).abs() - 0.0625

        dense = self.extract(gap, bounds, 5, 5)
        refined = self.extract(gap, bounds, 3, 5)
        np.testing.assert_allclose(refined, dense, atol=1e-5)
        # Two sheets, one vertex per transverse grid point on each.
        self.assertEqual(len(refined), 2 * 32 * 32)
        np.testing.assert_allclose(np.abs(refined[:, 0] - 2), 0.0625, atol=2e-3)

    def test_sparse_refinement_uses_the_y_extent(self):
        query_sizes = []

        def plane(p):
            query_sizes.append(p.shape[1])
            return 64 * (p[..., 1:2] - 0.375)

        vertices = self.extract(plane, (-1.0, -2.0, -3.0, 1.0, 2.0, 3.0), 4, 5)
        self.assertGreater(query_sizes[-1], 0)
        self.assertLess(query_sizes[-1], 32**3)
        np.testing.assert_allclose(vertices[:, 1], 0.375, atol=1e-3)

    def test_refined_plane_stays_flat_in_narrow_box(self):
        # A rounded fp16 inverse can skip an x slice even with distinct samples.
        bounds = (0.5, -1.0, -1.0, 0.51, 1.0, 1.0)
        vertices = self.extract(lambda p: p[..., 1:2] - 0.125, bounds, 3, 4)
        np.testing.assert_allclose(vertices[:, 1], 0.125, atol=1e-3)

    def test_refined_contained_sphere_stays_closed(self):
        # Top 31/32 sits halfway between the old last sample 15/16 and +1.
        def sphere(p):
            center = p.new_tensor([0, 23 / 32, 0], dtype=torch.float32)
            return torch.linalg.vector_norm(p.float() - center, dim=-1, keepdim=True) - 0.25

        (v, f), = hierarchical_extract_geometry(sphere, torch.device("cpu"), 1.0, 4, 5)
        self.assertIsNotNone(v)
        self.assertGreater(len(f), 0)
        self.assertTrue(np.isfinite(v).all())
        edges = np.stack([f, np.roll(f, 1, axis=1)], axis=-1).reshape(-1, 2)
        unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        self.assertTrue(np.all(counts == 2))
        self.assertEqual(len(v) - len(unique) + len(f), 2)
        self.assertLess(v[:, 1].max(), 1.0)
