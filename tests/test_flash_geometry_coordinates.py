"""CPU regression tests for flash_extract_geometry coordinate mapping.

Verifies that flash_extract_geometry maps unnormalized DiffDMC vertices
([0, resolutions[-1]]) back to world space using the actual final grid
interval count (resolutions[-1] == grid_logits.shape[0] - 1) rather than
2 ** octree_depth, and casts fp16 logits to float32 before scaling.

Runs on CPU without CUDA, model weights, or compiled diso by patching only
inference_utils.DiffDMC per test with a CPU double matching SarahWeiii/diso's
normalize=False index-space contract ([0, dim - 1]).
"""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from skimage import measure

_DISO_WAS_MISSING = "diso" not in sys.modules
if _DISO_WAS_MISSING:
    sys.modules["diso"] = SimpleNamespace(DiffDMC=None)
try:
    from triposg import inference_utils
finally:
    if _DISO_WAS_MISSING:
        sys.modules.pop("diso", None)


class _DummyDecoder:
    def __init__(self):
        self.topk_calls = []

    def set_topk(self, value):
        self.topk_calls.append(value)


class _AnalyticVAE:
    """Minimal VAE stub evaluating an analytic signed field on CPU."""

    def __init__(self, field_fn):
        self.decoder = _DummyDecoder()
        self.field_fn = field_fn
        self.total_queries = 0
        self.call_counts = []

    def decode(self, latents, sampled_points):
        self.total_queries += int(sampled_points.shape[0] * sampled_points.shape[1])
        self.call_counts.append(int(sampled_points.shape[0] * sampled_points.shape[1]))
        vals = self.field_fn(sampled_points)
        if vals.ndim == 2:
            vals = vals.unsqueeze(-1)
        return SimpleNamespace(sample=vals.to(dtype=latents.dtype))


class _CPUDiffDMCDouble:
    """CPU test double for diso.DiffDMC preserving the normalize=False contract.

    In SarahWeiii/diso (diso/__init__.py, DiffDMC.forward):
      - normalize=False returns vertices in grid index coordinates [0, dim - 1]
      - normalize=True divides by (dim - 1) to return [0, 1].
    Extracts the zero isosurface via skimage Lewiner marching cubes over cubes
    whose 8 corners are all finite, returning vertices in [0, dim - 1].
    """

    last_sdf = None
    last_sdf_shape = None
    last_normalize = None

    def __init__(self, dtype=torch.float32):
        self.dtype = dtype

    def to(self, device):
        return self

    def __call__(self, sdf, deform=None, isovalue=0.0, return_quads=False, normalize=True):
        _CPUDiffDMCDouble.last_sdf = sdf.detach().cpu()
        _CPUDiffDMCDouble.last_sdf_shape = tuple(sdf.shape)
        _CPUDiffDMCDouble.last_normalize = normalize
        arr = sdf.detach().cpu().numpy().astype(np.float32)
        finite = np.isfinite(arr)
        cube_valid = (
            finite[:-1, :-1, :-1]
            & finite[1:, :-1, :-1]
            & finite[:-1, 1:, :-1]
            & finite[1:, 1:, :-1]
            & finite[:-1, :-1, 1:]
            & finite[1:, :-1, 1:]
            & finite[:-1, 1:, 1:]
            & finite[1:, 1:, 1:]
        )
        filled = np.where(finite, arr, 1.0)
        verts, faces, _, _ = measure.marching_cubes(
            filled, level=float(isovalue), method="lewiner"
        )
        centroids = (verts[faces[:, 0]] + verts[faces[:, 1]] + verts[faces[:, 2]]) / 3.0
        max_idx = np.array(cube_valid.shape, dtype=np.int64) - 1
        cidx = np.clip(np.floor(centroids).astype(np.int64), 0, max_idx)
        f_valid = cube_valid[cidx[:, 0], cidx[:, 1], cidx[:, 2]]
        faces = faces[f_valid]
        used, inv = np.unique(faces, return_inverse=True)
        verts = verts[used]
        faces = inv.reshape(-1, 3)

        verts_t = torch.from_numpy(np.ascontiguousarray(verts)).to(dtype=self.dtype)
        if normalize:
            denom = torch.tensor(arr.shape, dtype=self.dtype) - 1.0
            verts_t = verts_t / denom
        faces_t = torch.from_numpy(np.ascontiguousarray(faces)).long()
        return verts_t, faces_t


class _ExactIndexDiffDMCDouble:
    """Returns exact known grid-index corners/center to test mapping without MC bias."""

    last_sdf = None
    last_sdf_shape = None

    def __init__(self, dtype=torch.float32):
        self.dtype = dtype

    def to(self, device):
        return self

    def __call__(self, sdf, deform=None, isovalue=0.0, return_quads=False, normalize=True):
        _ExactIndexDiffDMCDouble.last_sdf = sdf.detach().cpu()
        _ExactIndexDiffDMCDouble.last_sdf_shape = tuple(sdf.shape)
        dim = sdf.shape[0] - 1
        verts = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [dim / 2.0, dim / 2.0, dim / 2.0],
                [float(dim), float(dim), float(dim)],
            ],
            dtype=self.dtype,
        )
        if normalize:
            verts = verts / float(dim)
        faces = torch.tensor([[0, 1, 2]], dtype=torch.long)
        return verts, faces


class TestFlashGeometryCoordinates(unittest.TestCase):
    def test_exact_bounds_mapping_default_ratio_depth7(self):
        """Multi-level Flash grid (resolutions=[63, 126] for depth=7) maps endpoints and center exactly."""
        latents = torch.zeros((1, 4, 4), dtype=torch.float32)
        vae = _AnalyticVAE(lambda p: 0.5 - torch.linalg.norm(p, dim=-1))
        with patch.object(inference_utils, "DiffDMC", _ExactIndexDiffDMCDouble):
            (verts, faces), = inference_utils.flash_extract_geometry(
                latents,
                vae,
                bounds=1.01,
                num_chunks=50000,
                octree_depth=7,
                min_resolution=63,
                mini_grid_num=4,
            )
        self.assertIsNotNone(verts)
        self.assertEqual(_ExactIndexDiffDMCDouble.last_sdf_shape, (127, 127, 127))
        expected = np.array(
            [
                [-1.01, -1.01, -1.01],
                [0.0, 0.0, 0.0],
                [1.01, 1.01, 1.01],
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(verts, expected, atol=1e-5)

    def test_analytic_plane_and_sphere_multi_level_depth7(self):
        """At octree_depth=7 (resolutions=[63, 126], same 63/64 ratio as default depth=9 504/512),
        extracted plane x=0.25 and sphere r=0.5 align with analytic geometry."""
        latents = torch.zeros((1, 4, 4), dtype=torch.float32)

        with patch.object(inference_utils, "DiffDMC", _CPUDiffDMCDouble):
            vae_plane = _AnalyticVAE(lambda p: 0.25 - p[..., 0])
            (verts, faces), = inference_utils.flash_extract_geometry(
                latents,
                vae_plane,
                bounds=1.01,
                num_chunks=50000,
                octree_depth=7,
                min_resolution=63,
                mini_grid_num=4,
            )
            self.assertIsNotNone(verts)
            self.assertGreater(len(faces), 0)
            max_plane_err = float(np.max(np.abs(verts[:, 0] - 0.25)))
            self.assertLess(max_plane_err, 1e-3, f"Plane x=0.25 drifted by {max_plane_err:.6f}")

            vae_sphere = _AnalyticVAE(lambda p: 0.5 - torch.linalg.norm(p, dim=-1))
            (verts_s, faces_s), = inference_utils.flash_extract_geometry(
                latents,
                vae_sphere,
                bounds=1.01,
                num_chunks=50000,
                octree_depth=7,
                min_resolution=63,
                mini_grid_num=4,
            )
            self.assertIsNotNone(verts_s)
            self.assertGreater(len(faces_s), 0)
            center = verts_s.mean(axis=0)
            radii = np.linalg.norm(verts_s, axis=1)
            self.assertLess(float(np.linalg.norm(center)), 2e-3, f"Sphere center shifted to {center}")
            self.assertLess(float(np.mean(np.abs(radii - 0.5))), 2e-3)

    def test_single_level_dense_flash_depth5(self):
        """Single-level Flash (octree_depth=5 < min_resolution=63 -> resolutions=[31])
        divides by 31, not 32."""
        latents = torch.zeros((1, 4, 4), dtype=torch.float32)
        vae = _AnalyticVAE(lambda p: 0.25 - p[..., 0])
        with patch.object(inference_utils, "DiffDMC", _CPUDiffDMCDouble):
            (verts, faces), = inference_utils.flash_extract_geometry(
                latents,
                vae,
                bounds=1.01,
                num_chunks=50000,
                octree_depth=5,
                min_resolution=63,
                mini_grid_num=4,
            )
        self.assertIsNotNone(verts)
        self.assertEqual(_CPUDiffDMCDouble.last_sdf_shape, (32, 32, 32))
        max_err = float(np.max(np.abs(verts[:, 0] - 0.25)))
        self.assertLess(max_err, 1e-3, f"Single-level plane drifted by {max_err:.6f}")

    def test_asymmetric_translated_bounds(self):
        """Translated, non-cubic bounds [1, -2, 0, 3, 2, 1] align without drift."""
        latents = torch.zeros((1, 4, 4), dtype=torch.float32)
        vae = _AnalyticVAE(lambda p: 2.25 - p[..., 0])
        with patch.object(inference_utils, "DiffDMC", _CPUDiffDMCDouble):
            (verts, faces), = inference_utils.flash_extract_geometry(
                latents,
                vae,
                bounds=[1.0, -2.0, 0.0, 3.0, 2.0, 1.0],
                num_chunks=50000,
                octree_depth=5,
                min_resolution=63,
                mini_grid_num=4,
            )
        self.assertIsNotNone(verts)
        max_err = float(np.max(np.abs(verts[:, 0] - 2.25)))
        self.assertLess(max_err, 1e-3, f"Translated plane drifted by {max_err:.6f}")

    def test_fp16_pipeline_default_bounds_and_no_underflow(self):
        """FP16 latents with TripoSGPipeline default bounds (+/-1.005) stay aligned
        and small positive fp16 logits do not underflow to -0.0 when scaled."""
        bounds = (-1.005, -1.005, -1.005, 1.005, 1.005, 1.005)
        latents_fp16 = torch.zeros((1, 4, 4), dtype=torch.float16)

        with patch.object(inference_utils, "DiffDMC", _CPUDiffDMCDouble):
            # 1. Sphere r=0.5 at pipeline default bounds (+/-1.005) in fp16
            vae_sphere = _AnalyticVAE(lambda p: 0.5 - torch.linalg.norm(p.float(), dim=-1))
            (verts_s, faces_s), = inference_utils.flash_extract_geometry(
                latents_fp16,
                vae_sphere,
                bounds=bounds,
                num_chunks=50000,
                octree_depth=7,
                min_resolution=63,
                mini_grid_num=4,
            )
            self.assertIsNotNone(verts_s)
            self.assertGreater(len(faces_s), 0)
            center = verts_s.mean(axis=0)
            radii = np.linalg.norm(verts_s, axis=1)
            self.assertLess(float(np.linalg.norm(center)), 2e-3, f"FP16 sphere center shifted to {center}")
            self.assertLess(float(np.mean(np.abs(radii - 0.5))), 2e-3)

            # 2. Shallow fp16 field where positive logits (~1e-5) would underflow to -0.0
            # if divided by final_resolution in fp16 before casting to float32.
            vae_shallow = _AnalyticVAE(lambda p: 2e-4 * (0.25 - p.float()[..., 0]))
            (verts_p, faces_p), = inference_utils.flash_extract_geometry(
                latents_fp16,
                vae_shallow,
                bounds=bounds,
                num_chunks=50000,
                octree_depth=7,
                min_resolution=63,
                mini_grid_num=4,
            )
            self.assertIsNotNone(verts_p)
            self.assertGreater(len(faces_p), 0)
            sdf = _CPUDiffDMCDouble.last_sdf
            self.assertEqual(sdf.dtype, torch.float32)
            # Every strictly positive fp16 logit on x < 0.25 must stay strictly negative (< 0.0).
            xs = torch.linspace(-1.005, 1.005, 127, dtype=torch.float32)
            pos_logits_mask = (2e-4 * (0.25 - xs)).to(torch.float16) > 0
            finite_pos = torch.isfinite(sdf) & pos_logits_mask[:, None, None]
            self.assertTrue(bool(torch.all(sdf[finite_pos] < 0.0)))
            max_plane_err = float(np.max(np.abs(verts_p[:, 0] - 0.25)))
            self.assertLess(max_plane_err, 1e-3, f"FP16 shallow plane drifted by {max_plane_err:.6f}")


if __name__ == "__main__":
    unittest.main()
