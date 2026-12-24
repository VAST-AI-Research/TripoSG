"""CPU regression tests for optional FlashVDM decoder contracts in `triposg.flashvdm.decoder`.

Covers three independent failure modes on CPU without model weights or CUDA:
1. SDF sign alignment vs `diso.DiffDMC`'s `+1` outer boundary padding (prevents
   spurious outer bounding-box shells and preserves outward face normals).
2. `mc_level` sign and application across `extract_near_surface_volume_fn`,
   the refinement band, and `DiffDMC` extraction (`mc_level=0`, positive, negative).
3. Empty refinement bands (multi-level and single-level) returning `[(None, None)]`
   instead of raising an unhandled `IndexError` at `next_points.min(axis=0)`.
4. Pipeline default lazy-import isolation (`use_flash_decoder=False` does not
   import `triposg.flashvdm` or `diso`).

`sys.modules` mutations for optional `diso` (and `einops`/`diffusers` if absent
in a minimal CPU environment) are strictly scoped per test and restored on exit.
"""

from __future__ import annotations

import ast
import importlib
import os
import sys
import types
import unittest
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from skimage import measure


class _ContractDiffDMC(torch.nn.Module):
    """CPU contract double matching SarahWeiii/diso DiffDMC's padding, sign, and winding.

    Matches `diso/__init__.py` (`F.pad(..., isovalue + 1)`, early-exit on all-same-sign,
    unnormalized `[0, dim - 1]` vertex range) and `src/cudualmc.cu` (`< isovalue` inside,
    `>= isovalue` outside, outward normals for `< isovalue` inside, no NaN edge crossings).
    """

    def __init__(self, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.dtype = dtype

    def forward(
        self,
        grid: torch.Tensor,
        deform=None,
        isovalue: float = 0.0,
        return_quads: bool = False,
        normalize: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if grid.min() >= isovalue or grid.max() <= isovalue:
            return (
                torch.zeros((0, 3), dtype=self.dtype, device=grid.device),
                torch.zeros((0, 4), dtype=torch.int32, device=grid.device),
            )

        dim_x, dim_y, dim_z = grid.shape
        padded = F.pad(grid.to(torch.float32), (1, 1, 1, 1, 1, 1), "constant", isovalue + 1.0)
        vol = padded.detach().cpu().numpy()

        nan_mask = np.isnan(vol)
        if np.any(nan_mask):
            vol_clean = np.where(nan_mask, isovalue + 1.0, vol)
            if vol_clean.min() >= isovalue or vol_clean.max() <= isovalue:
                return (
                    torch.zeros((0, 3), dtype=self.dtype, device=grid.device),
                    torch.zeros((0, 3), dtype=torch.long, device=grid.device),
                )
            verts_np, faces_np, _, _ = measure.marching_cubes(
                vol_clean, level=float(isovalue), method="lewiner"
            )
            vi = np.floor(verts_np).astype(np.int64)
            vi = np.clip(vi, 0, np.array(vol.shape) - 2)
            cell_has_nan = (
                nan_mask[vi[:, 0], vi[:, 1], vi[:, 2]]
                | nan_mask[vi[:, 0] + 1, vi[:, 1], vi[:, 2]]
                | nan_mask[vi[:, 0], vi[:, 1] + 1, vi[:, 2]]
                | nan_mask[vi[:, 0], vi[:, 1], vi[:, 2] + 1]
                | nan_mask[vi[:, 0] + 1, vi[:, 1] + 1, vi[:, 2]]
                | nan_mask[vi[:, 0] + 1, vi[:, 1], vi[:, 2] + 1]
                | nan_mask[vi[:, 0], vi[:, 1] + 1, vi[:, 2] + 1]
                | nan_mask[vi[:, 0] + 1, vi[:, 1] + 1, vi[:, 2] + 1]
            )
            faces_np = faces_np[~np.any(cell_has_nan[faces_np], axis=1)]
            if len(faces_np) == 0:
                return (
                    torch.zeros((0, 3), dtype=self.dtype, device=grid.device),
                    torch.zeros((0, 3), dtype=torch.long, device=grid.device),
                )
            used_v, inv = np.unique(faces_np, return_inverse=True)
            verts_np = verts_np[used_v]
            faces_np = inv.reshape(-1, 3)
        else:
            verts_np, faces_np, _, _ = measure.marching_cubes(
                vol, level=float(isovalue), method="lewiner"
            )

        verts = torch.from_numpy(verts_np.copy()).to(device=grid.device, dtype=self.dtype) - 1.0
        faces = torch.from_numpy(faces_np.copy()).to(device=grid.device, dtype=torch.long)

        if normalize:
            scale = torch.tensor([dim_x, dim_y, dim_z], dtype=verts.dtype, device=verts.device) - 1.0
            verts = verts / scale

        return verts, faces


def _signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _outward_normal_fraction(vertices: np.ndarray, faces: np.ndarray, center: np.ndarray) -> float:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fc = (v0 + v1 + v2) / 3.0
    fn = np.cross(v1 - v0, v2 - v0)
    return float(np.mean(np.sum((fc - center) * fn, axis=-1) > 0))


def _connected_components(num_vertices: int, faces: np.ndarray) -> int:
    parent = np.arange(num_vertices, dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in faces:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
        ra, rc = find(int(a)), find(int(c))
        if ra != rc:
            parent[rc] = ra

    used = np.unique(faces)
    return len({find(int(v)) for v in used})


class _DummyDecoder:
    def set_topk(self, topk) -> None:
        self.last_topk = topk


class _AnalyticVAE:
    def __init__(self, field_fn: Callable[[torch.Tensor], torch.Tensor]):
        self.decoder = _DummyDecoder()
        self.field_fn = field_fn
        self.total_queries = 0

    def decode(self, latents: torch.Tensor, queries: torch.Tensor):
        self.total_queries += int(queries.shape[0] * queries.shape[1])
        vals = self.field_fn(queries).to(dtype=latents.dtype, device=latents.device)
        if vals.ndim == 2:
            vals = vals.unsqueeze(-1)
        return types.SimpleNamespace(sample=vals)


class _IsolatedFlashTestCase(unittest.TestCase):
    """Base test case isolating `sys.modules` per test without leaking stubs."""

    def setUp(self):
        self._saved = {}
        self._inject_if_missing("einops", self._make_einops_stub)
        self._inject_if_missing("diffusers", self._make_diffusers_stubs)

        self._saved["diso"] = sys.modules.get("diso")
        diso_mod = types.ModuleType("diso")
        diso_mod.DiffDMC = _ContractDiffDMC
        sys.modules["diso"] = diso_mod

        for name in ("triposg.flashvdm.decoder", "triposg.flashvdm"):
            self._saved[name] = sys.modules.get(name)
        self.decoder_mod = importlib.import_module("triposg.flashvdm.decoder")

    def tearDown(self):
        for name, prev in reversed(list(self._saved.items())):
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev

    def _inject_if_missing(self, pkg: str, factory):
        if pkg in sys.modules:
            return
        try:
            importlib.import_module(pkg)
        except ImportError:
            for name, mod in factory().items():
                self._saved[name] = sys.modules.get(name)
                sys.modules[name] = mod

    @staticmethod
    def _make_einops_stub():
        mod = types.ModuleType("einops")

        def repeat(tensor, pattern, **kwargs):
            if pattern == "p c -> b p c":
                return tensor.unsqueeze(0).expand(kwargs["b"], -1, -1).contiguous()
            raise NotImplementedError(pattern)

        mod.repeat = repeat
        return {"einops": mod}

    @staticmethod
    def _make_diffusers_stubs():
        d = types.ModuleType("diffusers")
        dm = types.ModuleType("diffusers.models")
        dmap = types.ModuleType("diffusers.models.attention_processor")
        dme = types.ModuleType("diffusers.models.embeddings")
        dmap.Attention = object
        dme.apply_rotary_emb = lambda x, emb: x
        return {
            "diffusers": d,
            "diffusers.models": dm,
            "diffusers.models.attention_processor": dmap,
            "diffusers.models.embeddings": dme,
        }


class TestFlashSDFSignAndOuterPad(_IsolatedFlashTestCase):
    """Regression 1: SDF sign alignment vs DiffDMC `+1` outer boundary padding."""

    def test_single_level_sphere_no_spurious_outer_shell(self):
        bounds = (-1.005, -1.005, -1.005, 1.005, 1.005, 1.005)
        latents = torch.zeros((1, 8, 4), dtype=torch.float32)
        vae = _AnalyticVAE(lambda p: torch.linalg.norm(p, dim=-1) - 0.5)

        (verts, faces), = self.decoder_mod.flash_extract_geometry(
            latents, vae, bounds=bounds, octree_depth=5, min_resolution=63, mini_grid_num=4
        )
        self.assertIsNotNone(verts)
        self.assertEqual(_connected_components(len(verts), faces), 1)
        self.assertLess(float(np.max(np.abs(verts))), 0.65)
        self.assertGreater(_signed_volume(verts, faces), 0.0)
        self.assertGreater(_outward_normal_fraction(verts, faces, np.zeros(3)), 0.99)

    def test_multilevel_near_boundary_no_spurious_wall(self):
        bounds = (-1.005, -1.005, -1.005, 1.005, 1.005, 1.005)
        latents = torch.zeros((1, 8, 4), dtype=torch.float32)
        vae = _AnalyticVAE(lambda p: torch.linalg.norm(p, dim=-1) - 0.95)

        (verts, faces), = self.decoder_mod.flash_extract_geometry(
            latents, vae, bounds=bounds, octree_depth=7, min_resolution=63, mini_grid_num=4
        )
        self.assertIsNotNone(verts)
        self.assertEqual(_connected_components(len(verts), faces), 1)
        self.assertLess(float(np.linalg.norm(verts, axis=-1).max()), 1.0)
        self.assertGreater(_signed_volume(verts, faces), 0.0)

    def test_real_cached_vae_grid_if_present(self):
        cache_env = os.environ.get("TRIPOSG_OLD_A_NPZ")
        cache_path = Path(cache_env) if cache_env else None
        if cache_path is None or not cache_path.is_file():
            self.skipTest("Set TRIPOSG_OLD_A_NPZ to run the optional real cached VAE 32^3 check")

        g = np.load(cache_path)["g"].astype(np.float32)
        self.assertEqual(g.shape, (32, 32, 32))
        self.assertLess(float(g[16, 16, 16]), 0.0)
        self.assertGreater(float(g[0, 0, 0]), 0.0)

        ref_v, ref_f, _, _ = measure.marching_cubes(g, 0, method="lewiner")
        g_t = torch.from_numpy(g)

        def lookup(pts: torch.Tensor) -> torch.Tensor:
            idx = torch.round((pts + 1.005) / 2.01 * 31.0).long().clamp(0, 31)
            return g_t[idx[..., 0], idx[..., 1], idx[..., 2]]

        latents = torch.zeros((1, 8, 4), dtype=torch.float32)
        vae = _AnalyticVAE(lookup)
        (verts, faces), = self.decoder_mod.flash_extract_geometry(
            latents,
            vae,
            bounds=(-1.005, -1.005, -1.005, 1.005, 1.005, 1.005),
            octree_depth=5,
            min_resolution=63,
            mini_grid_num=4,
        )
        self.assertEqual(_connected_components(len(verts), faces), 1)
        self.assertEqual(len(verts), len(ref_v))
        self.assertEqual(len(faces), len(ref_f))
        self.assertGreater(_signed_volume(verts, faces), 0.0)
        self.assertAlmostEqual(_outward_normal_fraction(verts, faces, verts.mean(0)), 1.0, places=4)


class TestFlashMcLevelContract(_IsolatedFlashTestCase):
    """Regression 2: `mc_level` sign in near-surface detection and extraction."""

    def test_extract_near_surface_volume_fn_sign_and_zero(self):
        ax = torch.linspace(-1.0, 1.0, 33, dtype=torch.float32)
        X, Y, Z = torch.meshgrid(ax, ax, ax, indexing="ij")
        R = torch.sqrt(X**2 + Y**2 + Z**2)
        grid = R - 0.5

        for alpha, expected_r in ((0.0, 0.5), (0.25, 0.75), (-0.2, 0.3)):
            mask = self.decoder_mod.extract_near_surface_volume_fn(grid, alpha=alpha)
            sel_r = R[mask > 0]
            self.assertGreater(sel_r.numel(), 0)
            self.assertAlmostEqual(float(sel_r.mean()), expected_r, delta=0.06)

    def test_flash_extract_geometry_nonzero_mc_level(self):
        bounds = (-1.005, -1.005, -1.005, 1.005, 1.005, 1.005)
        latents = torch.zeros((1, 8, 4), dtype=torch.float32)
        # f(x) = 3*(r - 0.5): level 0 -> r=0.50; level +0.75 -> r=0.75; level -0.60 -> r=0.30
        field = lambda p: 3.0 * (torch.linalg.norm(p, dim=-1) - 0.5)

        radii_by_level = {}
        for level in (0.0, 0.75, -0.60):
            vae = _AnalyticVAE(field)
            (verts, faces), = self.decoder_mod.flash_extract_geometry(
                latents,
                vae,
                bounds=bounds,
                mc_level=level,
                octree_depth=7,
                min_resolution=63,
                mini_grid_num=4,
            )
            self.assertIsNotNone(verts)
            self.assertEqual(_connected_components(len(verts), faces), 1)
            # Measure centered radius so this test is independent of PR #75's 126/128 scaling
            center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
            radii_by_level[level] = float(np.linalg.norm(verts - center, axis=-1).mean())

        # Expected shift: (0.75 - 0.50) * (126/128) = +0.246, (0.30 - 0.50) * (126/128) = -0.197
        self.assertAlmostEqual(radii_by_level[0.75] - radii_by_level[0.0], 0.25 * (126 / 128), delta=0.015)
        self.assertAlmostEqual(radii_by_level[-0.60] - radii_by_level[0.0], -0.20 * (126 / 128), delta=0.015)


class TestFlashEmptyBandAndLazyImport(_IsolatedFlashTestCase):
    """Regression 3: empty refinement bands and default pipeline lazy import."""

    def test_empty_refinement_band_multilevel_returns_none(self):
        bounds = (-1.005, -1.005, -1.005, 1.005, 1.005, 1.005)
        latents = torch.zeros((1, 8, 4), dtype=torch.float32)
        vae = _AnalyticVAE(lambda p: torch.full(p.shape[:-1], 5.0, dtype=p.dtype, device=p.device))

        out = self.decoder_mod.flash_extract_geometry(
            latents, vae, bounds=bounds, octree_depth=7, min_resolution=63, mini_grid_num=4
        )
        self.assertEqual(out, [(None, None)])

    def test_empty_field_single_level_returns_none(self):
        bounds = (-1.005, -1.005, -1.005, 1.005, 1.005, 1.005)
        latents = torch.zeros((1, 8, 4), dtype=torch.float32)
        vae = _AnalyticVAE(lambda p: torch.full(p.shape[:-1], 5.0, dtype=p.dtype, device=p.device))

        out = self.decoder_mod.flash_extract_geometry(
            latents, vae, bounds=bounds, octree_depth=5, min_resolution=63, mini_grid_num=4
        )
        self.assertEqual(out, [(None, None)])

    def test_pipelines_default_nonflash_and_lazy_import(self):
        repo_root = Path(__file__).resolve().parent.parent
        for rel in (
            "triposg/pipelines/pipeline_triposg.py",
            "triposg/pipelines/pipeline_triposg_scribble.py",
        ):
            src = (repo_root / rel).read_text(encoding="utf-8")
            tree = ast.parse(src)
            # No top-level import of flashvdm or diso
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("flashvdm", alias.name)
                        self.assertNotEqual(alias.name, "diso")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertNotIn("flashvdm", mod)
                    self.assertNotEqual(mod, "diso")
            # Default use_flash_decoder=False in __call__
            call_fn = [
                n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "__call__"
            ][0]
            arg_names = [a.arg for a in call_fn.args.args]
            defaults = call_fn.args.defaults
            default_map = dict(zip(arg_names[-len(defaults) :], defaults))
            self.assertIn("use_flash_decoder", default_map)
            self.assertIsInstance(default_map["use_flash_decoder"], ast.Constant)
            self.assertIs(default_map["use_flash_decoder"].value, False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
