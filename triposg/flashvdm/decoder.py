# Optional FlashVDM decoder module for TripoSG (disabled by default; opt-in via `use_flash_decoder=True`).
#
# Modified from Tencent Hunyuan FlashVDM (https://github.com/Tencent-Hunyuan/FlashVDM).
# Notice: Tencent Hunyuan FlashVDM is licensed under the Tencent Hunyuan FlashVDM Community
# License Agreement, Copyright (c) 2025 Tencent. All Rights Reserved. The trademark rights of
# "Tencent Hunyuan" are owned by Tencent or its affiliate.
#
# See `triposg/flashvdm/LICENSE` for full terms (note: excludes the European Union, United
# Kingdom, and South Korea, and includes a 1M MAU commercial threshold).
#
# Using `flash_extract_geometry` also requires the optional `diso` package (CC BY-NC 4.0).

from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.attention_processor import Attention
from diffusers.models.embeddings import apply_rotary_emb
from einops import repeat


class FlashTripoSGAttnProcessor2_0:
    r"""
    Optional attention processor implementing FlashVDM top-k cross-attention decoding
    (enabled only when `use_flash_decoder=True`).
    """

    def __init__(self, topk=True):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "FlashTripoSGAttnProcessor2_0 requires PyTorch 2.0, to use it, please upgrade PyTorch to 2.0."
            )
        self.topk = topk

    def qkv(self, attn, q, k, v, attn_mask, dropout_p, is_causal):
        if k.shape[-2] == 3072:
            topk = 1024
        elif k.shape[-2] == 512:
            topk = 256
        else:
            topk = k.shape[-2] // 3

        if self.topk is True:
            q1 = q[:, :, ::100, :]
            sim = q1 @ k.transpose(-1, -2)
            sim = torch.mean(sim, -2)
            topk_ind = torch.topk(sim, dim=-1, k=topk).indices.squeeze(-2).unsqueeze(-1)
            topk_ind = topk_ind.expand(-1, -1, -1, v.shape[-1])
            v0 = torch.gather(v, dim=-2, index=topk_ind)
            k0 = torch.gather(k, dim=-2, index=topk_ind)
            out = F.scaled_dot_product_attention(q, k0, v0)
        elif self.topk is False:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            idx, counts = self.topk
            start = 0
            outs = []
            for grid_coord, count in zip(idx, counts):
                end = start + count
                q_chunk = q[:, :, start:end, :]
                q1 = q_chunk[:, :, ::50, :]
                sim = q1 @ k.transpose(-1, -2)
                sim = torch.mean(sim, -2)
                topk_ind = torch.topk(sim, dim=-1, k=topk).indices.squeeze(-2).unsqueeze(-1)
                topk_ind = topk_ind.expand(-1, -1, -1, v.shape[-1])
                v0 = torch.gather(v, dim=-2, index=topk_ind)
                k0 = torch.gather(k, dim=-2, index=topk_ind)
                out = F.scaled_dot_product_attention(q_chunk, k0, v0)
                outs.append(out)
                start += count
            out = torch.cat(outs, dim=-2)
        self.topk = False
        return out

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(
                batch_size, channel, height * width
            ).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape
            if encoder_hidden_states is None
            else encoder_hidden_states.shape
        )

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(
                attention_mask, sequence_length, batch_size
            )
            # scaled_dot_product_attention expects attention_mask shape to be
            # (batch, heads, source_length, target_length)
            attention_mask = attention_mask.view(
                batch_size, attn.heads, -1, attention_mask.shape[-1]
            )

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(
                1, 2
            )

        query = attn.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(
                encoder_hidden_states
            )

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        # NOTE that tripo2 split heads first then split qkv or kv, like .view(..., attn.heads, 3, dim)
        # instead of .view(..., 3, attn.heads, dim). So we need to re-split here.
        if not attn.is_cross_attention:
            qkv = torch.cat((query, key, value), dim=-1)
            split_size = qkv.shape[-1] // attn.heads // 3
            qkv = qkv.view(batch_size, -1, attn.heads, split_size * 3)
            query, key, value = torch.split(qkv, split_size, dim=-1)
        else:
            kv = torch.cat((key, value), dim=-1)
            split_size = kv.shape[-1] // attn.heads // 2
            kv = kv.view(batch_size, -1, attn.heads, split_size * 2)
            key, value = torch.split(kv, split_size, dim=-1)

        head_dim = key.shape[-1]

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        # Apply RoPE if needed
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb)
            if not attn.is_cross_attention:
                key = apply_rotary_emb(key, image_rotary_emb)

        # flashvdm topk
        hidden_states = self.qkv(
            attn, query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )

        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch_size, -1, attn.heads * head_dim
        )
        hidden_states = hidden_states.to(query.dtype)

        # linear proj
        hidden_states = attn.to_out[0](hidden_states)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(
                batch_size, channel, height, width
            )

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states


def extract_near_surface_volume_fn(input_tensor: torch.Tensor, alpha: float):
    """
    Args:
        input_tensor: shape [D, D, D], torch.float16
        alpha: isosurface offset
    Returns:
        mask: shape [D, D, D], torch.int32
    """
    # subtract isosurface level and exclude invalid sentinel values
    valid_mask = input_tensor > -9000
    val = input_tensor - alpha

    # obtain neighbors
    def get_neighbor(t, shift, axis):
        if shift == 0:
            return t.clone()

        pad_dims = [0, 0, 0, 0, 0, 0]  # [x_front, x_back, y_front, y_back, z_front, z_back]

        if axis == 0:  # x axis
            pad_idx = 0 if shift > 0 else 1
            pad_dims[pad_idx] = abs(shift)
        elif axis == 1:  # y axis
            pad_idx = 2 if shift > 0 else 3
            pad_dims[pad_idx] = abs(shift)
        elif axis == 2:  # z axis
            pad_idx = 4 if shift > 0 else 5
            pad_dims[pad_idx] = abs(shift)

        # Apply padding with replication at boundaries
        padded = F.pad(t.unsqueeze(0).unsqueeze(0), pad_dims[::-1], mode="replicate")

        # Create dynamic slicing indices
        slice_dims = [slice(None)] * 3
        if axis == 0:  # x axis
            if shift > 0:
                slice_dims[0] = slice(shift, None)
            else:
                slice_dims[0] = slice(None, shift)
        elif axis == 1:  # y axis
            if shift > 0:
                slice_dims[1] = slice(shift, None)
            else:
                slice_dims[1] = slice(None, shift)
        elif axis == 2:  # z axis
            if shift > 0:
                slice_dims[2] = slice(shift, None)
            else:
                slice_dims[2] = slice(None, shift)

        # Apply slicing and restore dimensions
        padded = padded.squeeze(0).squeeze(0)
        sliced = padded[tuple(slice_dims)]
        return sliced

    # Get neighbors in all directions
    left = get_neighbor(val, 1, axis=0)  # x axis
    right = get_neighbor(val, -1, axis=0)
    back = get_neighbor(val, 1, axis=1)  # y axis
    front = get_neighbor(val, -1, axis=1)
    down = get_neighbor(val, 1, axis=2)  # z axis
    up = get_neighbor(val, -1, axis=2)

    valid_f = valid_mask.to(torch.float32)

    # Handle invalid boundary values
    def safe_where(neighbor, shift, axis):
        neighbor_valid = get_neighbor(valid_f, shift, axis) > 0.5
        return torch.where(neighbor_valid, neighbor, val)

    left = safe_where(left, 1, axis=0)
    right = safe_where(right, -1, axis=0)
    back = safe_where(back, 1, axis=1)
    front = safe_where(front, -1, axis=1)
    down = safe_where(down, 1, axis=2)
    up = safe_where(up, -1, axis=2)

    # Calculate sign consistency
    sign = torch.sign(val.to(torch.float32))
    neighbors_sign = torch.stack(
        [
            torch.sign(left.to(torch.float32)),
            torch.sign(right.to(torch.float32)),
            torch.sign(back.to(torch.float32)),
            torch.sign(front.to(torch.float32)),
            torch.sign(down.to(torch.float32)),
            torch.sign(up.to(torch.float32)),
        ],
        dim=0,
    )

    # Check if all signs are consistent
    same_sign = torch.all(neighbors_sign == sign, dim=0)

    # Generate final mask
    mask = (~same_sign).to(torch.int32)
    return mask * valid_mask.to(torch.int32)


def generate_dense_grid_points_2(
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    octree_resolution: int,
    indexing: str = "ij",
):
    length = bbox_max - bbox_min
    num_cells = octree_resolution

    x = np.linspace(bbox_min[0], bbox_max[0], int(num_cells) + 1, dtype=np.float32)
    y = np.linspace(bbox_min[1], bbox_max[1], int(num_cells) + 1, dtype=np.float32)
    z = np.linspace(bbox_min[2], bbox_max[2], int(num_cells) + 1, dtype=np.float32)
    [xs, ys, zs] = np.meshgrid(x, y, z, indexing=indexing)
    xyz = np.stack((xs, ys, zs), axis=-1)
    grid_size = [int(num_cells) + 1, int(num_cells) + 1, int(num_cells) + 1]

    return xyz, grid_size, length


@torch.no_grad()
def flash_extract_geometry(
    latents: torch.FloatTensor,
    vae: Callable,
    bounds: Union[Tuple[float], List[float], float] = 1.01,
    num_chunks: int = 10000,
    mc_level: float = 0.0,
    octree_depth: int = 9,
    min_resolution: int = 63,
    mini_grid_num: int = 4,
    **kwargs,
):
    try:
        from diso import DiffDMC
    except ImportError as e:
        raise ImportError(
            "The optional FlashVDM decoder (`use_flash_decoder=True`) requires `diso` "
            "(licensed under CC BY-NC 4.0). Install it with `pip install diso`, or set "
            "`use_flash_decoder=False` to use the default hierarchical marching cubes decoder."
        ) from e

    geo_decoder = vae.decoder
    device = latents.device
    dtype = latents.dtype
    # resolution to depth
    octree_resolution = 2**octree_depth
    resolutions = []
    if octree_resolution < min_resolution:
        resolutions.append(octree_resolution)
    while octree_resolution >= min_resolution:
        resolutions.append(octree_resolution)
        octree_resolution = octree_resolution // 2
    resolutions.reverse()
    resolutions[0] = round(resolutions[0] / mini_grid_num) * mini_grid_num - 1
    for i, resolution in enumerate(resolutions[1:]):
        resolutions[i + 1] = resolutions[0] * 2 ** (i + 1)

    # 1. generate query points
    if isinstance(bounds, float):
        bounds = [-bounds, -bounds, -bounds, bounds, bounds, bounds]
    bbox_min = np.array(bounds[0:3])
    bbox_max = np.array(bounds[3:6])
    bbox_size = bbox_max - bbox_min

    xyz_samples, grid_size, length = generate_dense_grid_points_2(
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        octree_resolution=resolutions[0],
        indexing="ij",
    )

    dilate = nn.Conv3d(1, 1, 3, padding=1, bias=False, device=device, dtype=dtype)
    dilate.weight = torch.nn.Parameter(
        torch.ones(dilate.weight.shape, dtype=dtype, device=device)
    )

    grid_size = np.array(grid_size)

    # 2. latents to 3d volume
    xyz_samples = torch.from_numpy(xyz_samples).to(device, dtype=dtype)
    batch_size = latents.shape[0]
    mini_grid_size = xyz_samples.shape[0] // mini_grid_num
    xyz_samples = (
        xyz_samples.view(
            mini_grid_num,
            mini_grid_size,
            mini_grid_num,
            mini_grid_size,
            mini_grid_num,
            mini_grid_size,
            3,
        )
        .permute(0, 2, 4, 1, 3, 5, 6)
        .reshape(-1, mini_grid_size * mini_grid_size * mini_grid_size, 3)
    )
    batch_logits = []
    num_batchs = max(num_chunks // xyz_samples.shape[1], 1)
    for start in range(0, xyz_samples.shape[0], num_batchs):
        queries = xyz_samples[start : start + num_batchs, :]
        batch = queries.shape[0]
        batch_latents = repeat(latents.squeeze(0), "p c -> b p c", b=batch)
        # geo_decoder.set_topk(True)
        geo_decoder.set_topk(False)
        logits = vae.decode(batch_latents, queries).sample
        batch_logits.append(logits)
    grid_logits = (
        torch.cat(batch_logits, dim=0)
        .reshape(
            mini_grid_num,
            mini_grid_num,
            mini_grid_num,
            mini_grid_size,
            mini_grid_size,
            mini_grid_size,
        )
        .permute(0, 3, 1, 4, 2, 5)
        .contiguous()
        .view((batch_size, grid_size[0], grid_size[1], grid_size[2]))
    )

    for octree_depth_now in resolutions[1:]:
        grid_size = np.array([octree_depth_now + 1] * 3)
        resolution = bbox_size / octree_depth_now
        next_index = torch.zeros(tuple(grid_size), dtype=dtype, device=device)
        next_logits = torch.full(next_index.shape, -10000.0, dtype=dtype, device=device)
        curr_points = extract_near_surface_volume_fn(grid_logits.squeeze(0), mc_level)
        curr_points += (grid_logits.squeeze(0) - mc_level).abs() < 0.95

        if octree_depth_now == resolutions[-1]:
            expand_num = 0
        else:
            expand_num = 1
        for i in range(expand_num):
            curr_points = dilate(curr_points.unsqueeze(0).to(dtype)).squeeze(0)
            curr_points = dilate(curr_points.unsqueeze(0).to(dtype)).squeeze(0)
        (cidx_x, cidx_y, cidx_z) = torch.where(curr_points > 0)
        if cidx_x.numel() == 0:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return [(None, None)]

        next_index[cidx_x * 2, cidx_y * 2, cidx_z * 2] = 1
        for i in range(2 - expand_num):
            next_index = dilate(next_index.unsqueeze(0)).squeeze(0)
        nidx = torch.where(next_index > 0)

        next_points = torch.stack(nidx, dim=1)
        next_points = next_points * torch.tensor(
            resolution, dtype=torch.float32, device=device
        ) + torch.tensor(bbox_min, dtype=torch.float32, device=device)

        query_grid_num = 6
        min_val = next_points.min(axis=0).values
        max_val = next_points.max(axis=0).values
        span = torch.where(max_val > min_val, max_val - min_val, torch.ones_like(max_val))
        vol_queries_index = (
            (next_points - min_val) / span * (query_grid_num - 0.001)
        )
        index = torch.floor(vol_queries_index).long()
        index = (
            index[..., 0] * (query_grid_num**2)
            + index[..., 1] * query_grid_num
            + index[..., 2]
        )
        index = index.sort()
        next_points = next_points[index.indices].unsqueeze(0).contiguous()
        unique_values = torch.unique(index.values, return_counts=True)
        grid_logits = torch.zeros(
            (next_points.shape[1]), dtype=latents.dtype, device=latents.device
        )
        input_grid = [[], []]
        logits_grid_list = []
        start_num = 0
        sum_num = 0
        for grid_index, count in zip(
            unique_values[0].cpu().tolist(), unique_values[1].cpu().tolist()
        ):
            if sum_num + count < num_chunks or sum_num == 0:
                sum_num += count
                input_grid[0].append(grid_index)
                input_grid[1].append(count)
            else:
                # geo_decoder.set_topk(input_grid)
                geo_decoder.set_topk(False)
                logits_grid = vae.decode(
                    latents, next_points[:, start_num : start_num + sum_num]
                ).sample
                start_num = start_num + sum_num
                logits_grid_list.append(logits_grid)
                input_grid = [[grid_index], [count]]
                sum_num = count
        if sum_num > 0:
            # geo_decoder.set_topk(input_grid)
            geo_decoder.set_topk(False)
            logits_grid = vae.decode(
                latents, next_points[:, start_num : start_num + sum_num]
            ).sample
            logits_grid_list.append(logits_grid)
        logits_grid = torch.cat(logits_grid_list, dim=1)
        grid_logits[index.indices] = logits_grid.squeeze(0).squeeze(-1)
        next_logits[nidx] = grid_logits
        grid_logits = next_logits.unsqueeze(0)

    grid_logits[grid_logits == -10000.0] = float("nan")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    mesh_v_f = []
    grid_logits = grid_logits[0]
    try:
        print("final grids shape = ", grid_logits.shape)
        dmc = DiffDMC(dtype=torch.float32).to(grid_logits.device)
        sdf = grid_logits.to(torch.float32).contiguous()
        if mc_level != 0.0:
            sdf.sub_(mc_level)
        sdf.div_(octree_resolution)
        vertices, faces = dmc(sdf, deform=None, return_quads=False, normalize=False)
        if vertices.numel() == 0 or faces.numel() == 0:
            return [(None, None)]
        vertices = vertices.detach().cpu().numpy()
        faces = faces.detach().cpu().numpy()
        vertices = vertices / (2**octree_depth) * bbox_size + bbox_min
        mesh_v_f = (vertices.astype(np.float32), np.ascontiguousarray(faces))
    except Exception as e:
        print(e)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mesh_v_f = (None, None)

    return [mesh_v_f]
