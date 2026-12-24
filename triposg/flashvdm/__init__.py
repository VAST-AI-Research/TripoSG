# Optional FlashVDM decoder module for TripoSG (disabled by default; opt-in via `use_flash_decoder=True`).
#
# Portions of this module are adapted from Tencent Hunyuan FlashVDM
# (https://github.com/Tencent-Hunyuan/FlashVDM) and are subject to the
# Tencent Hunyuan FlashVDM Community License Agreement (see `triposg/flashvdm/LICENSE`),
# which excludes the European Union, United Kingdom, and South Korea and includes
# additional commercial terms (1M MAU threshold).
#
# Using `flash_extract_geometry` also requires the optional `diso` package (CC BY-NC 4.0).

from .decoder import (
    FlashTripoSGAttnProcessor2_0,
    extract_near_surface_volume_fn,
    flash_extract_geometry,
    generate_dense_grid_points_2,
)

__all__ = [
    "FlashTripoSGAttnProcessor2_0",
    "extract_near_surface_volume_fn",
    "flash_extract_geometry",
    "generate_dense_grid_points_2",
]
