"""CPU pipeline regression. No checkpoint, FlashVDM implementation or diso needed."""
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from triposg.models.autoencoders import TripoSGVAEModel
from triposg.pipelines.pipeline_triposg import TripoSGPipeline
from triposg.pipelines.pipeline_triposg_scribble import TripoSGScribblePipeline


class Stub:
    _execution_device = torch.device("cpu")
    order = 1

    def __init__(self, vae):
        self.register_to_config(dummy=True)
        self.vae = vae
        self.scheduler = self
        self.transformer = SimpleTransformer()

    def set_timesteps(self, n, device):
        self.timesteps = torch.arange(n)

    def step(self, noise, t, z, return_dict):
        return (z,)

    def encode_image(self, image, device, copies):
        return image, torch.zeros_like(image)

    encode_text = encode_image

    def progress_bar(self, total):
        return nullcontext(SimpleNamespace(update=lambda: None))

    def maybe_free_model_hooks(self):
        pass


class SimpleTransformer:
    config = SimpleNamespace(in_channels=64)

    def __call__(self, x, *args, **kwargs):
        return (torch.zeros_like(x),)


class Image(Stub, TripoSGPipeline):
    pass


class Scribble(Stub, TripoSGScribblePipeline):
    pass


def invoke(pipe, z, flash, depth=3, fine=3):
    x = torch.zeros(len(z), 4, 3)
    extra = dict(prompt=x) if isinstance(pipe, Scribble) else {}
    return pipe(x, latents=z, num_inference_steps=1, bounds=1.,
                use_flash_decoder=flash, flash_octree_depth=3,
                dense_octree_depth=depth, hierarchical_octree_depth=fine, **extra)


def tiny():
    return TripoSGVAEModel(width_decoder=64, width_encoder=64,
                           num_layers_decoder=2, num_layers_encoder=2).eval()


class Retry(unittest.TestCase):
    def test_call_scoped_processor(self):
        for cls in (Image, Scribble):
            for fail in (True, False):
                for existing in (False, True):
                    with self.subTest(pipe=cls.__name__, fail=fail, existing=existing):
                        self.check_call(cls, fail, existing)

    def check_call(self, cls, fail, existing):
        vae = tiny()
        pipe = cls(vae)
        block = vae.decoder.blocks[-1]
        marker = object()
        if existing:
            block.flash_processor = marker
            block.attn2.set_processor(object())
        previous = block.attn2.processor
        error = ImportError("optional dependency")

        def extract(z, model, **kwargs):
            self.assertIs(block.attn2.processor, block.flash_processor)
            self.assertIsNot(block.attn2.processor, previous)
            if fail:
                raise error
            return [(np.eye(3), np.array([[0, 1, 2]]))]

        module = SimpleNamespace(FlashTripoSGAttnProcessor2_0=object,
                                 flash_extract_geometry=extract)
        with patch.dict(sys.modules, {"triposg.flashvdm": module}):
            z = torch.zeros(1, 24, 64)
            if fail:
                with self.assertRaises(ImportError) as caught:
                    invoke(pipe, z, True)
                self.assertIs(caught.exception, error)
            else:
                self.assertEqual(len(invoke(pipe, z, True).meshes), 1)
            self.assertIs(block.attn2.processor, previous)
            self.assertEqual(hasattr(block, "flash_processor"), existing)
            if existing:
                self.assertIs(block.flash_processor, marker)
            vae.set_flash_decoder()
            self.assertIs(block.attn2.processor, block.flash_processor)
            self.assertIsNot(block.attn2.processor, previous)
