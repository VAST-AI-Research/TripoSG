# TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models

<div align="center">

[![Project Page](https://img.shields.io/badge/🏠-Project%20Page-blue.svg)](https://yg256li.github.io/TripoSG-Page/)
[![Paper](https://img.shields.io/badge/📑-Paper-green.svg)](https://arxiv.org/abs/2502.06608)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-TripoSG-yellow.svg)](https://huggingface.co/VAST-AI/TripoSG)
[![Online Demo](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Space-TripoSG-blue)](https://huggingface.co/spaces/VAST-AI/TripoSG)
[![Online Demo](https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Space-TripoSG%20scribble-blue)](https://huggingface.co/spaces/VAST-AI/TripoSG-scribble)

**By [Tripo](https://www.tripo3d.ai)**

</div>

![teaser](assets/doc/triposg_teaser.png)

TripoSG is an advanced high-fidelity, high-quality and high-generalizability image-to-3D generation foundation model. It leverages large-scale rectified flow transformers, hybrid supervised training, and a high-quality dataset to achieve state-of-the-art performance in 3D shape generation.

## ✨ Key Features

- **High-Fidelity Generation**: Produces meshes with sharp geometric features, fine surface details, and complex structures
- **Semantic Consistency**: Generated shapes accurately reflect input image semantics and appearance
- **Strong Generalization**: Handles diverse input styles including photorealistic images, cartoons, and sketches
- **Robust Performance**: Creates coherent shapes even for challenging inputs with complex topology

## 🔬 Technical Highlights

- **Large-Scale Rectified Flow Transformer**: Combines RF's linear trajectory modeling with transformer architecture for stable, efficient training
- **Advanced VAE Architecture**: Uses Signed Distance Functions (SDFs) with hybrid supervision combining SDF loss, surface normal guidance, and eikonal loss
- **High-Quality Dataset**: Trained on 2 million meticulously curated Image-SDF pairs, ensuring superior output quality
- **Efficient Scaling**: Implements architecture optimizations for high performance even at smaller model scales

## 🔥 Updates

* [2025-04] Release TripoSG-scribble, a CFG-distilled, 512 token model for fast shape prototyping from scribble+prompt! Try the online demo [here](https://huggingface.co/spaces/VAST-AI/TripoSG-scribble).
* [2025-03] Release of TripoSG 1.5B parameter rectified flow model and VAE trained on 2048 latent tokens, along with inference code and interactive demo

## 🔨 Installation

Clone the repo:
```bash
git clone https://github.com/VAST-AI-Research/TripoSG.git
cd TripoSG
```

Create a conda environment (optional):
```bash
conda create -n tripoSG python=3.10
conda activate tripoSG
```

Install dependencies:
```bash
# pytorch (select correct CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/{your-cuda-version}

# other dependencies
pip install -r requirements.txt
```

## 💡 Quick Start

Generate a 3D mesh from an image:
```bash
python -m scripts.inference_triposg --image-input assets/example_data/hjswed.png --output-path ./output.glb
```

### Adjusting inference steps

For image-conditioned generation, `--num-inference-steps` controls how many denoising iterations the model runs. The default is `50`. Use a positive integer: fewer steps reduce denoising work and can be useful for previews, while more steps take more denoising work and may change the generated geometry. More steps do not guarantee better results.

For example, compare the same image and seed with 25 and 50 steps:

```bash
python -m scripts.inference_triposg --image-input assets/example_data/hjswed.png --seed 42 --num-inference-steps 25 --output-path ./preview.glb
python -m scripts.inference_triposg --image-input assets/example_data/hjswed.png --seed 42 --num-inference-steps 50 --output-path ./default.glb
```

Compare the resulting meshes visually. Total runtime also includes model loading, image preprocessing, mesh decoding, and export, so timings depend on the hardware and input; the step count alone is not a runtime estimate.

Limiting the number of faces:
```bash
python -m scripts.inference_triposg --image-input assets/example_data/hjswed.png --faces 5000 --output-path ./output.glb
```

or from scribble+prompt:
```bash
 python -m scripts.inference_triposg_scribble --image-input assets/example_scribble_data/cat_with_wings.png --prompt "a cat with wings" --scribble-conf 0.3 --output-path output.glb
```

The required model weights will be automatically downloaded:
- TripoSG (image condition) model from [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG) → `pretrained_weights/TripoSG`
- TripoSG-scribble (scribble+prompt condition) model from [VAST-AI/TripoSG-scribble](https://huggingface.co/VAST-AI/TripoSG-scribble) → `pretrained_weights/TripoSG-scribble`
- RMBG model from [briaai/RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) → `pretrained_weights/RMBG-1.4` *(demo preprocessing only — non-commercial license; swap out for commercial use, see [License](#-license))*

## 💻 System Requirements

- CUDA-enabled GPU with at least 8GB VRAM

## 📝 Tips

- If you want to use the full VAE module (including the encoder part), you need to uncomment the Line-15 in `triposg/models/autoencoders/autoencoder_kl_triposg.py` and install `torch-cluster`. and run:
```
python -m scripts.inference_vae --surface-input assets/example_data_point/surface_point_demo.npy
```

## 🤝 Community & Support

- **Issues & Discussions**: Use GitHub Issues for bug reports and feature requests.
- **Contributing**: We welcome contributions!

## 📚 Citation

```
@article{li2025triposg,
  title={TripoSG: High-Fidelity 3D Shape Synthesis using Large-Scale Rectified Flow Models},
  author={Li, Yangguang and Zou, Zi-Xin and Liu, Zexiang and Wang, Dehu and Liang, Yuan and Yu, Zhipeng and Liu, Xingchao and Guo, Yuan-Chen and Liang, Ding and Ouyang, Wanli and others},
  journal={arXiv preprint arXiv:2502.06608},
  year={2025}
}
```

## 📄 License

- **TripoSG Code & Model Weights**: Released under the [MIT License](LICENSE) (including the released checkpoints at [VAST-AI/TripoSG](https://huggingface.co/VAST-AI/TripoSG) and [VAST-AI/TripoSG-scribble](https://huggingface.co/VAST-AI/TripoSG-scribble)). Certain model/scheduler files (`triposg/models/transformers/triposg_transformer.py`, `triposg/models/attention_processor.py`, `triposg/schedulers/scheduling_rectified_flow.py`) are adapted from [🤗 Diffusers](https://github.com/huggingface/diffusers) under the **Apache License 2.0**, and the bundled image encoder (`facebook/dinov2-large`) is licensed under the **Apache License 2.0**.
- **Demo Background Removal (`briaai/RMBG-1.4`)**: `scripts/briarmbg.py` and the automatic background removal step in `scripts/inference_triposg.py` use [briaai/RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4), which is provided **for demo preprocessing only** under a **non-commercial license** (`bria-rmbg-1.4`). For commercial use, replace it with a commercially licensed background remover or provide pre-segmented RGBA images with an alpha mask.
- **Optional FlashVDM Decoder (`triposg/flashvdm/`, disabled by default)**: An optional accelerated mesh decoder adapted from [FlashVDM](https://github.com/Tencent-Hunyuan/FlashVDM) is isolated under `triposg/flashvdm/` and can be enabled by passing `use_flash_decoder=True` to the pipeline (requires installing `diso`). This optional module is subject to the **Tencent Hunyuan FlashVDM Community License Agreement** (see [triposg/flashvdm/LICENSE](triposg/flashvdm/LICENSE), which excludes the EU, UK, and South Korea and has a 1M MAU commercial threshold) and depends on [diso](https://github.com/SarahWeiii/diso) (**CC BY-NC 4.0**). Default inference (`use_flash_decoder=False`) does not load or use `triposg/flashvdm/` or `diso`.

See [NOTICE](NOTICE) for full third-party attribution details.

## ⭐ Acknowledgements

We would like to thank the following open-source projects and research works that made TripoSG possible:

- [DINOv2](https://github.com/facebookresearch/dinov2) for their powerful visual features
- [RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4) for demo background removal
- [🤗 Diffusers](https://github.com/huggingface/diffusers) for their excellent diffusion model framework (including its Apache 2.0 HunyuanDiT implementation)
- [FlashVDM](https://github.com/Tencent-Hunyuan/FlashVDM) for their optional lightning vecset decoder (`triposg/flashvdm/`)
- [3DShape2VecSet](https://github.com/1zb/3DShape2VecSet) for 3D shape representation

We are grateful to the broader research community for their open exploration and contributions to the field of 3D generation.
