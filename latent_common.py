"""
Shared frozen-VQGAN latent I/O for the latent-space flow models (2x2x2 ablation).

The concat-diffusion trainer (training/train_concat_diffusion.py) already encodes/decodes
CT and PET through the frozen VQGAN CPDM uses. This module extracts that exact convention so
the latent flow trainers/samplers reuse it verbatim, keeping the latent identical across the
diffusion and flow families (fairness). No quantize on encode, quantize on decode,
normalize_latent=False -- matching model/BrownianBridge/CT2PETDiffusionModel.py.
"""

import torch

from model.VQGAN.vqgan import VQModel
from utils import dict2namespace


def load_frozen_vqgan(vqgan_params):
    """Build a VQModel from a plain-dict params block and freeze it.

    VQModel.__init__ loads its own weights from vqgan_params['ckpt_path'] via init_from_ckpt.
    """
    vqgan = VQModel(**vars(dict2namespace(vqgan_params))).eval()
    for p in vqgan.parameters():
        p.requires_grad_(False)
    return vqgan


@torch.no_grad()
def vq_encode(vqgan, x):
    """1x64x64 image in [-1,1] -> 4x16x16 latent (encoder + quant_conv, no quantize)."""
    h = vqgan.encoder(x)
    return vqgan.quant_conv(h)


@torch.no_grad()
def vq_decode(vqgan, latent):
    """4x16x16 latent -> 1x64x64 image (quantize + decode)."""
    quant, _, _ = vqgan.quantize(latent)
    return vqgan.decode(quant)


def compute_scale_factor(latent, eps=1e-6):
    """LDM-style latent scaling: 1/std over the whole tensor. Set once on the first batch."""
    return (1.0 / latent.std().clamp(min=eps)).detach()
