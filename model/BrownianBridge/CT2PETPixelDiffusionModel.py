"""
Pixel-space Brownian-bridge CPDM (the pixel cell of the diffusion x bridge x space axis).

Identical conditioning to CT2PETDiffusionModel (attention map + CT-derived 511 keV attenuation
map, each rescaled by a SpatialRescaler), but the Brownian bridge runs directly on 1x64x64
images instead of the 4x16x16 VQGAN latent. This is achieved by:

  * NOT constructing/loading the VQGAN (there is no autoencoder in pixel space);
  * making encode()/decode() the identity, so the inherited forward()/sample() bridge the raw
    CT image to the raw PET image (the BrownianBridgeModel math is resolution-agnostic);
  * configuring the two SpatialRescaler cond-stages with n_stages=0 so the 64x64 attention and
    attenuation maps are kept at 64x64 (only their channels are remapped by a 1x1 conv), instead
    of being downsampled 64 -> 16 as in the latent model.

The denoiser UNet therefore takes image_size=64 and in_channels = 1 (noisy PET) + 2*out_channels
of the cond-stages (attention context + attenuation context). Everything else -- get_attention_map,
get_attenuation_map, the bridge schedule, p_losses, p_sample_loop -- is inherited unchanged and
works because those methods already produce 64x64 maps and call self.encode/self.decode.
"""

import torch

from model.BrownianBridge.BrownianBridgeModel import BrownianBridgeModel
from model.BrownianBridge.base.modules.encoders.modules import SpatialRescaler
from model.BrownianBridge.CT2PETDiffusionModel import CT2PETDiffusionModel


class CT2PETPixelDiffusionModel(CT2PETDiffusionModel):
    def __init__(self, model_config):
        # Skip CT2PETDiffusionModel.__init__ (which builds the VQGAN); go straight to the
        # BrownianBridgeModel, then set up the pixel-space conditioning stages.
        BrownianBridgeModel.__init__(self, model_config)

        self.attention_map_train_path = model_config.attention_map_train_path
        self.attention_map_val_path = model_config.attention_map_val_path

        # No VQGAN in pixel space.
        self.vqgan = None

        # Two SpatialRescaler cond-stages, one for the attention map and one for the
        # attenuation map. CondStageParams must carry n_stages=0 so the 64x64 maps keep their
        # resolution (only the 1x1 channel_mapper runs); out_channels sets the context width.
        if self.condition_key == 'SpatialRescaler':
            self.cond_stage_model = SpatialRescaler(**vars(model_config.CondStageParams))
            self.cond_stage_model_1 = SpatialRescaler(**vars(model_config.CondStageParams))
        else:
            raise NotImplementedError(
                'CT2PETPixelDiffusionModel only supports condition_key=SpatialRescaler')

    @torch.no_grad()
    def encode(self, x, cond=True, normalize=None):
        # Identity: the "latent" IS the pixel image in this variant.
        return x

    @torch.no_grad()
    def decode(self, x_latent, cond=True, normalize=None):
        return x_latent

    @torch.no_grad()
    def sample_vqgan(self, x):
        # No autoencoder to reconstruct through; return the input unchanged.
        return x
