"""
Concatenation-conditioned latent diffusion — Diffusion 2 of the 2x2 comparison.

A standard eps-prediction DDPM in the frozen VQGAN latent CPDM uses, conditioned
by concatenating the CT latent to the noisy PET latent (the OpenAI UNetModel does
the concat internally via condition_key='concat'). This is the plain-conditional-
diffusion contrast to CPDM (Brownian-bridge + attention/attenuation), latent fixed.

  python train_concat_diffusion.py --config config/ConcatDiff-autoPET-fb64.yaml \
      --data-root data/processed_fullbody --batch-size 8

Checkpoints land in checkpoints/ConcatDiff/. Sample + evaluate with
sample_concat_diffusion.py (dumps [0,1] .npy for eval_masked.py).
"""

import sys as _sys, pathlib as _pathlib  # repo-root bootstrap (script moved into a subfolder)
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import argparse
import os
import time

import torch
import pytorch_lightning as pl

from model.VQGAN.vqgan import VQModel
from model.BrownianBridge.base.modules.diffusionmodules.openaimodel import UNetModel
from model.ConcatDiff.ddpm import GaussianDiffusion
from utils import dict2namespace
import pmrf_common as C


class ConcatDiffusionModule(pl.LightningModule):
    def __init__(self, vqgan_params, unet_params, diff_params, lr=5e-4,
                 max_epochs=100, print_every=20, pixel=False):
        super().__init__()
        self.save_hyperparameters()
        # pixel=True is the pixel-space cell of the ablation: the DDPM runs directly on the
        # 1x64x64 images with the CT image concatenated (no VQGAN, no latent scaling). The
        # GaussianDiffusion and UNetModel code are shape/channel-agnostic, so only encode/decode
        # and _latents change (config sets in_channels=2, out_channels=1, image_size=64).
        self.pixel = pixel
        if not pixel:
            # Frozen VQGAN (loads its own ckpt via VQModel.__init__ -> init_from_ckpt).
            self.vqgan = VQModel(**vars(dict2namespace(vqgan_params))).eval()
            for p in self.vqgan.parameters():
                p.requires_grad_(False)
        else:
            self.vqgan = None
        self.unet = UNetModel(**unet_params)
        self.diffusion = GaussianDiffusion(
            num_timesteps=diff_params['num_timesteps'],
            beta_start=diff_params['beta_start'],
            beta_end=diff_params['beta_end'])
        self.sample_step = int(diff_params.get('sample_step', 200))
        self.lr = lr
        self.max_epochs = max_epochs
        self.print_every = print_every
        # LDM-style latent scaling: set on the first training batch, persisted as a
        # buffer so sampling reuses it. (On resume it reloads; recompute is skipped.)
        self.register_buffer('scale_factor', torch.tensor(1.0))
        # Pixel space needs full standardisation (centre + unit variance), not just 1/std. PET is
        # ~98% background, so its pixel mean is far from zero (~-0.98) and its std is tiny (~0.06);
        # a standard eps-DDPM noise schedule assumes ~unit-variance, zero-mean data, so the raw
        # pixels must be standardised (x0 and the CT condition separately) or the reverse process
        # diverges. The VQGAN supplies this implicitly in latent space; here it is made explicit.
        self.register_buffer('x0_mean', torch.tensor(0.0))
        self.register_buffer('x0_std', torch.tensor(1.0))
        self.register_buffer('cond_mean', torch.tensor(0.0))
        self.register_buffer('cond_std', torch.tensor(1.0))
        self._scale_set = False
        self._t = time.time()

    # --- VQGAN latent I/O, identical to CT2PETDiffusionModel (no quantize on
    # encode, normalize_latent=False; quantize on decode). ---
    @torch.no_grad()
    def encode(self, x):
        if self.pixel:
            return x
        h = self.vqgan.encoder(x)
        return self.vqgan.quant_conv(h)

    @torch.no_grad()
    def decode(self, latent):
        if self.pixel:
            return latent
        quant, _, _ = self.vqgan.quantize(latent)
        return self.vqgan.decode(quant)

    @staticmethod
    def _unpack(batch):
        (pet, _), (ct, _) = batch
        return ct, pet

    def _latents(self, ct, pet):
        with torch.no_grad():
            x0 = self.encode(pet)
            cond = self.encode(ct)
        if not self._scale_set:
            if self.pixel:
                self.x0_mean.fill_(x0.mean()); self.x0_std.fill_(x0.std().clamp(min=1e-6))
                self.cond_mean.fill_(cond.mean()); self.cond_std.fill_(cond.std().clamp(min=1e-6))
                print(f'[concatdiff-pixel] standardise x0 mean={self.x0_mean.item():.4f} '
                      f'std={self.x0_std.item():.4f}; cond mean={self.cond_mean.item():.4f} '
                      f'std={self.cond_std.item():.4f}', flush=True)
            else:
                self.scale_factor.fill_(1.0 / x0.std().clamp(min=1e-6))
                print(f'[concatdiff] scale_factor = {self.scale_factor.item():.4f}', flush=True)
            self._scale_set = True
        if self.pixel:
            return (x0 - self.x0_mean) / self.x0_std, (cond - self.cond_mean) / self.cond_std
        return x0 * self.scale_factor, cond * self.scale_factor

    @torch.no_grad()
    def cond_input(self, ct):
        """CT image -> conditioning tensor the UNet expects (standardised for pixel, scaled for
        latent). Mirrors the cond branch of _latents so the sampler matches training exactly."""
        cond = self.encode(ct)
        if self.pixel:
            return (cond - self.cond_mean) / self.cond_std
        return cond * self.scale_factor

    @torch.no_grad()
    def to_image(self, sample):
        """Model sample -> [-1,1] PET image (undo x0 standardisation/scaling, then decode)."""
        if self.pixel:
            return sample * self.x0_std + self.x0_mean
        return self.decode(sample / self.scale_factor)

    def training_step(self, batch, batch_idx):
        ct, pet = self._unpack(batch)
        x0, cond = self._latents(ct, pet)
        loss = self.diffusion.p_losses(self.unet, x0, cond)
        self.log('train_loss', loss, on_step=True, on_epoch=True, batch_size=ct.size(0))
        if batch_idx % self.print_every == 0:
            print(f'[cd train] e{self.current_epoch} step {batch_idx:5d} '
                  f'mse={loss.item():.5f} dt={time.time() - self._t:.1f}s', flush=True)
            self._t = time.time()
        return loss

    def validation_step(self, batch, batch_idx):
        ct, pet = self._unpack(batch)
        x0, cond = self._latents(ct, pet)
        loss = self.diffusion.p_losses(self.unet, x0, cond)
        self.log('val_loss', loss, on_epoch=True, sync_dist=True, batch_size=ct.size(0))
        return loss

    def on_validation_epoch_end(self):
        m = {k: float(v) for k, v in self.trainer.callback_metrics.items() if k.startswith('val')}
        print(f'[cd val ] e{self.current_epoch} {m}', flush=True)

    def on_load_checkpoint(self, checkpoint):
        # scale_factor came back via the buffer; don't overwrite it on resume.
        self._scale_set = True

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.unet.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.max_epochs)
        return {'optimizer': opt, 'lr_scheduler': sched}


def main():
    parser = C.add_common_args(argparse.ArgumentParser())
    parser.set_defaults(config='config/ConcatDiff-autoPET-fb64.yaml')
    parser.add_argument('--ckpt-dir', default='checkpoints/ConcatDiff',
                        help='where to write checkpoints (use a fresh dir for the GAN-VQGAN rerun)')
    parser.add_argument('--pixel', action='store_true',
                        help='pixel-space cell of the ablation: run the DDPM directly on 1x64x64 '
                             'images (no VQGAN). Requires a config with UNetParams in=2/out=1/'
                             'image_size=64 (config/ConcatDiff-autoPET-fb64-pixel.yaml).')
    args = parser.parse_args()
    pl.seed_everything(args.seed)

    cfg = C.load_config(args.config)
    train_ds, val_ds = C.build_datasets(cfg, args.data_root, args.max_samples)
    print(f'train: {len(train_ds)}  val: {len(val_ds)}', flush=True)
    train_loader, val_loader = C.build_dataloaders(train_ds, val_ds, args.batch_size, args.num_workers)

    vqgan_params = cfg['model']['VQGAN']['params']
    unet_params = dict(cfg['model']['UNetParams'])
    diff_params = dict(cfg['model']['diffusion'])
    model = ConcatDiffusionModule(vqgan_params, unet_params, diff_params,
                                  lr=args.lr, max_epochs=args.max_epochs,
                                  print_every=args.print_every, pixel=args.pixel)
    n_unet = sum(p.numel() for p in model.unet.parameters())
    print(f'UNet denoiser params: {n_unet / 1e6:.2f}M (lighter than CPDM by design)', flush=True)

    # Pixel: precompute standardisation stats over ~50 batches (first-batch std is far too noisy
    # for background-dominated PET) and freeze them into the buffers before training. Persisted in
    # the checkpoint, so sampling reuses the identical transform.
    if args.pixel:
        n = 0; sx = sx2 = sc = sc2 = 0.0
        for i, ((pet, _), (ct, _)) in enumerate(train_loader):
            n += pet.numel()
            sx += float(pet.sum()); sx2 += float((pet ** 2).sum())
            sc += float(ct.sum());  sc2 += float((ct ** 2).sum())
            if i >= 49:
                break
        xm = sx / n; xs = max((sx2 / n - xm ** 2) ** 0.5, 1e-6)
        cm = sc / n; cs = max((sc2 / n - cm ** 2) ** 0.5, 1e-6)
        model.x0_mean.fill_(xm); model.x0_std.fill_(xs)
        model.cond_mean.fill_(cm); model.cond_std.fill_(cs)
        model._scale_set = True
        print(f'[concatdiff-pixel] standardisation over {n} px: '
              f'x0 mean={xm:.4f} std={xs:.4f}; cond mean={cm:.4f} std={cs:.4f}', flush=True)

    ckpt_dir = args.ckpt_dir
    os.makedirs(ckpt_dir, exist_ok=True)
    logger = C.build_logger(args, cfg, 'CT2PET-ConcatDiff',
                            args.wandb_name or 'ConcatDiff-AutoPET-64-headtorso-cropped',
                            {'unet_params_M': round(n_unet / 1e6, 2), **diff_params,
                             'lr': args.lr, 'batch_size': args.batch_size,
                             'train': len(train_ds), 'val': len(val_ds)})
    trainer, ckpt_cb = C.build_trainer(args, logger, 'val_loss', ckpt_dir, 'cd', 'logs/ConcatDiff')

    print('Starting concat-conditioned diffusion training...', flush=True)
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    print(f'Best ckpt: {ckpt_cb.best_model_path}', flush=True)


if __name__ == '__main__':
    main()
