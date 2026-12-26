"""Methods figure: the per-volume background-removal crop (contribution #3), before vs after.

Loads one raw autoPET CT volume, picks a representative foreground slice, and shows the full
field-of-view slice with the body bounding box, then the cropped-and-resized 64x64 result the
models actually see. The in-frame body-tissue fraction is computed for both and annotated, making
the ~8% -> ~25% claim concrete. Writes thesis/figures/crop_before_after.png.
"""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import glob
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from skimage.transform import resize

from training.preprocess_autopet import (load_nifti_volume, normalize_ct, is_foreground,
                                         compute_body_bbox, crop_to_square)

OUT = 'thesis/figures/crop_before_after.png'
BODY_HU = -500.0


def main():
    ct_files = sorted(glob.glob('data/raw/autoPET/imagesTr/*_0000.nii.gz'))
    vol = load_nifti_volume(ct_files[0])  # raw HU, (H, W, Z)
    # kept (foreground) slices
    kept = [i for i in range(vol.shape[2]) if is_foreground(vol[:, :, i], BODY_HU)]
    bbox = compute_body_bbox(vol, kept, BODY_HU)          # union box over the volume
    i = kept[int(0.55 * len(kept))]                       # a representative mid slice
    raw = vol[:, :, i]

    before = normalize_ct(raw)                            # full FOV, [-1, 1]
    crop = crop_to_square(normalize_ct(raw), bbox, pad_value=-1.0)
    after = resize(crop, (64, 64), order=1, preserve_range=True, anti_aliasing=True)

    frac_before = float((raw > BODY_HU).mean())
    rmin, rmax, cmin, cmax = bbox
    frac_after = float((raw[rmin:rmax + 1, cmin:cmax + 1] > BODY_HU).mean())

    disp = lambda a: np.rot90(a)                          # radiological display orientation
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 4.4))
    ax[0].imshow(disp(before), cmap='gray', vmin=-1, vmax=1)
    H = before.shape[0]
    # bbox rectangle in the rotated frame: rot90 maps (r,c)->(c, H-1-r)
    ax[0].add_patch(Rectangle((rmin, H - 1 - cmax), rmax - rmin, cmax - cmin,
                              fill=False, edgecolor='#e41a1c', lw=1.8))
    ax[0].set_title(f'Before: full field of view\nbody-tissue fraction ~{frac_before*100:.0f}%',
                    fontsize=10)
    ax[1].imshow(disp(after), cmap='gray', vmin=-1, vmax=1)
    ax[1].set_title(f'After: body-box crop, resized to $64^2$\nbody-tissue fraction ~{frac_after*100:.0f}%',
                    fontsize=10)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    os.makedirs('thesis/figures', exist_ok=True)
    fig.savefig(OUT, dpi=130, bbox_inches='tight')
    print(f'wrote {OUT}  (before {frac_before*100:.1f}%  after {frac_after*100:.1f}%)')


if __name__ == '__main__':
    main()
