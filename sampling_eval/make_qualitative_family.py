"""
Family-grouped qualitative comparison for the appendix (2x2x2 design). Two big figures, one per
generative family, with each architecture's PIXEL and LATENT variant placed side by side so the
representation (space) effect is visible along each row:

  diffusion: CT | Concat-diff pixel | Concat-diff latent | CPDM pixel | CPDM latent | Ground truth
  flow:      CT | Concat-flow pixel | Concat-flow latent | PMRF pixel | PMRF latent | Ground truth

Rows are the highest GT-lesion-fraction test slices (SUV>2.5), spread across patients. PET columns
use a per-row `hot` colormap stretched to the 99.5th percentile of that slice's GT, applied
identically to every column in the row so they are visually comparable. Reads the shared [0,1]
pred dumps in results/eval/<key>/pred. Writes thesis/figures/qualitative_{diffusion,flow}.png.
"""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import glob
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CT_DIR = 'data/processed_fullbody/test/CT'
GT_DIR = 'results/eval/pm_pix/gt'
SUV_MAX = 32.0
N_ROWS = 4

FAMILIES = {
    'diffusion': ('thesis/figures/qualitative_diffusion.png', [
        ('Concat-diff\n(pixel)',  'results/eval/concatdiff_pix/pred'),
        ('Concat-diff\n(latent)', 'results/eval/concatdiff_lat/pred'),
        ('CPDM\n(pixel)',         'results/eval/cpdm_pix/pred'),
        ('CPDM\n(latent)',        'results/eval/cpdm_lat/pred'),
    ]),
    'flow': ('thesis/figures/qualitative_flow.png', [
        ('Concat-flow\n(pixel)',  'results/eval/cflow_pix/pred'),
        ('Concat-flow\n(latent)', 'results/eval/cflow_lat/pred'),
        ('PMRF\n(pixel)',         'results/eval/pmrf_pix/pred'),
        ('PMRF\n(latent)',        'results/eval/pmrf_lat/pred'),
    ]),
}


def load01(p):
    return np.clip(np.load(p).astype(np.float32).squeeze(), 0, 1)


def patient(nm):
    m = nm.split('_')
    return '_'.join(m[:2]) if len(m) >= 2 else nm


def pick_spread(cands, k):
    """k names, round-robin across patients so no single patient dominates."""
    by_pat = {}
    for nm in cands:
        by_pat.setdefault(patient(nm), []).append(nm)
    order = sorted(by_pat, key=lambda p: -len(by_pat[p]))
    out = []
    while len(out) < k and any(by_pat[p] for p in order):
        for p in order:
            if by_pat[p]:
                out.append(by_pat[p].pop(0))
                if len(out) == k:
                    break
    return out


def shared_rows(all_dirs):
    """One row set for BOTH family figures, so Figs 8 and 9 show identical slices and can be
    compared across families. Slices common to CT, GT, and every model of every family; the
    N_ROWS highest GT-lesion-fraction, spread across patients."""
    names = set(os.path.basename(f) for f in glob.glob(os.path.join(GT_DIR, '*.npy')))
    names &= set(os.path.basename(f) for f in glob.glob(os.path.join(CT_DIR, '*.npy')))
    for d in all_dirs:
        names &= set(os.path.basename(f) for f in glob.glob(os.path.join(d, '*.npy')))
    names = sorted(names)
    if not names:
        raise SystemExit('no common slices across all models')
    frac = [(nm, float((load01(os.path.join(GT_DIR, nm)) * SUV_MAX > 2.5).mean())) for nm in names]
    frac.sort(key=lambda x: x[1], reverse=True)
    return pick_spread([nm for nm, _ in frac], N_ROWS)


def render(models, out, rows):
    cols = ['CT'] + [lbl for lbl, _ in models] + ['Ground\ntruth']
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(1.9 * len(cols), 2.0 * len(rows)))
    if len(rows) == 1:
        axes = axes[None, :]
    for r, nm in enumerate(rows):
        ct = np.load(os.path.join(CT_DIR, nm)).astype(np.float32).squeeze()
        ct01 = (np.clip(ct, -1, 1) + 1) / 2
        gt = load01(os.path.join(GT_DIR, nm))
        vmax = max(float(np.percentile(gt, 99.5)), 0.12)
        imgs = [ct01] + [load01(os.path.join(d, nm)) for _, d in models] + [gt]
        for c, img in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(img, cmap='gray' if c == 0 else 'hot',
                      vmin=0, vmax=1 if c == 0 else vmax)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
        axes[r, 0].set_ylabel(f'slice {r + 1}', fontsize=8)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {out}  ({len(rows)} slices x {len(cols)} cols)')


def main():
    all_dirs = [d for _out, models in FAMILIES.values() for _lbl, d in models]
    rows = shared_rows(all_dirs)
    print('shared rows:', [patient(n) for n in rows])
    for fam, (out, models) in FAMILIES.items():
        render(models, out, rows)


if __name__ == '__main__':
    main()
