"""Latent -> pixel slopegraphs: the representation (space) effect per architecture, one panel per
metric. Each line goes from the latent value to the pixel value of one architecture, so the slope
direction and size are the space effect. Panels: global SSIM, active SSIM, lesion SSIM (higher
better) and KID (lower better). Reads results/eval/metrics_2x2x2.json; writes
thesis/figures/space_slopes.png.
"""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

JSON = 'results/eval/metrics_2x2x2.json'
OUT = 'thesis/figures/space_slopes.png'
ARCH = {'cpdm': ('#d62728', 'CPDM'), 'concatdiff': ('#ff7f0e', 'Concat-diff'),
        'cflow': ('#1f77b4', 'Concat-flow'), 'pmrf': ('#2ca02c', 'PMRF')}
PANELS = [('global SSIM', lambda m: m['tiers']['global']['ssim'][0], 'higher = better'),
          ('active SSIM', lambda m: m['tiers']['active']['ssim'][0], 'higher = better'),
          ('lesion SSIM', lambda m: m['tiers']['lesion']['ssim'][0], 'higher = better'),
          (r'KID $\times10^{3}$', lambda m: m['kid_x1e3'][0], 'lower = better')]


def arch_of(k):
    for a in ('concatdiff', 'cpdm', 'cflow', 'pmrf'):
        if k.startswith(a):
            return a
    return None


def main():
    models = json.load(open(JSON))['models']
    by = {}
    for k, m in models.items():
        a = arch_of(k)
        if a is None:
            continue
        by.setdefault(a, {})[m['factors']['space']] = m

    fig, axes = plt.subplots(1, len(PANELS), figsize=(3.2 * len(PANELS), 4.2))
    for ax, (title, fn, sub) in zip(axes, PANELS):
        for a, (col, lbl) in ARCH.items():
            if 'latent' in by.get(a, {}) and 'pixel' in by[a]:
                yl, yp = fn(by[a]['latent']), fn(by[a]['pixel'])
                ax.plot([0, 1], [yl, yp], '-o', color=col, ms=6, lw=1.6, label=lbl)
        ax.set_xlim(-0.25, 1.25); ax.set_xticks([0, 1]); ax.set_xticklabels(['latent', 'pixel'])
        ax.set_title(f'{title}\n({sub})', fontsize=10); ax.grid(alpha=0.3, axis='y')
    axes[0].set_ylabel('metric value', fontsize=10)
    axes[-1].legend(fontsize=8, frameon=False, loc='best')
    fig.suptitle('Representation effect: latent $\\to$ pixel, per architecture', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs('thesis/figures', exist_ok=True)
    fig.savefig(OUT, dpi=130, bbox_inches='tight')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
