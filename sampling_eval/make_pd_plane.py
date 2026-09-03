"""The perception-distortion plane: every model as a point, best = bottom-left.

A 2x2 grid so both choices of each axis are shown:
  columns = distortion axis:  (1 - lesion SSIM)   |   global MAE
  rows    = perception axis:   KID (x10^3)         |   FID
Lower is better on every axis, so the ideal corner is bottom-left in all four panels.

The eight 2x2x2 models plus the posterior-mean anchor are read from
results/eval/metrics_2x2x2.json. Colour = architecture; a filled marker is the pixel variant and an
open marker the latent variant, joined by a thin tie-line so the representation (space) effect is
the length and direction of that connector. Writes thesis/figures/pd_plane.png.
"""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

JSON = 'results/eval/metrics_2x2x2.json'
OUT = 'thesis/figures/pd_plane.png'
# architecture -> (colour, display label); key prefix identifies the architecture
ARCH = {'cpdm': ('#d62728', 'CPDM'), 'concatdiff': ('#ff7f0e', 'Concat-diff'),
        'cflow': ('#1f77b4', 'Concat-flow'), 'pmrf': ('#2ca02c', 'PMRF'), 'pm': ('#555555', 'PM anchor')}


def arch_of(key):
    for a in ('concatdiff', 'cpdm', 'cflow', 'pmrf', 'pm'):
        if key.startswith(a):
            return a
    return None


def load():
    models = json.load(open(JSON))['models']
    pts = {}
    for k, m in models.items():
        a = arch_of(k)
        les = m['tiers']['lesion']['ssim']; mae = m['tiers']['global']['mae']
        kid = m['kid_x1e3']; fid = m['fid']
        pts[k] = dict(arch=a, space=m['factors']['space'],
                      les=les, mae=mae, kid=kid, fid=fid)
    return pts


def _x(d, xkind):
    if xkind == 'les':
        pt, lo, hi = d['les']; x = 1 - pt
        return x, np.array([[x - (1 - hi)], [(1 - lo) - x]])
    pt, lo, hi = d['mae']
    return pt, np.array([[pt - lo], [hi - pt]])


def _y(d, ykind):
    if ykind == 'kid':
        pt, lo, hi = d['kid']
        return pt, np.array([[pt - lo], [hi - pt]])
    return d['fid'], None


def draw(ax, pts, xkind, ykind, xlabel, ylabel):
    # tie-lines: connect the two space variants of each architecture
    for a in ('cpdm', 'concatdiff', 'cflow', 'pmrf', 'pm'):
        two = {pts[k]['space']: k for k in pts if pts[k]['arch'] == a}
        if 'latent' in two and 'pixel' in two:
            xl, _ = _x(pts[two['latent']], xkind); yl, _ = _y(pts[two['latent']], ykind)
            xp, _ = _x(pts[two['pixel']], xkind); yp, _ = _y(pts[two['pixel']], ykind)
            ax.plot([xl, xp], [yl, yp], color=ARCH[a][0], lw=0.9, alpha=0.55, zorder=2)
    seen = set()
    for k, d in pts.items():
        x, xe = _x(d, xkind); y, ye = _y(d, ykind)
        col = ARCH[d['arch']][0]
        filled = d['space'] == 'pixel'
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt='o', ms=8,
                    color=col, ecolor=col, elinewidth=1, capsize=2,
                    markerfacecolor=col if filled else 'white', markeredgecolor=col,
                    markeredgewidth=1.3, alpha=0.95, zorder=3,
                    label=ARCH[d['arch']][1] if d['arch'] not in seen else None)
        seen.add(d['arch'])
    ax.set_xlabel(xlabel, fontsize=10); ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(alpha=0.3)
    ax.annotate('better', xy=(0.06, 0.06), xytext=(0.30, 0.30),
                xycoords='axes fraction', textcoords='axes fraction', fontsize=8,
                color='green', arrowprops=dict(arrowstyle='->', color='green', lw=1.2))


def main():
    pts = load()
    fig, ax = plt.subplots(2, 2, figsize=(11, 9))
    draw(ax[0, 0], pts, 'les', 'kid', r'distortion:  $1-$ lesion SSIM', r'perception:  KID $\times10^{3}$')
    draw(ax[0, 1], pts, 'mae', 'kid', 'distortion:  global MAE', r'perception:  KID $\times10^{3}$')
    draw(ax[1, 0], pts, 'les', 'fid', r'distortion:  $1-$ lesion SSIM', 'perception:  FID')
    draw(ax[1, 1], pts, 'mae', 'fid', 'distortion:  global MAE', 'perception:  FID')
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=5, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle('Perception--distortion plane (lower-left is best). Filled = pixel, open = latent; '
                 'tie-line = the space effect.\nError bars = patient-clustered 95% CI; FID point-only.',
                 fontsize=11, y=0.95)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    os.makedirs('thesis/figures', exist_ok=True)
    fig.savefig(OUT, dpi=130, bbox_inches='tight')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
