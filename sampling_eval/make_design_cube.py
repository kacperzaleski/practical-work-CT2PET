"""
The 2x2x2 design cube: the three binary design axes (family x conditioning x space) are the cube's
three spatial axes, so the eight model instances sit at the eight vertices. Two cubes are drawn side
by side, vertices coloured by a headline metric: KID (perception) and lesion SSIM (distortion). A
colour gradient aligned with one face means that axis carries the dominant effect on that metric.

Reads results/eval/metrics_2x2x2.json. Writes thesis/figures/design_cube.png.
"""
import sys as _sys, pathlib as _pathlib
_sys.path.insert(0, str(_pathlib.Path(__file__).resolve().parent.parent))
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

JSON = 'results/eval/metrics_2x2x2.json'
OUT = 'thesis/figures/design_cube.png'

# axis codes: family diffusion=0 / flow=1 ; conditioning native=0 / concat=1 ; space latent=0 / pixel=1
FAM = {'diffusion': 0, 'flow': 1}
CON = {'bridge': 0, 'pm-init': 0, 'concat': 1}
SPC = {'latent': 0, 'pixel': 1}
SHORT = {'cpdm_lat': 'CPDM', 'cpdm_pix': 'CPDM', 'concatdiff_lat': 'C-diff', 'concatdiff_pix': 'C-diff',
         'pmrf_lat': 'PMRF', 'pmrf_pix': 'PMRF', 'cflow_lat': 'C-flow', 'cflow_pix': 'C-flow'}


def cube_edges(ax):
    for s in (0, 1):
        for a, b in [((0, 0, s), (1, 0, s)), ((0, 1, s), (1, 1, s)),
                     ((0, 0, s), (0, 1, s)), ((1, 0, s), (1, 1, s))]:
            ax.plot(*zip(a, b), color='0.7', lw=0.8, zorder=1)
    for x in (0, 1):
        for y in (0, 1):
            ax.plot(*zip((x, y, 0), (x, y, 1)), color='0.7', lw=0.8, zorder=1)


def draw(ax, models, metric, label, cmap, title):
    xs, ys, zs, cs, names = [], [], [], [], []
    for k, m in models.items():
        f = m['factors']
        if f.get('family') == 'anchor':
            continue
        xs.append(FAM[f['family']]); ys.append(CON[f['conditioning']]); zs.append(SPC[f['space']])
        cs.append(metric(m)); names.append(SHORT[k])
    cube_edges(ax)
    p = ax.scatter(xs, ys, zs, c=cs, cmap=cmap, s=260, edgecolors='k', linewidths=0.6,
                   depthshade=False, zorder=3)
    for x, y, z, c, nm in zip(xs, ys, zs, cs, names):
        ax.text(x, y, z + 0.06, f'{nm}\n{c:.2f}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['diffusion', 'flow'], fontsize=8)
    ax.set_yticks([0, 1]); ax.set_yticklabels(['native', 'concat'], fontsize=8)
    ax.set_zticks([0, 1]); ax.set_zticklabels(['latent', 'pixel'], fontsize=8)
    ax.set_xlabel('family', fontsize=9); ax.set_ylabel('conditioning', fontsize=9)
    ax.set_zlabel('space', fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.view_init(elev=22, azim=-58)
    fig = ax.get_figure()
    cb = fig.colorbar(p, ax=ax, shrink=0.55, pad=0.10)
    cb.set_label(label, fontsize=8); cb.ax.tick_params(labelsize=7)


def main():
    models = json.load(open(JSON))['models']
    fig = plt.figure(figsize=(13, 5.6))
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    draw(ax1, models, lambda m: m['kid_x1e3'][0], r'KID $\times10^{3}$ (lower=better)',
         'viridis_r', 'Perception (KID)')
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    draw(ax2, models, lambda m: m['tiers']['lesion']['ssim'][0], 'lesion SSIM (higher=better)',
         'viridis', 'Distortion (lesion SSIM)')
    fig.suptitle('The 2$\\times$2$\\times$2 design cube: eight models at the vertices of '
                 'family $\\times$ conditioning $\\times$ space', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    os.makedirs('thesis/figures', exist_ok=True)
    fig.savefig(OUT, dpi=130, bbox_inches='tight')
    print('wrote', OUT)


if __name__ == '__main__':
    main()
