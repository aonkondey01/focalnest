"""Maps of one sample: cells coloured by type, nests outlined."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull, Delaunay
from sklearn.neighbors import NearestNeighbors

PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#4a3aa7']
OTHER, INK = '#bdbcb6', '#0b0b0b'


def _alpha_edges(pts, alpha):
    if len(pts) < 4: return None
    try: tri = Delaunay(pts)
    except Exception: return None
    P = pts[tri.simplices]
    ab = np.linalg.norm(P[:, 0] - P[:, 1], axis=1); bc = np.linalg.norm(P[:, 1] - P[:, 2], axis=1)
    ca = np.linalg.norm(P[:, 2] - P[:, 0], axis=1); s = (ab + bc + ca) / 2
    area = np.sqrt(np.maximum(s * (s - ab) * (s - bc) * (s - ca), 1e-12))
    good = tri.simplices[(ab * bc * ca / (4 * area)) < alpha]
    if len(good) == 0: return None
    e = np.sort(np.vstack([good[:, [0, 1]], good[:, [1, 2]], good[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True); b = u[cnt == 1]
    return [(pts[i], pts[j]) for i, j in b] if len(b) else None


def outline(pts, alpha_mult=4.0):
    """Concave outline (alpha shape, alpha = alpha_mult x median spacing); convex hull as fallback."""
    if len(pts) >= 4:
        d, _ = NearestNeighbors(n_neighbors=2).fit(pts).kneighbors(pts)
        seg = _alpha_edges(pts, alpha_mult * float(np.median(d[:, 1])))
        if seg is not None: return seg
    if len(pts) >= 3:
        try:
            v = pts[ConvexHull(pts).vertices]; return [(v[i], v[(i + 1) % len(v)]) for i in range(len(v))]
        except Exception: pass
    return []


def plot_sample(cells, sample_id, channels, out_png, x='x', y='y', sample='sample', cell_type='cell_type',
                niches=None, highlight=None, fig_in=10.0, title=None):
    """Cells of one sample: channel cell types coloured, everything else grey; nests outlined.

    niches    : iterable of niche_ids to outline (default: every nest in the sample)
    highlight : extra non-channel cell types to colour, e.g. ['Plasma']
    """
    d = cells[cells[sample].astype(str) == str(sample_id)] if sample in cells.columns else cells
    X, Y = d[x].to_numpy(float), d[y].to_numpy(float)
    xr, yr = np.ptp(X), np.ptp(Y)
    occ = len(set(zip((X // 25).astype(np.int64), (Y // 25).astype(np.int64)))) * 625.0   # occupied tissue area
    um_per_cell = np.sqrt(occ / max(len(d), 1)); pt_per_um = fig_in * 0.92 * 72 / max(xr, yr)
    s0 = float(np.clip((1.6 * um_per_cell * pt_per_um) ** 2, 0.05, 40))                 # dots scale with density
    coloured = list(channels) + list(highlight or [])
    colour = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(coloured)}
    fig, ax = plt.subplots(figsize=(fig_in, fig_in * max(yr, 1) / max(xr, 1) + 0.6))
    lab = d[cell_type].astype(str).to_numpy()
    rest = ~np.isin(lab, coloured)
    ax.scatter(X[rest], Y[rest], s=s0, c=OTHER, alpha=0.5, linewidths=0, marker='.', rasterized=True, zorder=1)
    for z, c in enumerate(coloured[::-1]):
        m = lab == c
        ax.scatter(X[m], Y[m], s=s0 * (1.5 if c in channels else 1.0), c=colour[c], alpha=0.95, linewidths=0,
                   marker='.', rasterized=True, zorder=2 + z)
    ids = sorted(set(d.loc[d['niche_id'] >= 0, 'niche_id'])) if niches is None else list(niches)
    for n in ids:
        seg = outline(d.loc[d['niche_id'] == n, [x, y]].to_numpy(float))
        if seg:
            ax.add_collection(LineCollection(seg, colors='white', linewidths=3.0, zorder=10))
            ax.add_collection(LineCollection(seg, colors=INK, linewidths=1.3, zorder=11))
    ax.set_aspect('equal'); ax.invert_yaxis(); ax.axis('off')
    ax.set_title(title or str(sample_id), loc='left', fontsize=13, color=INK)
    h = [Line2D([0], [0], color=INK, lw=2, label='nest')]
    h += [Line2D([0], [0], marker='o', ls='', mfc=colour[c], mec='none', ms=8, label=c) for c in coloured]
    h += [Line2D([0], [0], marker='o', ls='', mfc=OTHER, mec='none', ms=8, label='other cells')]
    ax.legend(handles=h, loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=10, labelcolor=INK)
    fig.savefig(out_png, dpi=200, bbox_inches='tight'); plt.close(fig)
