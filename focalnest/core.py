"""Detect focal nests of selected cell lineages in spatial single-cell data.

A nest is a connected patch of cells whose neighbourhoods are rich in one lineage
("channel", e.g. macrophages or T cells). For every channel, on every sample:

1. Neighbourhood: each cell's k nearest neighbours; n = how many belong to the channel.
2. Contrast: the channel's share among the k neighbours is compared with its share in the
   wider surroundings (a Gaussian-smoothed map at ``ring_um``):
   z = (f_local - f_ring) / sqrt(f_ring (1 - f_ring) / k).
3. Each cell is assigned to the channel with the largest local share (ties -> first channel).
4. Bars, per sample: grow bar = max(ceil(grow_frac * k), binom.ppf(q_grow, k, p_sample) + 1),
   core bar = max(ceil(core_frac * k), binom.ppf(q_core, k, p_sample) + 1), where p_sample is
   the channel's share of all cells in that sample. The fixed part protects rare lineages, the
   background part stops growth flooding samples where the lineage is common (e.g. T cells in
   lymph nodes).
5. Core cells (z >= z_core and n >= core bar) start nests; grow cells (n >= grow bar) extend them.
6. Grow cells are linked with a density-adaptive mutual radius; each connected component is a
   candidate. A candidate is kept if it has >= 1 core cell, >= min_cells cells and
   >= min_mass cells of the channel. Candidates almost entirely inside a larger one are merged.

Members of a nest can be any cell type (membership depends on the neighbourhood, not the label).
"""
import warnings
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull
from scipy.stats import binom
from sklearn.neighbors import KDTree, NearestNeighbors


@dataclass
class Params:
    """All tunable settings. Defaults are the values used for the myeloma immune-nest analysis."""
    # neighbourhood and contrast
    k: int = 20                      # nearest neighbours per cell (self excluded)
    ring_um: float = 120.0           # Gaussian sigma (um) of the surroundings used for the contrast test
    grid_um: float = 50.0            # bin size (um) of the grid the surroundings are computed on
    z_core: float = 4.0              # contrast needed to start a nest
    # count bars (fraction of the k neighbours, and per-sample background quantile)
    core_frac: float = 0.30          # fixed core bar: ceil(core_frac * k) channel neighbours
    grow_frac: float = 0.18          # fixed grow bar: ceil(grow_frac * k) channel neighbours
    q_core: float = 0.999            # core bar must also beat this quantile of the sample's random-placement background
    q_grow: float = 0.99             # same, for the grow bar
    # keeping a candidate (the per-channel minimum channel-cell count is set with the channels)
    min_cells: int = 50              # minimum cells in a nest
    nest_contain_frac: float = 0.98  # merge a nest into a larger one if this share of its cells lies inside the larger one's convex hull
    # linking grow cells into candidates
    link_mode: str = 'mutual'        # 'mutual' (both cells within each other's radius), 'union' (either), or 'knn'
    link_mult: float = 2.0           # radius = link_mult x distance to the link_s-th nearest grow cell
    link_s: int = 3
    link_cap_mult: float = 1.3       # radius capped at link_cap_mult x the median radius
    link_floor_mult: float = 1.0     # radius at least link_floor_mult x the median nearest-grow-cell distance
    link_k: int = 8                  # neighbours used when link_mode == 'knn'
    percolation_warn_frac: float = 0.6  # warn if one candidate holds more than this share of a sample's grow cells

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- building blocks
def knn_index(xy, k):
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="kd_tree", n_jobs=-1).fit(xy)
    _, idx = nn.kneighbors(xy)
    return idx[:, 1:]


def ring_fraction(xy, is_L, grid_um, ring_um):
    """Share of the lineage in each cell's surroundings: 2-D histograms on a grid_um grid,
    blurred with a Gaussian of sigma ring_um, lineage / all cells, read back at each cell."""
    x0, y0 = xy[:, 0].min(), xy[:, 1].min()
    gx = np.minimum(((xy[:, 0] - x0) / grid_um).astype(np.int64), 10**7)
    gy = np.minimum(((xy[:, 1] - y0) / grid_um).astype(np.int64), 10**7)
    nx, ny = int(gx.max()) + 1, int(gy.max()) + 1
    Hall = np.zeros((nx, ny), np.float64); HL = np.zeros((nx, ny), np.float64)
    np.add.at(Hall, (gx, gy), 1.0)
    np.add.at(HL, (gx, gy), is_L.astype(np.float64))
    sigma = max(ring_um / grid_um, 0.5)
    Hall_s = gaussian_filter(Hall, sigma, mode='constant')
    HL_s = gaussian_filter(HL, sigma, mode='constant')
    fring = (HL_s / (Hall_s + 1e-9))[gx, gy].astype(np.float32)
    return np.clip(fring, 0.0, 1.0)


def contrast_z(f_local, f_ring, k):
    p = np.clip(f_ring, 1e-3, 1 - 1e-3)
    se = np.sqrt(p * (1 - p) / k)
    return (f_local - f_ring) / se


def count_bars(p_sample, prm):
    """(grow bar, core bar) in neighbour counts for a channel with share p_sample in the sample."""
    g_fix, c_fix = int(np.ceil(prm.grow_frac * prm.k - 1e-9)), int(np.ceil(prm.core_frac * prm.k - 1e-9))
    g_bg = int(binom.ppf(prm.q_grow, prm.k, p_sample)) + 1
    c_bg = int(binom.ppf(prm.q_core, prm.k, p_sample)) + 1
    return max(g_fix, g_bg), max(c_fix, c_bg), dict(grow_fixed=g_fix, grow_background=g_bg,
                                                    core_fixed=c_fix, core_background=c_bg)


def link_components(sxy, prm):
    """Density-adaptive linking of grow cells -> (n_components, component label per cell)."""
    n_s = sxy.shape[0]
    if n_s == 0: return 0, np.array([], np.int32)
    if n_s == 1: return 1, np.zeros(1, np.int32)
    tree = KDTree(sxy)
    dS, _ = tree.query(sxy, k=min(prm.link_s + 1, n_s))
    r_i = prm.link_mult * dS[:, -1].astype(np.float64)
    r_floor = prm.link_floor_mult * float(np.median(dS[:, 1]))
    r_cap = prm.link_cap_mult * float(np.median(r_i))
    if r_cap < r_floor: r_cap = r_floor
    r_i = np.clip(r_i, r_floor, r_cap)
    if prm.link_mode == 'knn':
        _, iK = tree.query(sxy, k=min(prm.link_k + 1, n_s))
        rows = np.repeat(np.arange(n_s), iK.shape[1] - 1); cols = iK[:, 1:].ravel()
        A = coo_matrix((np.ones(cols.size), (rows, cols)), shape=(n_s, n_s)).tocsr()
        A = A.minimum(A.T)
    else:
        ind = tree.query_radius(sxy, r=r_i)
        lens = np.fromiter((len(x) for x in ind), int, n_s)
        rows = np.repeat(np.arange(n_s), lens)
        cols = np.concatenate(ind)
        A = coo_matrix((np.ones(cols.size), (rows, cols)), shape=(n_s, n_s)).tocsr()
        A = A.minimum(A.T) if prm.link_mode == 'mutual' else A.maximum(A.T)
    ncomp, cl = connected_components(A, directed=False)
    return ncomp, cl.astype(np.int32)


def merge_nested(xy, loc, n_labels, contain_frac):
    """Merge a nest into the smallest larger nest whose convex hull contains >= contain_frac of its cells."""
    if n_labels <= 1: return loc, n_labels
    members = [np.flatnonzero(loc == i) for i in range(n_labels)]
    hulls, areas = {}, {}
    for i, idx in enumerate(members):
        pts = xy[idx]
        if len(pts) >= 3:
            try:
                h = ConvexHull(pts); areas[i] = h.volume; hulls[i] = MplPath(pts[h.vertices])
            except Exception:
                pass
    parent = list(range(n_labels))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for i in sorted(range(n_labels), key=lambda i: areas.get(i, np.inf)):
        pts_i = xy[members[i]]
        if len(pts_i) == 0: continue
        best_j, best_area = None, np.inf
        for j in hulls:
            if j == i or areas[j] <= areas.get(i, -1): continue
            if hulls[j].contains_points(pts_i).mean() >= contain_frac and areas[j] < best_area:
                best_j, best_area = j, areas[j]
        if best_j is not None: parent[find(i)] = find(best_j)
    roots = np.array([find(i) for i in range(n_labels)])
    uniq = sorted(set(roots.tolist())); remap = {r: k for k, r in enumerate(uniq)}
    new_loc = loc.copy()
    for i in range(n_labels): new_loc[loc == i] = remap[roots[i]]
    return new_loc, len(uniq)


# ---------------------------------------------------------------- main entry point
def detect_nests(cells, channels, params=None, x='x', y='y', sample='sample', cell_type='cell_type',
                 verbose=True):
    """Find nests.

    cells     : DataFrame, one row per cell, with x / y coordinates (um), a sample column and a
                cell-type column. Cell types listed in `channels` are the lineages nests are built
                for; all other cell types are background.
    channels  : dict {cell type: minimum number of that cell type in a nest}, e.g.
                {'Macrophage': 30, 'T_cell': 50}. Order matters only for ties in step 3.
    params    : Params (defaults if None).
    Returns (cells_out, nests, bars):
      cells_out : copy of `cells` + niche_id (-1 = no nest), niche_channel, is_core
      nests     : one row per nest: niche_id, sample, channel, n_cells, n_<channel cell type>
      bars      : the grow / core bars used per sample x channel
    """
    prm = params or Params()
    chans = list(channels)
    if sample not in cells.columns:
        cells = cells.assign(**{sample: 'all'})
    XY = cells[[x, y]].to_numpy(np.float64)
    lab = cells[cell_type].astype(str).to_numpy()
    smp = cells[sample].astype(str).to_numpy()
    nid = np.full(len(cells), -1, np.int64); is_core = np.zeros(len(cells), bool)
    rows_nest, rows_bar = [], []
    offset = 0
    for s in sorted(pd.unique(smp)):
        m = smp == s; xy = XY[m]; ls = lab[m]
        if m.sum() <= prm.k:
            warnings.warn(f"sample {s}: {m.sum()} cells <= k, skipped"); continue
        idx = knn_index(xy, prm.k)
        code = {c: i for i, c in enumerate(chans)}                          # channels -> 0..C-1, rest -> -1
        lc = np.array([code.get(v, -1) for v in ls], np.int32)
        nb = lc[idx]                                                         # integer labels of the k neighbours
        frac = {c: (nb == code[c]).mean(axis=1).astype(np.float32) for c in chans}
        del nb
        dom = np.argmax(np.vstack([frac[c] for c in chans]), axis=0)        # ties -> first channel
        slide_nid = np.full(m.sum(), -1, np.int64); slide_core = np.zeros(m.sum(), bool)
        msg = []
        for ci, c in enumerate(chans):
            isL = ls == c
            z = contrast_z(frac[c], ring_fraction(xy, isL, prm.grid_um, prm.ring_um), prm.k)
            n = np.rint(frac[c] * prm.k)
            p_s = float(isL.mean())
            g_bar, c_bar, parts = count_bars(p_s, prm)
            rows_bar.append(dict(sample=s, channel=c, share_of_cells=round(p_s, 4), grow_bar=g_bar,
                                 core_bar=c_bar, k=prm.k, **parts))
            core = (z >= prm.z_core) & (n >= c_bar) & (dom == ci)
            grow = (n >= g_bar) & (dom == ci)
            slide_core |= core
            sidx = np.flatnonzero(grow)
            nk = 0
            if sidx.size:
                ncomp, cl = link_components(xy[sidx], prm)
                size = np.bincount(cl, minlength=ncomp)
                if size.max() / sidx.size > prm.percolation_warn_frac and size.max() >= prm.min_cells:
                    warnings.warn(f"sample {s}, {c}: one candidate holds {size.max()}/{sidx.size} grow cells "
                                  "(growth may be percolating; consider raising q_grow or grow_frac)")
                mass = np.zeros(ncomp); np.add.at(mass, cl, isL[sidx].astype(float))
                ncore = np.zeros(ncomp); np.add.at(ncore, cl, core[sidx].astype(float))
                keep = np.flatnonzero((size >= prm.min_cells) & (mass >= channels[c]) & (ncore >= 1))
                remap = np.full(ncomp, -1, np.int32); remap[keep] = np.arange(keep.size)
                loc = np.full(m.sum(), -1, np.int32); loc[sidx] = remap[cl]
                loc, nk = merge_nested(xy, loc, int(keep.size), prm.nest_contain_frac)
                gm = loc >= 0
                slide_nid[gm] = loc[gm].astype(np.int64) + offset
                for j in range(nk):
                    mj = loc == j
                    rows_nest.append(dict(niche_id=offset + j, sample=s, channel=c, n_cells=int(mj.sum()),
                                          n_channel_cells=int((mj & isL).sum())))
            offset += nk
            msg.append(f"{c} {nk}")
        nid[m] = slide_nid; is_core[m] = slide_core
        if verbose: print(f"{s}: " + ", ".join(msg) + " nests", flush=True)
    out = cells.copy()
    out['niche_id'] = nid
    ch_of = {r['niche_id']: r['channel'] for r in rows_nest}
    out['niche_channel'] = pd.Series(nid, index=out.index).map(ch_of).fillna('')
    out['is_core'] = is_core
    nests = pd.DataFrame(rows_nest, columns=['niche_id', 'sample', 'channel', 'n_cells', 'n_channel_cells'])
    return out, nests, pd.DataFrame(rows_bar)
