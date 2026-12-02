"""Composition summary of each nest and an optional composition cut."""
import numpy as np
import pandas as pd


def nest_composition(cells, cell_type='cell_type', niche='niche_id', sample='sample'):
    """One row per nest: sample, n_cells, and the count + fraction of every cell type inside it."""
    d = cells[cells[niche] >= 0]
    counts = pd.crosstab(d[niche], d[cell_type].astype(str))
    out = pd.DataFrame({'sample': d.groupby(niche)[sample].first() if sample in d.columns else 'all',
                        'n_cells': counts.sum(axis=1)})
    for ct in counts.columns:
        out[f'n_{ct}'] = counts[ct]
        out[f'frac_{ct}'] = counts[ct] / out['n_cells']
    out.index.name = niche
    return out


def composition_cut(comp, max_frac=None, min_frac=None):
    """Boolean Series: which nests pass.

    max_frac : {cell type: f}            keep only nests where that cell type is < f of the nest
               e.g. {'Plasma': 0.5}      (the dominant background must not be the majority)
    min_frac : {(cell type, ...): f}     keep only nests where those cell types together are > f
               e.g. {('Macrophage', 'T_cell'): 0.25}
    Cell types absent from a nest count as 0.
    """
    keep = pd.Series(True, index=comp.index)
    count = lambda c: comp[f'n_{c}'] if f'n_{c}' in comp else 0
    for ct, f in (max_frac or {}).items():
        keep &= count(ct) / comp['n_cells'] < f
    for cts, f in (min_frac or {}).items():
        cts = (cts,) if isinstance(cts, str) else cts
        keep &= sum(count(c) for c in cts) / comp['n_cells'] > f     # sum counts first: exact at the boundary
    return keep
