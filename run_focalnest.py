#!/usr/bin/env python
"""Command-line runner for focalnest. See README.md for a worked example and every parameter."""
import argparse
import json
import os
import sys

import pandas as pd

from focalnest import Params, detect_nests, nest_composition, composition_cut


def parse_args():
    p = argparse.ArgumentParser(description="Find focal nests of chosen cell lineages in spatial single-cell data.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    io = p.add_argument_group('input / output')
    io.add_argument('--input', required=True, help='cells table: .csv / .tsv / .parquet, or .h5ad (reads obs)')
    io.add_argument('--out', required=True, help='output folder')
    io.add_argument('--x', default='x', help='x coordinate column (um)')
    io.add_argument('--y', default='y', help='y coordinate column (um)')
    io.add_argument('--spatial-key', default=None, help='.h5ad only: take x / y from obsm[KEY] columns 0 / 1 instead')
    io.add_argument('--sample', default='sample', help='sample / section column (each is processed separately); '
                                                       'if missing, all cells are one sample')
    io.add_argument('--cell-type', default='cell_type', help='cell-type label column')
    io.add_argument('--plots', action='store_true', help='also write one map per sample')
    lin = p.add_argument_group('lineages')
    lin.add_argument('--group', action='append', default=[], metavar='NAME=label1;label2',
                     help='merge fine labels into one lineage (repeatable); labels not in any group keep their name')
    lin.add_argument('--channel', action='append', required=True, metavar='NAME:MIN_CELLS',
                     help='lineage to build nests for, and the minimum number of that lineage in a nest (repeatable)')
    qc = p.add_argument_group('composition cut (optional)')
    qc.add_argument('--qc-max', action='append', default=[], metavar='NAME=FRAC',
                    help='drop nests where this cell type is >= FRAC of the nest (repeatable)')
    qc.add_argument('--qc-min', action='append', default=[], metavar='NAME+NAME=FRAC',
                    help='drop nests where these cell types together are <= FRAC of the nest (repeatable)')
    d = Params()
    pr = p.add_argument_group('detection parameters (defaults = myeloma immune-nest settings)')
    for name, val in d.to_dict().items():
        kw = dict(default=val, type=type(val))
        if name == 'link_mode': kw['choices'] = ['mutual', 'union', 'knn']
        pr.add_argument('--' + name.replace('_', '-'), dest=name, **kw)
    return p.parse_args()


def load(a):
    ext = os.path.splitext(a.input)[1].lower()
    if ext == '.h5ad':
        import anndata as ad
        h = ad.read_h5ad(a.input, backed='r')
        df = h.obs.copy()
        if a.spatial_key:
            xy = h.obsm[a.spatial_key]
            df[a.x], df[a.y] = xy[:, 0], xy[:, 1]
        return df
    if ext == '.parquet': return pd.read_parquet(a.input)
    return pd.read_csv(a.input, sep='\t' if ext in ('.tsv', '.txt') else ',', index_col=0)


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = load(a)
    for col in (a.x, a.y, a.cell_type):
        if col not in df.columns: sys.exit(f"column '{col}' not found in {a.input}")
    df[a.x] = pd.to_numeric(df[a.x], errors='coerce'); df[a.y] = pd.to_numeric(df[a.y], errors='coerce')
    bad = df[[a.x, a.y]].isna().any(axis=1)
    if bad.any():
        print(f"dropping {int(bad.sum())} cells without coordinates", flush=True); df = df[~bad]
    groups = {}
    for g in a.group:
        name, labels = g.split('=', 1)
        for lab in labels.split(';'): groups[lab.strip()] = name.strip()
    df['lineage'] = df[a.cell_type].astype(str).map(lambda v: groups.get(v, v))
    channels = {}
    for c in a.channel:
        name, mm = c.rsplit(':', 1); channels[name] = int(mm)
    missing = [c for c in channels if c not in set(df['lineage'])]
    if missing: sys.exit(f"channel lineage(s) not found after grouping: {missing}")
    prm = Params(**{k: getattr(a, k) for k in Params().to_dict()})

    cells, nests, bars = detect_nests(df, channels, prm, x=a.x, y=a.y, sample=a.sample, cell_type='lineage')
    comp = nest_composition(cells, cell_type='lineage', sample=a.sample if a.sample in cells else 'sample')
    nests = nests.set_index('niche_id').join(comp.drop(columns=['sample', 'n_cells']))
    max_frac = {s.split('=')[0]: float(s.split('=')[1]) for s in a.qc_max}
    min_frac = {tuple(s.split('=')[0].split('+')): float(s.split('=')[1]) for s in a.qc_min}
    nests['passes_qc'] = composition_cut(nests, max_frac, min_frac) if (max_frac or min_frac) else True
    cells['passes_qc'] = cells['niche_id'].isin(nests.index[nests['passes_qc'].astype(bool)])

    keep_cols = [c for c in (a.sample, a.x, a.y, a.cell_type, 'lineage', 'niche_id', 'niche_channel',
                             'is_core', 'passes_qc') if c in cells.columns]
    cells[keep_cols].to_csv(f"{a.out}/cells.csv")
    nests.round(4).to_csv(f"{a.out}/nests.csv")
    bars.to_csv(f"{a.out}/bars.csv", index=False)
    with open(f"{a.out}/run_settings.json", 'w') as fh:
        json.dump(dict(input=a.input, channels=channels, groups=groups, qc_max=max_frac,
                       qc_min={'+'.join(k): v for k, v in min_frac.items()}, params=prm.to_dict()), fh, indent=2)
    n_pass = int(nests['passes_qc'].sum())
    print(f"\n{len(nests)} nests found, {n_pass} pass the composition cut; "
          f"{int(cells['passes_qc'].sum()):,} cells in passing nests -> {a.out}", flush=True)

    if a.plots:
        from focalnest.plot import plot_sample
        os.makedirs(f"{a.out}/maps", exist_ok=True)
        smp = a.sample if a.sample in cells.columns else None
        hl = [k for k in max_frac if k not in channels]
        for s in (sorted(cells[smp].astype(str).unique()) if smp else ['all']):
            plot_sample(cells.assign(niche_id=cells['niche_id'].where(cells['passes_qc'], -1)), s, list(channels),
                        f"{a.out}/maps/{s}_nests.png", x=a.x, y=a.y, sample=smp or 'sample', cell_type='lineage',
                        highlight=hl)
        print(f"maps -> {a.out}/maps/", flush=True)


if __name__ == '__main__':
    main()
