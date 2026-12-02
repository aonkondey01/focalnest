"""Synthetic tissue: planted macrophage nests, T-cell zones and one mixed nest in a tumour background,
plus a large DIFFUSE macrophage-rich field that should NOT be called (it is not focal).

    python examples/toy_example.py          # writes examples/toy_cells.csv and examples/toy_nests.png
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from focalnest import Params, detect_nests, nest_composition, composition_cut
from focalnest.plot import plot_sample

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)

# --- 2 x 2 mm of tissue, ~1 cell per 100 um^2 (jittered grid, like segmented cells)
side, step = 2000.0, 10.0
g = np.arange(0, side, step)
xy = np.array([(a, b) for a in g for b in g]) + rng.uniform(-3.5, 3.5, (len(g) ** 2, 2))
lab = rng.choice(['Tumour', 'Stroma', 'Macrophage', 'T_cell'], size=len(xy), p=[0.86, 0.10, 0.025, 0.015])

def paint(cx, cy, r, shares):
    """Inside a disc, re-draw labels with the given shares (rest stays as drawn)."""
    m = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy) < r
    u = rng.random(m.sum()); out = lab[m].copy(); lo = 0.0
    for ct, s in shares.items():
        out[(u >= lo) & (u < lo + s)] = ct; lo += s
    lab[m] = out

for cx, cy, r in [(300, 300, 70), (700, 250, 90), (350, 800, 60)]:          # macrophage nests
    paint(cx, cy, r, {'Macrophage': 0.55})
for cx, cy, r in [(1500, 400, 110), (1650, 750, 90)]:                      # T-cell zones
    paint(cx, cy, r, {'T_cell': 0.55})
paint(1000, 1600, 90, {'Macrophage': 0.30, 'T_cell': 0.30})                # mixed immune nest
paint(400, 1500, 380, {'Macrophage': 0.08})                                # diffuse field: enriched, NOT focal

cells = pd.DataFrame({'x': xy[:, 0], 'y': xy[:, 1], 'sample': 'toy', 'cell_type': lab},
                     index=[f'cell{i}' for i in range(len(xy))])
cells.to_csv(os.path.join(HERE, 'toy_cells.csv'))
print(f"{len(cells):,} cells:", cells['cell_type'].value_counts().to_dict())

# --- detect, summarise, apply the composition cut
out, nests, bars = detect_nests(cells, channels={'Macrophage': 30, 'T_cell': 50}, params=Params())
comp = nest_composition(out)
comp['passes'] = composition_cut(comp, max_frac={'Tumour': 0.5}, min_frac={('Macrophage', 'T_cell'): 0.25})
pd.set_option('display.width', 160)
print(nests.set_index('niche_id').join(comp[['frac_Macrophage', 'frac_T_cell', 'frac_Tumour', 'passes']]).round(2))
print(bars)
plot_sample(out, 'toy', ['Macrophage', 'T_cell'], os.path.join(HERE, 'toy_nests.png'),
            title='Toy tissue: nests found (diffuse field at lower left should be ignored)')
print("map -> examples/toy_nests.png")
