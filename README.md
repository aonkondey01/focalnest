# focalnest

Find **focal nests** of chosen cell lineages (for example macrophages, T cells, B cells) in spatial
single-cell data such as Xenium, CosMx or MERFISH.

A nest is a connected patch of tissue where one lineage is **concentrated compared with its own
surroundings**, not merely common. A slide where macrophages are spread evenly at 10 % has no
nests; a 150 µm cluster where they reach 50 % against a 3 % background is one. Members of a nest can
be any cell type: membership is decided by the neighbourhood, not by a cell's own label.

![toy example](examples/toy_nests.png)

## Install

```bash
git clone https://github.com/aonkondey01/focalnest.git
cd focalnest
pip install -r requirements.txt      # numpy, pandas, scipy, scikit-learn, matplotlib (+ anndata for .h5ad)
```

## Quick start

### 1. Toy data (runs in a few seconds, no data needed)

```bash
python examples/toy_example.py
```

This simulates 2 × 2 mm of tumour tissue (40,000 cells) with three macrophage nests, two T-cell zones,
one mixed nest and a large *diffuse* macrophage-rich field. It finds all six planted structures and
nothing in the diffuse field (map above: enriched, but evenly so, is not a nest). The composition cut
then drops one small macrophage nest whose cells are exactly 50 % tumour (the cut keeps < 50 %).
It writes `examples/toy_cells.csv` and draws `examples/toy_nests.png`.

### 2. Command line

On the toy cells written by step 1:

```bash
python run_focalnest.py \
    --input examples/toy_cells.csv --out focalnest_out \
    --channel Macrophage:30 --channel T_cell:50 \
    --qc-max Tumour=0.5 --qc-min Macrophage+T_cell=0.25 \
    --plots
```

On real data you will usually merge fine labels into lineages first and point at your own columns:

```bash
python run_focalnest.py \
    --input my_sections.h5ad --out focalnest_out \
    --x x_centroid --y y_centroid --sample sample_id --cell-type cell_type_fine \
    --group "Macrophage=Macrophages;CD163+ Macrophages;SPP1+ Macrophages" \
    --group "T_cell=CD4 T;Treg;CD8 T effector;CD8 T exhausted" \
    --group "Plasma=Plasma cell 1;Plasma cell 2" \
    --channel Macrophage:30 --channel T_cell:50 \
    --qc-max Plasma=0.5 --qc-min Macrophage+T_cell=0.25 \
    --plots
```

### 3. Python

```python
import pandas as pd
from focalnest import Params, detect_nests, nest_composition, composition_cut

cells = pd.read_csv("examples/toy_cells.csv", index_col=0)   # columns: x, y (um), sample, cell_type
out, nests, bars = detect_nests(cells, channels={"Macrophage": 30, "T_cell": 50}, params=Params(k=20))

comp = nest_composition(out)                                   # count + fraction of every cell type per nest
keep = composition_cut(comp, max_frac={"Tumour": 0.5}, min_frac={("Macrophage", "T_cell"): 0.25})
```

## Input

One row per cell with:

| column | meaning |
|---|---|
| `x`, `y` | cell centroid in **µm** (names set with `--x`, `--y`; for `.h5ad`, `--spatial-key` reads `obsm` instead) |
| `sample` | section / slide id; every sample is processed on its own (optional: missing = one sample) |
| `cell_type` | cell-type label; the lineages you name with `--channel` must appear here (after `--group`) |

Accepted files: `.csv` (first column = cell id), `.tsv`, `.parquet`, `.h5ad` (reads `obs`).

## How it works

For every channel (lineage) and every sample:

1. **Neighbourhood.** Each cell's `k` nearest neighbours; *n* = how many belong to the channel.
2. **Contrast.** The channel's share among those neighbours is compared with its share in the wider
   surroundings (a Gaussian-smoothed map, sigma = `ring_um`):
   z = (f<sub>local</sub> − f<sub>surround</sub>) / √(f<sub>surround</sub>(1 − f<sub>surround</sub>)/k).
3. **One channel per cell.** A cell can only join the channel with the largest local share.
4. **Per-sample bars.** Two minimum neighbour counts, each the stricter of a fixed bar and the
   sample's own random-placement level:
   - grow bar = max(⌈`grow_frac`·k⌉, binom.ppf(`q_grow`, k, p) + 1)
   - core bar = max(⌈`core_frac`·k⌉, binom.ppf(`q_core`, k, p) + 1)

   where *p* is the channel's share of all cells in the sample. The fixed part protects rare lineages;
   the background part stops growth flooding tissue where the lineage is common (e.g. T cells in a
   lymph node). The bars used are written to `bars.csv`.
5. **Start and grow.** *Core* cells (z ≥ `z_core` and n ≥ core bar) start nests; *grow* cells
   (n ≥ grow bar, no contrast needed) extend them. Starting on contrast but growing on absolute level
   means a large nest fills in completely instead of only its edges lighting up.
6. **Link and keep.** Grow cells are joined with a density-adaptive radius; each connected group is a
   candidate. A candidate is kept if it contains ≥ 1 core cell, ≥ `min_cells` cells and at least the
   channel's minimum count (`--channel NAME:MIN`). A nest lying almost entirely inside a larger one is
   merged into it.
7. **Composition cut (optional).** Drop nests dominated by a background cell type (`--qc-max`) or with
   too little of the lineages of interest (`--qc-min`).

## Parameters

Defaults are the settings used for macrophage / T-cell nests in myeloma Xenium sections. Every
parameter is a `--flag` on the command line (underscores become dashes, e.g. `--z-core`) and a
field of `Params` in Python.

### Lineages and composition cut

| setting | example | what it does |
|---|---|---|
| `--group NAME=a;b;c` | `T_cell=CD4 T;Treg` | merge fine labels into one lineage before anything else. Repeatable. Labels not in a group keep their own name |
| `--channel NAME:MIN` | `Macrophage:30` | build nests for this lineage; a nest needs at least MIN cells of it. Repeatable; order only breaks ties in step 3 |
| `--qc-max NAME=F` | `Plasma=0.5` | drop nests where NAME makes up ≥ F of the nest (strict: keeps < F) |
| `--qc-min A+B=F` | `Macrophage+T_cell=0.25` | drop nests where A and B together make up ≤ F of the nest (strict: keeps > F) |

### Neighbourhood and contrast

| parameter | default | what it does | raise it to … / lower it to … |
|---|---|---|---|
| `k` | 20 | neighbours per cell. Sets the spatial resolution: smaller = tighter, smaller nests | raise for smoother, larger nests; lower to split touching nests |
| `ring_um` | 120 | sigma (µm) of the "surroundings" the contrast test compares against | raise to compare with a wider area (picks up larger structures); lower for very small foci |
| `grid_um` | 50 | bin size (µm) used to compute the surroundings. Pure discretisation; keep ≲ `ring_um` / 2 | rarely changed |
| `z_core` | 4.0 | how much a neighbourhood must stand out from its surroundings to **start** a nest | raise to keep only sharp foci; lower to accept softer ones |

### Count bars

| parameter | default | what it does | raise it to … / lower it to … |
|---|---|---|---|
| `core_frac` | 0.30 | fixed core bar as a share of `k` (0.30 × 20 → 6 of 20 neighbours) | raise for denser cores |
| `grow_frac` | 0.18 | fixed grow bar (0.18 × 20 → 4 of 20). Controls how far a nest spreads | raise if nests are too large or stringy; lower if they look clipped |
| `q_core` | 0.999 | core bar must also beat this quantile of the sample's random-placement background (≈ 1 cell in 1,000 by chance) | raise in samples where the lineage is very common |
| `q_grow` | 0.99 | same for the grow bar (≈ 1 in 100) | raise if growth floods tissue where the lineage is common |

### Keeping and merging nests

| parameter | default | what it does |
|---|---|---|
| `min_cells` | 50 | minimum total cells in a nest (any type) |
| `nest_contain_frac` | 0.98 | merge a nest into a larger one if this share of its cells lies inside the larger one's convex hull |

### Linking grow cells

| parameter | default | what it does |
|---|---|---|
| `link_mode` | `mutual` | `mutual`: two cells link only if each is within the other's radius (resists thin bridges). `union`: either one suffices (merges more). `knn`: link `link_k` nearest grow cells |
| `link_mult` | 2.0 | each cell's radius = `link_mult` × distance to its `link_s`-th nearest grow cell |
| `link_s` | 3 | which neighbour sets the radius (higher = smoother, merges more) |
| `link_cap_mult` | 1.3 | radius capped at `link_cap_mult` × the sample's median radius (stops sparse cells reaching far) |
| `link_floor_mult` | 1.0 | radius at least `link_floor_mult` × the median nearest-grow-cell distance |
| `link_k` | 8 | neighbours used when `link_mode = knn` |
| `percolation_warn_frac` | 0.6 | warning only: one candidate holds more than this share of a sample's grow cells (growth may be flooding) |

### Tuning tips

- **Nests flood whole regions** (one huge nest, percolation warning): raise `q_grow` or `grow_frac`.
- **Nests are stringy or chain together**: lower `link_cap_mult` or `link_mult`, or keep `link_mode = mutual`.
- **Too many tiny nests**: raise the channel minimum (`--channel NAME:MIN`) or `min_cells`.
- **A clear cluster is missed**: lower `z_core`; if it is very large, raise `ring_um` so its interior is
  compared with tissue outside it.
- **Denser or sparser tissue**: `k`, `ring_um` and the channel minimums scale with cell spacing; for
  tissue twice as sparse, start by scaling `ring_um` up.

## Output (`--out` folder)

| file | contents |
|---|---|
| `cells.csv` | every cell: sample, x, y, original label, `lineage`, `niche_id` (−1 = not in a nest), `niche_channel`, `is_core`, `passes_qc` |
| `nests.csv` | every nest: sample, channel, size, count and fraction of every cell type, `passes_qc` |
| `bars.csv` | the grow / core bars used for each sample × channel (fixed part, background part, used) |
| `run_settings.json` | every setting used, for reproducibility |
| `maps/` | with `--plots`: one map per sample, channel cells coloured, passing nests outlined |

## License

MIT
