# OrthoG code and data

OrthoG: Orthogonal Graph Learning for Spatial Multi-Omic Integration with Deep Embedded Clustering.

![Framework](./Pic/fig_framework_orthog.png)

This package provides **minimal reproducible demos** (train + mclust clustering + UMAP/spatial visualization) for the four datasets used in the paper. Downstream analyses, baseline comparisons, motivation ablations, and sensitivity sweeps are not included.

## Layout

```text
OrthoG_code_and_data/
├── Pic/
├── Simulation/OrthoG_sim/          # simulated data (K=5)
├── Mouse_Brain_E11/OrthoG_E11/     # MISAR-seq E11.0 (K=8)
├── Mouse_Brain_E15/OrthoG_E15/     # MISAR-seq E15.5 (K=12)
└── Mouse_Brain_E18/OrthoG_E18/     # MISAR-seq E18.5 (K=14)
```

Each dataset folder contains:

- `OrthoG/` — model package
- `data/` — RNA/ATAC AnnData + annotations
- `main.py` — train, cluster, UMAP
- `requirements.txt`

## Environment

```bash
conda create -n orthog python=3.9
conda activate orthog
cd Mouse_Brain_E15/OrthoG_E15
pip install -r requirements.txt
```

Clustering uses the R package `mclust` via `rpy2`. Install R and `mclust`, then set `R_HOME` to your R installation (replace the `you_R_HOME` placeholder):

```bash
export R_HOME=/path/to/your/R
```

(or edit the default in `main.py`: `os.environ["R_HOME"] = os.environ.get("R_HOME", "you_R_HOME")`).

## Quick start

```bash
cd Mouse_Brain_E15/OrthoG_E15
python main.py
```

Outputs:

- printed mclust ARI
- `results/umap_spatial.png` (UMAP + spatial clusters + annotation)

Repeat for `Simulation/OrthoG_sim`, `Mouse_Brain_E11/OrthoG_E11`, and `Mouse_Brain_E18/OrthoG_E18`.

## GPU

Edit `DEVICE` in `main.py` (`cuda:0` / `cuda:1` / `cpu`) as needed.

## Data download

All datasets used in this package can be downloaded from SMART’s Zenodo release:

https://doi.org/10.5281/zenodo.17093158
