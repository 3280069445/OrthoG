"""OrthoG demo: train + mclust + UMAP for simulated spatial multi-omics."""
import os
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
import torch
from muon import atac as ac
from sklearn.metrics import adjusted_rand_score

from OrthoG.build_graph import Cal_Spatial_Net
from OrthoG.layer import SAGEConv_Decoder, SAGEConv_Encoder
from OrthoG.train import train_OrthoG
from OrthoG.utils import clustering, pca, set_seed

warnings.filterwarnings("ignore")

SEED = 2027
N_CLUSTERS = 5
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
os.environ["R_HOME"] = os.environ.get("R_HOME", "you_R_HOME")
print(f"Using R_HOME={os.environ['R_HOME']}")
file_fold = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SAVE_FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "umap_spatial.png")


def main():
    set_seed(SEED)
    os.makedirs(os.path.dirname(SAVE_FIG), exist_ok=True)

    adata_omics1 = sc.read_h5ad(os.path.join(file_fold, "adata_RNA.h5ad"))
    adata_omics2 = sc.read_h5ad(os.path.join(file_fold, "adata_ATAC.h5ad"))
    adata_omics1.var_names_make_unique()
    adata_omics2.var_names_make_unique()
    # anno.txt is ordered by cell id 0..N-1; obs_names are those ids (string), not row order
    anno = pd.read_csv(os.path.join(file_fold, "anno.txt"), header=None).squeeze("columns")
    anno.index = anno.index.astype(str)
    adata_omics1.obs["anno"] = anno.astype(str)

    sc.pp.filter_genes(adata_omics1, min_cells=10)
    sc.pp.highly_variable_genes(adata_omics1, flavor="seurat_v3", n_top_genes=3000)
    sc.pp.normalize_total(adata_omics1, target_sum=1e4)
    sc.pp.log1p(adata_omics1)
    sc.pp.scale(adata_omics1)
    adata_omics1_high = adata_omics1[:, adata_omics1.var["highly_variable"]]
    adata_omics1.obsm["feat"] = pca(adata_omics1_high, n_comps=30)

    adata_omics2 = adata_omics2[adata_omics1.obs_names].copy()
    ac.pp.tfidf(adata_omics2, scale_factor=1e4)
    sc.pp.normalize_per_cell(adata_omics2, counts_per_cell_after=1e4)
    sc.pp.log1p(adata_omics2)
    adata_omics2.obsm["feat"] = pca(adata_omics2, n_comps=60)

    Cal_Spatial_Net(adata_omics1, model="KNN", n_neighbors=4)
    Cal_Spatial_Net(adata_omics2, model="KNN", n_neighbors=4)

    adata_list = [adata_omics1, adata_omics2]
    x = [torch.FloatTensor(adata.obsm["feat"]).to(DEVICE) for adata in adata_list]
    edges = [torch.LongTensor(adata.uns["edgeList"]).to(DEVICE) for adata in adata_list]

    model, _ = train_OrthoG(
        features=x,
        edges=edges,
        weights=[1, 1],
        emb_dim=64,
        n_epochs=200,
        lr=0.001,
        device=DEVICE,
        fusion="add",
        use_mmd=True,
        mmd_weight=1,
        mmd_sample_ratio=0.3,
        mmd_kernel_num=3,
        mmd_sample_threshold=800,
        return_loss=True,
        print_every=100,
        Conv_Encoder=SAGEConv_Encoder,
        Conv_Decoder=SAGEConv_Decoder,
        laplacian_alpha=0,
        use_dec=True,
        dec_weight=0.1,
        n_clusters=N_CLUSTERS,
        dec_start_epoch=100,
        dec_update_interval=10,
    )

    z_final, _, _, _ = model(x, edges)
    adata_omics1.obsm["OrthoG"] = z_final.cpu().detach().numpy()
    clustering(
        adata_omics1,
        key="OrthoG",
        add_key="OrthoG",
        n_clusters=N_CLUSTERS,
        method="mclust",
        use_pca=True,
    )
    ari = adjusted_rand_score(adata_omics1.obs["anno"], adata_omics1.obs["OrthoG"])
    print(f"mclust ARI: {ari:.4f}")

    fig, ax_list = plt.subplots(1, 3, figsize=(11, 3))
    sc.pp.neighbors(adata_omics1, use_rep="OrthoG", n_neighbors=10)
    sc.tl.umap(adata_omics1)
    sc.pl.umap(adata_omics1, color="OrthoG", ax=ax_list[0], title="OrthoG", s=20, show=False)
    sc.pl.embedding(adata_omics1, basis="spatial", color="OrthoG", ax=ax_list[1], title="OrthoG", s=30, show=False)
    sc.pl.embedding(adata_omics1, basis="spatial", color="anno", ax=ax_list[2], title="anno", s=30, show=False)
    plt.tight_layout(w_pad=0.3)
    plt.savefig(SAVE_FIG, dpi=200, bbox_inches="tight")
    print(f"Figure saved to {SAVE_FIG}")
    plt.close()


if __name__ == "__main__":
    main()
