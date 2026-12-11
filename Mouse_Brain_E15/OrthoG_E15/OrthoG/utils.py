import os
import random
import numpy as np
import torch
import scanpy as sc
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans


def set_seed(seed=2024):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def pca(adata, use_reps=None, n_comps=10):
    from sklearn.decomposition import PCA
    from scipy.sparse import csc_matrix, csr_matrix

    pca_model = PCA(n_components=n_comps)
    if use_reps is not None:
        feat_pca = pca_model.fit_transform(adata.obsm[use_reps])
    else:
        if isinstance(adata.X, (csc_matrix, csr_matrix)):
            feat_pca = pca_model.fit_transform(adata.X.toarray())
        else:
            feat_pca = pca_model.fit_transform(adata.X)
    return feat_pca


def mclust_R(adata, num_cluster, modelNames="EEE", used_obsm="emb_pca", random_seed=2020):
    np.random.seed(random_seed)
    import rpy2.robjects as robjects
    import rpy2.robjects.numpy2ri

    robjects.r.library("mclust")
    rpy2.robjects.numpy2ri.activate()
    robjects.r["set.seed"](random_seed)
    rmclust = robjects.r["Mclust"]
    res = rmclust(rpy2.robjects.numpy2ri.numpy2rpy(adata.obsm[used_obsm]), num_cluster, modelNames)
    mclust_res = np.array(res[-2])
    adata.obs["mclust"] = mclust_res
    adata.obs["mclust"] = adata.obs["mclust"].astype("int").astype("category")
    return adata


def search_res(adata, n_clusters, method="leiden", use_rep="emb", start=0.1, end=3.0, increment=0.01):
    print(f"Searching resolution for {n_clusters} clusters")
    sc.pp.neighbors(adata, n_neighbors=50, use_rep=use_rep)
    for res in sorted(np.arange(start, end, increment), reverse=True):
        if method == "leiden":
            sc.tl.leiden(adata, random_state=0, resolution=res)
            count = len(adata.obs["leiden"].unique())
        else:
            sc.tl.louvain(adata, random_state=0, resolution=res)
            count = len(adata.obs["louvain"].unique())
        print(f"resolution={res:.3f}, n_clusters={count}")
        if count == n_clusters:
            return res
    raise ValueError(f"Failed to find resolution yielding {n_clusters} clusters")


def clustering(
    adata,
    n_clusters=7,
    key="emb",
    add_key="OrthoG",
    method="mclust",
    start=0.1,
    end=3.0,
    increment=0.01,
    use_pca=False,
    n_comps=20,
):
    if use_pca:
        adata.obsm[key + "_pca"] = pca(adata, use_reps=key, n_comps=n_comps)

    if method == "mclust":
        adata = mclust_R(adata, used_obsm=(key + "_pca" if use_pca else key), num_cluster=n_clusters)
        adata.obs[add_key] = adata.obs["mclust"]
    elif method in ["leiden", "louvain"]:
        res = search_res(
            adata,
            n_clusters,
            use_rep=(key + "_pca" if use_pca else key),
            method=method,
            start=start,
            end=end,
            increment=increment,
        )
        if method == "leiden":
            sc.tl.leiden(adata, random_state=0, resolution=res)
            adata.obs[add_key] = adata.obs["leiden"]
        else:
            sc.tl.louvain(adata, random_state=0, resolution=res)
            adata.obs[add_key] = adata.obs["louvain"]
    elif method == "gmm":
        X = adata.obsm[key + "_pca"] if use_pca else adata.obsm[key]
        gmm = GaussianMixture(n_components=n_clusters, random_state=0)
        adata.obs[add_key] = gmm.fit_predict(X).astype("category")
    elif method == "kmeans":
        X = adata.obsm[key + "_pca"] if use_pca else adata.obsm[key]
        kmeans = KMeans(n_clusters=n_clusters, random_state=0)
        adata.obs[add_key] = kmeans.fit_predict(X).astype("category")
    else:
        raise ValueError("Clustering method must be one of ['mclust', 'leiden', 'louvain', 'gmm', 'kmeans'].")
