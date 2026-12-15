# import numpy as np
# from scipy.sparse import csr_matrix
from lager import lager

from .._rapids import import_rsc

# import cupy as cp                               # Installed with rsc
# from cuml.metrics import pairwise_distances     # Installed with rsc


__all__ = ["gene_scores"]


@lager
def gene_scores(
    adata,
    var_keys: str | list | tuple,
    ctrl_size: int | None = None,
    ctrl_as_ref: bool = True,
    use: str | None = None,  # use -> layer
) -> None:
    """Gene scoring using `rsc.tl.score_genes`.

    The score is the average expression of a set of genes subtracted with the average expression
    of a reference set of genes. The reference set is randomly sampled from the gene pool for
    each binned expression value.

    Parameters
    ----------
    adata : anndata.AnnData
        Annotated dataframe of gene expression
    var_keys : str|list|tuple
        Keys in adata.vars of boolean series indicating which genes to score. These keys
        will be added to adata.obs along with the calculated scores.
    ctrl_size : int|None
        Number of randomly selected genes to use as control. If None, uses the same number as
        being scored. Default: None.
    ctrl_as_ref : bool
        Allow the algorithm to use the control genes as reference. Default: True.
    use : str, None
        Layer in adata to use for scoring. Usually, filtered and normalized counts (not log transformed).
        If None, uses adata.X. Default: None.

    Returns
    -------
    None
    """
    rsc = import_rsc()
    if isinstance(var_keys, str):
        if not var_keys in adata.var:
            raise KeyError(var_keys)
        var_keys = [var_keys]
    elif isinstance(var_keys, (list, tuple)):
        if not all(var in adata.var for var in var_keys):
            raise KeyError(var_keys)
    else:
        raise TypeError("var_keys must be a str or list")

    for nm in var_keys:
        genes = adata.var_names[adata.var[nm] == True].tolist()

        if ctrl_size is None:
            cs = len(genes)
        else:
            cs = ctrl_size

        rsc.tl.score_genes(
            adata,
            gene_list=genes,
            ctrl_size=cs,
            ctrl_as_ref=ctrl_as_ref,
            score_name=nm,
            layer=use,
        )


# @lager
# def smooth_genes_scores(
#         adata,
#         var_keys: str|list|tuple,
#         k: int = 15,
#         N: int = 5,
#         beta: float = 0.1,
#         use: str | None = None,   # use -> layer
#         metric: str = "euclidean",
#         **dist_kwargs
# ) -> None:
#     """Gene scoring with iterative nearest neighbors smoothing
#
#     The score is the average expression of a set of genes.
#     Adapted from PRESCIENT: https://www.nature.com/articles/s41467-021-23518-w
#
#     The smoothing formula is:
#     s_i+1 = beta * s_i + (1 - beta) * mean(s_k)
#
#     PCA must be performed first, and the result stored in obsm["X_pca"]
#
#     Parameters
#     ----------
#     adata : anndata.AnnData
#         Annotated dataframe of gene expression
#     var_keys : str|list|tuple
#         Keys in adata.vars of boolean series indicating which genes to score. These keys
#         will be added to adata.obs along with the calculated scores.
#     k : int
#         Number of neighbors to use for smoothing. Default: 15.
#     N : int
#         Number of smoothing iterations. Default 5.
#     beta : float
#         Parameter used to smooth gene expression. Default 0.1.
#     use : str, None
#         Layer in adata to use for scoring. Usually, filtered and normalized counts (not log transformed).
#         If None, uses adata.X. Default: None.
#     metric : str
#         Distance metric used to measure neighbors. See `cuml.metrics.pairwise_distances`
#         for more information. Default: 'euclidean'
#     dist_kwargs : dict
#         Optional keyword arguments passed to `cuml.metrics.pairwise_distances`.
#
#     Returns
#     -------
#     None
#         Scores are to adata added in-place. New keys obs["var_key"] and obs["var_key_smooth"] are
#         inserted containing the non-smooth and smooth scores.
#     """
#     # A.X -> use=None
#     if isinstance(var_keys, str):
#         assert var_keys in adata.var, f"{var_keys} not in adata.var"
#         var_keys = [var_keys]
#     elif isinstance(var_keys, (list, tuple)):
#         assert all(var in adata.var for var in var_keys), f"{var_keys} not in adata.var"
#     else:
#         raise TypeError("var_names must be a str or list")
#
#     # Check that layer exists
#     if not use in adata.layers:
#         raise KeyError(f"'{use}' not in adata.layers")
#     # Check that PCA already performed
#     # Could possibly do it here if hvg already selected
#     if "X_pca" in adata.obsm:
#         X_pca = adata.obsm["X_pca"].copy()
#     else:
#         raise KeyError(f"'X_pca' not in adata.obsm. Calculate principal components first")
#
#     # Move X_pca to GPU as sparse or dense array
#     if isinstance(X_pca, csr_matrix):
#         X_pca = cp.sparse.csr_matrix(X_pca)
#     elif isinstance(X_pca, np.ndarray):
#         X_pca = cp.asarray(X_pca)
#     else:
#         raise TypeError(f"Unable to process 'X_pca' matrix of type '{type(X_pca)}'")
#
#     # Calculate pairwise distance from X_pca
#     D = pairwise_distances(X_pca, metric=metric, **dist_kwargs)
#     # Sort distances row-wise and return indices; get from GPU
#     d_idx = cp.argsort(D, axis=1).get()
#
#     for nm in var_keys:
#
#         genes = adata.var_names[adata.var[nm] == True].tolist()
#
#         if ctrl_size is None:
#             cs = len(genes)
#         else:
#             cs = ctrl_size
#
#         rsc.tl.score_genes(
#             adata,
#             gene_list=genes,
#             ctrl_size=cs,
#             ctrl_as_ref=ctrl_as_ref,
#             score_name=nm,
#             layer=use
#         )
#         prev_score = adata.obs[nm].values.copy()
#
#         # n cells x p genes as scipy.sparse.csr_matrix or np.ndarray
#         #X = adata[:, adata.var[nm] == True].layers[use].copy()
#         # Mean gene count per cell n x 1
#         #prev_score = X.mean(axis=1)
#
#         curr_score = np.zeros(prev_score.shape)
#         for _ in range(N):
#             for i in range(prev_score.shape[0]):
#                 curr_score[i] = beta * prev_score[d_idx[i,0]] + (1 - beta) * prev_score[d_idx[i, 1:k+1]].mean()
#             prev_score = curr_score.copy()
#         # Add smooth scores to adata
#         #adata.obs[nm] = X.mean(axis=1)
#         adata.obs[f"{nm}_smooth"] = curr_score
#
#     return None
#
# @lager
# def compute_growth(
#         adata,
#         birth_key: str,
#         death_key: str,
#         L0: float = 0.3,
#         L: float = 1.2,
#         k: float = 0.001,
#         growth_key: str = "growth_rate"
# ) -> None:
#     """Growth rate using smooth gene scores.
#
#     Applies a logistic function to smooth gene scores then calculates growth rate.
#     Adapted from PRESCIENT: https://www.nature.com/articles/s41467-021-23518-w
#
#     Growth is modeled as a birth-death process for a given clone:
#     n = exp(dt * (b - d))
#     g = b - d = log(n)/dt
#
#     The logistic formula is:
#     b = L0 + L / (1 + exp(-kb * s_b))
#     d = L0 + L / (1 + exp(-kd * s_d))
#     where s_b, s_d are smooth birth and death scores and
#     kb = log(k) / s_bmin
#     kd = log(k) / s_dmin
#
#     Parameters
#     ----------
#     adata : anndata.AnnData
#         Annotated dataframe of gene expression
#     birth_key : str
#         Key in obs specifying birth scores. Expects obs["birth_key"]
#         and obs["birth_key_smooth"].
#     death_key : str
#         Key in obs specifying birth scores. Expects obs["death_key"]
#         and obs["death_key_smooth"].
#     L0 : float
#         Minimum birth/death rate. Default: 0.3.
#     L : float
#         Maximum birth/death rate. Default: 1.2.
#     k : float
#         Parameter adjusting logistic growth rate - the steepness of
#         the curve. Default: 0.001.
#     growth_key : str
#         Key to add to obs for calculated growth rate. Default: "growth_rate".
#
#     Returns
#     -------
#     None
#         Growth is added to adata in-place to obs["growth_key"]
#     """
#     # Close copy of function `compute_growth` in https://github.com/gifford-lab/prescient/blob/master/prescient/utils.py
#
#     if not all(key in adata.obs for key in [birth_key, f"{birth_key}_smooth", death_key, f"{death_key}_smooth"]):
#         raise KeyError(f"Missing birth and death obs keys")
#
#     # Get min values from non-smooth values
#     b_min = adata.obs[birth_key].min()
#     d_min = adata.obs[death_key].min()
#
#     kb = np.log(k) / b_min
#     kd = np.log(k) / d_min
#
#     # Get smooth values
#     b = adata.obs[f"{birth_key}_smooth"].copy()
#     d = adata.obs[f"{birth_key}_smooth"].copy()
#     # Apply logistic transformation
#     b = L0 + L / (1 + np.exp(-kb * b))
#     d = L0 + L / (1 + np.exp(-kd * d))
#     # Calculate growth and add to obs
#     adata.obs[growth_key] = b - d
#
#     return None
