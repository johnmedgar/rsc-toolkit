import logging
import anndata
import numpy as np
from lager import lager
import rapids_singlecell as rsc

logger = logging.getLogger(__name__)

__all__ = ["hvg_recipe"]


def _filter_var(adata, var_key, filter_by, set_value=False):
    """Filter adata.var[var_key] by adata.var[filter_by] and assign set_value."""

    if not var_key in adata.var:
        raise KeyError(var_key)

    if isinstance(filter_by, str):
        if not filter_by in adata.var:
            raise KeyError(filter_by)

        adata.var.loc[adata.var[filter_by], var_key] = set_value

    elif isinstance(filter_by, (list,tuple)):
        if not all(key in adata.var for key in filter_by):
            raise KeyError(filter_by)

        #filter_by = [key for key in filter_by if key in adata.var_names]

        for key in filter_by:
            adata.var.loc[adata.var[key], var_key] = set_value
    else:
        logger.warning(f"'filter_by' is not a valid type: {type(filter_by)}.")


@lager
def _hvg_pearson_residuals(
        adata: anndata.AnnData,
        theta: int = 100,
        clip: float | None = None,
        n_top_genes: int = 1000,
        check_values: bool = True,
        batch: str | None = None, # batch -> batch_key
        n_comps: int | None = 50,
        use: str | None = None,   # use -> layer
        var_exclude: str | list[str] | None = None,
        **pca_kwargs
) -> None:
    """Highly variable gene selection using pearson residuals"""

    # which is based on this paper:
    # Expects raw count data
    rsc.pp.highly_variable_genes(adata,
                                 n_top_genes=n_top_genes,
                                 flavor="pearson_residuals",
                                 theta=theta,
                                 clip=clip,
                                 batch_key=batch,
                                 check_values=check_values,
                                 layer=use)

    # Filter hvg by keys in adata.var
    if var_exclude is not None:
        _filter_var(adata, "highly_variable", var_exclude, set_value=False)

    # Select hvg for normalization and pca
    adata_pca = adata[:, adata.var["highly_variable"]].copy()

    # Normalize HVG
    rsc.pp.normalize_pearson_residuals(adata_pca,
                                       theta=theta,
                                       clip=clip,
                                       check_values=check_values,
                                       layer=use)
    # PCA
    # mask="highly_variable" not needed because that is all of adata_pca
    rsc.pp.pca(adata_pca,
               n_comps=n_comps,
               layer=use,
               mask=None,
               **pca_kwargs)

    # Move adata_pca from GPU to CPU memory
    rsc.get.anndata_to_CPU(adata_pca, convert_all=True)

    # Add normalization result to original adata
    adata.uns["pearson_residuals_normalization"] = adata_pca.uns["pearson_residuals_normalization"]

    # normalization_param = adata_pca.uns["pearson_residuals_normalization"]
    # normalization_dict = dict(**normalization_param, pearson_residuals_df=adata_pca.to_df()) # move to cpu before to_df?
    # adata.uns["pearson_residuals_normalization"] = normalization_dict

    # Zero-pad loadings to shape of original adata
    mask_var = adata.var["highly_variable"].to_numpy()
    loadings = adata_pca.varm['PCs']
    padded = np.zeros(shape=(adata.n_vars, loadings.shape[1]))
    padded[mask_var] = loadings

    # Add PCA results to original adata
    adata.varm["PCs"] = padded
    adata.obsm['X_pca'] = adata_pca.obsm['X_pca']
    adata.uns['pca'] = adata_pca.uns['pca']


@lager
def _hvg_cell_ranger(
        adata: anndata.AnnData,
        target_sum: float | None =1e4,
        n_top_genes: int = 1000,
        batch: str | None = None,
        n_comps: int | None = 50,
        use: str | None = None,
        log: bool = True,
        var_exclude: str | list[str] | None = None,
        **pca_kwargs
) -> None:
    """Highly variable gene selection using cell_ranger flavor"""

    # Only consider genes with more than one count
    rsc.pp.filter_genes(adata, min_counts=1)
    # Copy layer to avoid applying transform to it
    adata.layers["log1p"] = adata.layers[use].copy()
    # Normalize total counts per cell
    rsc.pp.normalize_total(adata, target_sum=target_sum, use="log1p")
    # Log transform
    rsc.pp.log1p(adata, layer="log1p")
    # Calculate HVG using flavor 'cell_ranger'
    rsc.pp.highly_variable_genes(adata,
                                 n_top_genes=n_top_genes,
                                 flavor='cell_ranger',
                                 batch_key=batch,
                                 layer="log1p")

    # Filter hvg by keys in adata.var
    if var_exclude is not None:
        _filter_var(adata, "highly_variable", var_exclude, set_value=False)

    # PCA
    rsc.pp.pca(adata,
               n_comps=n_comps,
               layer="log1p",
               mask="highly_variable",
               **pca_kwargs)

    # Remove layer if not requested to keep
    if not log:
        del adata.layers["log1p"]


@lager
def _hvg_seurat(
        adata: anndata.AnnData,
        target_sum: float | None = 1e4,
        n_top_genes: int = 1000,
        batch: str | None = None,
        n_comps: int | None = 50,
        use: str | None = None,
        log: bool = True,
        var_exclude: str | list[str] | None = None,
        **pca_kwargs
) -> None:
    """Highly variable gene selection using seurat flavor"""
    # Copy layer to avoid applying transform to it
    adata.layers["log1p"] = adata.layers[use].copy()
    # Normalize total counts per cell
    rsc.pp.normalize_total(adata, target_sum=target_sum, use="log1p")
    # Log transform
    rsc.pp.log1p(adata, layer="log1p")
    # Calculate HVG using flavor
    rsc.pp.highly_variable_genes(adata,
                                 n_top_genes=n_top_genes,
                                 flavor='seurat',
                                 batch_key=batch,
                                 layer="log1p")

    # Filter hvg by keys in adata.var
    if var_exclude is not None:
        _filter_var(adata, "highly_variable", var_exclude, set_value=False)

    # PCA
    rsc.pp.pca(adata,
               n_comps=n_comps,
               layer="log1p",
               mask="highly_variable",
               **pca_kwargs)

    # Remove layer if not requested to keep
    if not log:
        del adata.layers["log1p"]


def hvg_recipe(
        adata: anndata.AnnData,
        flavor: str = "pearson_residuals",
        n_comps: int | None = 50,
        use: str | None = None,   # use -> layer
        var_exclude: str | list[str] | None = None,
        batch: str | None = None, # batch -> batch_key
        # Cell ranger/Seurat specific
        target_sum: float | None = 1e4,
        n_top_genes: int = 1000,
        log: bool = True,
        # Pearson residuals specific
        theta: int = 100,
        clip: float | None = None,
        check_values: bool = True,
        **pca_kwargs
) -> None:
    """Highly variable gene selection.

    For "cell_ranger" and "seurat" flavors: counts are first normalized and
    log1p transformed. Highly variable genes are selected and those genes are
    used for PCA.

    For "pearson_residuals" flavor: highly variable genes are selected and normalized
    from raw counts. PCA is then performed using those genes.

    See `rapids_singlecell.pp.highly_variable_genes` for more information.

    Parameters
    ----------
    adata : anndata.AnnData
        The (annotated) data matrix of shape n_obs × n_vars. Rows correspond to
        cells and columns to genes.
    flavor : str, optional
        One of "cell_ranger", "seurat", or "pearson_residuals".
        Default is "pearson_residuals".
    target_sum : float, optional
        Value that total counts are normalized to. If None, after normalization,
        each cell has a total count equal to the median of total counts
        for cells before normalization. For "cell_ranger" and "seurat" flavors only.
        Default is 1e4.
    n_top_genes : int, optional
        Number of highly-variable genes to keep. Default is 1000.
    batch : str, None, optional
        If specified (e.g. A.obs['batch'] or 'obs.batch'), highly-variable genes are
        selected within each batch separately and merged. Default is None.
    n_comps : int, None, optional
        Number of principal components to compute. Defaults to 50, or 1 - minimum dimension
        size of selected representation. Default is 50.
    use : str, optional
        Which matrix to use for expression values, e.g. A.X or A.layers['counts'].
        Strings are resolved by `anndata.acc.AdAcc.resolve`, e.g. 'layers.counts'.
        Default is None (uses adata.X).
    log : bool, optional
        When True, log1p transformed values are stored in adata.layers["log1p"].
        For "cell_ranger" and "seurat" flavors only. Default is True.
    theta : int, optional
        The negative binomial overdispersion parameter theta for Pearson residuals.
        Higher values correspond to less overdispersion (var = mean + mean^2/theta),
        and theta=np.inf corresponds to a Poisson model. Ignored for "cell_ranger"
        and "seurat" flavors. Default is 100.
    clip : float, None, optional
        If None, residuals are clipped to the interval [-sqrt(n_obs), sqrt(n_obs)],
        where n_obs is the number of cells in the dataset (default behavior).
        If any scalar c, residuals are clipped to the interval [-c, c]. Set clip=np.inf
        for no clipping. Ignored for "cell_ranger" and "seurat" flavors. Default is None.
    check_values : bool, optional
        Check if counts in selected layer are integers. A Warning is returned if
        set to True. Ignored for "cell_ranger" and "seurat" flavors. Default is True.
    var_exclude : str, list[str], None, optional
        A key or list of keys in adata.var to exclude from highly variable genes. The genes are removed after
        hvg selection but before PCA. Intended to exclude cell-cycle genes. Default is None.
    pca_kwargs : Additional keyword arguments passed to `rapids_singlecell.pp.pca`

    Returns
    -------
    None
        Happens in-place
    """

    if flavor == "pearson_residuals":
        _hvg_pearson_residuals(
            adata,
            theta = theta,
            n_top_genes = n_top_genes,
            batch = batch,
            use = use,
            clip = clip,
            check_values = check_values,
            n_comps = n_comps,
            var_exclude = var_exclude,
            **pca_kwargs
        )

    elif flavor == "cell_ranger":
        _hvg_cell_ranger(
            adata,
            target_sum = target_sum,
            n_top_genes=n_top_genes,
            log = log,
            batch = batch,
            n_comps = n_comps,
            var_exclude = var_exclude,
            **pca_kwargs
        )

    elif flavor == "seurat":
        _hvg_seurat(
            adata,
            target_sum=target_sum,
            n_top_genes=n_top_genes,
            log=log,
            batch=batch,
            n_comps=n_comps,
            var_exclude=var_exclude,
            **pca_kwargs
        )
    else:
        raise NotImplementedError(f"Flavor '{flavor}'")