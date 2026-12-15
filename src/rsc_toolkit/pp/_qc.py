import logging

import anndata
from lager import lager

from .._rapids import import_rsc

logger = logging.getLogger(__name__)


__all__ = ["label_genes", "qc_recipe", "split_features"]


@lager
def label_genes(adata, **kwargs) -> None:
    """Add a boolean series to var that labels the provided list of genes.

    Intended for marking cell cycle genes to allow filtering.

    Examples
    --------
    ```python
    # Add cell cycle genes
    label_genes(adata, cell_cycle=["CDK2","CDK4","CDK6"])
    # Exclude those genes
    adata[:, adata.var["cell_cycle"]==False]
    # or
    adata[:, ~adata.var["cell_cycle"]]
    ```

    Parameters
    ----------
    adata : anndata.AnnData
    **kwargs :
        Keyword arguments where the key is added to .var and value is a list of genes.

    Returns
    -------
    None
    """
    for k, v in kwargs.items():
        if isinstance(v, (list, tuple)):
            # Remove any genes from list that are not in adata
            added = [gene for gene in v if gene in adata.var_names]
            missing = [gene for gene in v if gene not in adata.var_names]

            # Add as boolean series in adata.vars
            adata.var[k] = adata.var_names.isin(added)

            if missing:
                logger.warning(
                    f"{len(missing)} of {len(v)} genes not in adata: "
                    f" {', '.join(missing)}"
                )
        else:
            raise TypeError(f"{k} is not a list/tuple of gene names")


# @lager
# def find_ig_genes(
#         adata: anndata.AnnData,
#         var_key: str = 'vdj',
#         ig_genes: list|tuple = ("IGHV","IGHJ","IGHM","IGHD","IGHG","IGHA","IGHE","IGKV","IGKD","IGKJ","IGKC","IGLV","IGLD","IGLJ","IGLC"),
#         add_to_var: str|None = "feature_types"
# ) -> None:
#     """Find immunoglobulin genes.
#
#     Ig genes will be marked by a boolean series in .var using:
#     `adata.var[var_key] = adata.var_names.str.startswith(ig_genes)`
#
#     Parameters
#     ----------
#     adata : anndata.AnnData
#     var_key : str
#         Name of key to add to var. Default is 'vdj'.
#     ig_genes : list|tuple
#         A tuple/list of values to search for.
#         Default is ("IGHV","IGHJ","IGHM","IGHD","IGHG","IGHA","IGHE",
#                     "IGKV","IGKD","IGKJ","IGKC","IGLV","IGLD","IGLJ","IGLC")
#     add_to_var : str|None
#         A var key to add Ig labels to. Default is 'feature_types'.
#
#     Returns
#     -------
#     None
#     """
#     adata.var[var_key] = adata.var_names.str.startswith(ig_genes)
#
#     if add_to_var is not None:
#         try:
#             adata.var.loc[adata.var[var_key], add_to_var] = var_key
#         except KeyError:
#             print(f"Key {add_to_var} not in var. Available keys: {list(adata.var.keys())} ")
#     return None


@lager
def split_features(
    adata: anndata.AnnData, var_key: str = "feature_types", keep: str = "gene"
) -> anndata.AnnData:
    """For adata containing multiple modalities in adata.X, move to adata.obsm

    Different modalities (features), like protein, ATAC, VDJ may be contained
    in adata.X with a var name identifier, often in adata.var['feature_types'].

    Features in adata.var[var_key] != keep are moved to adata.obsm with a key
    that matches the label in adata.var[var_key].

    Parameters
    ----------
    adata : anndata.AnnData
    var_key : str
        Key in var to look for features. Default is 'feature_types'.
    keep : str
        Feature to keep in adata.X. Default is 'gene'.

    Returns
    -------
    adata : anndata.AnnData
    """
    try:
        # Get all feature types
        feat_types = list(adata.var[var_key].unique().dropna())
        # Remove 'keep' feature
        feat_types = [elm for elm in feat_types if keep not in elm.lower()]

        if len(feat_types) == 0:
            logger.warning(f"No additional features in adata.var['{var_key}']")
        else:
            for f in feat_types:
                # Make key name to add to obsm
                f_nm = "_".join(f.lower().split(" "))
                # Copy to obsm[f_nm]
                adata.obsm[f_nm] = adata[:, adata.var[var_key] == f].X.copy()
                # Remove from adata
                adata = adata[:, adata.var["feature_types"] != f]
                print(f"Added to adata.obsm: '{f_nm}'")
    except KeyError:
        logger.warning(
            f"Key '{var_key}' not in adata.var. Available keys: {', '.join(list(adata.var.keys()))}"
        )
    return adata


@lager
def qc_recipe(
    adata: anndata.AnnData,
    qc_metrics: dict[str, str | list | tuple] | None = None,
    min_counts: int = 1,
    min_cells: int = 3,
    min_genes: int = 100,
    use: str | None = None,  # use -> layer
    log: bool = True,
    # scrublet params
    batch: str | None = None,  # batch -> batch_key
    sim_doublet_ratio: float = 2.0,
    expected_doublet_rate: float = 0.05,
    stdev_doublet_rate: float = 0.02,
    rmv_doublets: bool = True,
) -> anndata.AnnData:
    """Calculate QC metrics and filter cells/genes; doublet detection using Scrublet.

    Notes
    -----
    - The QC metrics are calculated and added to adata but not used for filtering. To filter for high mito content
    (for example) use `adata = adata[adata.obs["pct_counts_mt"] < 20]` after calling this function.
    - Samples ARE filtered by `min_cells` and `min_genes`.
    - Doublets are scored but their removal is optional

    Parameters
    ----------
    adata : anndata.AnnData
        Annotated data matrix.
    qc_metrics : dict[str,str]
        Gene identifiers for QC metrics calculation. Default is {'mt':'MT-'} for mitochondrial genes.
        The key is the name of the column added to adata.var and the value is what is searched for.
        Other metrics could include "ribo":("RPS", "RPL") and "hb":"^HB[^(P)]".
    min_counts : int
        Filter genes with fewer than min_counts. Default is 1.
    min_cells : int
        Filter genes expressed in < min_cells cell. Default is 3.
    min_genes : int
        Filter cells expressing < min_genes genes. Default is 100.
    use : str | None
        The layer to use when calculating QC metrics. When None, use adata.X. Default is None.
    log : bool
        Set False to skip computing log1p transformed annotations when calculating QC metrics. Default is True.
    batch : str | None
        Key in adata.obs containing batch information. If set, Scrublet will be applied per batch. Default is None.
    sim_doublet_ratio : float
        See `rapids_singlecell.pp.scrublet`. Default is 2.0.
    expected_doublet_rate : float
        See `rapids_singlecell.pp.scrublet`. Default is 0.05.
    stdev_doublet_rate : float
        See `rapids_singlecell.pp.scrublet`. Default is 0.02.
    rmv_doublets : bool
        Remove doublets. Default is True.

    Returns
    -------
    None
        Applied inplace
    """
    rsc = import_rsc()
    rsc.pp.filter_genes(adata, min_counts=min_counts)
    
    if qc_metrics is None:
        qc_metrics = {"mt": "MT-", "ribo": ("RPS", "RPL"), "hb": "^HB[^(P)]"}

    # Add QC vars
    for key, val in qc_metrics.items():
        if isinstance(val, list):
            val = tuple(val)
        adata.var[key] = adata.var_names.str.startswith(val)

    # Calculate metrics for these genes
    rsc.pp.calculate_qc_metrics(
        adata, qc_vars=list(qc_metrics.keys()), layer=use, log1p=log
    )

    # Filter low cell and gene counts
    rsc.pp.filter_cells(adata, min_genes=min_genes)
    rsc.pp.filter_genes(adata, min_cells=min_cells)

    # Doublet detection
    rsc.pp.scrublet(
        adata,
        batch_key=batch,
        # use = use, # both 'use' and 'layer' throw an error
        sim_doublet_ratio=sim_doublet_ratio,
        expected_doublet_rate=expected_doublet_rate,
        stdev_doublet_rate=stdev_doublet_rate,
    )
    if rmv_doublets:
        n_doublets = int(adata.obs["predicted_doublet"].sum())
        adata = adata[adata.obs["predicted_doublet"] == False]
        print(f"Scrublet: removed {n_doublets} doublets")

    return adata

