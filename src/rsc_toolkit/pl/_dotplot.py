import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from matplotlib.figure import Figure

# Local imports
from ._subplots import empty_subplot

# Defaults mirroring `celltypist.dotplot`; overridden by **dotplot_kw
CELLTYPIST_DOTPLOT_KW = {
    "title": "CellTypist label transfer",
    "colorbar_title": "Fraction of cells",
    "size_title": "Fraction of cells (%)",
    "cmap": "RdBu_r",
    "vmin": 0.0,
    "vmax": 1.0,
    "dot_min": 0.0,
    "dot_max": 1.0,
}


def celltypist_dotplot(
    adata: AnnData,
    use_as_ref: str = "predicted_labels",
    use_as_predict: str = "majority_voting",
    use_as_color: str | None = None,
    width: float = 12,
    height: float = 6,
    subplot_kw: dict | None = None,
    **dotplot_kw,
) -> Figure:
    """Wrapper for scanpy.pl.dotplot that shows a CellTypist label transfer using
    matplotlib.pyplot.subplots.

    Each column is a reference label and each row a predicted label. Dot size
    shows the fraction of cells of the reference label that were assigned to the
    predicted label. Dot color shows the same fraction, or the mean of
    `use_as_color` over those cells. Reference labels are ordered so the largest
    fractions form a diagonal.

    Parameters
    ----------
    adata : anndata.AnnData
    use_as_ref : str, optional
        Key in adata.obs with the reference labels (or clusters).
        Default is 'predicted_labels'.
    use_as_predict : str, optional
        Key in adata.obs with the predicted labels. Default is 'majority_voting'.
    use_as_color : str, optional
        Key in adata.obs with a numeric score to color dots by, e.g.
        'conf_score'. If None, dots are colored by the fraction of cells.
        Default is None.
    width : float, optional
        Width of the plot in inches. Default is 12 inches.
    height : float, optional
        Height of the plot in inches. Default is 6 inches.
    subplot_kw : dict, optional
        A dict of parameters passed to `matplotlib.pyplot.subplots`. Default is None.
    **dotplot_kw :
        Additional keyword arguments passed to `scanpy.pl.dotplot`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    # Check for keys in adata.obs
    assert use_as_ref in adata.obs, (
        f"Argument use_as_ref='{use_as_ref}' not in adata.obs"
    )
    assert use_as_predict in adata.obs, (
        f"Argument use_as_predict='{use_as_predict}' not in adata.obs"
    )
    assert use_as_color is None or use_as_color in adata.obs, (
        f"Argument use_as_color='{use_as_color}' not in adata.obs"
    )

    # One-hot encode the predicted labels; within each reference group, the mean
    # and the fraction of cells > 0 are then the fraction assigned to each label
    ref = adata.obs[use_as_ref].astype(str).astype("category")
    one_hot = pd.get_dummies(adata.obs[use_as_predict].astype(str), dtype=float)
    label_adata = AnnData(
        X=one_hot.to_numpy(),
        obs=pd.DataFrame({use_as_ref: ref}),
        var=pd.DataFrame(index=one_hot.columns),
    )
    fractions = one_hot.groupby(ref, observed=True).mean()

    # Optionally color by the mean score of the cells assigned to each label
    color_kw = {}
    if use_as_color is not None:
        color_kw = {
            "dot_color_df": _mean_score(one_hot, ref, adata.obs[use_as_color]),
            "colorbar_title": f"Mean {use_as_color}",
        }

    # Construct the subplot; scanpy nests its own gridspec inside the axes, which
    # constrained layout cannot resolve, so use tight layout to fit long labels
    fig, axs = empty_subplot(
        width=width, height=height, subplot_kw=subplot_kw, layout="tight"
    )

    sc.pl.dotplot(
        label_adata,
        var_names=label_adata.var_names,
        groupby=use_as_ref,
        categories_order=_diagonal_order(fractions),
        swap_axes=True,
        ax=axs[0],
        show=False,
        **{
            **CELLTYPIST_DOTPLOT_KW,
            "figsize": (width, height),
            **color_kw,
            **dotplot_kw,
        },
    )
    return fig


def _diagonal_order(fractions: pd.DataFrame) -> list[str]:
    """Order rows by the column of their maximum, then by decreasing maximum."""
    values = fractions.to_numpy()
    order = np.lexsort((-values.max(axis=1), values.argmax(axis=1)))
    return fractions.index[order].tolist()


def _mean_score(
    one_hot: pd.DataFrame, ref: pd.Series, score: pd.Series
) -> pd.DataFrame:
    """Mean score per reference group of the cells assigned to each label."""
    totals = one_hot.mul(score, axis=0).groupby(ref, observed=True).sum()
    counts = one_hot.groupby(ref, observed=True).sum()
    return (totals / counts).fillna(0)
