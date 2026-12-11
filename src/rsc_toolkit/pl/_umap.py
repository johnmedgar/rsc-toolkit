import scanpy as sc
from matplotlib.axes import Axes

# Local imports
from ._subplots import _empty_subplot

__all__ = ["umap"]


def umap(
    adata,
    color: str | list[str] | None = None,
    groups: str | list[str] | None = None,
    n_row: int | None = None,
    n_col: int | None = None,
    size: float = 5,
    wspace: float = 0.5,
    hspace: float = 0.25,
    sharex: bool = False,
    sharey: bool = False,
    layout: str = "constrained",
    subplot_kw: dict | None = None,
    **kwargs,
):
    """Wrapper for scanpy.pl.umap that creates plots using matplotlib.pyplot.subplots.

    Parameters
    ----------
    adata : anndata.AnnData
    color : str or list of str
        Keys for annotations of observations/cells or variables/genes, e.g., 'ann1' or ['ann1', 'ann2']. Default is None.
    groups : str or list of str
        Restrict to a few categories in categorical observation annotation.
        The default is not to restrict to any groups
    n_row : int, optional
        Number of rows to plot. If n_row and n_col are None, a 3 column plot will be created. If one of n_row or
        n_col are provided, the other row/column value will be adjusted for the required number of save_plots. Default is None.
    n_col : int, optional
        Number of columns to plot. If n_row and n_col are None, a 3 column plot will be created. If one of n_row or
        n_col are provided, the other row/column value will be adjusted for the required number of save_plots. Default is None.
    size : float, optional
        Width/height of a single subplot in inches. The subplots are square. Default is 5 inches.
    wspace : float, optional
        The width between subplots as a fraction of the subplot width. Default is 0.5.
    hspace : float, optional
        The height between subplots as a fraction of the subplot height. Default is 0.25.
    sharex : bool, optional
        Subplots share the x-axis. Default is False.
    sharey : bool, optional
        Subplots share the y-axis. Default is False.
    layout : str, optional
        Layout of the subplots, e.g. 'tight', 'constrained'. Default is 'constrained'.
    subplot_kw : dict, optional
        A dict of parameters passed to `matplotlib.pyplot.subplots`. Default is None.
    **kwargs :
        Additional keyword arguments passed to scanpy.pl.umap.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if color is None or isinstance(color, str):
        color = [color]
        n_plots = 1
    elif isinstance(color, (list, tuple)):
        n_plots = len(color)
    else:
        raise TypeError(f"Argument color must be str or list of str, not {type(color)}")

    if groups is None:
        groups = [None for _ in range(n_plots)]
    elif isinstance(groups, str):
        assert len(color) == 1
        groups = [groups]
    elif isinstance(groups, (list, tuple)):
        assert len(groups) == len(color)
    else:
        raise TypeError(f"Argument groups must be str or list of str, not {type(groups)}")

    # Construct the subplot
    # Contains len(color) axes; any extra are deleted
    # The axes are returned flattened
    fig, axs = _empty_subplot(
        n_plots=n_plots,
        n_row=n_row,
        n_col=n_col,
        width=size,
        height=size,
        wspace=wspace,
        hspace=hspace,
        sharex=sharex,
        sharey=sharey,
        layout=layout,
        subplot_kw=subplot_kw,
    )
    # Single subplot may return Axes instead of array of Axes
    if isinstance(axs, Axes):
        axs = (axs,)

    # Add to subplots
    for i, c in enumerate(color):
        sc.pl.umap(
            adata,
            color = c,
            groups = groups[i],
            ax = axs[i],
            show=False,
            **kwargs
        )

    return fig
