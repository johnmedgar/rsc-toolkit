import scanpy as sc
from matplotlib.axes import Axes

# Local imports
from ._subplots import _empty_subplot

__all__ = ["violin"]


def violin(
    adata,
    keys: str | list[str],
    use: str | None = None,
    n_row: int | None = None,
    n_col: int | None = None,
    width: float = 2,
    height: float = 4,
    wspace: float = 0.5,
    hspace: float = 0.25,
    sharex: bool = False,
    sharey: bool = False,
    layout: str = "constrained",
    subplot_kw: dict | None = None,
    **violin_kw,
):
    """Wrapper for scanpy.pl.violin that creates plots using matplotlib.pyplot.subplots.

    Parameters
    ----------
    adata : anndata.AnnData
    keys : str or list of str
        Keys for accessing variables of .var_names or fields of .obs.
    use : str, optional
        Layer in adata to use. By default, adata.raw.X unless `use_raw=False` is
        provided to as a keyword argument.
    n_row : int, optional
        Number of rows to plot. If n_row and n_col are None, a 3 column plot will be created. If one of n_row or
        n_col are provided, the other row/column value will be adjusted for the required number of save_plots. Default is None.
    n_col : int, optional
        Number of columns to plot. If n_row and n_col are None, a 3 column plot will be created. If one of n_row or
        n_col are provided, the other row/column value will be adjusted for the required number of save_plots. Default is None.
    width : float, optional
        Width of a single subplot in inches. Default is 2 inches.
    height : float, optional
        Height of a single subplot in inches. Default is 4 inches.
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
    **violin_kw :
        Additional keyword arguments passed to `scanpy.pl.violin`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    # If single subplot with or without color, make fig and return
    if isinstance(keys, str):
        keys = [keys]
        n_plots = 1
    # Else set rows and columns for multiple subplots
    elif isinstance(keys, (list, tuple)):
        n_plots = len(keys)
    else:
        raise TypeError("Argument keys must be str or list of str")

    # Construct the subplot
    # contains len(color) axes; any extra are deleted
    # axes are returned flattened
    fig, axs = _empty_subplot(
        n_plots=n_plots,
        n_row=n_row,
        n_col=n_col,
        width=width,
        height=height,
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
    for i, k in enumerate(keys):
        sc.pl.violin(
            adata,
            keys=k,
            multi_panel=False,
            layer=use,
            ax=axs[i],
            show=False,
            **violin_kw,
        )

    return fig
