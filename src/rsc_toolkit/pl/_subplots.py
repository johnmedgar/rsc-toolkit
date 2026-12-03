from math import ceil
from typing import Any

import matplotlib.pyplot as plt

# Local imports
from ._settings import _default_cols, default_figsize


def _empty_subplot(
    n_plots: int = 1,
    n_row: int | None = None,
    n_col: int | None = None,
    width: float | None = None,
    height: float | None = None,
    wspace: float | None = 0.5,
    hspace: float | None = 0.25,
    sharex: bool | None = False,
    sharey: bool | None = False,
    aspect: float | None = None,
    layout: str | None = "constrained",
    subplot_kw: dict[str, Any] | None = None,
) -> tuple:
    """
    Parameters
    ----------
    n_plots : int, optional
    n_row : int, optional
    n_col : int, optional
    width : float, optional
    height : float, optional
    wspace : float, optional
    hspace : float, optional
    sharex : bool, optional
    sharey : bool, optional
    aspect : float, optional
    layout : str, optional
    subplot_kw : dict, optional

    """

    assert isinstance(n_plots, int)

    # Get n_row and n_col from user provided or use default
    if n_row is None and n_col is None:
        n_col = min(n_plots, _default_cols())
        n_row = ceil(n_plots / n_col)
    elif n_col is not None:
        assert isinstance(n_col, int)
        n_row = ceil(n_plots / n_col)
    elif n_row is not None:
        assert isinstance(n_row, int)
        n_col = ceil(n_plots / n_row)
    else:
        assert all(isinstance(x, (int, float)) for x in [n_col, n_row])
        assert n_col * n_row >= n_plots, (
            "Insufficient number of rows/columns for the number of save_plots."
        )

    if width is None and height is None:
        width, height = default_figsize()
    elif width is None:
        width, _ = default_figsize()
    elif height is None:
        _, height = default_figsize()
    else:
        assert all(isinstance(x, (int, float)) for x in [width, height])

    # Set aspect ratio if not provided
    if aspect is None:
        aspect = height / width

    if isinstance(subplot_kw, dict):
        subplot_kw["box_aspect"] = aspect
    else:
        subplot_kw = {"box_aspect": aspect}

    # Make figsize from per axes width/height
    figsize = (
        n_col * width + (n_col - 1) * wspace * width,
        n_row * height + (n_row - 1) * hspace * height,
    )

    fig, axs = plt.subplots(
        nrows=n_row,
        ncols=n_col,
        figsize=figsize,
        subplot_kw=subplot_kw,
        layout=layout,
        sharex=sharex,
        sharey=sharey,
        squeeze=False,  # always a 2D array, even for a single plot
    )
    axs = axs.flatten()

    # Delete any unused axes
    if len(axs) > n_plots:
        for i in range(n_plots, len(axs)):
            fig.delaxes(axs[i])
    return fig, axs
