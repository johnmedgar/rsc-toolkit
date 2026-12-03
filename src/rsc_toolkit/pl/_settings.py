from typing import Any

import matplotlib.pyplot as plt

__all__ = ["default_figsize", "default_fontsize", "plot_defaults"]


_DEFAULT_COLS: int = 3
_PLOT_STYLE: str = "tableau-colorblind10"
_RCPARAMS: dict[str, Any] = {
    "figure.figsize": (5, 5),
    # Typography
    "font.size": 10,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "font.family": "sans-serif",
    # Line and Tick aesthetics
    "axes.linewidth": 1,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 1,
    "ytick.major.width": 1,
    "axes.spines.top": True,
    "axes.spines.bottom": True,
    "axes.spines.left": True,
    "axes.spines.right": True,
    # Output quality
    "savefig.format": "svg",
    "savefig.dpi": 300,
    "figure.dpi": 150,
}


def _default_cols() -> int:
    return _DEFAULT_COLS


def plot_defaults(
    style: str | None = None,
    rcparams: dict[str, Any] | None = None,
) -> None:
    """Apply default plot settings to matplotlib.pyplot.rcParams.

    Parameters
    ----------
    style : str, optional
        A matplotlib style sheet to apply (e.g. "ggplot", "seaborn-v0_8", "tableau-colorblind10").
        Applies plot settings that can be adjusted further using rcParams.
        Defaults to "tableau-colorblind10".
    rcparams : dict, optional
        A dict of parameters passed to `matplotlib.pyplot.rcParams.update()`. Defaults to None.
    """
    global _PLOT_STYLE
    if isinstance(style, str):
        _PLOT_STYLE = style
    plt.style.use(_PLOT_STYLE)

    # Update defaults with user-provided
    if isinstance(rcparams, dict):
        _RCPARAMS.update(rcparams)

    # Set rcParams
    plt.rcParams.update(_RCPARAMS)


def default_figsize(figsize=None) -> tuple[float, float] | None:
    """Set or get the default figure size.

    Parameters
    ----------
    figsize : tuple[float,float], optional
        Updates the default figure size.

    Returns
    -------
    tuple[float,float] or None
        When `figsize` is provided, updates the default figure size and returns None.
        Else returns the default figure size.
    """
    if isinstance(figsize, (tuple, list)):
        plot_defaults(rcparams={"figure.figsize": figsize})
        return None
    return _RCPARAMS["figure.figsize"]


def default_fontsize(fontsize=None) -> int | None:
    """Set or get the default font size.

    Parameters
    ----------
    fontsize : int, optional
        Updates the default font size.

    Returns
    -------
    int or None
        When `fontsize` is provided, updates the default font size and returns None.
        Else returns the default font size.
    """
    if isinstance(fontsize, int):
        plot_defaults(rcparams={"font.size": fontsize})
        return None
    return _RCPARAMS["font.size"]
