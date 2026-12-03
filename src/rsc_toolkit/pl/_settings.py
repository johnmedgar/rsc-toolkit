import matplotlib.pyplot as plt

from typing import Any

# Default max number of columns
_DEFAULT_COLS: int = 3

# Matplotlib rcParams default settings
_RCPARAMS: dict[str, Any] = {
    'figure.figsize': (5, 5),
    # Typography
    'font.size': 10,
    'axes.labelsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'font.family': 'sans-serif',
    # Line and Tick aesthetics
    'axes.linewidth': 1,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'xtick.major.width': 1,
    'ytick.major.width': 1,
    'axes.spines.top': True,
    'axes.spines.bottom': True,
    'axes.spines.left': True,
    'axes.spines.right': True,
    # Output quality
    'savefig.format': 'svg',
    'savefig.dpi': 300,
    'figure.dpi': 150
}


def plot_defaults(
        style: str = "tableau-colorblind10",
        rcparams: dict[str,Any]|None = None,
) -> None:
    """Apply default plot settings to matplotlib.pyplot.rcParams.

    Defaults can be modified using `rcparams`.

    Parameters
    ----------
    style : str, optional
        A matplotlib style sheet to apply (e.g. "ggplot", "seaborn-v0_8", "tableau-colorblind10").
        Applies plot settings that can be adjusted further using rcParams.
        Defaults to "tableau-colorblind10".
    rcparams : dict, optional
        A dict of parameters passed to `matplotlib.pyplot.rcParams.update()`. Defaults to None.
    """
    plt.style.use(style)

    # Update defaults with user-provided
    if isinstance(rcparams, dict):
        rcparams = _RCPARAMS | rcparams
    else:
        rcparams = _RCPARAMS

    # Set rcParams
    plt.rcParams.update(rcparams)

def def_figsize() -> tuple[float,float]:
    return _RCPARAMS['figure.figsize']

def def_cols() -> int:
    return _DEFAULT_COLS

def print_plot_defaults() -> None:
    for key, val in _RCPARAMS.items():
        print(f"{key}: {val}")