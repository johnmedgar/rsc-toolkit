from ._settings import *
from ._subplots import empty_subplot
from ._umap import umap
from ._violin import violin
from ._dotplot import celltypist_dotplot


__all__=[
    # _settings
    "plot_defaults",
    "print_plot_defaults",
    # plotting functions
    "umap",
    "violin",
    "celltypist_dotplot",
]

# Apply default plot settings to rcParams
plot_defaults()