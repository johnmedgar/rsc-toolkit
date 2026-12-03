import os
# Will use the environment variable if already set, else default to "0"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES","0")

from ._qc import label_genes, split_feature_var, qc_recipe
from ._hvg import hvg_recipe

__all__ = [
    "label_genes",
    "split_feature_var",
    "qc_recipe",
    "hvg_recipe"
]
