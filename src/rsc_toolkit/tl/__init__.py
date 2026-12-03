import os
# Will use the environment variable if already set, else default to "0"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES","0")

from ._useful import RunTime, infer_type
from ._score import gene_scores

__all__ = [
    "RunTime",
    "infer_type",
    "gene_scores",
]