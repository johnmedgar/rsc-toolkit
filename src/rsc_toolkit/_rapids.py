"""Lazy import of rapids-singlecell, which needs Linux with a CUDA GPU.

Functions that use rapids-singlecell import it when called, so the rest of the
package can be imported where it is not installed.
"""

from types import ModuleType


def import_rsc() -> ModuleType:
    """Import rapids_singlecell, with a clear error where it is not installed."""
    try:
        import rapids_singlecell as rsc
    except ImportError as error:
        raise ImportError(
            "This function needs rapids-singlecell, which requires Linux with a "
            "CUDA GPU."
        ) from error
    return rsc
