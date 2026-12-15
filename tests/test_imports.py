"""The package imports without rapids-singlecell, which needs Linux with CUDA."""

import subprocess
import sys

import pytest

from rsc_toolkit._rapids import import_rsc


def test_package_import_does_not_load_rapids() -> None:
    """Checked in a new interpreter, which no other test has imported into."""
    code = "import sys, rsc_toolkit; assert 'rapids_singlecell' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_import_rsc_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    # A None entry in sys.modules makes the import raise ImportError
    monkeypatch.setitem(sys.modules, "rapids_singlecell", None)
    with pytest.raises(ImportError, match="requires Linux with a CUDA GPU"):
        import_rsc()
