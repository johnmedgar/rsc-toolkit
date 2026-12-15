import json
import re
from pathlib import Path

import anndata as ad
import pandas as pd
import scanpy as sc
from lager import lager

__all__ = ["load_gene_list", "load_hgnc", "read_to_adata", "resolve_path"]

# Columns of the HGNC complete set used to harmonize gene names
HGNC_COLUMNS = ["symbol", "prev_symbol", "alias_symbol", "ensembl_gene_id"]


def _parse_mtx(
    mtx_dir: Path,
    prefix: str | None = None,
) -> dict | None:
    """Checks a directory for .mtx and .tsv file before reading with scanpy.read_10x_mtx"""
    # Find all .mtx, .tsv, etc. in directory
    mtx_files = set(
        list(mtx_dir.glob("*.mtx"))
        + list(mtx_dir.glob("*.mtx.gz"))
        + list(mtx_dir.glob("*.tsv"))
        + list(mtx_dir.glob("*.tsv.gz"))
    )
    # Just keep filenames
    mtx_files = [f.name for f in mtx_files]

    # Check for matching prefix if provided
    if prefix is not None:
        mtx_files = [f for f in mtx_files if f.startswith(prefix)]
    # Check for 3 files
    if len(mtx_files) != 3:
        return None
    # Check for expected names
    if not any("matrix.mtx" in f for f in mtx_files):
        return None
    if not any("barcodes.tsv" in f for f in mtx_files):
        return None
    if not any("features.tsv" in f for f in mtx_files):
        return None

    # Make dict of arguments to send to scanpy.read_10x_mtx
    load_mtx = {}
    # Select matrix file - necessary now that mtx and tsv are together
    mtx_files = [f for f in mtx_files if "matrix.mtx" in f]
    # Get prefix eg. "SAMPLE_" from "SAMPLE_matrix.mtx"
    match = re.search(r"^(.*?)matrix\.mtx", mtx_files[0])
    if match:
        load_mtx["prefix"] = match.group(1)
    else:
        load_mtx["prefix"] = None
    # Check for .gz suffix
    if mtx_files[0].endswith(".gz"):
        load_mtx["compressed"] = True
    else:
        load_mtx["compressed"] = False
    return load_mtx


# ----- API facing -----


@lager
def read_to_adata(
    file_path: str | Path,
    gex_only: bool = True,
    make_unique: bool = True,
    file_prefix: str | None = None,
) -> ad.AnnData:
    """Load file as AnnData object.

    A wrapper for scanpy.read, scanpy.read_10x_h5, and scanpy.read_10x_mtx function to load
    '.h5ad', '.zarr', or 10x-formatted '.h5', and '.mtx' files as anndata.AnnData objects.

    Parameters
    ----------
    file_path : str
        Path to file to load. If a directory is provided, it is expected to contain 'matrix.mtx',
        'barcodes.tsv', and 'features.tsv' files (compressed are okay, e.g. 'matrix.mtx.gz').
    gex_only : bool, optional
        Only keep ‘Gene Expression’ data and ignore other feature types, e.g. ‘Antibody Capture’,
        ‘CRISPR Guide Capture’, or ‘Custom’. Defaults to True.
    make_unique : bool, optional
        Whether to make the variables index unique by appending ‘-1’, ‘-2’ etc. Defaults to True.
    file_prefix : str, optional
        For .mtx files, a filename prefix, e.g. "prefix_matrix.mtx", to identify which files to load.
        Use when loading from a directory containing multiple .mtx files. Otherwise, the prefix will
        be detected automatically. Defaults to None.

    Returns
    -------
    adata : anndata.AnnData
    """
    file_path = Path(file_path)

    # Handles dirs containing .mtx and .csv files
    if file_path.is_dir():
        read_mtx = _parse_mtx(file_path, prefix=file_prefix)
        if read_mtx is None:
            raise FileNotFoundError(file_path)
        return sc.read_10x_mtx(
            file_path,
            gex_only=gex_only,
            make_unique=make_unique,
            **read_mtx
        )

    # Handles .h5 or .h5ad files
    elif file_path.is_file():
        if file_path.suffix == ".h5":
            # Load the 10x h5 file
            adata = sc.read_10x_h5(file_path, gex_only=gex_only)
            if make_unique:
                adata.var_names_make_unique()
            return adata

        elif file_path.suffix in [".h5ad", ".zarr"]:
            # Load the h5ad/zarr file
            return sc.read(file_path)

        else:
            raise FileNotFoundError(f"Unknown file extension: '{file_path.suffix}'")
    else:
        raise FileNotFoundError(file_path)


def resolve_path(path: Path | str, exists=False, make=False) -> Path:
    """Resolves absolute path to a file or directory

    Expands "~" and returns absolute path. Optionally, checks that
    the path exists or creates it if it does not.

    Parameters
    ----------
    path : str, Path
    exists : bool, optional
        When True, checks that path exists and raises an error if it does not. Defaults to False.
    make: bool, optional
        When True, creates the path if it doesn't exist. Use carefully - does not check if the
        path includes a filename and will create a directory with the same name as the file.
        Defaults to False.

    Returns
    -------
    path : Path
        Absolute path

    Raises
    ------
    IOError when 'exists=True' amd path does not exist.
    """
    try:
        path = Path(path).expanduser().resolve()
    except RuntimeError:
        path = Path(path).resolve()

    if exists and not path.exists():
        raise OSError(f"Path does not exist: {path}")

    if make:
        path.mkdir(parents=True, exist_ok=True)

    return path


@lager
def load_hgnc(file_path: str | Path) -> pd.DataFrame:
    """Read the gene name columns of a local HGNC table.

    Reads `hgnc_complete_set.txt`, a tab-separated file from
    https://www.genenames.org/download/. Nothing is downloaded.

    Parameters
    ----------
    file_path
        Path to the HGNC table.

    Returns
    -------
    hgnc
        One row per approved gene with the columns `symbol`, `prev_symbol`,
        `alias_symbol` and `ensembl_gene_id`, as strings. Previous and alias
        symbols hold several names separated by "|". Missing values are NaN.
    """
    return pd.read_csv(file_path, sep="\t", usecols=HGNC_COLUMNS, dtype=str)


def load_gene_list(file_path: str | Path, key: str | None = None) -> list:
    """Read a file of gene names to a list.

    Accept file types are text, JSON, CSV, TSV. A JSON file can contain a list or a dict where
    a key is provided for a list. For CSV and TSV files, a column key must be provided. Text
    files can use any extension but should contain one gene per line.

    Parameters
    ----------
    file_path : str, Path
        The file containing the genes.
    key : str, optional
        The name of the column to return (for .csv or .tsv) or a dict key (for .json). Defaults to None.

    Returns
    -------
    genes : list
        List of gene names.
    """

    def _csv_to_list(f, key, sep=","):
        df = pd.read_csv(file_path, sep=sep)
        if key in df:
            return df[key].tolist()
        else:
            raise KeyError(f"Key '{key}' not a column in {file_path.name}")

    file_path = Path(file_path)

    if file_path.is_file():
        if file_path.suffix == ".json":
            with open(file_path, "r") as file:
                genes = json.load(file)
            if isinstance(genes, dict):
                assert key is not None, "Must provide dict key"
                assert key in genes, "Not a valid key"
                assert isinstance(genes[key], list), f"Value of '{key}' must be a list"
                return genes[key]
            elif isinstance(genes, list):
                return genes
            else:
                raise TypeError(f"Not a valid type: '{type(genes)}' in '{file_path}'")

        elif file_path.suffix == ".tsv":
            assert key is not None, "Must provide column key"
            return _csv_to_list(file_path, key, sep="\t")

        elif file_path.suffix == ".csv":
            assert key is not None, "Must provide column key"
            return _csv_to_list(file_path, key, sep=",")

        else:
            with open(file_path, "r") as file:
                return [line.strip() for line in file]
    else:
        raise FileNotFoundError(file_path)
