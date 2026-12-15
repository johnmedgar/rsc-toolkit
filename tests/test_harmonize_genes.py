"""Tests for `io.load_hgnc` and `pp.harmonize_genes`."""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from rsc_toolkit.io import load_hgnc
from rsc_toolkit.pp import harmonize_genes

ID_H2AZ1 = "ENSG00000164032"
ID_MATR3 = "ENSG00000015479"
ID_MATR3_1 = "ENSG00000280987"  # Not in HGNC
ID_SOD2 = "ENSG00000112096"
ID_CLONE = "ENSG00000237491"  # Not in HGNC

HGNC = pd.DataFrame(
    {
        "symbol": ["H2AZ1", "MATR3", "AGPS-DT", "GENEA", "GENEB", "CD4", "LINC1"],
        "prev_symbol": ["H2AFZ", np.nan, np.nan, "OLDX", "OLDX|OLDA", np.nan, np.nan],
        "alias_symbol": [
            "H2A.Z",
            np.nan,
            "AC019080.1",
            np.nan,
            np.nan,
            np.nan,
            "CD4",
        ],
        "ensembl_gene_id": [ID_H2AZ1, ID_MATR3, np.nan, np.nan, np.nan, np.nan, ""],
    }
)
SOD2 = pd.DataFrame({"symbol": ["SOD2"], "ensembl_gene_id": [ID_SOD2]})
HGNC = pd.concat([HGNC, SOD2], ignore_index=True)


def make_adata(
    names: list[str], ids: list[str] | None = None, sparse: bool = True
) -> ad.AnnData:
    """Counts of 3 cells where gene j has j + 1 counts in every cell."""
    X = np.tile(np.arange(1, len(names) + 1, dtype=np.float32), (3, 1))
    var = pd.DataFrame(index=names)
    if ids is not None:
        var["gene_ids"] = ids
    return ad.AnnData(X=sp.csr_matrix(X) if sparse else X, var=var)


def harmonized(names: list[str], ids: list[str] | None = None, **kwargs) -> dict:
    """Rule used for each harmonized name."""
    key = None if ids is None else "gene_ids"
    adata = harmonize_genes(make_adata(names, ids), HGNC, ensembl_key=key, **kwargs)
    return adata.var["harmonized_by"].to_dict()


def test_previous_symbol_renamed() -> None:
    assert harmonized(["H2AFZ"]) == {"H2AZ1": "previous"}


def test_ambiguous_previous_symbol_unchanged() -> None:
    assert harmonized(["OLDX", "OLDA"]) == {"OLDX": "unmapped", "GENEB": "previous"}


def test_approved_symbol_that_is_an_alias_unchanged() -> None:
    assert harmonized(["CD4"], use_aliases=True) == {"CD4": "approved"}


def test_clone_alias_renamed_only_with_use_aliases() -> None:
    assert harmonized(["AC019080.1"]) == {"AC019080.1": "unmapped"}
    assert harmonized(["AC019080.1"], use_aliases=True) == {"AGPS-DT": "alias"}


def test_make_unique_suffix_kept_apart() -> None:
    result = harmonized(["MATR3", "MATR3-1"], [ID_MATR3, ID_MATR3_1])
    assert result == {"MATR3": "ensembl", ID_MATR3_1: "ensembl_id"}


def test_ensembl_id_overrides_name() -> None:
    assert harmonized(["SOD2-1"], [ID_SOD2]) == {"SOD2": "ensembl"}


def test_clone_gene_not_in_hgnc_becomes_id() -> None:
    assert harmonized(["AC123456.1"], [ID_CLONE]) == {ID_CLONE: "ensembl_id"}


@pytest.mark.parametrize(
    "value", [f"GRCh38_{ID_H2AZ1}", f"{ID_H2AZ1}.12", f"GRCh38_{ID_H2AZ1}.3"]
)
def test_ensembl_id_extracted(value: str) -> None:
    adata = harmonize_genes(make_adata(["X"], [value]), HGNC, ensembl_key="gene_ids")
    assert adata.var_names.tolist() == ["H2AZ1"]
    assert adata.var["gene_ids"].tolist() == [ID_H2AZ1]


def test_ids_without_ensembl_fall_back_to_names() -> None:
    names = ["H2AFZ", "CD4", "AC123456.1"]
    result = harmonized(names, ids=list(names), use_aliases=True)
    assert result == {"H2AZ1": "previous", "CD4": "approved", "AC123456.1": "unmapped"}


def test_missing_ids_fall_back_to_names() -> None:
    adata = make_adata(["H2AFZ", "MATR3"])
    adata.var["gene_ids"] = [np.nan, ID_MATR3]
    result = harmonize_genes(adata, HGNC, ensembl_key="gene_ids")
    assert result.var["gene_ids"].tolist() == ["", ID_MATR3]
    assert result.var["harmonized_by"].tolist() == ["previous", "ensembl"]


DUPLICATES = ["H2AFZ", "MATR3", "H2AZ1"]  # H2AFZ is renamed to H2AZ1


@pytest.mark.parametrize("sparse", [True, False])
def test_duplicates_summed(sparse: bool) -> None:
    result = harmonize_genes(make_adata(DUPLICATES, sparse=sparse), HGNC)

    assert result.var_names.tolist() == ["H2AZ1", "MATR3"]
    assert result.var.loc["H2AZ1", "original_name"] == "H2AFZ|H2AZ1"
    assert result.var.loc["H2AZ1", "harmonized_by"] == "previous|approved"
    assert sp.issparse(result.X) == sparse
    assert result.X.dtype == np.float32
    X = result.X.toarray() if sparse else result.X
    np.testing.assert_array_equal(X, np.tile([4.0, 2.0], (3, 1)))


def test_duplicates_with_layers_raise() -> None:
    adata = make_adata(DUPLICATES)
    adata.layers["log1p"] = make_adata(DUPLICATES).X
    with pytest.raises(ValueError, match=r"layers \['log1p'\]"):
        harmonize_genes(adata, HGNC)


def duplicates_with(value: float, sparse: bool) -> ad.AnnData:
    """Counts of DUPLICATES where every value is 1 except the first, `value`."""
    X = np.ones((3, len(DUPLICATES)))
    X[0, 0] = value
    var = pd.DataFrame(index=DUPLICATES)
    return ad.AnnData(X=sp.csr_matrix(X) if sparse else X, var=var)


@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize(
    "value, non_integer_counts, error",
    [
        (0.5, False, "non-integer"),
        (-1.0, False, "negative or NaN"),
        (np.nan, False, "negative or NaN"),
        (-1.0, True, "negative or NaN"),
        (np.nan, True, "negative or NaN"),
    ],
)
def test_duplicates_without_counts_raise(
    sparse: bool, value: float, non_integer_counts: bool, error: str
) -> None:
    adata = duplicates_with(value, sparse)
    with pytest.raises(ValueError, match=error):
        harmonize_genes(adata, HGNC, non_integer_counts=non_integer_counts)


@pytest.mark.parametrize("sparse", [True, False])
def test_non_integer_counts_summed_when_allowed(sparse: bool) -> None:
    adata = duplicates_with(0.5, sparse)
    result = harmonize_genes(adata, HGNC, non_integer_counts=True)

    X = result.X.toarray() if sparse else result.X
    np.testing.assert_array_equal(X[:, 0], [1.5, 2.0, 2.0])


def test_layers_and_non_counts_kept_without_duplicates() -> None:
    X = np.full((3, 2), 0.5)
    log1p = np.log1p(X)
    var = pd.DataFrame(index=["H2AFZ", "MATR3"])
    adata = ad.AnnData(X=X.copy(), var=var, layers={"log1p": log1p.copy()})
    result = harmonize_genes(adata, HGNC)

    assert result.var_names.tolist() == ["H2AZ1", "MATR3"]
    np.testing.assert_array_equal(result.X, X)
    np.testing.assert_array_equal(result.layers["log1p"], log1p)


def test_obs_kept() -> None:
    adata = make_adata(["H2AFZ"])
    adata.obs["sample"] = "a"
    adata.obsm["X_pca"] = np.ones((3, 2))
    result = harmonize_genes(adata, HGNC)
    pd.testing.assert_frame_equal(result.obs, adata.obs)
    np.testing.assert_array_equal(result.obsm["X_pca"], adata.obsm["X_pca"])


def test_missing_ensembl_key_raises() -> None:
    with pytest.raises(KeyError, match="gene_ids"):
        harmonize_genes(make_adata(["H2AFZ"]), HGNC, ensembl_key="gene_ids")


def test_incomplete_hgnc_raises() -> None:
    with pytest.raises(KeyError, match="prev_symbol"):
        harmonize_genes(make_adata(["H2AFZ"]), HGNC.drop(columns="prev_symbol"))


def test_load_hgnc(tmp_path: Path) -> None:
    path = tmp_path / "hgnc_complete_set.txt"
    HGNC.assign(hgnc_id="HGNC:1", name="x").to_csv(path, sep="\t", index=False)
    hgnc = load_hgnc(path)
    assert hgnc.columns.tolist() == HGNC.columns.tolist()
    assert hgnc.loc[4, "prev_symbol"] == "OLDX|OLDA"
