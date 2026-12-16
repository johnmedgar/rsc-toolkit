"""Harmonize gene names across datasets using the HGNC table."""

import logging
from copy import deepcopy

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from lager import lager

from ..io._loader import HGNC_COLUMNS

__all__ = ["harmonize_genes"]

logger = logging.getLogger(__name__)

# Matched anywhere in a value, to drop prefixes like "GRCh38_" and versions like ".12"
ENSEMBL_PATTERN = r"(ENS[A-Z]*G\d{11})"
# Renaming rules in order of priority; the first that gives a name is used
RULES = ["ensembl", "approved", "previous", "alias", "ensembl_id", "unmapped"]


@lager
def harmonize_genes(
    adata: ad.AnnData,
    hgnc: pd.DataFrame,
    ensembl_key: str | None = None,
    use_aliases: bool = False,
    non_integer_counts: bool = False,
) -> ad.AnnData:
    """Rename genes to HGNC approved symbols, or Ensembl IDs, and sum duplicates.

    Puts datasets annotated with different gene annotations on one naming
    scheme before concatenation. Each gene is renamed by the first rule that
    applies:

    1. `ensembl`: its Ensembl ID is in HGNC; use the approved symbol of that ID.
    2. `approved`: its name is an approved symbol; keep it.
    3. `previous`: its name is a previous symbol of exactly one approved symbol;
       use that symbol.
    4. `alias`: only with `use_aliases`, as for previous symbols.
    5. `ensembl_id`: it has an Ensembl ID; use the ID.
    6. `unmapped`: keep its name.

    Suffixes added by `var_names_make_unique`, like "MATR3-1", are never
    stripped, as they mark distinct genes. Genes that end up with the same
    name are summed. That needs raw counts in `X` and no layers, which may hold
    transformed values that can't be summed. When no genes share a name, the
    values of `X` and the layers are unchanged.

    Parameters
    ----------
    adata
        Annotated data matrix with gene names in `var_names`.
    hgnc
        HGNC table, as returned by `rsc_toolkit.io.load_hgnc`.
    ensembl_key
        Column of `adata.var` with Ensembl gene IDs. An ID is found anywhere in
        a value, dropping genome prefixes like "GRCh38_" and version suffixes;
        values without one count as missing. Rules 1 and 5 are skipped if None.
    use_aliases
        Whether to rename genes by alias symbols. Aliases are mostly old clone
        names, like "AC019080.1" for "AGPS-DT".
    non_integer_counts
        Whether to sum genes when `X` holds non-integer values. Set it to
        explicitly allow counts that are not whole numbers, such as ambient
        RNA-corrected counts from SoupX that were not rounded. Values must
        still be non-negative.

    Returns
    -------
    adata
        A new AnnData with the summed `X`, and copies of the layers, `obs`,
        `obsm`, `obsp` and `uns`. `varm` and `varp` are dropped. `var` holds
        the `original_name`, extracted Ensembl ID (`gene_ids`, "" if missing)
        and rule (`harmonized_by`) of each gene. For summed genes, each column
        holds its unique non-empty values joined by "|", so the columns don't
        line up by position, e.g. three names may have two IDs and one rule.

    Raises
    ------
    ValueError
        If genes share a name and `adata` has layers, or `X` holds negative or
        NaN values, or non-integer values without `non_integer_counts`.
    """
    missing = set(HGNC_COLUMNS).difference(hgnc.columns)
    if missing:
        raise KeyError(f"HGNC table lacks columns: {sorted(missing)}")

    names = pd.Series(adata.var_names.to_numpy(), dtype=str)
    ids = _ensembl_ids(adata.var, ensembl_key)
    candidates = _candidates(names, ids, hgnc, use_aliases)
    var = pd.DataFrame(
        {
            "original_name": names,
            "gene_ids": ids,
            "harmonized_by": candidates.notna().idxmax(axis=1),
        }
    )
    var.index = pd.Index(candidates.bfill(axis=1).iloc[:, 0], dtype=str)

    counts = var["harmonized_by"].value_counts().reindex(RULES, fill_value=0)
    logger.info(f"Genes renamed by rule: {counts.to_dict()}")
    return _sum_duplicates(adata, var, non_integer_counts)


def _ensembl_ids(var: pd.DataFrame, key: str | None) -> pd.Series:
    """Ensembl gene ID found in each value of `var[key]`, "" if none."""
    if key is None:
        return pd.Series("", index=range(len(var)))
    if key not in var:
        raise KeyError(f"{key!r} is not a column of adata.var")
    values = pd.Series(var[key].to_numpy(), dtype=str)
    return values.str.extract(ENSEMBL_PATTERN, expand=False).fillna("")


def _candidates(
    names: pd.Series, ids: pd.Series, hgnc: pd.DataFrame, use_aliases: bool
) -> pd.DataFrame:
    """Name each rule gives each gene, NaN where it doesn't apply, genes x rules."""
    approved = set(hgnc["symbol"].dropna())
    alias = names.map(_symbol_map(hgnc, "alias_symbol")) if use_aliases else None
    return pd.DataFrame(
        {
            "ensembl": ids.map(_symbol_map(hgnc, "ensembl_gene_id")),
            "approved": names.where(names.isin(approved)),
            "previous": names.map(_symbol_map(hgnc, "prev_symbol")),
            "alias": alias,
            "ensembl_id": ids.where(ids != ""),
            "unmapped": names,
        },
        columns=RULES,
    )


def _symbol_map(hgnc: pd.DataFrame, column: str) -> pd.Series:
    """Approved symbol of each name in a "|" separated HGNC column.

    Names that map to more than one approved symbol are left out.
    """
    pairs = hgnc[[column, "symbol"]].dropna()
    pairs = pairs.assign(**{column: pairs[column].str.split("|")}).explode(column)
    pairs[column] = pairs[column].str.strip()
    pairs = pairs[pairs[column] != ""].drop_duplicates()
    unique = ~pairs[column].duplicated(keep=False)
    return pairs[unique].set_index(column)["symbol"]


def _sum_duplicates(
    adata: ad.AnnData, var: pd.DataFrame, non_integer_counts: bool
) -> ad.AnnData:
    """AnnData with the counts of genes sharing a name in `var.index` summed."""
    codes, unique = pd.factorize(var.index)
    shared = var.index[var.index.duplicated()].unique()
    # anndata >= 0.14 also lists X as layers[None]
    layers = {k: v for k, v in adata.layers.items() if k is not None}
    if len(shared):
        _check_summable(adata.X, list(layers), shared, non_integer_counts)
        n_summed = len(var) - len(unique) + len(shared)
        logger.info(
            f"Summed {n_summed} genes into {len(shared)} shared names: "
            f"{list(shared[:10])}"
        )
    summed_var = var.groupby(level=0, sort=False).agg(_join_unique).reindex(unique)
    return ad.AnnData(
        X=_sum_columns(adata.X, codes, len(unique)),
        obs=adata.obs.copy(),
        var=summed_var,
        uns=deepcopy(adata.uns),
        obsm=deepcopy(dict(adata.obsm)),
        obsp=deepcopy(dict(adata.obsp)),
        # Only reached without layers when genes are summed
        layers=deepcopy(layers),
    )


def _check_summable(
    X: np.ndarray | sp.spmatrix | sp.sparray,
    layers: list[str],
    shared: pd.Index,
    non_integer_counts: bool,
) -> None:
    """Raise unless genes sharing a name can be summed: counts in X, no layers."""
    names = f"{len(shared)} names are shared by several genes, e.g. {list(shared[:5])}"
    if layers:
        raise ValueError(
            f"{names}, but their values can't be summed while adata has layers "
            f"{layers}, which may be transformed. Keep raw counts in X and delete "
            "the layers."
        )
    values = X if isinstance(X, np.ndarray) else X.data
    # `not >=` also catches NaN
    if values.size and not values.min() >= 0:
        raise ValueError(
            f"{names}, but their values can't be summed as X holds negative or "
            "NaN values, which are not counts."
        )
    if not non_integer_counts and not np.array_equal(values, np.round(values)):
        raise ValueError(
            f"{names}, but their values can't be summed as X holds non-integer "
            "values. Pass non_integer_counts=True to sum counts that are not whole "
            "numbers, such as those corrected by SoupX."
        )


def _sum_columns(
    X: np.ndarray | sp.spmatrix | sp.sparray, codes: np.ndarray, n_groups: int
) -> np.ndarray | sp.spmatrix | sp.sparray:
    """Sum the columns of `X` with the same code, keeping its type and dtype."""
    n_genes = X.shape[1]
    indicator = sp.csr_matrix(
        (np.ones(n_genes, dtype=X.dtype), (np.arange(n_genes), codes)),
        shape=(n_genes, n_groups),
    )
    if isinstance(X, np.ndarray):
        return np.asarray(X @ indicator)
    return (X @ indicator).asformat(X.format)


def _join_unique(values: pd.Series) -> str:
    """Unique non-empty values joined by "|"."""
    return "|".join(v for v in values.unique() if v)
