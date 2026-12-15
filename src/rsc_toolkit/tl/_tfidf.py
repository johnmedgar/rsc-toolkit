"""Marker gene ranking and cluster labeling by TF-IDF on binarised expression."""

from collections.abc import Mapping, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from lager import lager
from scipy.stats import false_discovery_control, hypergeom

# Number of detection-rate bins used to match random genes to marker genes
N_DETECTION_BINS = 20


@lager
def tfidf_markers(
    adata: ad.AnnData,
    groupby: str,
    layer: str | None = None,
    n_top: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Rank marker genes for each group by TF-IDF on binarized expression.

    A gene counts as detected in a cell when its expression is > 0, so the
    result does not depend on normalization.

    Parameters
    ----------
    adata
        Annotated data matrix.
    groupby
        Key in `adata.obs` with the cluster assignments.
    layer
        Layer to use for detection. Uses `adata.X` when None.
    n_top
        Number of top-ranked genes to report per group.

    Returns
    -------
    markers
        Top `n_top` genes per group with their TF-IDF score, fraction of cells
        expressing the gene inside and outside the group, and a hypergeometric
        p-value for enrichment of detection in the group.
    scores
        TF-IDF scores for all genes, groups x genes.
    detection
        Fraction of all cells in which each gene is detected.
    """
    X = adata.layers[layer] if layer else adata.X
    detected = sp.csr_matrix(X) > 0
    groups = adata.obs[groupby].astype("category")
    n_cells = adata.n_obs
    onehot = sp.csr_matrix(
        (np.ones(n_cells), (np.arange(n_cells), groups.cat.codes.to_numpy()))
    )
    n_in = np.asarray((onehot.T @ detected).todense())  # groups x genes
    size = np.asarray(onehot.sum(axis=0)).ravel()[:, None]  # cells per group
    n_total = n_in.sum(axis=0)  # cells expressing each gene

    tf = n_in / size
    idf = np.log(n_cells / np.maximum(n_total, 1))
    tfidf = tf * idf
    frac_out = (n_total - n_in) / np.maximum(n_cells - size, 1)
    pval = hypergeom.sf(n_in - 1, n_cells, n_total, size)

    clusters = groups.cat.categories
    tables = []
    for i, cluster in enumerate(clusters):
        top = np.argsort(-tfidf[i])[:n_top]
        tables.append(
            pd.DataFrame(
                {
                    "cluster": cluster,
                    "gene": adata.var_names[top],
                    "tfidf": tfidf[i, top],
                    "frac_in": tf[i, top],
                    "frac_out": frac_out[i, top],
                    "pval": pval[i, top],
                }
            )
        )
    scores = pd.DataFrame(tfidf, index=clusters, columns=adata.var_names)
    detection = pd.Series(n_total / n_cells, index=adata.var_names)
    return pd.concat(tables, ignore_index=True), scores, detection


@lager
def label_clusters(
    scores: pd.DataFrame,
    detection: pd.Series,
    reference: Mapping[str, Sequence[str]],
    max_pval: float = 0.05,
    n_perm: int = 1000,
    seed: int = 0,
    unknown: str = "Unknown",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label each cluster with the reference cell type whose markers score highest.

    Each cluster's best score is tested against a null distribution made by
    replacing every marker of the chosen cell type with a random gene detected
    in a similar fraction of cells. P-values are adjusted across clusters with
    Benjamini-Hochberg, but not for picking the best of many cell types. The
    runner-up cell type and the margin between the two best scores are reported
    so that close calls can be identified.

    Parameters
    ----------
    scores
        TF-IDF scores, clusters x genes, as returned by `tfidf_markers`.
    detection
        Fraction of all cells in which each gene is detected, as returned by
        `tfidf_markers`. Used to match random genes to marker genes.
    reference
        Marker genes for each reference cell type. Genes prefixed with "-" are
        negative markers, expected to be absent from the cell type. Genes absent
        from `scores` score zero, so a cell type is not scored on its few
        remaining genes.
    max_pval
        Clusters whose adjusted p-value is above this are labelled `unknown`.
    n_perm
        Number of random gene sets. The smallest possible p-value is
        1 / (n_perm + 1).
    seed
        Seed for drawing random gene sets.
    unknown
        Label for clusters that match no reference cell type.

    Returns
    -------
    calls
        For each cluster: `label`, the best `score`, the `runner_up` cell type,
        its `runner_up_score`, the `margin` between the two scores, and the
        `pval` and Benjamini-Hochberg adjusted `padj` of the best score.
    ref_scores
        Score of each reference cell type, clusters x cell types: the mean TF-IDF
        score of its positive markers minus that of its negative markers.
    """
    # Extra zero column: get_indexer gives -1 for missing genes, which selects it
    values = np.column_stack([scores.to_numpy(), np.zeros(len(scores))])
    columns = {
        cell_type: _marker_columns(scores.columns, markers)
        for cell_type, markers in reference.items()
    }
    ref_scores = pd.DataFrame(
        {cell_type: _set_scores(values, *cols) for cell_type, cols in columns.items()},
        index=scores.index,
    )

    best = ref_scores.idxmax(axis=1)
    best_score = ref_scores.max(axis=1)
    others = ref_scores.mask(ref_scores.columns.to_numpy() == best.to_numpy()[:, None])
    # A single reference cell type has no runner-up
    runner_up = others.fillna(-np.inf).idxmax(axis=1).where(others.notna().any(axis=1))
    runner_up_score = others.max(axis=1)

    bins = pd.qcut(
        detection.reindex(scores.columns),
        N_DETECTION_BINS,
        labels=False,
        duplicates="drop",
    ).to_numpy()
    pvals = _null_pvals(values, columns, ref_scores.to_numpy(), bins, n_perm, seed)
    pval = pvals[np.arange(len(pvals)), ref_scores.columns.get_indexer(best)]
    padj = false_discovery_control(pval)

    calls = pd.DataFrame(
        {
            "label": best.where(padj <= max_pval, unknown),
            "score": best_score,
            "runner_up": runner_up,
            "runner_up_score": runner_up_score,
            "margin": best_score - runner_up_score,
            "pval": pval,
            "padj": padj,
        }
    )
    return calls, ref_scores


def _null_pvals(
    values: np.ndarray,
    columns: Mapping[str, tuple[np.ndarray, np.ndarray]],
    observed: np.ndarray,
    bins: np.ndarray,
    n_perm: int,
    seed: int,
) -> np.ndarray:
    """Empirical p-value of each observed score, clusters x cell types.

    Each cell type is compared against `n_perm` random gene sets matched to its
    markers by detection rate.
    """
    rng = np.random.default_rng(seed)
    pvals = np.empty_like(observed)
    for i, (positive, negative) in enumerate(columns.values()):
        null = _set_scores(
            values,
            _matched_columns(positive, bins, n_perm, rng),
            _matched_columns(negative, bins, n_perm, rng),
        )
        n_extreme = (null >= observed[:, [i]]).sum(axis=1)
        pvals[:, i] = (1 + n_extreme) / (n_perm + 1)
    return pvals


def _matched_columns(
    columns: np.ndarray, bins: np.ndarray, n_perm: int, rng: np.random.Generator
) -> np.ndarray:
    """Random columns from the same detection bin as each column, n_perm x k.

    Missing genes (column -1) stay missing.
    """
    sampled = np.full((n_perm, len(columns)), -1)
    for j, column in enumerate(columns):
        if column >= 0:
            sampled[:, j] = rng.choice(np.flatnonzero(bins == bins[column]), n_perm)
    return sampled


def _marker_columns(
    genes: pd.Index, markers: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Column indices of positive and "-" prefixed negative markers, -1 if missing."""
    positive = [g for g in markers if not g.startswith("-")]
    negative = [g.removeprefix("-") for g in markers if g.startswith("-")]
    if not positive:
        raise ValueError(f"Reference needs at least one positive marker: {markers}")
    return genes.get_indexer(positive), genes.get_indexer(negative)


def _set_scores(
    values: np.ndarray, positive: np.ndarray, negative: np.ndarray
) -> np.ndarray:
    """Mean of positive minus mean of negative columns, over the last index axis.

    Column arrays of shape (k,) give one score per cluster; arrays of shape
    (n_perm, k) give clusters x n_perm scores.
    """
    score = values[:, positive].mean(axis=-1)
    if negative.shape[-1]:
        score -= values[:, negative].mean(axis=-1)
    return score
