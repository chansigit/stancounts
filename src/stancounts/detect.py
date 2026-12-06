"""Heuristics to detect whether data is log1p-normalized and determine the log base."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from stancounts.core import INV_LOG1P, integer_fraction, twice_counts


def _sample_rows(X, n: int, rng: np.random.RandomState):
    """Get indices of up to *n* random rows."""
    n_rows = X.shape[0]
    if n_rows <= n:
        return np.arange(n_rows)
    return rng.choice(n_rows, n, replace=False)


def _row_nonzero(X, i, X_csr=None):
    """Return the nonzero values of row *i* as a 1-D ndarray."""
    if X_csr is not None:
        s, e = X_csr.indptr[i], X_csr.indptr[i + 1]
        return X_csr.data[s:e]
    row = np.asarray(X[i]).ravel()
    return row[row != 0]


def _integer_ratio_score(values: np.ndarray, tol: float = 0.01) -> float:
    """Fraction of values whose ratio to the minimum is near-integer."""
    nz = values[values > 0]
    if len(nz) < 5:
        return 0.0
    min_val = nz.min()
    ratios = nz / min_val
    deviations = np.abs(ratios - np.round(ratios))
    return float((deviations < tol).sum() / len(deviations))


def _is_integer_data(X, X_csr, idx) -> bool:
    """Check if the data is already integer-valued (raw counts)."""
    for i in idx:
        row = _row_nonzero(X, i, X_csr)
        if len(row) > 0 and not np.allclose(row, np.round(row), atol=1e-6):
            return False
    return True


def detect_normalization(
    X,
    *,
    n_sample: int = 200,
    seed: int = 0,
) -> dict:
    """Detect whether *X* is log1p-normalized and determine the log base.

    Parameters
    ----------
    X : array-like or sparse matrix
        Expression matrix (cells x genes).
    n_sample : int
        Number of cells to sample for the heuristic.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict with keys:
        ``is_log1p`` : bool
            Whether the data appears to be log1p-normalized.
        ``is_log1p_twice`` : bool
            Whether normalize_total + log1p were applied twice (scanpy run again on log1p
            data), which ``reverse_log1p(base="e_twice")`` undoes; base ``'e_twice'``.
        ``is_linear`` : bool
            Whether the data appears scaled per cell without a log (CPM,
            counts / size factor), which ``reverse_log1p(base="linear")`` undoes.
        ``base`` : str or None
            Best-guess log base (``'e'``, ``'2'``, ``'10'``), ``'linear'``, or None.
        ``scores`` : dict
            Per-base integer-ratio scores (higher = more likely), ``'linear'`` included.
        ``is_integer`` : bool
            Whether the raw data is already integer-valued.
        ``max_value`` : float
            Maximum value in the sampled data.
    """
    rng = np.random.RandomState(seed)
    idx = _sample_rows(X, n_sample, rng)

    X_csr = X.tocsr() if sp.issparse(X) else None

    is_int = _is_integer_data(X, X_csr, idx)

    # Sample max value and cache per-row nonzero vectors (reused across bases)
    rows = [_row_nonzero(X, i, X_csr) for i in idx]
    max_val = float(max((r.max() for r in rows if r.size), default=0.0))

    scores = {}
    for base_name, inv_fn in INV_LOG1P.items():
        cell_scores = []
        for nz in rows:
            if len(nz) < 5:
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                inv = inv_fn(nz.astype(np.float64))
            if not np.all(np.isfinite(inv)):
                continue
            cell_scores.append(_integer_ratio_score(inv))
        scores[base_name] = float(np.mean(cell_scores)) if cell_scores else 0.0

    log_scores = {b: s for b, s in scores.items() if b != "linear"}
    best_base, best_score = max(log_scores.items(), key=lambda kv: kv[1])

    # Decision:
    # - Integer data with large max → raw counts
    # - Otherwise, a best-base score above 0.7 indicates log1p
    if is_int and max_val > 20:
        is_log1p = False
        detected_base = None
    elif best_score > 0.7:
        is_log1p = True
        detected_base = best_base
    else:
        is_log1p = False
        detected_base = None

    # Linear per-cell scaling (CPM, counts / size factor): not integer, no negative value, and in each cell the
    # values are integer multiples of the smallest one. Recovery divides by that smallest value and rounds, so
    # the pattern must hold for nearly every value: a TPM matrix (divided by gene length too) or a corrected
    # one does not show it. It beats a log base that scores lower: values in the hundreds (normalize_total to
    # 1e4 without a log) give expm1 results so large that their ratios look integer (2026-12-05: log10 0.73
    # against linear 1.0 made counts of 2e9). A tie stays log1p.
    is_linear = (not is_int and scores["linear"] > 0.95 and scores["linear"] > best_score
                 and not any((r < 0).any() for r in rows))
    if is_linear:
        is_log1p = False
        detected_base = "linear"

    # normalize_total + log1p twice: expm1(x) = a * log1p(s * c) per cell. Like linear, it beats a model that
    # scores lower; with many count-1 genes a single log base scores about 0.7 on it (GSE164522: 0.69).
    twice = []
    for nz in rows:
        nz = nz[nz > 0]
        if len(nz) < 5 or np.unique(nz).size < 3:  # one or two levels fit any s: no evidence
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            c = twice_counts(np.expm1(nz.astype(np.float64)))
        if np.all(np.isfinite(c)):
            twice.append(integer_fraction(c))
    scores["e_twice"] = float(np.mean(twice)) if twice else 0.0
    # A single log1p is twice's limit s -> 0 and scores about 0.98 there, so twice must win by a margin.
    is_twice = (not is_int and scores["e_twice"] > 0.95 and scores["e_twice"] > max(best_score, scores["linear"]) + 0.05
                and not any((r < 0).any() for r in rows))
    if is_twice:
        is_log1p = is_linear = False
        detected_base = "e_twice"

    return {
        "is_log1p": is_log1p,
        "is_linear": is_linear,
        "is_log1p_twice": is_twice,
        "base": detected_base,
        "scores": scores,
        "is_integer": is_int,
        "max_value": max_val,
    }


def is_log1p_normalized(X, **kwargs) -> bool:
    """Convenience wrapper: returns True if *X* appears log1p-normalized."""
    return detect_normalization(X, **kwargs)["is_log1p"]
