"""Tests for stancounts.get_counts (source selection + recovery)."""

import anndata
import numpy as np
import pytest
import scipy.sparse as sp

import stancounts
from stancounts import CountsUnavailable, get_counts


def _counts(n_cells=120, n_genes=60, seed=0):
    rng = np.random.RandomState(seed)
    return rng.poisson(0.6, size=(n_cells, n_genes)).astype(np.float64)


def _lognorm(counts, target_sum=1e4):
    lib = counts.sum(axis=1, keepdims=True)
    lib[lib == 0] = 1
    return np.log1p(counts / lib * target_sum)


def test_from_counts_layer():
    counts = _counts()
    ad = anndata.AnnData(X=_lognorm(counts))
    ad.layers["counts"] = sp.csr_matrix(counts)
    res = get_counts(ad)
    assert res["source"] == "layer:counts"
    np.testing.assert_array_equal(np.asarray(res["counts"].todense()), counts)


def test_whitelist_beats_X():
    counts = _counts()
    ad = anndata.AnnData(X=sp.csr_matrix(counts))  # X is integer too
    ad.layers["raw_counts"] = sp.csr_matrix(counts)
    res = get_counts(ad)
    assert res["source"] == "layer:raw_counts"  # whitelist checked before X


def test_from_X_integer():
    counts = _counts()
    ad = anndata.AnnData(X=sp.csr_matrix(counts))
    res = get_counts(ad)
    assert res["source"] == "X"
    np.testing.assert_array_equal(np.asarray(res["counts"].todense()), counts)


def test_from_raw_aligned():
    counts = _counts(n_genes=60)
    ad = anndata.AnnData(X=_lognorm(counts[:, :40]))  # adata has 40 genes
    ad.var_names = [f"G{i}" for i in range(40)]
    raw = anndata.AnnData(X=sp.csr_matrix(counts))    # raw has 60 genes (superset)
    raw.var_names = [f"G{i}" for i in range(60)]
    ad.raw = raw
    res = get_counts(ad)
    assert res["source"] == "raw"
    assert res["counts"].shape == (counts.shape[0], 40)
    np.testing.assert_array_equal(np.asarray(res["counts"].todense()), counts[:, :40])


def test_recovered_from_log1p():
    counts = _counts()
    ad = anndata.AnnData(X=sp.csr_matrix(_lognorm(counts)))  # only log1p X, no counts
    res = get_counts(ad)
    assert res["source"] == "recovered"
    np.testing.assert_array_equal(np.asarray(res["counts"].todense()), counts)


def test_velocity_layers_not_mistaken_for_counts():
    counts = _counts()
    ad = anndata.AnnData(X=sp.csr_matrix(_lognorm(counts)))
    ad.layers["spliced"] = sp.csr_matrix(_counts(seed=1))    # integer, but velocity
    ad.layers["unspliced"] = sp.csr_matrix(_counts(seed=2))
    res = get_counts(ad)
    assert res["source"] == "recovered"  # spliced/unspliced excluded -> recover from X


def _scaled(counts):
    """A scaled (z-scored) matrix with negatives — neither integer nor log1p."""
    ln = _lognorm(counts)
    return (ln - ln.mean(0)) / (ln.std(0) + 1e-8)


def test_recovered_from_log1p_layer_when_X_scaled():
    # X is scaled (has negatives): not integer, not log1p. The recoverable signal
    # lives in a log1p layer -> recover from the layer instead of giving up.
    counts = _counts()
    ad = anndata.AnnData(X=_scaled(counts))
    ad.layers["lognorm"] = sp.csr_matrix(_lognorm(counts))
    res = get_counts(ad)
    assert res["source"] == "recovered:layer:lognorm"
    np.testing.assert_array_equal(np.asarray(res["counts"].todense()), counts)


def test_recovery_prefers_normalized_named_layer():
    # Among multiple log1p layers, one whose name hints at normalized data wins.
    counts = _counts()
    ad = anndata.AnnData(X=_scaled(counts))
    ad.layers["aaa_other"] = sp.csr_matrix(_lognorm(_counts(seed=9)))  # log1p but unhinted
    ad.layers["data"] = sp.csr_matrix(_lognorm(counts))                # hinted -> preferred
    res = get_counts(ad)
    assert res["source"] == "recovered:layer:data"
    np.testing.assert_array_equal(np.asarray(res["counts"].todense()), counts)


def test_scaled_X_no_recoverable_layer_raises():
    # X scaled, no integer layer and no log1p layer -> genuinely unavailable.
    ad = anndata.AnnData(X=_scaled(_counts()))
    with pytest.raises(CountsUnavailable):
        get_counts(ad)


def test_unavailable_raises():
    rng = np.random.RandomState(0)
    floats = rng.uniform(0.1, 5.0, size=(50, 30))  # non-integer, not log1p of counts
    ad = anndata.AnnData(X=floats)
    with pytest.raises(CountsUnavailable):
        get_counts(ad, allow_recovery=False)


def test_custom_prefer_and_exclude_override():
    counts = _counts()
    ad = anndata.AnnData(X=sp.csr_matrix(_lognorm(counts)))
    ad.layers["my_counts"] = sp.csr_matrix(counts)
    # "my_counts" not in default whitelist -> would recover; custom prefer picks it
    res = get_counts(ad, prefer_layers=("my_counts",))
    assert res["source"] == "layer:my_counts"
    # excluding it -> falls back to recovery from X
    res2 = get_counts(ad, prefer_layers=("my_counts",), exclude_layers=("my_counts",))
    assert res2["source"] == "recovered"


def test_recovered_from_linearly_scaled_X():
    # CPM without a log (3CA's Geistlinger2020_ovarian, 2026-12-04): per cell an integer multiple of the
    # smallest value, so the counts come back exactly.
    counts = _counts()
    lib = counts.sum(axis=1, keepdims=True)
    ad = anndata.AnnData(X=sp.csr_matrix((counts / lib * 1e6).astype(np.float32)))
    res = get_counts(ad)
    assert (res["source"], res["base"]) == ("recovered", "linear")
    np.testing.assert_array_equal(np.asarray(res["counts"].todense()), counts)


def test_linear_beats_a_log_base_on_moderate_values():
    # normalize_total to 1e4 without a log: values in the hundreds, whose expm1 is so large that a log base
    # scored above 0.7 and took the recovery, giving counts of 2e9 (2026-12-05). Linear scores 1.0 and wins.
    rng = np.random.RandomState(0)
    mu = rng.gamma(0.3, 2.0, size=1000)
    counts = rng.poisson(mu[None, :] * rng.uniform(0.5, 2, size=(200, 1))).astype(np.float64)
    lib = counts.sum(axis=1, keepdims=True)
    X = sp.csr_matrix(counts / lib * 1e4)
    det = stancounts.detect_normalization(X)
    assert det["is_linear"] and not det["is_log1p"] and max(det["scores"][b] for b in ("e", "2", "10")) > 0.7
    res = get_counts(anndata.AnnData(X=X))
    assert (res["source"], res["base"]) == ("recovered", "linear")
    np.testing.assert_array_equal(np.asarray(res["counts"].todense()), counts)
    # read as log1p it overflows, and says so instead of returning wrapped int32 values
    with pytest.raises(OverflowError, match="not log1p base 10"):
        stancounts.reverse_log1p(X, base="10")


def test_recovered_from_log1p_applied_twice():
    # scanpy's normalize_total + log1p run again on log1p data (Bai et al.'s GSE164522, 2026-12-05): a single
    # log base scores about 0.7, e_twice 1.0; the counts come back exactly.
    rng = np.random.RandomState(0)
    mu = rng.gamma(0.3, 2.0, size=1000)
    counts = rng.poisson(mu[None, :] * rng.uniform(0.5, 2, size=(200, 1))).astype(np.float64)
    once = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 1e4)
    X = sp.csr_matrix(np.log1p(once / once.sum(axis=1, keepdims=True) * 1e4))
    det = stancounts.detect_normalization(X)
    assert det["is_log1p_twice"] and det["base"] == "e_twice" and not det["is_log1p"] and not det["is_linear"]
    res = get_counts(anndata.AnnData(X=X))
    assert (res["source"], res["base"]) == ("recovered", "e_twice")
    np.testing.assert_array_equal(np.asarray(res["counts"].todense()), counts)
    # a single log1p is not taken for twice
    assert stancounts.detect_normalization(sp.csr_matrix(once))["base"] == "e"


def test_tpm_like_X_not_recovered():
    # Divided by gene length as well (TPM): the per-cell ratios are no integers, so nothing is recovered.
    counts = _counts()
    length = np.random.RandomState(1).uniform(500, 5000, counts.shape[1])
    tpm = counts / length
    tpm = tpm / tpm.sum(axis=1, keepdims=True) * 1e6
    with pytest.raises(CountsUnavailable):
        get_counts(anndata.AnnData(X=sp.csr_matrix(tpm)))

