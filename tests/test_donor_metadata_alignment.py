"""Regression tests for cohort donor_metadata alignment and duplicate index checks."""
from __future__ import annotations

import warnings
import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import isocline


def _make_de_fixture():
    rng = np.random.default_rng(11)
    donors = [f"d{i}" for i in range(6) for _ in range(15)]
    conds = ["ctrl", "ctrl", "ctrl", "trt", "trt", "trt"]
    X = rng.poisson(4.0, size=(len(donors), 12)).astype(np.float32)
    X[45:, :4] += rng.poisson(6.0, size=(45, 4)).astype(np.float32)
    adata = ad.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"donor": donors}, index=[f"cell_{i}" for i in range(len(donors))]),
        var=pd.DataFrame(index=[f"G{j}" for j in range(12)]),
    )
    exact_meta = pd.DataFrame(
        {"cond": pd.Categorical(conds, categories=["ctrl", "trt"]), "batch": ["b0", "b1", "b0", "b0", "b1", "b0"]},
        index=[f"d{i}" for i in range(6)],
    )
    cohort_meta = pd.DataFrame(
        {
            "cond": pd.Categorical(conds + ["veh", "veh", "veh"], categories=["ctrl", "trt", "veh"]),
            "batch": ["b0", "b1", "b0", "b0", "b1", "b0", np.nan, np.nan, np.nan],
        },
        index=[f"d{i}" for i in range(9)],
    )
    return adata, exact_meta, cohort_meta


def test_de_cohort_donor_metadata_ignores_absent_donors_and_levels():
    adata, exact_meta, cohort_meta = _make_de_fixture()
    ref = isocline.de(adata, "donor", "~ cond", "cond", donor_metadata=exact_meta, block="batch", basis=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = isocline.de(adata, "donor", "~ cond", "cond", donor_metadata=cohort_meta, block="batch", basis=None)
    assert not [w for w in caught if "rank-deficient" in str(w.message)]
    assert res.diagnostics["n_donors"] == 6 and np.isfinite(res.diagnostics["d0_global"])
    np.testing.assert_allclose(res.table["log2fc"].to_numpy(), ref.table["log2fc"].to_numpy(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(res.table["pval"].to_numpy(), ref.table["pval"].to_numpy(), rtol=1e-10, atol=1e-10)

    off = np.vstack([np.full((6, adata.n_vars), 0.2), np.full((3, adata.n_vars), np.nan)])
    wt = pd.DataFrame(np.ones((9, adata.n_vars)), index=cohort_meta.index)
    wt.iloc[6:] = np.nan
    ref_o = isocline.de(adata, "donor", "~ cond", "cond", donor_metadata=exact_meta, offset=off[:6], weights=wt.iloc[:6], basis=None)
    res_o = isocline.de(adata, "donor", "~ cond", "cond", donor_metadata=cohort_meta, offset=off, weights=wt, basis=None)
    np.testing.assert_allclose(res_o.table["log2fc"].to_numpy(), ref_o.table["log2fc"].to_numpy(), rtol=1e-10, atol=1e-10)


def test_de_and_bulk_reject_duplicate_metadata_index():
    adata, exact_meta, _ = _make_de_fixture()
    dup_meta = pd.concat([exact_meta, exact_meta.iloc[[0]]])
    with pytest.raises(ValueError, match="duplicate"):
        isocline.de(adata, "donor", "~ cond", "cond", donor_metadata=dup_meta, basis=None)
    counts = pd.DataFrame(np.full((6, 5), 20.0), index=exact_meta.index, columns=[f"G{j}" for j in range(5)])
    with pytest.raises(ValueError, match="duplicate"):
        isocline.bulk(counts, dup_meta, formula="~ cond", contrast="cond")


def test_bulk_dataframe_drops_unused_categorical_levels():
    rng = np.random.default_rng(13)
    meta = pd.DataFrame(
        {"cond": pd.Categorical(["ctrl"] * 3 + ["trt"] * 3 + ["veh"] * 2, categories=["ctrl", "trt", "veh"])},
        index=[f"s{i}" for i in range(8)],
    )
    counts = pd.DataFrame(rng.poisson(25.0, size=(6, 10)).astype(np.float64), index=[f"s{i}" for i in range(6)], columns=[f"G{j}" for j in range(10)])
    counts.iloc[3:, :3] += 30.0
    ref_meta = meta.iloc[:6].copy()
    ref_meta["cond"] = ref_meta["cond"].cat.remove_unused_categories()
    ref = isocline.bulk(counts, ref_meta, formula="~ cond", contrast="cond")
    res = isocline.bulk(counts, meta, formula="~ cond", contrast="cond")
    np.testing.assert_allclose(res.table["pval"].to_numpy(), ref.table["pval"].to_numpy(), rtol=1e-10, atol=1e-10)
