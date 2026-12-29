"""Regression tests for NumPy 2.6 np.require compatibility and buffer flags."""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import isocline
from isocline import _backends as be, _scale as api, math_core


def _unaligned_view(arr: np.ndarray) -> np.ndarray:
    """Return an unaligned view with identical shape, dtype, and values."""
    nbytes = arr.size * arr.dtype.itemsize
    raw = np.zeros(nbytes + 1, dtype=np.uint8)
    view = np.ndarray(shape=arr.shape, dtype=arr.dtype, buffer=raw[1:])
    view[...] = arr
    assert not view.flags.aligned
    return view


def test_backends_np_require_no_deprecation_and_enforces_ca():
    if be._load_cpp_lib() is None:
        pytest.skip("requires native library")

    rng = np.random.default_rng(17)
    raw = rng.poisson(2.0, (24, 16)).astype(np.float64)
    raw[:, 0] = 1.0
    scaled = raw * (1000.0 / np.maximum(1.0, raw.sum(axis=1)))[:, None]
    csr = sp.csr_matrix(scaled)

    # Non-contiguous / unaligned inputs to exercise np.require copies for C++ buffers.
    csr_strided = csr.copy()
    csr_strided.indptr = np.repeat(csr.indptr, 2)[::2]
    csr_strided.data = _unaligned_view(csr.data)
    assert not csr_strided.indptr.flags.c_contiguous
    assert not csr_strided.data.flags.aligned

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        ref_total, ref_what = be.csr_scan_cpp(csr)
        got_total, got_what = be.csr_scan_cpp(csr_strided)
    np.testing.assert_array_equal(got_total, ref_total)
    assert got_what == ref_what

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        ref_steps, ref_frac = be.umi_rows_cpp(csr, False, api._UMI_TOL)
        got_steps, got_frac = be.umi_rows_cpp(csr_strided, False, api._UMI_TOL)
        # Also test convert=True with non-contiguous steps (exercises _backends.py:590).
        strided_steps = np.repeat(ref_steps, 2)[::2]
        assert not strided_steps.flags.c_contiguous
        counts_ref = be.umi_rows_cpp(csr, False, api._UMI_TOL, convert=True, steps=ref_steps)
        counts_got = be.umi_rows_cpp(csr_strided, False, api._UMI_TOL, convert=True, steps=strided_steps)
    np.testing.assert_array_equal(got_steps, ref_steps)
    np.testing.assert_array_equal(got_frac, ref_frac)
    np.testing.assert_array_equal(counts_got, counts_ref)


def test_ordered_cells_np_require_no_deprecation_and_enforces_ca():
    lib = be._load_cpp_lib()
    if lib is None:
        pytest.skip("requires native library")

    rng = np.random.default_rng(42)
    n_cells, n_genes, n_donors, n_states = 40, 12, 4, 2
    Y = sp.csr_matrix(rng.poisson(2.0, (n_cells, n_genes)).astype(np.float64))
    sample = np.repeat(np.arange(n_donors, dtype=np.int64), n_cells // n_donors)
    state = (np.arange(n_cells, dtype=np.int64) % n_states)

    Y_noncontig = Y.copy()
    Y_noncontig.indices = np.repeat(Y.indices, 2)[::2]
    Y_noncontig.data = _unaligned_view(Y.data)
    Y_noncontig.indptr = np.repeat(Y.indptr, 2)[::2]
    sample_strided = np.repeat(sample, 2)[::2]
    state_strided = np.repeat(state, 2)[::2]

    assert not Y_noncontig.indices.flags.c_contiguous
    assert not Y_noncontig.data.flags.aligned
    assert not Y_noncontig.indptr.flags.c_contiguous
    assert not sample_strided.flags.c_contiguous
    assert not state_strided.flags.c_contiguous

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        oc_ref = math_core.OrderedCells(Y, sample, state, n_states, n_donors, lib)
        oc = math_core.OrderedCells(Y_noncontig, sample_strided, state_strided, n_states, n_donors, lib)
        st_ref = oc_ref.collect(Y, 1000, "cpp")
        st = oc.collect(Y_noncontig, 1000, "cpp")
        oc.arrange(state_strided)

    for arr in (oc.indices, oc.values, oc.indptr, oc.d):
        assert arr.flags.c_contiguous
        assert arr.flags.aligned
    np.testing.assert_array_equal(st["C"], st_ref["C"])
    np.testing.assert_array_equal(st["L"], st_ref["L"])


def test_bulk_and_de_zero_deprecation_with_fortran_and_c_inputs():
    rng = np.random.default_rng(7)
    n_samples, n_genes = 8, 20
    counts_c = np.ascontiguousarray(rng.poisson(15, (n_samples, n_genes)), dtype=np.float64)
    counts_f = np.asfortranarray(counts_c)
    assert counts_c.flags.c_contiguous and not counts_f.flags.c_contiguous

    sample_ids = [f"S{i}" for i in range(n_samples)]
    gene_ids = [f"G{j}" for j in range(n_genes)]
    md = pd.DataFrame(
        {"group": ["ctrl"] * 4 + ["trt"] * 4},
        index=sample_ids,
    )
    df_c = pd.DataFrame(counts_c, index=sample_ids, columns=gene_ids)
    df_f = pd.DataFrame(counts_f, index=sample_ids, columns=gene_ids)

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        res_c = isocline.bulk(df_c, md, "~ group", "group[T.trt]")
        res_f = isocline.bulk(df_f, md, "~ group", "group[T.trt]")
    pd.testing.assert_frame_equal(res_c.table, res_f.table)

    n_cells, n_donors = 48, 6
    cell_counts = rng.poisson(2.5, (n_cells, n_genes)).astype(np.float64)
    obs = pd.DataFrame(
        {
            "donor": [f"D{i % n_donors}" for i in range(n_cells)],
            "group": ["ctrl" if (i % n_donors) < 3 else "trt" for i in range(n_cells)],
        },
        index=[f"cell_{i}" for i in range(n_cells)],
    )
    var = pd.DataFrame(index=gene_ids)
    adata = ad.AnnData(X=sp.csr_matrix(cell_counts), obs=obs, var=var)
    adata.obsm["X_pca"] = rng.normal(size=(n_cells, 4))

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        de_res = isocline.de(
            adata,
            "donor",
            "~ group",
            "group[T.trt]",
            basis="X_pca",
            backend="cpp" if be._load_cpp_lib() is not None else "auto",
        )
    assert len(de_res.table) == n_genes
