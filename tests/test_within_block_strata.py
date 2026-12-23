import itertools
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import isocline
from isocline.manifold import interpolate_cell_isoclines
from isocline.math_core import _estimate_block_random_intercept_var_infl


def _cohort(seed, keep, n_patients=4, n_genes=150, n_cells=20, n_strata=4, effect=0.0):
    """Null (or 20-gene signal) paired cohort; `keep(stratum, patient, arm)` gives the number of samples to emit."""
    rng = np.random.default_rng(seed)
    mu = np.exp(rng.normal(-0.3, 0.9, n_genes))
    patient_effect = rng.normal(0.0, 0.8, (n_patients, n_strata, n_genes))
    beta = np.where(np.arange(n_genes) < 20, effect * np.where(np.arange(n_genes) % 2, 1.0, -1.0), 0.0)
    counts, obs = [], []
    for i, arm, k in itertools.product(range(n_patients), (0, 1), range(n_strata)):
        for rep in range(keep(k, i, arm)):
            rate = mu * np.exp(patient_effect[i, k] + arm * beta + rng.normal(0.0, 0.25, n_genes))
            counts.append(rng.poisson(rate, (n_cells, n_genes)))
            obs += [(f"P{i}_{arm}_{rep}", f"P{i}", "ab"[arm], f"S{k}")] * n_cells
    obs = pd.DataFrame(obs, columns=["sample", "patient", "cond", "celltype"], index=[f"c{i}" for i in range(len(obs))])
    return ad.AnnData(np.vstack(counts).astype(float), obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(n_genes)]))


def _de(adata, **kwargs):
    kwargs = {"strata_key": "celltype", **kwargs}
    return isocline.de(adata, donor_key="sample", formula="~ cond", contrast="cond", block="patient", **kwargs)


def _false_calls(results):
    return [int((r.table["padj"] < 0.05).sum()) for r in results]


def _s0_pairs(m):
    """S1-S3 fully paired; S0 keeps `m` complete pairs and one sample for every other patient."""
    return lambda k, i, arm: int(k > 0 or i < m or i % 2 == arm)


def test_marginal_df_is_monotone_in_complete_pairs():
    seen = []
    for m in range(5):
        res = _de(_cohort(0, _s0_pairs(m)))
        assert res.diagnostics["block_mode"] == "fixed_schur"
        assert res.diagnostics["n_strata_identifiable"] == 4
        seen.append(bool(np.isfinite(res.stratum_log2fc.to_numpy()[0]).any()))
        if m < 2:
            assert np.all(res.stratum_pval.to_numpy()[0] == 1.0)
    assert seen == [False, False, True, True, True]


def test_sparse_stratum_null_is_calibrated():
    assert max(_false_calls(_de(_cohort(s, _s0_pairs(1))) for s in range(4))) == 0


def test_one_pair_strata_pool_df_in_the_joint_fit():
    # Each stratum has one complete pair, from a different patient: no stratum has its own test, the joint fit has 3 df.
    def one_pair(k, i, arm):
        return int(i == k or i % 2 == arm)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*unstandardized global donor counts.*")
        null = [_de(_cohort(s, one_pair)) for s in range(3)]
        hit = _de(_cohort(0, one_pair, effect=1.6))
        # Patients whose two arms never share a stratum are not blocks for any stratified fit
        split = _de(_cohort(0, lambda k, i, arm: int((k % 2 == arm) == (i % 2 == 0)), n_patients=8))
    assert split.diagnostics["block_mode"] == "none"
    assert max(_false_calls(null)) == 0
    assert np.isnan(hit.stratum_log2fc.to_numpy()).all()
    assert (hit.table["pval_rare"] == 1.0).all()
    assert int((hit.table["padj"][:20] < 0.05).sum()) >= 10


def test_results_do_not_depend_on_stratum_order():
    # S0 repeats samples inside one arm and has no crossover, so on its own it is a random-intercept design.
    adata = _cohort(1, lambda k, i, arm: 1 if k else 2 * int(i % 2 == arm))
    tables = []
    for sparse_name in ("A", "Z"):
        renamed = adata.copy()
        renamed.obs["celltype"] = renamed.obs["celltype"].astype(str).replace("S0", sparse_name)
        res = _de(renamed)
        assert res.diagnostics["block_mode"] == "fixed_schur"
        tables.append(res.table.select_dtypes("number"))
    np.testing.assert_allclose(tables[0], tables[1], rtol=1e-9, atol=1e-12)


def test_unpaired_patients_do_not_cost_joint_power():
    # A block intercept absorbs an unpaired sample, so adding seven of them to two pairs must not cost the joint fit its
    # power. Counting them as clusters overstated the sandwich df, which collapsed the prior df of the dispersion.
    hits = {"with_unpaired": 0, "pairs_only": 0}
    for seed in range(4):
        full = _cohort(seed, lambda k, i, arm: int(i < 2 or i % 2 == arm), n_patients=9, effect=1.2)
        paired = full[full.obs["patient"].isin(["P0", "P1"])].copy()
        for name, adata in (("with_unpaired", full), ("pairs_only", paired)):
            hits[name] += int((_de(adata).table["padj"][:20] < 0.05).sum())
    assert hits["with_unpaired"] >= 0.8 * hits["pairs_only"]


def test_gls_within_df_matches_the_hat_matrix_expectation():
    from isocline.math_core import _re_gls_block_df

    rng = np.random.default_rng(0)
    # (a) Exact GLS within-block residual df (Da - B) - tr(W H) matches Monte Carlo E[||W res||^2]/(1 - rho)
    # on both 1-pair + 10-singletons (where the identifiability guard fires on full estimation) and
    # 2-pairs + 10-singletons (where random-intercept estimation is identifiable and recovers rho).
    cases = [
        (np.r_[0, 0, np.arange(1, 11)], np.c_[np.ones(12), np.r_[0, 1, np.arange(10) % 2]], False),
        (np.r_[0, 0, 1, 1, np.arange(2, 12)], np.c_[np.ones(14), np.r_[0, 1, 0, 1, np.arange(10) % 2]], True),
    ]
    for block, X, identifiable in cases:
        Da, p = X.shape
        uniq_b, inv_b = np.unique(block, return_inverse=True)
        B_n = len(uniq_b)
        m_b = np.bincount(inv_b, minlength=B_n).astype(float)
        B_sp = sp.csr_matrix((np.ones(Da), (inv_b, np.arange(Da))), shape=(B_n, Da))
        Q_X, _ = np.linalg.qr(X, mode="reduced")
        BQ = B_sp @ Q_X
        B_mat = (block[:, None] == block[None, :]).astype(float)
        W = np.eye(Da) - B_mat / B_mat.sum(axis=1, keepdims=True)
        for rho in (0.3, 0.6, 0.8):
            R = (1.0 - rho) * np.eye(Da) + rho * B_mat
            F = X.T @ np.linalg.solve(R, X)
            z = np.linalg.cholesky(R) @ rng.normal(size=(Da, 40_000))
            res = z - X @ np.linalg.solve(F, X.T @ np.linalg.solve(R, z))
            n_genes = z.shape[1]
            df_bet, df_wit, _, _ = _re_gls_block_df(Q_X, B_sp, BQ, m_b, p, Da, B_n, rho_fit=np.full(n_genes, rho))
            emp_within = np.sum((W @ res) ** 2, axis=0).mean() / (1.0 - rho)
            assert df_wit[0] == pytest.approx(emp_within, rel=0.05)
            assert df_bet[0] + df_wit[0] == pytest.approx(float(Da - p), abs=1e-9)

            # Check full estimator preserves v0.6.0 identifiability guard when df_within_raw < 1
            # and recovers accurate rho_med using GLS df when identifiable (2 pairs + 10 singletons).
            w = np.ones((Da, 2000), dtype=np.float64)
            Finv = np.repeat(np.linalg.inv(F)[None], 2000, axis=0)
            df_ratio, rho_med, nu_med, rho_g = _estimate_block_random_intercept_var_infl(
                res[:, :2000], w, X, Finv, block, 1, rho_fit=np.full(2000, rho),
            )
            if not identifiable:
                assert rho_med == 0.0
                assert nu_med == pytest.approx(float(Da - p))
                assert np.all(rho_g == 0.0)
                assert np.all(df_ratio == 1.0)
            else:
                assert rho_med == pytest.approx(rho, abs=0.12)
                assert 0.0 < nu_med <= float(Da - p)


@pytest.mark.parametrize("entry", ["bulk", "basis_none"])
def test_single_pair_cohort_does_not_collapse(entry):
    # One complete pair and four unpaired patients, null: 6 seeds x 300 genes.
    small_p, icc = [], []
    for seed in range(6):
        adata = _cohort(seed, lambda k, i, arm: int(i < 1 or i % 2 == arm), n_patients=5, n_strata=1, n_genes=300)
        if entry == "basis_none":
            res = _de(adata, strata_key=None, basis=None)
        else:
            obs = adata.obs.drop_duplicates("sample").set_index("sample")[["patient", "cond"]]
            counts = pd.DataFrame(adata.X, columns=adata.var_names).groupby(adata.obs["sample"].to_numpy()).sum()
            res = isocline.bulk(counts, obs.loc[counts.index], "~ cond", "cond", block="patient")
        assert res.diagnostics["block_mode"] == "random_intercept"
        small_p.append(float((res.table["pval"] < 0.05).mean()))
        icc.append(res.diagnostics["block_icc"])
    assert np.mean(small_p) < 0.1
    assert max(icc) < 0.85


def _with_embedding(adata, seed=0):
    """Place each cell type at its own point of a line, so the manifold micro-strata follow the cell types."""
    centre = adata.obs["celltype"].str[1:].astype(int).to_numpy()
    rng = np.random.default_rng(seed)
    adata.obsm["X_pca"] = np.c_[4.0 * centre, np.zeros((adata.n_obs, 4))] + rng.normal(0.0, 1.0, (adata.n_obs, 5))
    return adata


def _manifold_de(adata):
    return _de(_with_embedding(adata), strata_key=None, basis="X_pca")


def test_untested_stratum_does_not_reach_cell_isoclines():
    res = _manifold_de(_cohort(0, _s0_pairs(1), n_cells=40, effect=1.0))
    lfc = res.stratum_log2fc.to_numpy()
    untested = res._valid_strata & np.isnan(lfc).all(axis=1)
    assert res._K_coarse is not None and untested.any() and np.isfinite(lfc).any()
    genes = res.table["gene"].tolist()
    for shrunk in (False, True):
        cells = res.cell_isoclines(genes, shrunk=shrunk)
        fields, codes = res.cell_isoclines(genes, shrunk=shrunk, compact=True)
        assert np.isfinite(cells.to_numpy()).all()
        np.testing.assert_array_equal(cells.to_numpy(), fields.to_numpy()[codes])
        tested = lfc[np.isfinite(lfc).all(axis=1)] if not shrunk else None
        if tested is not None:  # diffusion averages the tested strata, so it cannot leave their range
            assert (cells.to_numpy() <= tested.max(axis=0) + 1e-9).all()
            assert (cells.to_numpy() >= tested.min(axis=0) - 1e-9).all()


def test_cell_isoclines_without_any_tested_stratum_are_nan():
    K = np.ones((2, 2))
    vals = np.full((2, 3), np.nan)
    assert np.isnan(interpolate_cell_isoclines(vals, np.array([0, 1, 1]), np.array([True, True]), K)).all()
    # A missing estimate for one gene does not change the other genes
    vals[1, :2] = 2.0
    vals[0, 0] = 4.0
    out = interpolate_cell_isoclines(vals, np.array([0, 1]), np.array([True, True]), K)
    np.testing.assert_allclose(out, [[3.0, 2.0, np.nan]] * 2)


@pytest.mark.parametrize(
    "keep, n_patients",
    [
        # Each patient has two samples of one arm in S0/S2 and two of the other arm in S1/S3: no block spans the arms
        (lambda k, i, arm: 2 * int((k % 2 == arm) == (i % 2 == 0)), 8),
        # One patient (a, a, b) has within-block df in every stratum but is a single cluster; ten patients are unpaired
        (lambda k, i, arm: 2 - arm if i == 0 else int(i % 2 == arm), 11),
    ],
    ids=["cross_stratum_replicates", "one_informative_patient"],
)
def test_cohort_block_mode_matches_the_joint_design(keep, n_patients):
    small_p, false_calls = [], []
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*unstandardized global donor counts.*")
        for seed in range(4):
            res = _de(_cohort(seed, keep, n_patients=n_patients))
            assert res.diagnostics["block_mode"] == "random_intercept"
            assert res.diagnostics["reference_measure_mode"] == "joint_stratum_blocked"
            small_p.append(float((res.table["pval"] < 0.05).mean()))
            false_calls += _false_calls([res])
    assert np.mean(small_p) < 0.15
    assert np.mean(false_calls) <= 1


def test_unpaired_patients_do_not_add_smooth_test_df(monkeypatch):
    # Three complete pairs and ten unpaired patients carry 2 cluster df in the smooth test, not 12.
    seen, moderate = [], isocline.api.smyth_phipson_eb

    def spy(s2, df, **kwargs):
        seen.append(float(np.max(df)))
        return moderate(s2, df, **kwargs)

    monkeypatch.setattr(isocline.api, "smyth_phipson_eb", spy)
    hits = {"with_unpaired": 0, "pairs_only": 0}
    small_p_sm = {"with_unpaired": [], "pairs_only": []}
    for seed in range(3):
        full = _with_embedding(_cohort(seed, lambda k, i, arm: int(i < 3 or i % 2 == arm), n_patients=13, effect=1.2))
        paired = full[full.obs["patient"].isin(["P0", "P1", "P2"])].copy()
        for name, adata in (("with_unpaired", full), ("pairs_only", paired)):
            seen.clear()
            res = _de(adata, strata_key=None, basis="X_pca")
            assert res.diagnostics["block_mode"] == "fixed_schur"
            assert seen and max(seen) <= 2.0
            small_p_sm[name].append(float((res.table["pval_smooth"][20:] < 0.05).mean()))
            hits[name] += int((res.table["padj"][:20] < 0.05).sum())
    assert np.mean(small_p_sm["with_unpaired"]) <= 0.05
    assert np.mean(small_p_sm["pairs_only"]) <= 0.05
    assert hits["with_unpaired"] >= 0.8 * hits["pairs_only"]


def test_one_informative_patient_manifold_null_is_calibrated():
    # In default manifold mode, capping per-stratum mode to random_intercept avoids 1-patient fixed_schur collapse in Step 4.
    keep = lambda k, i, arm: 2 - arm if i == 0 else int(i % 2 == arm)
    small_p, small_p_sm, false_calls = [], [], []
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*unstandardized global donor counts.*")
        for seed in range(4):
            res = _manifold_de(_cohort(seed, keep, n_patients=11, n_cells=40))
            assert res.diagnostics["block_mode"] == "random_intercept"
            assert res.diagnostics["reference_measure_mode"] == "joint_stratum_blocked"
            small_p.append(float((res.table["pval"] < 0.05).mean()))
            small_p_sm.append(float((res.table["pval_smooth"] < 0.05).mean()))
            false_calls += _false_calls([res])
    assert np.mean(small_p) < 0.15
    assert np.mean(small_p_sm) < 0.15
    assert np.mean(false_calls) <= 1


def test_single_patient_stratum_in_fixed_block_cohort_is_untested():
    # S0 has only P0 (a, a, b) -> B_act == 1, so it must stay untested in a fixed_schur cohort.
    keep = lambda k, i, arm: (2 - arm if i == 0 else 0) if k == 0 else 1
    res = _de(_cohort(0, keep, n_patients=4))
    assert res.diagnostics["block_mode"] == "fixed_schur"
    assert np.isnan(res.stratum_log2fc.to_numpy()[0]).all()
    assert np.all(res.stratum_pval.to_numpy()[0] == 1.0)
    assert np.isfinite(res.stratum_log2fc.to_numpy()[1:]).any()


def test_disconnected_and_unsmoothed_untested_strata_stay_nan():
    # Disconnected untested stratum (row 2) and n_smooth == 0 must stay NaN, while genuine 0.0 averages stay finite.
    K = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    vals = np.array([[2.0, 1.0], [-2.0, np.nan], [np.nan, np.nan]])
    valid = np.array([True, True, True])
    out2 = interpolate_cell_isoclines(vals, np.array([0, 1, 2]), valid, K, n_smooth=2)
    np.testing.assert_allclose(out2[:2, 0], [0.0, 0.0])
    np.testing.assert_allclose(out2[:2, 1], [1.0, 1.0])
    assert np.isnan(out2[2]).all()
    out0 = interpolate_cell_isoclines(vals, np.array([0, 1, 2]), valid, K, n_smooth=0)
    assert np.isfinite(out0[0]).all() and np.isfinite(out0[1, 0])
    assert np.isnan(out0[1, 1]) and np.isnan(out0[2]).all()


def test_cell_isoclines_combines_blank_unsupported_and_untested_strata():
    from isocline.manifold import diffuse_stratum_fields

    # Stratum 0: supported & finite; Stratum 1: supported & NaN for gene 1; Stratum 2: unsupported (valid=False).
    # Blank cells (code -1) and unsupported cells (code 2) must remain NaN without biasing supported neighbors.
    K = np.ones((3, 3), dtype=np.float64)
    vals = np.array([[2.0, 1.0], [4.0, np.nan], [99.0, 99.0]], dtype=np.float64)
    valid = np.array([True, True, False])
    fields = diffuse_stratum_fields(vals, valid, K_coarse=K, n_smooth=2)
    np.testing.assert_allclose(fields[:2, 0], [3.0, 3.0])
    np.testing.assert_allclose(fields[:2, 1], [1.0, 1.0])
    assert np.isnan(fields[2]).all()

    codes = np.array([0, 1, 2, -1], dtype=np.int64)
    cells = interpolate_cell_isoclines(vals, codes, valid, K_coarse=K, n_smooth=2)
    np.testing.assert_allclose(cells[:2], fields[:2])
    assert np.isnan(cells[2]).all()
    assert np.isnan(cells[3]).all()


@pytest.mark.parametrize("inverse_shape", [(-1,), (1, -1)])
def test_diffusion_accepts_1d_and_2d_unique_inverse(monkeypatch, inverse_shape):
    from isocline.manifold import diffuse_stratum_fields

    # np.unique(..., axis=1, return_inverse=True) returns a (1, G) inverse on NumPy 2.0.0 and a 1-D one elsewhere.
    real_unique = np.unique

    def unique(*args, **kwargs):
        patterns, which = real_unique(*args, **kwargs)
        return patterns, which.reshape(inverse_shape)

    monkeypatch.setattr(np, "unique", unique)
    vals = np.array([[2.0, 1.0, np.nan, 6.0], [4.0, np.nan, np.nan, 0.0]])
    fields = diffuse_stratum_fields(vals, None, K_coarse=np.ones((2, 2)), n_smooth=2)
    np.testing.assert_allclose(fields, [[3.0, 1.0, np.nan, 3.0], [3.0, 1.0, np.nan, 3.0]])


def test_continuous_between_block_covariate_rounding_not_treated_as_within_block():
    from isocline.math_core import within_block_design

    blk = np.repeat(np.arange(10), 3)
    X0 = np.ones((30, 1))
    # Constant within each block, scaled up so float64 mean-subtraction leaves >1e-12 rounding noise
    X1 = np.repeat(1e6 + np.arange(10, dtype=np.float64) * 0.3, 3)[:, None]
    _, _, df_within, info_cl = within_block_design(X0, X1, blk, blk)
    assert df_within == 0 and not np.any(info_cl)


def test_within_block_design_extreme_scale_invariance():
    from isocline.math_core import within_block_design

    # Multi-column contrasts spanning 24 orders of magnitude keep exact rank & informative-cluster detection.
    blk = np.repeat(np.arange(6), 3)
    X0 = np.ones((18, 1))
    c1 = np.tile([0.0, 1.0, 0.0], 6)
    c2 = np.tile([0.0, 0.0, 1.0], 6)
    X1_unit = np.column_stack([c1, c2])
    X1_scaled = np.column_stack([1e12 * c1, 1e-12 * c2])
    _, _, df_u, info_u = within_block_design(X0, X1_unit, blk, blk)
    _, _, df_s, info_s = within_block_design(X0, X1_scaled, blk, blk)
    assert df_u == df_s == 10
    np.testing.assert_array_equal(info_u, info_s)
    assert np.all(info_s)
