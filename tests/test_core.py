"""The one model: designs, sums over cells, kernels, null laws."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import isocline
from isocline import _backends
from isocline import evidence as ev
from isocline._design import build_design_and_contrast
from isocline._scale import linear_scale
from isocline.math_core import _Squares, compute_strata_sufficient_stats


def _counts(rng, G, D, base=2.0, donor=0.3, effect=0.0, share=0.0):
    """Poisson counts with log-normal donors; `effect` in donor standard deviations for a share of genes. Returns counts, arms, changed genes."""
    arm = np.repeat([0, 1], D // 2)
    b = np.where(rng.random(G) < share, effect * donor * rng.choice([-1.0, 1.0], G), 0.0)
    mu = np.exp(rng.normal(base, 1.3, G) + np.outer(arm, b) + rng.normal(0.0, donor, (D, G)) + rng.normal(0.0, 0.3, D)[:, None])
    return rng.poisson(mu).astype(float), arm, b != 0


# --------------------------------------------------------------------------- designs
def test_design_does_not_depend_on_units():
    rng = np.random.default_rng(0)
    z, t = rng.normal(size=12), np.repeat([0.0, 1.0], 6)
    X, q, back = ev.orthogonal_design(np.column_stack([np.ones(12), z]), t)
    for a, b in ((1e-9, 1e9), (1e12, 1e-12), (1.0, 1e-6)):
        X2, q2, back2 = ev.orthogonal_design(np.column_stack([np.ones(12), a * z]), b * t)
        np.testing.assert_allclose(X2 * np.sign(np.sum(X2 * X, axis=0)), X, atol=1e-9)
        assert q == q2 == 1 and back2 * b == pytest.approx(back, rel=1e-9)
    np.testing.assert_allclose(X.T @ X - np.diag(np.diag(X.T @ X)), 0.0, atol=1e-9)


def test_design_is_exact_inside_blocks_however_large_their_levels():
    block, t = np.repeat(np.arange(6), 2), np.tile([0.0, 1.0], 6)
    level = np.repeat(np.r_[-1, 1, 1, -1, 1, -1] * 2.0 ** 39, 2)
    ref = ev.orthogonal_design(np.ones((12, 1)), t, block)
    far = ev.orthogonal_design(np.column_stack([np.ones(12), level]), t + level, block)
    np.testing.assert_allclose(far[0], ref[0], atol=1e-12)
    assert far[2] == pytest.approx(ref[2], rel=1e-12)


def test_several_coefficients_keep_what_the_samples_can_tell():
    three = np.eye(3)[np.repeat([0, 1, 2], 4)]
    assert ev.orthogonal_design(np.ones((12, 1)), three[:, 1:])[1] == 2
    two = np.arange(12) < 8  # the third group is missing
    assert ev.orthogonal_design(np.ones((8, 1)), three[two][:, 1:])[1] == 1
    assert ev.orthogonal_design(np.column_stack([np.ones(12), three[:, 1]]), three[:, 1]) is None  # confounded
    assert ev.orthogonal_design(np.ones((2, 1)), np.array([0.0, 1.0])) is None  # no residual left


def test_a_contrast_replaces_coefficients_without_touching_other_columns():
    rng = np.random.default_rng(1)
    meta = pd.DataFrame({"g": pd.Categorical(np.repeat(list("ABC"), 4)), "z": rng.normal(size=12)})
    X0, X1, _, _ = build_design_and_contrast(meta, "~ g + z", ("g", "C", "B"))
    full = np.column_stack([np.ones(12), meta["g"] == "B", meta["g"] == "C", meta["z"]]).astype(float)
    beta = np.array([1.0, 2.0, 5.0, -0.7])
    fit = np.linalg.lstsq(np.column_stack([X0, X1]), full @ beta, rcond=None)[0]
    np.testing.assert_allclose(np.column_stack([X0, X1]) @ fit, full @ beta, atol=1e-10)
    assert fit[-1] == pytest.approx(beta[2] - beta[1])
    assert any(np.array_equal(X0[:, j], full[:, 3]) for j in range(X0.shape[1]))
    for scale in (1e-9, 1.0, 1e9):
        a0, a1, _, _ = build_design_and_contrast(meta, "~ g + z", scale * np.array([[0.0, -1.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]]))
        assert ev.orthogonal_design(a0, a1)[1] == 2


def test_a_state_counts_only_if_no_single_donor_carries_it():
    one = np.ones((8, 1))
    lone, pair = np.r_[1.0, np.zeros(7)], np.r_[1.0, 1.0, np.zeros(6)]
    assert ev.testable(one, lone[:, None]) and not ev.testable(one, lone[:, None], replicated=True)
    assert ev.testable(one, pair[:, None], replicated=True)
    batch = np.column_stack([np.ones(8), np.r_[0.0, 0, 0, 0, 0, 0, 0, 1.0]])  # one donor of its own batch does not matter
    assert ev.testable(batch, pair[:, None], replicated=True)
    block, t = np.repeat(np.arange(4), 2), np.tile([0.0, 1.0], 4)[:, None]
    assert ev.testable(one, t, block, replicated=True)
    assert not ev.testable(one[:4], t[:4], block[:4], replicated=True)  # two pairs: one left has no residual
    level = np.r_[np.zeros(4), np.ones(4)][:, None]  # the arm is a property of the block: two blocks per arm
    assert ev.testable(one, level, block) and not ev.testable(one[:6], level[:6], block[:6], replicated=True)


def test_every_patient_enters_one_comparison():
    #        three pairs        two patients per arm with one condition, one of them sampled twice
    block = np.r_[0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 6]
    t = np.r_[0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1].astype(float)[:, None]
    parts = {p[0]: p for p in ev.comparisons(np.ones((11, 1)), t, block)}
    assert set(parts) == {"within", "between"}
    assert set(parts["within"][1]) == set(range(6)) and set(parts["between"][1]) == set(range(6, 11))
    assert len(parts["between"][3]) == 4  # the patient sampled twice is one sample


# --------------------------------------------------------------------------- sums over cells
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64, np.uint16])
def test_sums_over_cells_native_numpy_dense_and_in_groups(dtype):
    rng = np.random.default_rng(2)
    n, G, D, K = 600, 40, 5, 3
    Y = rng.poisson(300.0 * rng.random((n, G)) * (rng.random((n, G)) < 0.3)).astype(dtype)
    d, k = rng.integers(0, D, n), rng.integers(-1, K, n)
    F = Y.astype(float)
    ell = F.sum(axis=1)
    for X, kw in ((sp.csr_matrix(Y), {}), (sp.csr_matrix(Y), {"backend": "numpy"}), (sp.csc_matrix(Y), {"chunk_size": 97}), (Y, {"chunk_size": 64})):
        st = compute_strata_sufficient_stats(X, d, k, K, D, **kw)
        for limit in (1, 16_000_000):
            st["squares"].LIMIT, st["squares"].held = limit, None
            for i in range(K):
                y2, yl = st["squares"](i)
                for j in range(D):
                    on = (d == j) & (k == i)
                    np.testing.assert_allclose(st["C"][i, j], F[on].sum(axis=0), rtol=1e-12)
                    np.testing.assert_allclose(y2[j], (F[on] ** 2).sum(axis=0), rtol=1e-12)
                    np.testing.assert_allclose(yl[j], ell[on] @ F[on], rtol=1e-12)
                    np.testing.assert_allclose([st["L"][i, j], st["S2"][i, j], st["S3"][i, j]], [(ell[on] ** a).sum() for a in (1, 2, 3)], rtol=1e-12)
                    np.testing.assert_allclose(st["S4"][i, j], (ell[on] ** 4).sum(), rtol=1e-12)
        assert st["frac_non_int"] == 0.0
    assert _Squares.LIMIT == 16_000_000


def test_copies_per_molecule():
    rng = np.random.default_rng(3)
    D, n, G = 8, 60, 400
    d, deep = np.repeat(np.arange(D), n), np.repeat(np.r_[np.ones(4), np.full(4, 3.0)], n)
    size = np.exp(rng.normal(0, 0.8, D * n)) * deep
    mol = rng.poisson(size[:, None] * np.exp(rng.normal(-1.0, 1.0, G)) * rng.gamma(4.0, 0.25, (D * n, G)))
    stats = lambda Y: compute_strata_sufficient_stats(sp.csr_matrix(Y.astype(np.float32)), d, np.zeros(D * n, dtype=int), 1, D)
    assert ev.copies_per_molecule(stats(mol), 0).max() < 1.6
    reads = ev.copies_per_molecule(stats(mol * 25), 0)
    assert 20 < np.median(reads) < 60
    one = compute_strata_sufficient_stats(mol[:D].astype(float), np.arange(D), np.zeros(D, dtype=int), 1, D)  # bulk: nothing to learn it from
    assert np.all(ev.copies_per_molecule(one, 0) == 1.0)


def test_pairs_of_molecules_measure_the_variation_between_cells():
    rng = np.random.default_rng(4)
    lib = ev._lib("auto")
    for psi in (0.0, 0.5, 1.5):
        D, n, G = 6, 150, 300
        d = np.repeat(np.arange(D), n)
        size = np.exp(rng.normal(0, 0.5, D * n)) * np.repeat([1, 1, 1, 4, 4, 4], n)
        cells = rng.gamma(1 / psi, psi, (D * n, G)) if psi else 1.0
        # the size of a cell comes from many other genes
        Y = np.column_stack([rng.poisson(size[:, None] * 0.7 * cells * np.ones((1, G))), rng.poisson(size * 4000.0)])
        st = compute_strata_sufficient_stats(sp.csr_matrix(Y.astype(np.float64)), d, np.zeros(D * n, dtype=int), 1, D)
        plain, native = (ev._pairs(st, 0, np.arange(D), np.arange(G), None, None, np.ones(D), b) for b in (None, lib))
        for a, b in zip(plain[:4], native[:4]):
            np.testing.assert_allclose(a, b, rtol=1e-9)
        ratio = plain[0].sum(axis=1) / np.exp(plain[2]).sum(axis=1)  # to what they would be with the variation of all donors together
        np.testing.assert_allclose(ratio, 1.0, rtol=0.12)
        more, alone = ev._pairs(st, 0, np.arange(D), np.arange(G), None, None, np.ones(D), lib, True)
        np.testing.assert_allclose(more.sum() / alone.sum(), 1.0 + psi, rtol=0.05)


# --------------------------------------------------------------------------- kernels
def _same(a, b, tol):
    for k in a:
        if isinstance(a[k], np.ndarray):
            np.testing.assert_allclose(np.asarray(a[k], dtype=float), np.asarray(b[k], dtype=float), rtol=tol, atol=tol, err_msg=k)


@pytest.mark.parametrize("case", ["plain", "two coefficients", "offsets and weights", "own cells", "depth", "one donor alone"])
def test_native_and_numpy_fits_are_the_same(case):
    rng = np.random.default_rng(5)
    D, G = 9, 150
    C, _, _ = _counts(rng, G, D + 1, base=1.0)
    C = C[:D]
    C = C[:, C.sum(axis=0) > 0]
    G, q = C.shape[1], 2 if case == "two coefficients" else 1
    arms = np.eye(3)[np.arange(D) % 3][:, 1:1 + q] if case != "one donor alone" else np.eye(D)[:, :1]
    X = ev.orthogonal_design(np.ones((D, 1)), arms)[0]
    kw = {
        "offsets and weights": {"off": rng.normal(0, 0.2, (D, G)), "wt": 0.5 + rng.random((D, G)), "pc": rng.random((D, G)) * 0.1},
        "own cells": {"pc": (rng.random(D) * 0.3, rng.random(G))}, "depth": {"depth": rng.normal(0, 0.5, D)},
    }.get(case, {})
    fits = [ev.fit_node(C, np.log(C.sum(axis=1)), X, q, backend=b, **kw) for b in ("auto", "numpy")]
    tol = 2e-3 if case == "one donor alone" else 1e-4  # few genes and one donor say little about what is learned, so that rounding shows
    _same(*fits, tol)
    np.testing.assert_allclose(*(ev.pooled_pvalues([n], backend=b)[0] for n, b in zip(fits, ("auto", "numpy"))), rtol=tol)
    if case != "two coefficients":
        return
    for n in fits:
        n.update(q=q, genes=np.arange(G), molecules=C.sum(axis=0))
    for a, b in zip(*(ev.summed_pvalues([n, n], G, directions=4, backend=b) for n, b in zip(fits, ("auto", "numpy")))):
        np.testing.assert_allclose(a, b, rtol=1e-4)


def test_same_data_same_numbers_to_the_last_digit():
    """Order of donors and genes, units of weights and covariates, the way two coefficients are written, number of threads."""
    rng = np.random.default_rng(6)
    D, G = 12, 200
    C, _, _ = _counts(rng, G, D, base=1.5)
    z, w = rng.normal(size=(D, 1)), 0.5 + rng.random((D, G))
    arms = np.eye(3)[np.arange(D) % 3][:, 1:]
    genes, donors = rng.permutation(G), rng.permutation(D)

    def fit(C, z, arms, w):
        X, q, _ = ev.orthogonal_design(np.column_stack([np.ones(D), z]), arms)
        n = ev.fit_node(C, np.log(C.sum(axis=1)), X, q, wt=w)
        return {k: n[k] for k in ("evidence", "p_own", "var", "donor_var", "share")}

    ref = fit(C, z, arms, w)
    turned = fit(C[donors][:, genes], z[donors] * 1e7, (arms @ np.array([[1.0, -1.0], [0.3, 2.0]]))[donors], w[donors][:, genes])
    for k in ref:
        np.testing.assert_array_equal(ref[k][genes], turned[k], err_msg=k)


@pytest.mark.parametrize("D,base", [(4, 2.0), (60, 1.0), (60, -2.0), (300, 0.0)])
def test_points_that_follow_each_gene_are_as_good_as_a_dense_grid(D, base, monkeypatch):
    C, arm, _ = _counts(np.random.default_rng(D), 600, D, base=base, effect=3.0, share=0.1)
    C = C[:, C.sum(axis=0) > 0]
    fit = lambda: ev.fit_node(C, np.log(C.sum(axis=1)), ev.orthogonal_design(np.ones((D, 1)), arm.astype(float))[0])
    p = ev.pooled_pvalues([fit()])[0]
    monkeypatch.setattr(ev, "POINTS", 400)
    dense = ev.pooled_pvalues([fit()])[0]
    off = np.abs(np.log(p) - np.log(dense)) - 0.02 * np.abs(np.log(dense))  # a fiftieth of the logarithm, and little more
    assert np.quantile(off, 0.99) < 0.05 and np.all(off < 0.2)


def test_extreme_data_sets_stay_finite():
    """Few or many genes and donors, counts from 0 to 1e9, donors that differ by nothing or by a factor of e^3, and any share of changed genes."""
    for seed in range(60):
        r = np.random.default_rng(seed)
        G, D, q = int(r.choice([1, 2, 5, 30, 400])), int(r.choice([3, 4, 6, 12, 40])), int(r.choice([1, 1, 2]))
        arm = np.arange(D) % (q + 1)
        design = ev.orthogonal_design(np.ones((D, 1)), np.eye(q + 1)[arm][:, 1:])
        tau = np.exp(r.normal(r.choice([-6.0, -1.0, 0.5]), r.choice([0.01, 1.0]), G))
        eff = np.where(r.random(G) < r.choice([0, 0.1, 1.0]), r.normal(0, r.choice([0.1, 10.0]), G), 0) * tau
        mu = np.exp(r.normal(r.choice([-2.0, 2.0, 9.0]), r.choice([0.1, 3.0]), G))
        C = r.poisson(np.minimum(mu * np.exp(np.outer(arm == 1, eff) + r.normal(0, 1, (D, G)) * tau + r.normal(0, r.choice([0, 1.5]), D)[:, None]), 1e9)).astype(float)
        C = C[:, C.sum(axis=0) > 0]
        if design is None or C.shape[1] == 0 or (C.sum(axis=1) == 0).any():
            continue
        node = ev.fit_node(C, np.log(C.sum(axis=1)), design[0], q)
        p = ev.pooled_pvalues([node])[0]
        assert all(np.isfinite(np.asarray(node[k], dtype=float)).all() for k in ("evidence", "effect", "var", "donor_var", "p_own", "lfsr", "share", "residual", "rE", "E", "lP")), seed
        assert np.all((p >= 0) & (p <= 1)), seed


# --------------------------------------------------------------------------- the null, and what is found
def _cells(rng, G=1200, D=10, K=3, n=40, donor=0.4, shared=0.5, effect=0.0, copies=1):
    """K cell types; donors differ by log-normal factors that the types share in part; the first 60 genes change by `effect` in every type."""
    arm = np.repeat([0, 1], D // 2)
    base = rng.normal(-0.5, 1.0, G) + 0.7 * rng.normal(size=(K, G))
    common = rng.normal(0, donor * np.sqrt(shared), (D, G))
    rows, obs = [], []
    for d in range(D):
        for k in range(K):
            eta = base[k] + common[d] + rng.normal(0, donor * np.sqrt(1 - shared), G) + arm[d] * effect * (np.arange(G) < 60)
            rows.append(rng.poisson(np.exp(eta + rng.normal(0, 0.3, (n, 1)))) * copies)
            obs += [(f"D{d}", "ab"[arm[d]], f"T{k}")] * n
    return ad.AnnData(sp.csr_matrix(np.vstack(rows).astype(np.float32)), obs=pd.DataFrame(obs, columns=["donor", "arm", "type"], index=[f"c{i}" for i in range(len(obs))]))


def test_null_over_states_that_share_their_donors_noise():
    small, calls = [], 0
    for seed in range(4):
        t = isocline.de(_cells(np.random.default_rng(100 + seed)), "donor", "~ arm", "arm[T.b]", strata_key="type").table
        small.append([(t[c] < 0.05).mean() for c in ("pval", "pval_global", "pval_disp")])
        calls += int((t["padj"] < 0.05).sum()) + int((t["padj_disp"] < 0.05).sum())
    small = np.mean(small, axis=0)
    assert np.all(small < 0.075) and np.all(small[:2] > 0.025) and small[2] > 0.003, small  # the test of the spread is on the safe side, more so with few cells
    assert calls <= 2


@pytest.mark.parametrize("copies", [1, 30])
def test_changes_are_found_in_molecules_and_in_reads(copies):
    r = isocline.de(_cells(np.random.default_rng(7), effect=1.3, copies=copies), "donor", "~ arm", "arm[T.b]", strata_key="type")
    hit = r.table["padj"].to_numpy() < 0.05
    assert hit[:60].mean() > 0.8 and hit[60:].sum() <= max(3, 0.1 * hit.sum())
    np.testing.assert_allclose(np.median(r.table["log2fc"][:60]), 1.3 / np.log(2), atol=0.35)
    assert (r.table["evidence"][:60].median() > 20 * r.table["evidence"][60:].median()) and r.table["lfsr"][:60].median() < 0.01


def _summed(rng, G=900, D=16, K=3, bump=0.6):
    """One row per donor and state. A third of the genes each at about 50, 3 and exactly one molecule. Nothing changes, but for arms that differ a little in some strong genes of state 0."""
    arm, kind, rows = np.arange(D) % 2, np.arange(G) % 3, []
    for k in range(K):
        shift = np.where((kind == 0) & (rng.random(G) < 0.15) & (k == 0), rng.normal(0, bump, G), 0.0)
        C = rng.poisson(np.where(kind == 0, 50.0, 3.0) * np.exp(rng.normal(0, 0.3, G) + rng.normal(0, 0.2, (D, G)) + np.outer(arm - 0.5, shift)))
        C[:, kind == 2] = 0
        C[rng.integers(0, D, np.sum(kind == 2)), np.flatnonzero(kind == 2)] = 1
        rows.append(C)
    obs = pd.DataFrame({"donor": np.tile([f"D{d}" for d in range(D)], K), "pair": np.tile([f"P{d // 2}" for d in range(D)], K), "arm": np.tile(np.where(arm, "b", "a"), K),
                        "type": np.repeat([f"T{k}" for k in range(K)], D)}, index=[f"c{i}" for i in range(D * K)])
    return ad.AnnData(sp.csr_matrix(np.vstack(rows).astype(np.float32)), obs=obs), kind == 2


@pytest.mark.parametrize("design,backend", [("donors", "cpp"), ("donors", "numpy"), ("pairs", "cpp"), ("pairs and single donors", "cpp")])
def test_p_values_of_a_state_do_not_depend_on_the_other_states(design, backend):
    """Each state learns its own distribution of effects, so its p-values are those it has alone. With pairs and single donors a state has two comparisons."""
    a, _ = _summed(np.random.default_rng(30), G=150)
    if design == "pairs and single donors":
        a = a[~a.obs["donor"].isin(["D1", "D3", "D4", "D6"])].copy()
    fit = lambda x: isocline.de(x, "donor", "~ arm", "arm[T.b]", strata_key="type", block=None if design == "donors" else "pair", backend=backend)
    together = fit(a)
    assert ("_and_" in together.diagnostics["block_mode"]) == (design == "pairs and single donors")
    for k in together.stratum_pval.index:
        np.testing.assert_array_equal(together.stratum_pval.loc[k], fit(a[a.obs["type"] == k].copy()).stratum_pval.loc[k], err_msg=k)


def test_one_state_with_changes_leaves_the_null_of_every_state():
    """Evidence is larger throughout a state in which some genes change. Against a null shared by all states, its genes of one molecule were significant and the other states had no small p-values."""
    a, one = _summed(np.random.default_rng(31))
    p = isocline.de(a, "donor", "~ arm", "arm[T.b]", strata_key="type").stratum_pval.to_numpy()
    small = (p < 0.05).mean(axis=1)
    assert np.all(small > 0.02) and np.all(small < 0.1), small
    assert np.all((p[:, one] < 0.05).mean(axis=1) < 0.05)


def test_large_random_split_of_lognormal_donors_gives_no_calls():
    rng = np.random.default_rng(8)
    C, arm, _ = _counts(rng, 3000, 100, donor=0.9)
    t = isocline.bulk(C, pd.DataFrame({"g": np.where(arm, "b", "a")}), "~ g", "g[T.b]").table
    assert int((t["padj"] < 0.05).sum()) <= 1
    assert abs((t["pval"] < 0.05).mean() - 0.05) < 0.02


def test_swapping_arms_and_shuffling_genes_changes_nothing():
    rng = np.random.default_rng(9)
    C, arm, _ = _counts(rng, 800, 8, effect=5.0, share=0.1)
    fit = lambda C, a: isocline.bulk(C, pd.DataFrame({"g": np.where(a, "b", "a")}), "~ g", "g[T.b]").table
    a, b, order = fit(C, arm), fit(C, 1 - arm), rng.permutation(800)
    c = fit(C[:, order], arm)
    np.testing.assert_array_equal(a["pval"], b["pval"])
    np.testing.assert_array_equal(a["evidence"].to_numpy()[order], c["evidence"].to_numpy())
    np.testing.assert_allclose(a["log2fc"], -b["log2fc"], atol=1e-12)


# --------------------------------------------------------------------------- scale of the input
@pytest.mark.parametrize("base", [None, np.e, 2.0, 10.0])
def test_log_of_any_base_is_undone(base):
    rng = np.random.default_rng(10)
    n, G = 800, 600
    size = np.exp(rng.normal(0, 0.6, n))
    y = rng.poisson(size[:, None] * np.exp(rng.normal(-0.5, 1.2, G)) * rng.gamma(2.0, 0.5, (n, G))) * np.exp(rng.normal(0, 0.3, G))  # genes in units of their own
    linear = 1e4 * y / y.sum(axis=1, keepdims=True)
    given = linear if base is None else np.log1p(linear) / np.log(base)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = linear_scale(sp.csr_matrix(given.astype(np.float32))).toarray()
    ratio = (out[linear > 0] / linear[linear > 0])
    assert np.std(np.log(ratio)) < 0.1


def test_detections_do_not_tell_depth_from_expression():
    rng = np.random.default_rng(11)
    G, D, n = 800, 8, 60
    mu = np.exp(rng.normal(-1.0, 1.3, G))
    depth = np.repeat([1.0, 0.2], D * n // 2)[:, None] * np.exp(rng.normal(0, 0.3, (D * n, 1)))
    X = sp.csr_matrix((rng.poisson(depth * mu) > 0).astype(np.float32))
    obs = pd.DataFrame({"donor": np.repeat([f"D{i}" for i in range(D)], n), "arm": np.repeat(["a", "b"], D * n // 2)}, index=[f"c{i}" for i in range(D * n)])
    for kw in ({}, {"basis": None}):
        t = isocline.de(ad.AnnData(X, obs=obs), "donor", "~ arm", "arm[T.b]", **kw).table
        assert int((t["padj"] < 0.05).sum()) == 0 and int((t["pval_global"] < 1e-4).sum()) == 0


# --------------------------------------------------------------------------- what donors cannot show, and where zero is
def test_a_donor_alone_in_its_arm_is_not_believed():
    """Donors are, rarely, far off in single genes. In an arm of several donors that shows in their differences; one donor alone cannot show it, so the odds learned from all others count."""
    calls = 0
    for seed in range(4):
        rng = np.random.default_rng(20 + seed)
        C, _, _ = _counts(rng, 3000, 8, base=3.0, donor=0.15)
        far = rng.random(C.shape) < 0.002  # a gene that a donor has five times more or less of
        C = np.where(far, rng.poisson(C * np.exp(rng.choice([-1.6, 1.6], C.shape))), C).astype(float)
        t = isocline.bulk(C, pd.DataFrame({"g": np.r_[["b"], ["a"] * 7]}), "~ g", "g[T.b]").table
        calls += int((t["padj"] < 0.05).sum())
    assert calls <= 4


def test_most_genes_may_change_one_way():
    rng = np.random.default_rng(12)
    G, D = 3000, 12
    arm, up = np.repeat([0, 1], D // 2), rng.random(G) < 0.35
    C = rng.poisson(np.exp(rng.normal(3.5, 1.2, G) + np.outer(arm, up * 1.0) + rng.normal(0, 0.15, (D, G)))).astype(float)
    t = isocline.bulk(C, pd.DataFrame({"g": np.where(arm, "b", "a")}), "~ g", "g[T.b]").table
    hit = t["padj"].to_numpy() < 0.05
    assert hit[up].mean() > 0.9 and hit[~up].mean() < 0.02
    np.testing.assert_allclose(np.median(t["log2fc"][up]), 1.0 / np.log(2), atol=0.1)


def test_a_donor_of_few_cells_counts_less():
    """Cells differ; the mean of eight cells differs from the donor's by chance, that of three hundred does not."""
    rng = np.random.default_rng(13)
    G, psi, calls = 1500, 1.0, 0
    base = np.exp(rng.normal(0.5, 1.0, G))
    n = np.r_[8, 300, 300, 300, 300, 300]
    for seed in range(3):
        donor = np.exp(rng.normal(0, 0.1, (6, G)))
        X = sp.csr_matrix(np.vstack([rng.poisson(base * donor[d] * rng.gamma(1 / psi, psi, (n[d], G))) for d in range(6)]).astype(np.float32))
        obs = pd.DataFrame({"donor": np.repeat([f"D{d}" for d in range(6)], n), "arm": np.repeat(list("bbbaaa"), n)}, index=[f"c{i}" for i in range(n.sum())])
        calls += int((isocline.de(ad.AnnData(X, obs=obs), "donor", "~ arm", "arm[T.b]", basis=None).table["padj"] < 0.05).sum())
    assert calls <= 2


def test_a_gene_that_one_donor_has_is_no_change():
    """Zero in all donors but one or two, hundreds there: the likelihood of the donor variance rises over its whole range, by hundreds of units."""
    rng = np.random.default_rng(14)
    G, D = 3000, 24
    C, arm, _ = _counts(rng, G, D, base=2.0, donor=0.6)
    odd = np.arange(G) < 400
    C[:, odd] = 0.0
    for g in np.flatnonzero(odd):
        C[rng.choice(D, 1 + g % 2, replace=False), g] = rng.integers(20, 2000, 1 + g % 2)
    t = isocline.bulk(C, pd.DataFrame({"g": np.where(arm, "b", "a")}), "~ g", "g[T.b]").table
    assert int((t["padj"] < 0.05).sum()) <= 1
    assert (t["pval"][odd] < 0.01).mean() < 0.02


@pytest.mark.parametrize("molecules", [1e3, 4e3, 2e4])
def test_zero_of_an_arm_with_few_molecules(molecules):
    """Nothing changes, but most genes have 0 or 1 molecules in one arm: estimates of genes with a count are far up there, those without one say little. The zero stays where it is."""
    rng = np.random.default_rng(3)
    G, arm = 8000, np.r_[np.ones(2), np.zeros(6)]
    base = np.exp(rng.normal(0, 2.0, G))
    size = np.where(arm == 1, molecules, 1e6) * np.exp(rng.normal(0, 0.3, 8))
    C = rng.poisson(size[:, None] * base / base.sum() * np.exp(rng.normal(0, 1, (8, G)) * 0.3)).astype(float)
    C = C[:, C.sum(axis=0) > 0]
    n = ev.fit_node(C, np.log(C.sum(axis=1)), ev.orthogonal_design(np.ones((8, 1)), arm)[0], 1)
    off = n["log_size"] - np.log(size)
    assert abs(off[arm == 1].mean() - off[arm == 0].mean()) < 0.15
    p = np.sort(ev.pooled_pvalues([n])[0])
    assert not np.any(p * len(p) / np.arange(1, len(p) + 1) < 0.05)


def test_sizes_do_not_stay_where_they_start():
    """A quarter of the genes, the strong ones, follow another factor of the donors than the rest. Sizes start from all molecules, that is from the strong genes, which look steady there; a gene's own
    variance as its weight would keep them there (.4). Sizes are those of most genes."""
    rng = np.random.default_rng(8)
    G, arm = 9000, np.r_[1.0, 1.0, 0.0, 0.0]
    strong, size = np.arange(G) < G // 4, np.exp(np.array([0.5, -0.5, 0.4, -0.4]))
    base = np.exp(np.where(strong, 7.0, 4.0) + rng.normal(0, 1.0, G))
    other = np.exp(np.outer([0.3, -0.3, -0.3, 0.3], strong))
    C = rng.poisson(size[:, None] * base * other * np.exp(rng.normal(0, 1, (4, G)) * 0.1)).astype(float)
    n = ev.fit_node(C, np.log(C.sum(axis=1)), ev.orthogonal_design(np.ones((4, 1)), arm)[0], 1)
    off = n["log_size"] - np.log(size)
    assert max(abs(off[0] - off[1]), abs(off[2] - off[3])) < 0.2


def test_a_gene_that_holds_most_molecules_does_not_set_the_sizes_it_is_measured_by():
    """Red cells: one gene has two thirds of all molecules and differs between donors, the others have less than one each. It is no change between arms."""
    rng = np.random.default_rng(21)
    G, D, p = 3000, 10, []
    X = ev.orthogonal_design(np.ones((D, 1)), (np.arange(D) % 2).astype(float))[0]
    for _ in range(12):
        base = np.exp(rng.normal(0, 1.0, G))
        base[1:] *= 2000 / base[1:].sum()
        base[0] = 4000.0
        size = np.exp(rng.normal(0, 0.7, D))
        C = rng.poisson(size[:, None] * base * np.exp(rng.normal(0, 0.5, (D, G)) * (np.arange(G) == 0))).astype(float)
        C = C[:, C.sum(axis=0) > 0]
        n = ev.fit_node(C, np.log(C.sum(axis=1)), X, 1)
        p.append(n["p_own"][0])
        assert n["donor_var"][0] > 0.02
    assert min(p) > 1e-3
    q = ev.fit_node(C, np.log(C.sum(axis=1)), X, 1, backend="numpy")
    np.testing.assert_allclose(q["p_own"], n["p_own"], rtol=1e-4)


@pytest.mark.parametrize("deeper_by", ["genes", "sequencing"])
def test_deeper_cells_are_not_more_copies(deeper_by):
    """6,000 cells per donor, every molecule counted 2.08 times (in jumps of geometric size); cells of one arm are 20% deeper. Unchanged genes vary alike, however many cells there are."""
    rng, D, G, n, arm = np.random.default_rng(3), 24, 2000, 1200, np.arange(24) >= 12
    jump, k = 0.65, np.arange(41)
    mean, steps = np.exp(rng.uniform(np.log(0.003), np.log(1.0), 40)), np.r_[0.0, jump * (1.0 - jump) ** np.arange(40)]  # 40 levels of expression

    def counts(m):  # probabilities of 0, 1, ... counts in a cell of mean m
        p = np.zeros(41)
        p[0] = np.exp(-m * jump)
        for i in range(1, 41):
            p[i] = m * jump / i * np.sum(np.arange(1, i + 1) * steps[1:i + 1] * p[i - 1::-1][:i])
        return p / p.sum()

    C, y2, yl, (L, S2, S3, S4) = np.zeros((D, G)), np.zeros((D, G)), np.zeros((D, G)), np.zeros((4, D))
    for d in range(D):
        for c in (0.8, 0.9, 1.0, 1.1, 1.2):  # cells of five sizes
            deep = 1.2 if arm[d] and deeper_by == "sequencing" else 1.0
            base = 50.0 * mean.sum() * c * deep
            size = base * (1.2 if arm[d] and deeper_by == "genes" else 1.0)
            for j, m in enumerate(mean):
                N = rng.multinomial(n, counts(m * c * deep), size=G // 40)
                C[d, j::40] += N @ k
                y2[d, j::40] += N @ k ** 2
                yl[d, j::40] += size * (N @ k)
            if arm[d] and deeper_by == "genes":  # ten genes that are off in the other arm
                top = rng.poisson(0.2 * base / 10, (n, 10)).astype(float)
                C[d, -10:] += top.sum(axis=0)
                y2[d, -10:] += (top ** 2).sum(axis=0)
                yl[d, -10:] += size * top.sum(axis=0)
            L[d], S2[d], S3[d], S4[d] = L[d] + n * size, S2[d] + n * size ** 2, S3[d] + n * size ** 3, S4[d] + n * size ** 4
    full = np.full((1, D), 5 * n)
    st = {"C": C[None], "L": L[None], "S2": S2[None], "S3": S3[None], "S4": S4[None], "count": full, "full": full, "squares": lambda state: (y2, yl)}
    copies = ev.copies_per_molecule(st, 0)
    assert np.all(np.abs(copies - 2.077) < 0.05)
    np.testing.assert_allclose(copies, ev.copies_per_molecule(st, 0, ev._lib("auto")), rtol=2e-6)
    p = ev.infer(st, [0], np.ones((D, 1)), arm.astype(float)[:, None], spread=True)["gene"]["pval"][:-10]
    assert np.sort(p)[0] > 0.05 / len(p) / 10


def test_variation_is_what_is_left_around_a_line_through_the_sizes_of_the_cells():
    """Sums over cells against the projection itself, for a free line and for one in proportion to the sizes; also when all sizes are alike."""
    rng = np.random.default_rng(5)
    for n in (2, 3, 7, 60):
        for size in (np.exp(rng.normal(6.0, 0.6, n)), np.full(n, 500.0)):
            own = np.column_stack([rng.poisson(3.0 * (size / size.mean()) ** p) for p in np.linspace(-3, 5, 20)]).astype(float)
            y, L = own[:, own.sum(axis=0) > 0], size.sum()
            st = {"full": [[n]], "L": [[L]], "S2": [[(size ** 2).sum()]], "S3": [[(size ** 3).sum()]], "S4": [[(size ** 4).sum()]]}
            X = np.column_stack([np.ones(n), size])
            free = np.eye(n) - X @ np.linalg.pinv(X, rcond=1e-9)
            for ratio, P in ((False, free), (True, np.eye(n) - np.outer(size / size.mean(), np.ones(n)) / n)):
                Z = ev._cells(st, 0, np.array([0]), ratio)
                T, b = ev._left(y.sum(axis=0)[None], (y ** 2).sum(axis=0)[None], (y * size[:, None]).sum(axis=0)[None], Z)
                left, line = np.sum(P ** 2, axis=0), y - (P @ y if ratio else free @ y)  # left of the square of every cell; fitted values
                line = np.outer(size / size.mean(), y.mean(axis=0)) if ratio else line
                np.testing.assert_allclose(T[0], np.sum((P @ y) ** 2, axis=0), rtol=1e-6, atol=1e-5)
                np.testing.assert_allclose(b[0], left @ line, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(Z[0, 7], left @ (size / L) ** 2, rtol=1e-5, atol=1e-7)


@pytest.mark.skipif(_backends._load_cpp_lib() is None, reason="requires the native backend")
def test_values_that_are_no_numbers_do_not_end_the_process():
    """They look up tables in the compiled core: the answer may be unknown, but there has to be one."""
    G, K, M = 16, 5, 4
    A, x = np.zeros((G, K)), np.zeros((G, K))
    A[3], x[5] = np.nan, np.nan
    v, b, bad = np.ones((G, K)), np.ones((G, K)), np.full((G, K), np.nan)
    tail = ev.noise_tail(1, ev.ZFINE)
    for effect, variance in ((b, v), (bad, v), (b, bad)):
        out = ev._evidence(A, effect, effect, variance, x, np.arange(M, dtype=float), 1, np.full(M, 1.0 / M), np.full((G, K), 1.0 / K), 1.0, 0.0, tail, ev._lib("auto"), None, np.arange(G))
        assert len(out) == 6


def test_no_change_is_where_most_genes_are():
    """Six genes in a hundred hold most molecules and are the same in all donors; the others are up by a fifth in one arm. The few count so precisely that they could hold the zero."""
    rng, arm = np.random.default_rng(8), np.arange(24) >= 12
    C = rng.poisson(np.where(np.arange(1000) < 60, 36000.0, 120.0 * np.where(arm, 1.2, 1.0)[:, None])).astype(float)
    m = ev.fit_node(C, np.log(C.sum(axis=1)), ev.orthogonal_design(np.ones((24, 1)), arm.astype(float))[0], 1)
    np.testing.assert_allclose(np.median(m["effect"][60:]), 0.0, atol=0.01)
    np.testing.assert_allclose(m["effect"][:60], -np.log(1.2), atol=0.02)


@pytest.mark.parametrize("width", [0.05, 0.25])
def test_narrow_bells(width, monkeypatch):
    """The distribution of the donor variance is learned from bells of any width: far from a narrow one its value is zero, never infinity times zero."""
    monkeypatch.setattr(ev, "WIDTH", width)
    rng = np.random.default_rng(9)
    x = np.sort(rng.uniform(ev.LOG_VAR[0] - 3.0, ev.LOG_VAR[-1] + 3.0, (900, 25)), axis=1)
    A = -0.5 * ((x - rng.normal(-3.0, 1.5, 900)[:, None]) / rng.uniform(0.3, 3.0, 900)[:, None]) ** 2
    like = rng.normal(size=900)
    native, plain = (ev._shapes(A, x, like, lib)[0] for lib in (ev._lib("auto"), None))
    assert np.all(np.isfinite(native))
    np.testing.assert_allclose(native, plain, atol=1e-3 * np.max(plain))


@pytest.mark.parametrize("backend", ["auto", "numpy"])
@pytest.mark.parametrize("few", [1, 3])
def test_no_change_where_one_arm_has_few_molecules(few, backend):
    """150 molecules a donor against 90,000: most genes show none in the small arm and some show one. Those are no large effects, and the many zeros must not move the place of "no change"."""
    G, off, calls = 3000, [], 0
    for seed in range(3):
        rng, arm = np.random.default_rng([seed, few]), np.arange(few + 6) < few
        share = np.exp(rng.normal(0.0, 2.0, G))
        size = np.where(arm, 150.0, 90000.0) * np.exp(rng.normal(0.0, 0.5, len(arm)))
        C = rng.poisson(size[:, None] * share / share.sum() * np.exp(rng.normal(0.0, 0.3, (len(arm), G)))).astype(float)
        m = ev.fit_node(C, np.log(C.sum(axis=1)), ev.orthogonal_design(np.ones((len(arm), 1)), arm.astype(float))[0], 1, backend=backend)
        error = m["log_size"] - np.log(size)
        off.append(error[arm].mean() - error[~arm].mean())
        calls += int(np.sum(ev.pooled_pvalues([m], backend)[0] < 1e-5))
    assert np.max(np.abs(off)) < 0.4, off
    assert calls == 0
