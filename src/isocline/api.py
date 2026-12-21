"""Public user API for Isocline v0.3.0: unified Bulk, Discrete, Mixed/Blocked & Continuous Single-Cell DE."""
from __future__ import annotations
from dataclasses import dataclass, field
import time
import re
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.stats as stats
from statsmodels.stats.multitest import multipletests

from ._backends import resolve_backend
from .math_core import (
    iter_row_chunks,
    build_design_and_contrast,
    compute_strata_sufficient_stats,
    fit_isocline_atom,
    fit_joint_stratum_global,
    smyth_phipson_eb,
    asymmetric_ash_shrink,
)
from .manifold import (
    build_pure_graph_manifold,
    classify_identifiable_strata,
    combine_weighted_simes,
    interpolate_cell_isoclines,
)


@dataclass
class IsoclineResult:
    """Result container returned by `isocline.bulk()` and `isocline.de()`."""
    table: pd.DataFrame
    diagnostics: dict = field(default_factory=dict)
    stratum_log2fc: pd.DataFrame | None = None
    stratum_log2fc_shrunk: pd.DataFrame | None = None
    stratum_pval: pd.DataFrame | None = None
    stratum_lfsr: pd.DataFrame | None = None
    _stratum_se: pd.DataFrame | None = field(default=None, repr=False)
    _stratum_df: pd.DataFrame | None = field(default=None, repr=False)
    _obs_names: object | None = field(default=None, repr=False)
    _strata: np.ndarray | None = field(default=None, repr=False)
    _K_coarse: np.ndarray | None = field(default=None, repr=False)
    _valid_strata: np.ndarray | None = field(default=None, repr=False)

    def cell_isoclines(
        self, genes=None, shrunk: bool = True, smooth_steps: int = 2, compact: bool = False,
    ):
        """Return stratum-diffused cell-level log2FC fields (N cells x len(genes)).

        When `compact=True`, returns `(stratum_fields_df, strata_codes)` (shape `(K, len(genes))` and `(N,)`),
        which carries the exact same information in O(K * G + N) RAM instead of materializing dense N x G.
        """
        if self._strata is None or self.stratum_log2fc is None:
            raise ValueError("Cell-level isoclines are only available for single-cell results from `isocline.de()`.")
        if shrunk and self.stratum_log2fc_shrunk is None:
            if self._stratum_se is not None and self._stratum_df is not None:
                K, G = self.stratum_log2fc.shape
                sh_mat = np.zeros((K, G), dtype=np.float64)
                lfsr_mat = np.ones((K, G), dtype=np.float64)
                lfc_arr = self.stratum_log2fc.values
                se_arr = self._stratum_se.values
                df_arr = self._stratum_df.values
                for k in range(K):
                    if self._valid_strata is not None and not self._valid_strata[k]:
                        continue
                    sh_k, _, lf_k = asymmetric_ash_shrink(lfc_arr[k], se_arr[k], df_arr[k])
                    sh_mat[k] = sh_k
                    lfsr_mat[k] = lf_k
                self.stratum_log2fc_shrunk = pd.DataFrame(sh_mat, index=self.stratum_log2fc.index, columns=self.stratum_log2fc.columns)
                self.stratum_lfsr = pd.DataFrame(lfsr_mat, index=self.stratum_log2fc.index, columns=self.stratum_log2fc.columns)
        src = self.stratum_log2fc_shrunk if (shrunk and self.stratum_log2fc_shrunk is not None) else self.stratum_log2fc
        if genes is None:
            sig_mask = self.table["padj"].notna() & (self.table["padj"] < 0.05)
            sig = self.table.loc[sig_mask, "gene"].tolist()
            genes = sig[:50] if sig else self.table.nsmallest(min(20, len(self.table)), "pval")["gene"].tolist()
        genes = [str(g) for g in genes]
        sub = src.loc[:, genes].values

        if compact:
            K = sub.shape[0]
            val_mask_k = np.ones(K, dtype=np.float64) if self._valid_strata is None else self._valid_strata.astype(np.float64)
            v = sub * val_mask_k[:, None]
            if self._K_coarse is not None:
                Kc_v = self._K_coarse * val_mask_k[None, :]
                dc = Kc_v.sum(axis=1)
                Pc = np.where(dc > 1e-12, 1.0 / np.maximum(dc, 1e-12), 0.0)[:, None] * Kc_v
                for _ in range(smooth_steps):
                    v = Pc @ v
            return pd.DataFrame(v, index=src.index, columns=genes), self._strata.copy()

        N_c = len(self._strata)
        if N_c * len(genes) > 250_000_000:
            warnings.warn(
                f"Materializing dense ({N_c:,} x {len(genes)}) cell_isoclines DataFrame (~{N_c * len(genes) * 8 / 1e9:.1f} GB). "
                "Pass compact=True to return exact (K x genes, strata) representation in O(K*G + N) memory.",
                ResourceWarning,
                stacklevel=2,
            )
        cell_mat = interpolate_cell_isoclines(sub, self._strata, self._valid_strata, self._K_coarse, n_smooth=smooth_steps)
        idx_out = [str(x) for x in self._obs_names] if self._obs_names is not None else None
        return pd.DataFrame(cell_mat, index=idx_out, columns=genes)


def _bh_tested_only(pvals: np.ndarray, tested: np.ndarray) -> np.ndarray:
    """Apply Benjamini-Hochberg strictly over tested/expressed genes (NaN for never-expressed genes)."""
    padj = np.full(len(pvals), np.nan, dtype=np.float64)
    if np.any(tested):
        _, q_t, _, _ = multipletests(pvals[tested], method="fdr_bh")
        padj[tested] = q_t
    return padj


def _auto_pca_embedding(
    Y,
    donor_idx: np.ndarray,
    D: int,
    X1_donor: np.ndarray | None = None,
    max_comps: int = 50,
    chunk_size: int = 2_048,
):
    """3-pass streaming Grassmannian CS-decomposition spherical empirical-NB Pearson PCA (O(G_sub^2) = 32 MB RAM).

    1. Estimates baseline biological overdispersion phi_glob directly from top-quartile expressed genes
       (zero hand-set theta) so NB Pearson residuals R_ij = (Y_ij - lib_i p_j) / sqrt(lib_i p_j + phi_glob (lib_i p_j)^2)
       have zero depth-thinning mean shift at all orders and return rank 0 (K=1) on pure Poisson nulls.
    2. When X1_donor defines discrete multi-donor contrast levels (grouped via exact GL(q)-invariant SVD row
       equivalence, strictly invariant to contrast column order, covariate sign, scaling, and reference level),
       forms each level's Gavish-Donoho projector P_m = V_m V_m^T, spans the union U_ws[:, :max_m r_m] via thin
       SVD of W_stack = [V_1, ..., V_M], and retains the pooled within-donor directions exceeding the pooled
       Gavish-Donoho Marchenko-Pastur threshold on G_w_all. This retains both shared cell types and strong
       condition-exclusive cell states while pruning weak single-arm depth-noise axes and DE rotation axes.
    3. Projects cell embeddings uniformly onto the unit hypersphere Z_i / ||Z_i||_2 at every retained rank
       (n_keep >= 1) so binomial depth-thinning radial scaling cancels identically across all ranks (for a
       1-axis embedding, this maps cells onto {-1, +1}, separating two cell types into two depth-invariant strata).
    """
    N, G = Y.shape
    n_c = min(max_comps, max(1, N - 1), max(1, G - 1))
    donor_counts = np.bincount(donor_idx, minlength=D).astype(np.float64)
    pres_d = donor_counts > 0
    clip_val = float(np.sqrt(float(max(N, 1))))

    lib_tot = 0.0
    gsum = np.zeros(G, dtype=np.float64)
    s_y2_l = np.zeros(G, dtype=np.float64)
    for s, e, blk in iter_row_chunks(Y, chunk_size=chunk_size):
        if sp.issparse(blk):
            lib1 = np.maximum(np.asarray(blk.sum(axis=1)).ravel().astype(np.float64), 1.0)
            lib_tot += float(lib1.sum())
            gsum += np.asarray(blk.sum(axis=0)).ravel().astype(np.float64)
            b2 = blk.astype(np.float64)
            b2.data = b2.data ** 2
            s_y2_l += np.asarray((sp.diags(1.0 / lib1) @ b2).sum(axis=0)).ravel()
        else:
            arr = np.maximum(np.asarray(blk, dtype=np.float64), 0.0)
            lib1 = np.maximum(arr.sum(axis=1), 1.0)
            lib_tot += float(lib1.sum())
            gsum += arr.sum(axis=0)
            s_y2_l += np.sum((arr * arr) / lib1[:, None], axis=0)

    if lib_tot <= 0.0 or not np.any(gsum > 0.0):
        return np.zeros((N, 0), dtype=np.float64)

    p_g = np.maximum(gsum / lib_tot, 1e-18)
    var_p = np.where(gsum > 0.0, np.maximum((s_y2_l / p_g - gsum) / float(N), 0.0), 0.0)
    mean_mu_g = gsum / float(N)
    pos_mu = mean_mu_g > 0.0
    expr_m = mean_mu_g >= max(float(np.quantile(mean_mu_g[pos_mu], 0.75)), 1e-6) if np.any(pos_mu) else pos_mu
    phi_glob = (
        float(np.median(np.maximum(var_p[expr_m] - 1.0, 0.0) / np.maximum(mean_mu_g[expr_m], 1e-6)))
        if np.any(expr_m)
        else 0.0
    )
    var_nb = var_p / (1.0 + phi_glob * mean_mu_g)
    if G > 2000:
        top_g = np.sort(np.argsort(var_nb)[-2000:])
    else:
        top_g = np.arange(G, dtype=np.int64)
    G_sub = len(top_g)
    p_sub = p_g[top_g]

    # Exact GL(q)-invariant discrete multi-donor contrast-level equivalence classes
    lvl_d = None
    M_lvl = 1
    if X1_donor is not None and X1_donor.shape[0] == D and X1_donor.shape[1] >= 1:
        X1c = np.asarray(X1_donor, dtype=np.float64)
        X1c = X1c - np.mean(X1c, axis=0, keepdims=True)
        if np.all(np.isfinite(X1c)) and float(np.max(np.abs(X1c))) > 1e-12:
            U_x, s_x, _ = np.linalg.svd(X1c, full_matrices=False)
            r_x = int(np.sum(s_x > 1e-8 * float(s_x[0])))
            if r_x >= 1:
                Ux_r = U_x[:, :r_x]
                diff_x = Ux_r[:, None, :] - Ux_r[None, :, :]
                adj_x = np.sum(diff_x * diff_x, axis=2) < 1e-12
                n_uniq, inv_r = sp.csgraph.connected_components(sp.csr_matrix(adj_x), directed=False)
                lvl_d_cnt = np.bincount(inv_r, minlength=n_uniq)
                if n_uniq >= 2 and np.all(lvl_d_cnt >= 2):
                    lvl_d = inv_r.astype(np.int64)
                    M_lvl = int(n_uniq)

    donor_sums = np.zeros((D, G_sub), dtype=np.float64)
    sum_sub = np.zeros(G_sub, dtype=np.float64)
    grams_m = [np.zeros((G_sub, G_sub), dtype=np.float64) for _ in range(M_lvl)]
    n_m = np.zeros(M_lvl, dtype=np.float64)

    for s, e, blk in iter_row_chunks(Y, chunk_size=chunk_size):
        d_c = donor_idx[s:e]
        if sp.issparse(blk):
            lib1 = np.maximum(np.asarray(blk.sum(axis=1)).ravel().astype(np.float64), 1.0)
            arr_s = blk[:, top_g].toarray().astype(np.float64)
        else:
            arr = np.maximum(np.asarray(blk, dtype=np.float64), 0.0)
            lib1 = np.maximum(arr.sum(axis=1), 1.0)
            arr_s = arr[:, top_g]
        mu_b = np.outer(lib1, p_sub)
        arr_s -= mu_b
        mu_b *= (1.0 + phi_glob * mu_b)
        np.maximum(mu_b, 1e-12, out=mu_b)
        np.sqrt(mu_b, out=mu_b)
        arr_s /= mu_b
        np.clip(arr_s, -clip_val, clip_val, out=arr_s)
        Rc = arr_s
        sum_sub += Rc.sum(axis=0)
        M_d = sp.csr_matrix(
            (np.ones(e - s, dtype=np.float64), (d_c, np.arange(e - s))),
            shape=(D, e - s),
        )
        donor_sums += M_d @ Rc
        if M_lvl >= 2:
            lm_c = lvl_d[d_c]
            for m_i in range(M_lvl):
                msk = (lm_c == m_i)
                if np.any(msk):
                    Rm = Rc[msk]
                    grams_m[m_i] += Rm.T @ Rm
                    n_m[m_i] += float(Rm.shape[0])
        else:
            grams_m[0] += Rc.T @ Rc
            n_m[0] += float(e - s)

    def _gd_eigh(G_mat: np.ndarray, N_eff: float):
        G_mat = 0.5 * (G_mat + G_mat.T)
        ev_a, V_a = np.linalg.eigh(G_mat)
        ord_a = np.argsort(ev_a)[::-1]
        ev = np.maximum(ev_a[ord_a], 0.0)
        V_a = V_a[:, ord_a]
        m_d, n_d = float(min(int(max(N_eff, 1.0)), G_sub)), float(max(int(max(N_eff, 1.0)), G_sub))
        beta = m_d / max(n_d, 1.0)
        omega_sv = 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43
        nz = ev[ev > 1e-12 * max(float(ev[0]), 1e-12)]
        s_med = float(np.median(np.sqrt(nz))) if len(nz) > 0 else 0.0
        ev_thresh = (omega_sv * s_med) ** 2
        rk = min(n_c, int(np.sum(ev[:n_c] > ev_thresh)))
        return ev, V_a, rk

    if M_lvl >= 2:
        V_stack_list = []
        r_list = []
        for m_i in range(M_lvl):
            dm = np.where((lvl_d == m_i) & pres_d)[0]
            if len(dm) > 0:
                Sm = donor_sums[dm] / np.sqrt(donor_counts[dm])[:, None]
                G_wm = grams_m[m_i] - Sm.T @ Sm
            else:
                G_wm = grams_m[m_i]
            _, Vm, rm = _gd_eigh(G_wm, n_m[m_i])
            r_list.append(rm)
            if rm > 0:
                V_stack_list.append(Vm[:, :rm])
        r_max = max(r_list) if r_list else 0
        if r_max == 0 or not V_stack_list:
            return np.zeros((N, 0), dtype=np.float64)
        W_stack = np.hstack(V_stack_list)
        U_ws, _, _ = np.linalg.svd(W_stack, full_matrices=False)
        V_sub = U_ws[:, :r_max]
        G_tot = np.zeros((G_sub, G_sub), dtype=np.float64)
        for gm in grams_m:
            G_tot += gm
        if np.any(pres_d):
            S_all = donor_sums[pres_d] / np.sqrt(donor_counts[pres_d])[:, None]
            G_w_all = G_tot - S_all.T @ S_all
        else:
            G_w_all = G_tot
        ev_all_p, _, _ = _gd_eigh(G_w_all, float(N))
        m_da, n_da = float(min(N, G_sub)), float(max(N, G_sub))
        ba = m_da / max(n_da, 1.0)
        om_a = 0.56 * (ba ** 3) - 0.95 * (ba ** 2) + 1.82 * ba + 1.43
        nz_a = ev_all_p[ev_all_p > 1e-12 * max(float(ev_all_p[0]), 1e-12)]
        ev_th_all = (om_a * (float(np.median(np.sqrt(nz_a))) if len(nz_a) > 0 else 0.0)) ** 2
        G_red = V_sub.T @ (0.5 * (G_w_all + G_w_all.T)) @ V_sub
        ev_red, Q_red = np.linalg.eigh(0.5 * (G_red + G_red.T))
        ev_red = np.maximum(ev_red[::-1], 0.0)
        Q_red = Q_red[:, ::-1]
        n_keep = min(r_max, int(np.sum(ev_red > ev_th_all)))
        if n_keep == 0:
            return np.zeros((N, 0), dtype=np.float64)
        V = (V_sub @ Q_red[:, :n_keep]).copy()
    else:
        if np.any(pres_d):
            S_all = donor_sums[pres_d] / np.sqrt(donor_counts[pres_d])[:, None]
            G_w_all = grams_m[0] - S_all.T @ S_all
        else:
            G_w_all = grams_m[0]
        _, V_a, n_keep = _gd_eigh(G_w_all, float(N))
        if n_keep == 0:
            return np.zeros((N, 0), dtype=np.float64)
        V = V_a[:, :n_keep].copy()

    max_abs_idx = np.argmax(np.abs(V), axis=0)
    signs = np.sign(V[max_abs_idx, np.arange(n_keep)])
    signs = np.where(signs == 0, 1.0, signs)
    V = V * signs[None, :]

    Z = np.empty((N, n_keep), dtype=np.float64)
    mean_sub = sum_sub / float(N)
    shift_v = mean_sub @ V
    for s, e, blk in iter_row_chunks(Y, chunk_size=chunk_size):
        if sp.issparse(blk):
            lib1 = np.maximum(np.asarray(blk.sum(axis=1)).ravel().astype(np.float64), 1.0)
            arr_s = blk[:, top_g].toarray().astype(np.float64)
        else:
            arr = np.maximum(np.asarray(blk, dtype=np.float64), 0.0)
            lib1 = np.maximum(arr.sum(axis=1), 1.0)
            arr_s = arr[:, top_g]
        mu_b = np.outer(lib1, p_sub)
        arr_s -= mu_b
        mu_b *= (1.0 + phi_glob * mu_b)
        np.maximum(mu_b, 1e-12, out=mu_b)
        np.sqrt(mu_b, out=mu_b)
        arr_s /= mu_b
        np.clip(arr_s, -clip_val, clip_val, out=arr_s)
        Rc = arr_s
        Z[s:e] = Rc @ V - shift_v[None, :]
    z_nrm = np.sqrt(np.sum(Z * Z, axis=1, keepdims=True))
    Z = Z / np.maximum(z_nrm, 1e-12)
    return Z


def _deduplicate_names(names: list[str]) -> list[str]:
    if len(names) == len(set(names)):
        return names
    warnings.warn("Duplicate gene names detected in var_names; disambiguating with suffixes for internal tables.", UserWarning, stacklevel=3)
    used = set(names)
    seen: dict[str, int] = {}
    out: list[str] = []
    for g in names:
        c = seen.get(g, 0)
        if c == 0:
            out.append(g)
            seen[g] = 1
        else:
            cand = f"{g}_{c}"
            while cand in used:
                c += 1
                cand = f"{g}_{c}"
            used.add(cand)
            out.append(cand)
            seen[g] = c + 1
    return out


def _first_occurrence_positions(codes: np.ndarray, n_unique: int) -> np.ndarray:
    """Exact O(N) first-occurrence positions for integer codes in [0..n_unique-1] (replaces O(N*D) argmax loop!)."""
    # Reversing and writing indices overwrites with earliest index in a single vectorized O(N) pass!
    first = np.full(n_unique, -1, dtype=np.int64)
    first[codes[::-1]] = np.arange(len(codes) - 1, -1, -1, dtype=np.int64)
    return first


def _drop_unused_categories(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if isinstance(out[col].dtype, pd.CategoricalDtype):
            out[col] = out[col].cat.remove_unused_categories()
    return out


def _subset_optional_dg_matrix(mat, present_mask: np.ndarray, present_ids: list[str], n_meta: int, G: int):
    if mat is None or bool(np.all(present_mask)):
        return mat
    if isinstance(mat, pd.DataFrame) and len(mat) == n_meta:
        idx_str = mat.index.astype(str)
        if not idx_str.has_duplicates and set(present_ids).issubset(set(idx_str)):
            out = mat.copy()
            out.index = idx_str
            return out.loc[present_ids]
        return mat.iloc[np.flatnonzero(present_mask)]
    arr = np.asarray(mat)
    if arr.ndim == 2 and arr.shape == (n_meta, G):
        return arr[present_mask]
    return mat


def _validate_optional_dg_matrix(mat, D: int, G: int, name: str, nonneg: bool = False) -> np.ndarray | None:
    if mat is None:
        return None
    arr = np.asarray(mat.values if isinstance(mat, pd.DataFrame) else mat, dtype=np.float64)
    if arr.shape != (D, G):
        raise ValueError(f"{name} must have shape ({D}, {G}), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf values.")
    if nonneg and float(np.min(arr)) < 0.0:
        raise ValueError(f"{name} must be nonnegative.")
    return arr


def bulk(
    counts,
    metadata: pd.DataFrame,
    formula: str,
    contrast,
    gene_names=None,
    block: str | None = None,
    offset=None,
    weights=None,
    lfc_threshold: float = 0.0,
    backend: str = "auto",
) -> IsoclineResult:
    """Zero-tuning bulk RNA-seq differential expression (exact N=D limit of Isocline).

    Supports fixed-effect block-Schur paired/multi-timepoint designs (`block=`), exchangeable random-intercept
    repeated-measures designs (`block=` with between-block contrast), per-gene `offset` (e.g. tximport log-lengths),
    observation `weights` (e.g. quality weights), general linear contrasts `L @ beta = 0` or `("factor","B","C")`,
    and fold-change threshold testing (`lfc_threshold > 0`, TREAT).
    """
    t0 = time.perf_counter()
    b = resolve_backend(backend)
    if isinstance(counts, pd.DataFrame):
        if gene_names is None:
            gene_names = [str(g) for g in counts.columns]
        if metadata.index.has_duplicates:
            dups = pd.Index(metadata.index[metadata.index.duplicated()]).unique().tolist()[:5]
            raise ValueError(f"metadata.index contains duplicate sample IDs: {dups}.")
        sample_ids = list(counts.index)
        if not set(sample_ids).issubset(set(metadata.index)):
            missing = sorted(set(sample_ids) - set(metadata.index))[:5]
            raise ValueError(f"counts sample index does not match metadata.index (e.g. missing {missing}).")
        meta_aligned = _drop_unused_categories(metadata.loc[sample_ids])
        Y = np.asarray(counts.values, dtype=np.float64)
    else:
        Y = counts
        meta_aligned = _drop_unused_categories(metadata)
        if gene_names is None:
            gene_names = [f"G{g}" for g in range(Y.shape[1])]
        else:
            gene_names = [str(g) for g in gene_names]

    if Y.shape[0] != len(meta_aligned):
        raise ValueError(f"counts has {Y.shape[0]} samples but metadata has {len(meta_aligned)} rows.")

    gene_names = _deduplicate_names(gene_names)
    D, G = Y.shape
    off_dg = _validate_optional_dg_matrix(offset, D, G, "offset", nonneg=False)
    wt_dg = _validate_optional_dg_matrix(weights, D, G, "weights", nonneg=True)

    block_id = None
    if block is not None:
        if block not in meta_aligned.columns:
            raise ValueError(f"block column {block!r} not found in metadata.")
        if meta_aligned[block].isna().any():
            raise ValueError(f"block column {block!r} contains missing (NaN) values.")
        block_id, _ = pd.factorize(meta_aligned[block], sort=True)
        block_id = block_id.astype(np.int32)

    donor_idx = np.arange(D, dtype=np.int64)
    stratum_idx = np.zeros(D, dtype=np.int64)
    X, X0, X1, coef_cols, _ = build_design_and_contrast(meta_aligned, formula, contrast)

    st = compute_strata_sufficient_stats(Y, donor_idx, stratum_idx, K=1, D=D, backend=b)
    res = fit_isocline_atom(
        st["C"][0], st["L"][0], st["kappa"][0], st["rho"][0], st["psi_cell"][0],
        X, X0, X1, block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg,
        lfc_threshold=float(lfc_threshold), run_shrink=True, warn_low_df=True, backend=b,
    )
    padj = _bh_tested_only(res["pval"], res["tested"])
    table = pd.DataFrame({
        "gene": gene_names,
        "log2fc": res["log2fc"],
        "log2fc_shrunk": res["log2fc_shrunk"],
        "se": res["se"],
        "stat": res["stat"],
        "pval": res["pval"],
        "padj": padj,
        "lfsr": res["lfsr"],
        "pval_global": res["pval"],
        "pval_smooth": np.ones(G, dtype=np.float64),
        "pval_rare": np.ones(G, dtype=np.float64),
        "converged": res["converged"],
    })
    return IsoclineResult(
        table=table,
        diagnostics={
            "mode": "bulk",
            "block_mode": res["block_mode"],
            "block_icc": float(res["block_icc"]),
            "backend": b,
            "n_samples": D,
            "n_genes": G,
            "n_genes_tested": int(np.sum(res["tested"])),
            "n_nonconverged": int(np.sum(res["tested"] & ~res["converged"])),
            "contrast_cols": coef_cols,
            "d0_global": float(res["d0_global"]),
            "kappa4_donor": float(res["kappa4_donor"]),
            "geff_ratio": float(res["geff_ratio"]),
            "gamma": res["gamma"],
            "frac_non_int": float(st["frac_non_int"]),
            "runtime_s": time.perf_counter() - t0,
        },
    )


def de(
    adata,
    donor_key: str,
    formula: str,
    contrast,
    basis: str | None = "auto",
    strata_key: str | None = None,
    layer: str | None = None,
    donor_metadata: pd.DataFrame | None = None,
    block: str | None = None,
    offset=None,
    weights=None,
    lfc_threshold: float = 0.0,
    compute_stratum_shrink: bool = False,
    chunk_size: int = 100_000,
    backend: str = "auto",
) -> IsoclineResult:
    """Unified streaming donor-aware continuous manifold, discrete cell-type, blocked/mixed, and bulk DE.

    Supports in-memory CSR/CSC/dense matrices as well as backed `.h5ad` (`backed="r"`), Zarr, and Dask arrays
    in constant streaming memory.
    """
    t0 = time.perf_counter()
    b = resolve_backend(backend)
    Y = adata.layers[layer] if layer is not None else adata.X
    N, G = Y.shape
    gene_names = _deduplicate_names([str(g) for g in adata.var_names])
    obs_names = adata.obs_names

    if donor_key not in adata.obs.columns:
        raise ValueError(f"donor_key {donor_key!r} not found in adata.obs.")
    if adata.obs[donor_key].isna().any():
        raise ValueError(f"donor_key {donor_key!r} contains missing (NaN) values.")
    donor_col = adata.obs[donor_key]

    if donor_metadata is None:
        codes_raw, uniques_raw = pd.factorize(donor_col, sort=False)
        uniq_strs = [str(u) for u in uniques_raw]
        sort_ord = np.argsort(uniq_strs)
        uniq_donors = [uniq_strs[i] for i in sort_ord]
        inv_ord = np.empty(len(sort_ord), dtype=np.int64)
        inv_ord[sort_ord] = np.arange(len(sort_ord), dtype=np.int64)
        donor_idx = inv_ord[codes_raw].astype(np.int64)
        D = len(uniq_donors)
        # True O(N) first-row extraction (zero O(N*D) loop!)
        first_pos = _first_occurrence_positions(donor_idx, D)
        meta_donor = adata.obs.iloc[first_pos].copy()
        meta_donor.index = uniq_donors
        X, X0, X1, coef_cols, factor_keys = build_design_and_contrast(meta_donor, formula, contrast)
        formula_tokens = set()
        for fk in factor_keys:
            formula_tokens.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(fk.name())))
        if block is not None:
            formula_tokens.add(block)
        for col_c in adata.obs.columns:
            if col_c == donor_key or col_c not in formula_tokens:
                continue
            vals_c = adata.obs[col_c]
            c_codes, _ = pd.factorize(vals_c, use_na_sentinel=True)
            first_c = c_codes[first_pos]
            if np.any(c_codes != first_c[donor_idx]):
                bad_mask = c_codes != first_c[donor_idx]
                bad_d = [uniq_donors[i] for i in np.unique(donor_idx[bad_mask])[:3]]
                raise ValueError(
                    f"Design covariate {col_c!r} varies within donor_key={donor_key!r} (e.g. donors {bad_d}). "
                    "For paired/repeated-measures within-donor designs, pass a sample-level donor_key (e.g. "
                    "`sample_id`) and pass `block='patient'` for O(G*D*p^2) block-Schur or random-intercept modeling."
                )
    else:
        meta_ids = donor_metadata.index.astype(str)
        if meta_ids.has_duplicates:
            dups = pd.Index(meta_ids[meta_ids.duplicated()]).unique().tolist()[:5]
            raise ValueError(f"donor_metadata.index contains duplicate donor IDs: {dups}.")
        codes_raw, uniques_raw = pd.factorize(donor_col, sort=False)
        uniq_strs = [str(u) for u in uniques_raw]
        present_set = set(uniq_strs)
        missing = sorted(present_set - set(meta_ids))[:5]
        if missing:
            raise ValueError(f"Donors in adata.obs[{donor_key!r}] missing from donor_metadata.index: {missing}.")
        present_mask = np.fromiter((d in present_set for d in meta_ids), dtype=bool, count=len(meta_ids))
        uniq_donors = [d for d, keep in zip(meta_ids, present_mask) if keep]
        d_map = {d: i for i, d in enumerate(uniq_donors)}
        remap = np.array([d_map[u] for u in uniq_strs], dtype=np.int64)
        donor_idx = remap[codes_raw]
        D = len(uniq_donors)
        meta_donor = _drop_unused_categories(donor_metadata.iloc[np.flatnonzero(present_mask)])
        meta_donor.index = uniq_donors
        offset = _subset_optional_dg_matrix(offset, present_mask, uniq_donors, len(meta_ids), G)
        weights = _subset_optional_dg_matrix(weights, present_mask, uniq_donors, len(meta_ids), G)
        X, X0, X1, coef_cols, _ = build_design_and_contrast(meta_donor, formula, contrast)
    p, p0, q = X.shape[1], X0.shape[1], X1.shape[1]

    off_dg = _validate_optional_dg_matrix(offset, D, G, "offset", nonneg=False)
    wt_dg = _validate_optional_dg_matrix(weights, D, G, "weights", nonneg=True)
    block_id = None
    if block is not None:
        if block not in meta_donor.columns:
            raise ValueError(f"block column {block!r} not found in donor metadata.")
        if meta_donor[block].isna().any():
            raise ValueError(f"block column {block!r} contains missing (NaN) values.")
        block_id, _ = pd.factorize(meta_donor[block], sort=True)
        block_id = block_id.astype(np.int32)

    # Exact Bulk / Global Pseudobulk limit when N == D or both basis and strata_key are None!
    if N == D or (basis is None and strata_key is None):
        st = compute_strata_sufficient_stats(
            Y, donor_idx, np.zeros(N, dtype=np.int64), K=1, D=D, backend=b, chunk_size=chunk_size,
        )
        res = fit_isocline_atom(
            st["C"][0], st["L"][0], st["kappa"][0], st["rho"][0], st["psi_cell"][0],
            X, X0, X1, block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg,
            lfc_threshold=float(lfc_threshold), run_shrink=True, warn_low_df=True, backend=b,
        )
        padj = _bh_tested_only(res["pval"], res["tested"])
        table = pd.DataFrame({
            "gene": gene_names,
            "log2fc": res["log2fc"], "log2fc_shrunk": res["log2fc_shrunk"],
            "se": res["se"], "stat": res["stat"], "pval": res["pval"], "padj": padj, "lfsr": res["lfsr"],
            "pval_global": res["pval"], "pval_smooth": np.ones(G), "pval_rare": np.ones(G),
            "converged": res["converged"],
        })
        return IsoclineResult(
            table=table,
            diagnostics={
                "mode": "bulk_unified" if N == D else "global_pseudobulk",
                "block_mode": res["block_mode"],
                "block_icc": float(res["block_icc"]),
                "backend": b, "n_cells": N, "n_donors": D, "n_genes": G,
                "n_genes_tested": int(np.sum(res["tested"])),
                "n_nonconverged": int(np.sum(res["tested"] & ~res["converged"])),
                "contrast_cols": coef_cols, "d0_global": float(res["d0_global"]),
                "kappa4_donor": float(res["kappa4_donor"]), "geff_ratio": float(res["geff_ratio"]),
                "frac_non_int": float(st["frac_non_int"]), "runtime_s": time.perf_counter() - t0,
            },
        )

    # Build continuous manifold OR discrete cell-type strata
    if strata_key is not None:
        if strata_key not in adata.obs.columns:
            raise ValueError(f"strata_key {strata_key!r} not found in adata.obs.")
        # Fast O(N) vectorized factorization (zero string sort on 50M cells!)
        codes_s, uniques_s = pd.factorize(adata.obs[strata_key], sort=False)
        if np.any(codes_s < 0):
            raise ValueError(f"strata_key {strata_key!r} contains missing (NaN) values.")
        s_strs = [str(u) for u in uniques_s]
        s_ord = np.argsort(s_strs)
        stratum_names = [s_strs[i] for i in s_ord]
        inv_s = np.empty(len(s_ord), dtype=np.int64)
        inv_s[s_ord] = np.arange(len(s_ord), dtype=np.int64)
        strata = inv_s[codes_s].astype(np.int64)
        K = len(stratum_names)
        mf = {"strata": strata, "K_strata": K, "K_coarse_full": None, "n_comp": K, "k_eff": 0}
        mode_name = "discrete_strata"
        basis_used = f"strata:{strata_key}"
    else:
        if basis in ("auto", "within_donor_pca"):
            Z = _auto_pca_embedding(Y, donor_idx, D, X1_donor=X1, max_comps=50, chunk_size=min(chunk_size, 2_048))
            basis_used = "within_donor_pca"
        elif basis in adata.obsm:
            Z = np.asarray(adata.obsm[basis], dtype=np.float64)
            if not np.all(np.isfinite(Z)):
                raise ValueError(f"Embedding adata.obsm[{basis!r}] contains NaN or Inf values.")
            basis_used = f"obsm:{basis}"
        else:
            raise KeyError(
                f"Requested basis {basis!r} not found in adata.obsm (available: {list(adata.obsm.keys())}). "
                "Pass basis='within_donor_pca', basis='auto', or basis=None for global mode."
            )
        if Z.shape[1] == 0:
            mf = {"strata": np.zeros(N, dtype=np.int64), "K_strata": 1, "K_coarse_full": None, "n_comp": 1, "comp_labels": np.zeros(N, dtype=np.int64), "k_eff": 1}
        else:
            mf = build_pure_graph_manifold(Z, donor_idx, D, X, p0=p0)
        strata = mf["strata"]
        K = mf["K_strata"]
        stratum_names = [f"stratum_{k}" for k in range(K)]
        mode_name = "continuous_manifold"

    # Step 1: Streaming 2-pass zero-copy sufficient statistics
    st_all = compute_strata_sufficient_stats(
        Y, donor_idx, strata, K=K, D=D, backend=b, chunk_size=chunk_size,
    )
    C_kdg = st_all["C"]
    valid_strata, da_only_strata = classify_identifiable_strata(st_all["L"], X)
    L_kd, kappa_kd, rho_kd, psi_kg = st_all["L"], st_all["kappa"], st_all["rho"], st_all["psi_cell"]
    val_k = np.where(valid_strata)[0]
    Kv = len(val_k)

    # Precompute rotation-invariant smooth spectral eigenspace blocks on val_k
    R_s = 0
    U_sm_sub = None
    pi_sm = None
    sm_blocks = []
    if mf["K_coarse_full"] is not None and Kv >= 3:
        Kc = mf["K_coarse_full"][np.ix_(val_k, val_k)]
        dc = np.maximum(Kc.sum(axis=1), 1e-12)
        Sc = Kc / np.sqrt(np.outer(dc, dc))
        evals_c, evecs_c = np.linalg.eigh(Sc)
        order = np.argsort(evals_c)[::-1]
        evals_c, evecs_c = evals_c[order], evecs_c[:, order]
        lam_c = np.maximum(0.0, 1.0 - evals_c[1:])
        R_cand = min(int(np.sum(lam_c < 0.95)), 6)
        while R_cand < len(lam_c) and R_cand < 12 and abs(float(lam_c[R_cand] - lam_c[R_cand - 1])) < 1e-3:
            R_cand += 1
        if R_cand > 0:
            pi_sm = L_kd[val_k].sum(axis=1)
            pi_sm = pi_sm / max(float(pi_sm.sum()), 1e-12)
            Phi_raw = evecs_c[:, 1:1 + R_cand] / np.sqrt(np.maximum(dc, 1e-12))[:, None]
            Phi_c = Phi_raw - (pi_sm @ Phi_raw)[None, :]
            lam_sel = lam_c[:R_cand]
            raw_blocks = []
            b_start = 0
            for b_i in range(1, R_cand):
                if abs(float(lam_sel[b_i] - lam_sel[b_i - 1])) >= 1e-2:
                    raw_blocks.append((b_start, b_i))
                    b_start = b_i
            raw_blocks.append((b_start, R_cand))
            U_parts = []
            col_cur = 0
            for bs, be in raw_blocks:
                Pb = Phi_c[:, bs:be]
                Wb = Pb * np.sqrt(np.maximum(pi_sm, 0.0))[:, None]
                Gb = Wb.T @ Wb
                ev_b, V_b = np.linalg.eigh(0.5 * (Gb + Gb.T))
                kp_b = ev_b > 1e-10 * max(float(ev_b[-1]), 1e-12)
                if np.any(kp_b):
                    Ub = Pb @ (V_b[:, kp_b] / np.sqrt(ev_b[kp_b])[None, :])
                    mb = int(Ub.shape[1])
                    U_parts.append(Ub)
                    sm_blocks.append((col_cur, col_cur + mb, float(np.mean(lam_sel[bs:be]))))
                    col_cur += mb
            if U_parts:
                U_sm_sub = np.hstack(U_parts)
                R_s = int(U_sm_sub.shape[1])

    # Cluster IDs for donor/block-clustered cross-stratum influence aggregation
    if block_id is not None:
        _, cl_id = np.unique(block_id, return_inverse=True)
        cl_id = cl_id.astype(np.int64)
        B_cl = int(np.max(cl_id)) + 1
    else:
        cl_id = np.arange(D, dtype=np.int64)
        B_cl = D

    # Accumulators for influence-function smooth spectral modes (zero extra IRLS calls!)
    need_smooth_inf = (R_s > 0) and (Kv >= 3)
    if need_smooth_inf:
        W_sm_g = np.zeros(G, dtype=np.float64)
        U_sm_g = np.zeros((R_s, G), dtype=np.float64)
        B_sm0 = np.zeros((q, G), dtype=np.float64)
        B_sm = np.zeros((R_s, q, G), dtype=np.float64)
        Psi_sm0 = np.zeros((q, B_cl, G), dtype=np.float64)
        Psi_sm = np.zeros((R_s, q, B_cl, G), dtype=np.float64)
        Vp_sm0 = np.zeros(G, dtype=np.float64)
        Vp_sm1 = np.zeros((R_s, G), dtype=np.float64)
        Vp_sm2 = np.zeros((R_s, R_s, G), dtype=np.float64)
        Vpe_sm0 = np.zeros(G, dtype=np.float64)
        Vpe_sm1 = np.zeros((R_s, G), dtype=np.float64)
        Vpe_sm2 = np.zeros((R_s, R_s, G), dtype=np.float64)
        Vg_sm0 = np.zeros(G, dtype=np.float64)
        Vg_sm1 = np.zeros((R_s, G), dtype=np.float64)
        Vg_sm2 = np.zeros((R_s, R_s, G), dtype=np.float64)

    # Step 2: Per-stratum native-count fits
    stratum_lfc = np.full((K, G), np.nan, dtype=np.float64)
    stratum_se = np.full((K, G), np.nan, dtype=np.float64)
    stratum_df = np.ones((K, G), dtype=np.float64)
    stratum_p = np.ones((K, G), dtype=np.float64)
    stratum_lfc_s = np.full((K, G), np.nan, dtype=np.float64) if compute_stratum_shrink else None
    stratum_lfsr = np.full((K, G), np.nan, dtype=np.float64) if compute_stratum_shrink else None
    tested_any = np.zeros(G, dtype=bool)

    gamma_k = np.zeros((Kv, D), dtype=np.float64)
    v_donor_k = np.zeros((Kv, D), dtype=np.float64)
    tau2_k = np.full((Kv, G), 0.05, dtype=np.float64)
    k4_list, geff_list = [], []
    block_mode_stratum = "none"
    p_rmg = np.ones((max(Kv, 1), G), dtype=np.float64)
    lfc_rmg = np.zeros((max(Kv, 1), G), dtype=np.float64)
    am_single = None

    for i_m, k in enumerate(val_k):
        am = fit_isocline_atom(
            C_kdg[k], L_kd[k], kappa_kd[k], rho_kd[k], psi_kg[k],
            X, X0, X1, block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg,
            lfc_threshold=float(lfc_threshold),
            run_shrink=(compute_stratum_shrink or (Kv == 1)),
            warn_low_df=(Kv == 1),
            backend=b,
            return_influence=need_smooth_inf,
            cluster_id=cl_id,
            n_clusters=B_cl,
        )
        tested_any |= am["tested"]
        p_rmg[i_m] = am["pval"]
        lfc_rmg[i_m] = np.nan_to_num(am["log2fc"], nan=0.0)
        stratum_lfc[k] = am["log2fc"]
        stratum_se[k] = am["se"]
        stratum_df[k] = am["df_total"]
        stratum_p[k] = am["pval"]
        if compute_stratum_shrink:
            stratum_lfc_s[k] = am["log2fc_shrunk"]
            stratum_lfsr[k] = am["lfsr"]
        gamma_k[i_m] = am["gamma"]
        v_donor_k[i_m] = am["v_donor"]
        if "tau2_trend" in am:
            tau2_k[i_m] = am["tau2_trend"]
        if np.any(am["tested"]):
            k4_list.append(float(am["kappa4_donor"]))
            geff_list.append(float(am["geff_ratio"]))
            if block_mode_stratum == "none":
                block_mode_stratum = am["block_mode"]
        if Kv == 1:
            am_single = am
        if need_smooth_inf and "infl_cl" in am:
            tm = am["tested"] & np.isfinite(am["v_prior_c"]) & (am["v_prior_c"] > 1e-20)
            v_tot_k = np.maximum(am["v_prior_c"] + am["v_gauge_c"], 1e-12)
            wk = float(pi_sm[i_m]) * np.where(tm, 1.0 / v_tot_k, 0.0)
            wk2 = wk * wk
            u_k = U_sm_sub[i_m]
            uu_k = np.outer(u_k, u_k)
            bc_k = am["beta_c"]
            inf_k = am["infl_cl"]
            vp_k = wk2 * np.where(tm, am["v_prior_c"], 0.0)
            vpe_k = wk2 * np.where(tm, am["v_prior_eff_c"], 0.0)
            vg_k = wk2 * np.where(tm, am["v_gauge_c"], 0.0)
            wb_k = wk[None, :] * bc_k
            wi_k = wk[None, None, :] * inf_k
            W_sm_g += wk
            U_sm_g += u_k[:, None] * wk[None, :]
            B_sm0 += wb_k
            B_sm += u_k[:, None, None] * wb_k[None, :, :]
            Psi_sm0 += wi_k
            Psi_sm += u_k[:, None, None, None] * wi_k[None, :, :, :]
            Vp_sm0 += vp_k
            Vp_sm1 += u_k[:, None] * vp_k[None, :]
            Vp_sm2 += uu_k[:, :, None] * vp_k[None, None, :]
            Vpe_sm0 += vpe_k
            Vpe_sm1 += u_k[:, None] * vpe_k[None, :]
            Vpe_sm2 += uu_k[:, :, None] * vpe_k[None, None, :]
            Vg_sm0 += vg_k
            Vg_sm1 += u_k[:, None] * vg_k[None, :]
            Vg_sm2 += uu_k[:, :, None] * vg_k[None, None, :]

    # Step 3: Global test via joint stratum-blocked Firth QLF (zero synthetic direct-standardized pooling!)
    res_glob = None
    reference_measure_mode = "joint_stratum_blocked"
    n_donors_used_global = int(np.sum(L_kd[val_k].sum(axis=0) > 0)) if Kv >= 1 else int(np.sum(L_kd.sum(axis=0) > 0))
    if Kv == 1 and am_single is not None:
        res_glob = am_single
        reference_measure_mode = "single_stratum"
    elif Kv >= 2:
        k4_med = float(np.median(k4_list)) if k4_list else 0.0
        geff_med = float(np.median(geff_list)) if geff_list else 1.0
        res_glob = fit_joint_stratum_global(
            val_k, st_all, gamma_k, v_donor_k, tau2_k, X, X0, X1,
            block_id=block_id, block_mode_stratum=block_mode_stratum,
            offset_dg=off_dg, weights_dg=wt_dg, lfc_threshold=float(lfc_threshold),
            run_shrink=True, kappa4_prior=k4_med, geff_prior=geff_med, backend=b,
        )
        if res_glob is not None:
            n_donors_used_global = int(res_glob["n_donors_used"])
    if res_glob is None:
        warnings.warn(
            "No identifiable micro-stratum spans full donor design rank; "
            "falling back to unstandardized global donor counts for the global test.",
            UserWarning,
            stacklevel=2,
        )
        mode_name = f"{mode_name}_global_fallback"
        reference_measure_mode = "global_unstandardized_fallback"
        C_g = C_kdg.sum(axis=0)
        L_g = L_kd.sum(axis=0)
        k_g = np.ones(D, dtype=np.float64)
        r_g = np.where(L_g > 0, np.sum(rho_kd * (L_kd ** 2), axis=0) / np.maximum(L_g ** 2, 1e-30), 1.0)
        psi_g = np.mean(psi_kg, axis=0)
        n_donors_used_global = int(np.sum(L_g > 0))
        res_glob = fit_isocline_atom(
            C_g, L_g, k_g, r_g, psi_g, X, X0, X1,
            block_id=block_id, offset_dg=off_dg, weights_dg=wt_dg,
            lfc_threshold=float(lfc_threshold), run_shrink=True, warn_low_df=True, backend=b,
        )
    p_global = res_glob["pval"]
    tested_any |= res_glob["tested"]

    # Step 4: Exact O(m)-rotation-invariant eigenvalue-block smooth F-tests + Weighted Simes combination
    p_smooth = np.ones(G, dtype=np.float64)
    has_smooth = False
    if need_smooth_inf and sm_blocks:
        ok_g = W_sm_g > 1e-12
        if np.any(ok_g):
            p_cl_sm = min(p - (1 if block_mode_stratum == "fixed_schur" else 0), B_cl - 1)
            df_cl_sm = max(float(B_cl - p_cl_sm), 1.0)
            k4_med = float(np.median(k4_list)) if k4_list else 0.0
            df_base_sm = max(df_cl_sm / (1.0 + 0.5 * k4_med), 0.5)

            wg = W_sm_g[ok_g]
            inv_w = 1.0 / wg
            inv_w2 = inv_w * inv_w
            ubar = U_sm_g[:, ok_g] * inv_w[None, :]
            theta_all = (B_sm[:, :, ok_g] - ubar[:, None, :] * B_sm0[None, :, ok_g]) * inv_w[None, None, :]
            psi_all = (Psi_sm[:, :, :, ok_g] - ubar[:, None, None, :] * Psi_sm0[None, :, :, ok_g]) * inv_w[None, None, None, :]
            ub_g = ubar.T
            Vp_1_all = Vp_sm1[:, ok_g].T; Vpe_1_all = Vpe_sm1[:, ok_g].T; Vg_1_all = Vg_sm1[:, ok_g].T
            Vp_2_all = Vp_sm2[:, :, ok_g].transpose(2, 0, 1)
            Vpe_2_all = Vpe_sm2[:, :, ok_g].transpose(2, 0, 1)
            Vg_2_all = Vg_sm2[:, :, ok_g].transpose(2, 0, 1)
            Vp_0_o = Vp_sm0[ok_g]; Vpe_0_o = Vpe_sm0[ok_g]; Vg_0_o = Vg_sm0[ok_g]

            p_blk_list, w_blk_list = [], []
            for bs, be, lam_b in sm_blocks:
                mb = be - bs
                ub_b = ub_g[:, bs:be]
                ub_out = ub_b[:, :, None] * ub_b[:, None, :]
                th_b = theta_all[bs:be]
                ps_b = psi_all[bs:be]
                Vp_b = (Vp_2_all[:, bs:be, bs:be] - ub_b[:, :, None] * Vp_1_all[:, None, bs:be] - Vp_1_all[:, bs:be, None] * ub_b[:, None, :] + Vp_0_o[:, None, None] * ub_out) * inv_w2[:, None, None]
                Vpe_b = (Vpe_2_all[:, bs:be, bs:be] - ub_b[:, :, None] * Vpe_1_all[:, None, bs:be] - Vpe_1_all[:, bs:be, None] * ub_b[:, None, :] + Vpe_0_o[:, None, None] * ub_out) * inv_w2[:, None, None]
                Vg_b = (Vg_2_all[:, bs:be, bs:be] - ub_b[:, :, None] * Vg_1_all[:, None, bs:be] - Vg_1_all[:, bs:be, None] * ub_b[:, None, :] + Vg_0_o[:, None, None] * ub_out) * inv_w2[:, None, None]
                Vp_b = 0.5 * (Vp_b + Vp_b.transpose(0, 2, 1))
                Vpe_b = 0.5 * (Vpe_b + Vpe_b.transpose(0, 2, 1))
                Vg_b = 0.5 * (Vg_b + Vg_b.transpose(0, 2, 1))
                V_cl_b = np.einsum("rqcg,sqcg->grs", ps_b, ps_b) / float(q)

                ev_pe, U_pe = np.linalg.eigh(Vpe_b)
                ev_pe_max = np.maximum(ev_pe[:, -1], 0.0)
                keep_pe = ev_pe > (1e-8 * np.maximum(ev_pe_max, 1e-30))[:, None]
                r_eff_pe = np.sum(keep_pe, axis=1)
                inv_ev_pe = np.where(keep_pe, 1.0 / np.maximum(ev_pe, 1e-30), 0.0)
                u_vc_u = np.einsum("gri,grs,gsi->gi", U_pe, V_cl_b, U_pe)
                s2_b = np.where(r_eff_pe > 0, np.sum(inv_ev_pe * u_vc_u, axis=1) / np.maximum(r_eff_pe.astype(np.float64), 1.0), np.nan)
                df_b_vec = np.maximum(np.full(int(np.sum(ok_g)), df_base_sm, dtype=np.float64) * np.maximum(r_eff_pe.astype(np.float64), 1.0) / float(mb), 0.5)
                eb_b = smyth_phipson_eb(s2_b, df_b_vec, robust=True)
                s2_post_b = eb_b["s2_post"]
                df_tot_b = eb_b["df_total"]

                V_tot_b = s2_post_b[:, None, None] * Vp_b + Vg_b
                V_tot_b = 0.5 * (V_tot_b + V_tot_b.transpose(0, 2, 1))
                ev_t, U_t = np.linalg.eigh(V_tot_b)
                ev_t_max = np.maximum(ev_t[:, -1], 0.0)
                keep_t = ev_t > (1e-8 * np.maximum(ev_t_max, 1e-30))[:, None]
                r_eff_t = np.sum(keep_t, axis=1)
                inv_ev_t = np.where(keep_t, 1.0 / np.maximum(ev_t, 1e-30), 0.0)

                proj_t = np.einsum("gri,rqg->giq", U_t, th_b)
                q_form = np.sum(inv_ev_t[:, :, None] * (proj_t * proj_t), axis=(1, 2))
                if lfc_threshold > 0.0:
                    tr_inv_t = np.sum(inv_ev_t, axis=1)
                    tau_rad = float(lfc_threshold) * np.sqrt(np.maximum(tr_inv_t, 0.0))
                    q_form = np.maximum(np.sqrt(np.maximum(q_form, 0.0)) - tau_rad, 0.0) ** 2
                df1_b = np.maximum(r_eff_t.astype(np.float64) * float(q), 1.0)
                f_b = np.where(r_eff_t > 0, q_form / df1_b, 0.0)
                pm_b = np.ones(G, dtype=np.float64)
                pm_b[ok_g] = np.where(
                    r_eff_t > 0,
                    np.clip(np.nan_to_num(stats.f.sf(np.maximum(f_b, 0.0), df1_b, df_tot_b), nan=1.0), 0.0, 1.0),
                    1.0,
                )
                p_blk_list.append(pm_b)
                w_blk_list.append(float(mb) / (1.0 + lam_b))
            if p_blk_list:
                has_smooth = True
                p_smooth = combine_weighted_simes(np.vstack(p_blk_list), np.array(w_blk_list, dtype=np.float64))

    # Step 5: Fine Micro-Strata / Rare Niche DE (Weighted Simes)
    p_rare = np.ones(G, dtype=np.float64)
    has_rare = False
    peak_lfc = res_glob["log2fc"].copy()
    if Kv > 1:
        has_rare = True
        p_rare = combine_weighted_simes(p_rmg, weights=None)
        best_r = np.argmin(p_rmg, axis=0)
        best_r_p = p_rmg[best_r, np.arange(G)]
        if q == 1:
            peak_lfc = np.where(best_r_p < p_global, lfc_rmg[best_r, np.arange(G)], res_glob["log2fc"])

    active_p = [p_global]
    if has_smooth:
        active_p.append(p_smooth)
    if has_rare:
        active_p.append(p_rare)
    p_omni = combine_weighted_simes(np.vstack(active_p), weights=None)
    padj = _bh_tested_only(p_omni, tested_any)

    table = pd.DataFrame({
        "gene": gene_names,
        "log2fc": res_glob["log2fc"],
        "log2fc_shrunk": res_glob["log2fc_shrunk"],
        "peak_log2fc": peak_lfc,
        "se": res_glob["se"],
        "stat": res_glob["stat"],
        "pval": p_omni,
        "padj": padj,
        "lfsr": res_glob["lfsr"],
        "pval_global": p_global,
        "pval_smooth": p_smooth,
        "pval_rare": p_rare,
        "converged": res_glob["converged"],
    })

    return IsoclineResult(
        table=table,
        diagnostics={
            "mode": mode_name,
            "block_mode": res_glob["block_mode"],
            "block_icc": float(res_glob["block_icc"]),
            "basis_used": basis_used,
            "reference_measure_mode": reference_measure_mode,
            "backend": b,
            "n_cells": N,
            "n_donors": D,
            "n_donors_used_global": n_donors_used_global,
            "n_genes": G,
            "n_genes_tested": int(np.sum(tested_any)),
            "n_nonconverged": int(np.sum(res_glob["tested"] & ~res_glob["converged"])),
            "contrast_cols": coef_cols,
            "d0_global": float(res_glob["d0_global"]),
            "kappa4_donor": float(res_glob["kappa4_donor"]),
            "geff_ratio": float(res_glob["geff_ratio"]),
            "n_strata_total": int(K),
            "n_strata_identifiable": int(len(val_k)),
            "n_strata_da_only": int(np.sum(da_only_strata)),
            "n_components": int(mf["n_comp"]),
            "has_smooth": has_smooth,
            "has_rare": has_rare,
            "k_eff": int(mf["k_eff"]),
            "frac_non_int": float(st_all["frac_non_int"]),
            "runtime_s": time.perf_counter() - t0,
        },
        stratum_log2fc=pd.DataFrame(stratum_lfc, index=stratum_names, columns=gene_names),
        stratum_log2fc_shrunk=(
            pd.DataFrame(stratum_lfc_s, index=stratum_names, columns=gene_names) if compute_stratum_shrink else None
        ),
        stratum_pval=pd.DataFrame(stratum_p, index=stratum_names, columns=gene_names),
        stratum_lfsr=(
            pd.DataFrame(stratum_lfsr, index=stratum_names, columns=gene_names) if compute_stratum_shrink else None
        ),
        _stratum_se=pd.DataFrame(stratum_se, index=stratum_names, columns=gene_names),
        _stratum_df=pd.DataFrame(stratum_df, index=stratum_names, columns=gene_names),
        _obs_names=obs_names,
        _strata=strata,
        _K_coarse=mf["K_coarse_full"],
        _valid_strata=valid_strata,
    )
