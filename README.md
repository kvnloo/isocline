# Isocline v0.3.1

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/isocline/blob/main/paper/ISOCLINE.pdf)

https://github.com/user-attachments/assets/77d42478-b831-4df8-a472-26b8a0edb83d

**Donor-aware continuous single-cell, mixed/blocked, and bulk RNA-seq differential expression with zero public-API tuning knobs.**

https://github.com/user-attachments/assets/f66d1737-4989-424c-a6bb-e3b7a6f87992

Cell-level DE tests (Wilcoxon, t-test, hurdle models) ignore donor structure and yield 20–82% false positives on donor-shuffled nulls. Global pseudobulk (DESeq2, edgeR, limma-voom) stays calibrated across donors but erases continuous gradients and rare niches without upstream integration and clustering.

Isocline handles bulk RNA-seq, paired and repeated-measures cohorts, discrete cell-type DE and cluster-free continuous manifold DE with one donor-level count model. It supports design formulas (`~ condition + batch + sex + age`), arbitrary contrasts, `TREAT` fold-change thresholds, per-gene offsets and weights, and out-of-core `.h5ad`, Zarr and Dask inputs.

![Null calibration and compositional closure](figures/fig1_calibration_and_closure.png)

## What's new in v0.3.1

- **All-zero-block exclusion & convergence fix:** excludes per-gene empty `(stratum, donor)` blocks in block-Schur Firth QLF and raises `max_iter` to 60, dropping Kang 2018 IFN-β non-convergence from 8,081 / 12,224 (66.1%) to 1 / 12,224 (0.008%) and per-stratum median non-convergence from 46% to 0.0%.
- **Continuous-count kurtosis & Bell–McCaffrey cluster df (#4, @birnayt):** weights residual kurtosis by `mu^2 / (mu^2 + 25)` over full-support genes and uses contrast-invariant unit-variance cluster residuals with Bell–McCaffrey Satterthwaite df, fixing `d0_global` cap saturation on Kang IFN-β (100.0 → 11.65) and cutting unbalanced 2v10 null FPR from 13.8% to 7.5–8.2%.
- **Duplicate gene-name suffix safety (#5, @Ruheng-W):** avoids collisions when deduplicating `var_names` that already contain suffixed names (e.g. `["A", "A", "A_1"]`).
- **v0.3.0 foundation:** exact NB profile MLE gauge (27× lower unequal-depth bias), scaled-NB moments up to φ = 1,000, outlier-proof Ward splitting with Ashman's D rare-island guard, joint stratum-blocked global/smooth tests, and Fuller–Battese whitened GLS.

Full release notes and tradeoffs are in [CHANGELOG.md](CHANGELOG.md).

## Installation

```bash
pip install isocline
```

Prebuilt C++17/OpenMP wheels are built with `cibuildwheel` for Linux (`manylinux_2_28`), macOS `arm64` and Windows. Source installs compile the bundled C++17 engine automatically into `~/.cache/isocline/` and warn if falling back to chunked NumPy. For optional CUDA acceleration:

```bash
pip install "isocline[gpu]"
```

## Quick start

### Continuous single-cell DE (in-memory or backed `.h5ad`)

```python
import anndata as ad
import isocline

adata = ad.read_h5ad("atlas.h5ad", backed="r")  # raw UMI counts (backed or in-memory)
res = isocline.de(
    adata,
    donor_key="donor_id",
    formula="~ condition + batch + sex",
    contrast="condition[T.Disease]",
    basis="auto",           # streaming condition-orthogonal within-donor PCA
)

print(res.table.sort_values("pval").head(10))
# Columns: gene, log2fc, log2fc_shrunk, peak_log2fc, se, stat, pval, padj, lfsr,
#          pval_global, pval_smooth, pval_rare, converged

# Memory-safe compact stratum-diffused log2FC fields: (K x genes DataFrame, strata codes)
stratum_fields, strata_codes = res.cell_isoclines(["ISG15", "CXCL10"], compact=True)
```

### Paired, multi-timepoint or repeated-measures designs (`block=`)

```python
# Paired / multi-timepoint within-patient contrast (exact block-Schur solver)
res_paired = isocline.bulk(
    counts_df, meta_df,
    formula="~ treatment",
    contrast="treatment[T.treated]",
    block="patient_id",
)

# Between-donor contrast with several tissues/replicates per donor (Fuller-Battese whitened GLS)
res_mixed = isocline.bulk(
    counts_df, meta_df,
    formula="~ disease + tissue",
    contrast=("disease", "Case", "Control"),
    block="donor_id",
)
```

<details><summary>General contrasts, tximport offsets, quality weights and TREAT</summary>

```python
res = isocline.bulk(
    counts_df, meta_df,
    formula="~ group + batch",
    contrast=("group", "C", "B"),  # or numeric contrast vector/matrix L (L @ beta = 0)
    offset=log_length_offset_dg,   # optional (D, G) per-gene offset matrix
    weights=sample_weights_dg,     # optional (D, G) scale-invariant observation weights
    lfc_threshold=0.5,             # optional McCarthy-Smyth TREAT |log2FC| > 0.5 test (q == 1)
)
```

</details>

## Benchmarks

### Mathematical invariants and v0.3.1 fixes

| Benchmark | Earlier release | v0.3.1 | Change |
|---|---:|---:|---:|
| Kang 2018 IFN-β non-convergence (`block="replicate"`) | 8,081 / 12,224 (v0.3.0) | **1 / 12,224** (0.0% med/stratum) | 8,081× drop |
| Kang 2018 IFN-β global `d0_global` / `kappa4` | 100.0 cap / 3.182 (v0.3.0) | **11.65 / 0.000** (12/12 ISGs) | Finite calibration |
| Unbalanced 2v10 / 3v9 Gaussian global null FPR | 13.8% / 8.7% (v0.3.0) | **7.5–8.2% / 6.5–6.8%** (κ₄ 0.11 / 0.13) | Bell–McCaffrey df |
| Unequal-depth NB gauge bias (20× depth, φ = 1.0) | −2.747 log2FC (v0.2.0) | **−0.101 log2FC** | 27× lower bias |
| Scaled-NB deviance moments (k = 10, φ = 1.0) | −37.7% E / −87.1% V (v0.2.0) | **0.00% E / 0.00% V** | Exact invariance |
| Single-outlier collapse (2-cluster / gradient + outlier) | 17 → 1 / 12 → 1 (v0.2.0) | **20 → 21 / 13 → 14** | No collapse |
| Random-intercept `G_eff / G` (10 × 10, ICC = 0.8) | 0.0092 (v0.2.0) | **1.0000** (4.10% FPR) | 109× fixed |

### Null calibration and ground-truth recovery

False-positive rate on donor-shuffled nulls, with the number of genes at FDR < 0.05 in parentheses. Global pseudobulk sums all cells per donor (one total per donor); cluster pseudobulk runs R `edgeR-QLF` per default Leiden (`res = 1.0`) cluster with BH across cluster–gene tests. Cell-level comparators include Scanpy Wilcoxon and an in-house two-part hurdle test (not the R `MAST` package).

| Cohort / benchmark | Scale | v0.2.0 | v0.3.1 | Global PB / Cluster PB / In-house hurdle |
|---|---|---:|---:|---:|
| Kang 2018 PBMC control, 4 vs 4 (4 splits) | 12,315 × 11,077 | 2.69% (6, split 0) | **2.28% (3–6 / split)** | 5.84% (nominal) / 5.21% (32, split 0) / 23.53% |
| Smillie 2019 UC, 30 donors (unintegrated, 1 split) | 235,229 × 17,388 | 3.88% (76) | **4.39% (27)** | 3.20% (0) / — / 80.26% (13,749) |
| Myocarditis heart, 42 donors (unintegrated, 1 split) | 205,596 × 23,573 | **3.43% (47)** | 11.39% (**29**), 615 s | 27.06% (1,081) / — / 81.56% (19,049) |
| Heavy-tailed t₃ ZINB null, 3 vs 3 (1 seed) | 3,000 × 2,000 | **2.00% (0)** | **4.35% (0)** | — |
| Composition-only gradient null, 21 seeds | 3,600 × 600 | med 0/60 (max 60) | **med 0/60 (max 1)** | — |
| Pure DA, zero DE trajectory, 1–6 seeds | 18,000 × 1,500 | 0, 1, 0, 0, 0, 0 | 3, 2, 2, 0, 2, 1 (v0.3.0) | 385 (71.7%) / 0 (2/11 clusters testable) / — |
| Rare 1% 56-cell island, 5 seeds (`basis="auto"`) | 5,600 × 350 | 0.0% (v0.2.1: 94.0%) | **81.0%** (FPs: 0,0,0,0,2) | — |
| Two-island 48-cell pure-DA null, 5 seeds | 2,496 × 200 | — | **0/5 seeds** (0 FPs) | — |
| Opposing gradient / rare 1% (`basis="auto"`) | 10,000 × 1,500 | **98.3% / 85.0%** | **90.0% / 60.0%** (10 FP) | 0.0% / 0.0% (global) · 0.0% / 0.0% (unint. Leiden) |
| Opposing gradient / rare 1% (textbook Scanpy PCA) | 10,000 × 1,500 | — | **96.7% / 71.7%** (34 FP) | 0.0% / 0.0% (unint. Leiden: 0/15 clusters testable) |
| Opposing gradient / rare 1% (oracle coords) | 10,000 × 1,500 | 98.3% / 95.0% | **100.0% / 95.0%** (7 FP) | 0.0% / 0.0% (global) · **100.0% / 100.0%** (Leiden) |
| Compositional 10× storm, bias / AUPRC | Bulk 6 × 2,000 | +0.028 / 0.935 | +0.031 / 0.933 (v0.3.0) | edgeR −0.209 / 0.833 |

### Real biology

| Cohort | Scale | v0.2.0 | v0.3.1 | Incumbent |
|---|---|---|---|---|
| GSE52778 paired airway (`block="donor"`) | 8 × 22,000 | 8/8 top 251 (4,766 sig) | 8/8 top 659 (4,677 sig, `ZBTB16` #8, 0 nonconv; v0.3.0: top 257, #1) | — |
| Reyfman GSE122960 IPF, 16 donors | 79,242 × 20k | 10/10 signs (`SPP1` +1.87) | **10/10 signs (`SPP1` +3.07, `CHI3L1` +2.35)** | — |
| Kang 2018 IFN-β (`block="replicate"`, `X_pca`) | 24,673 × 12.2k | 12/12 ISGs (smooth off) | **12/12 ISGs** (2,595 sig, 840 smooth, 1 nonconv) | Cluster PB edgeR 12/12 ISGs (3,360 sig) |
| Haber 2017 intestine, *Salmonella* vs control | 5,010 × 11,907 | 373 (55 local-only) | **1,127 (86 local-only)**, 0 nonconv | Global PB edgeR 325 |
| GSE152075 SARS-CoV-2 bulk, 484 donors | 484 × 26,133 | **32.7 s**, 10/10 ISGs | 114.3 s, 10/10 ISGs (v0.3.0) | edgeR 47.5 s |

![Continuous isoclines and real biology](figures/fig2_continuous_isoclines_and_biology.png)

### Scale (peak RSS and wall time)

Rows marked *(v0.2.0)* are unchanged streaming/kernel baselines from v0.2.0.

| Workload | Scale | v0.1.1 | v0.2.0 | v0.3.0 / v0.3.1 |
|---|---|---:|---:|---:|
| 50M-cell streaming kernels *(v0.2.0)* | 50M × 30k × 500 donors | 8,400 GB (OOM) | **5.43 GB** (16.1 s accumulate) | *inherited kernel* |
| 10M-cell end-to-end `de()` *(v0.2.0)* | 10M × 2k × 12 donors | 480+ GB (OOM) | **5.02 GB** (3.00% null FPR) | *inherited kernel* |
| 500 paired patients via `block=` | 1,000 × 5,000 | 60 GB (OOM) | **1.00 GB, 59.2 s** (5.36% FPR) | 3.33 GB*, 185.5 s (5.36% FPR) |
| Covariate back-transform *(v0.2.0)* | 30k × p² (p = 50 / 101) | 4.3 min / 91 min | **0.67 s / 8.30 s** | *inherited kernel* |
| Gauge-variance contraction *(v0.2.0)* | 30k × D (D = 500 / 5,000) | 14 s / 20 min | **0.25 s / 2.41 s** | *inherited kernel* |
| Donor-graph spectral gap *(v0.2.0)* | D = 500 / 5,000 | 0.171 / 0.0017 | **4.000 / 4.000** | **4.000 / 4.000** |

*\*Measured in the same process that also ran Haber 2017, concurrently with 3 other large-cohort runs.*

![Blind held-out cohorts and scaling](figures/fig3_blind_heldout_and_scaling.png)

Figures 1–3 show v0.1.1 provenance plots; v0.2.0 and v0.3.1 numbers are in the tables.

## How it works

1. **One count equation** covers bulk (one observation per donor), discrete cell-type strata (`strata_key`) and continuous manifolds (`basis="auto"` or your own embedding).
2. **Out-of-core streaming:** a native C++17/OpenMP accumulator and 3-pass within-donor PCA never build per-donor second-moment tensors, keeping memory flat up to tens of millions of cells.
3. **Outlier-proof strata with rare-island preservation:** trimmed principal-axis feasible-interval 1D Ward bisection protects against outlier collapse while the Ashman's D ≥ 6.0 guard preserves isolated rare islands.
4. **Joint stratum-blocked global and smooth inference:** native-count block-Schur Firth QLF excludes empty blocks per gene, combines strata with Bell–McCaffrey donor-clustered EB variance, and runs influence-function smooth modes under `block=`, `offset=`, `weights=`, and `TREAT`.
5. **Paired, repeated-measures, and shrinkage:** within-block contrasts use exact block-Schur Firth QLF; between-block contrasts run Fuller–Battese whitened GLS; monotone EB moderation, ASH shrinkage, and BH FDR finish inference.

<details><summary>Model details</summary>

- **Streaming:** row-chunked C++17/OpenMP accumulator templated on stored dtypes (`float32`/`float64`/`int32`/`int64` counts, `int32`/`int64` indices), 2-pass `(K, G)` dispersion accumulation, and 3-pass exact within-donor Gram PCA (32 MB Gram matrix).
- **Compositional gauge:** exact closed-form quadratic NB profile MLE inside SQUAREM-accelerated Pairwise-Hodge on a complete graph (D ≤ 32) or doubling-stride expander (D > 32, spectral gap 4.0), plus multi-df Stage B refinement.
- **Within-block contrasts:** exact O(G · D · p²) block-diagonal Schur-complement Firth QLF excluding per-gene all-zero blocks (zero phantom Firth pseudo-counts) and scaling to 500+ paired patients.
- **Between-block contrasts:** exact O(G · D · p²) Fuller–Battese whitened exchangeable GLS Wald testing (2 outer pooled-ANOVA EB ICC updates) with whitened `G_eff` and exact `R(rho_g)^{-1}` gauge-variance contraction.
- **NB deviance moments:** 121 × 91 Catmull–Rom table (`log10(mu) in [-6, 6]`, `log10(phi) in [-6, 3]`) with exact scaling invariance (`mu_e = mu / k`, `phi_e = phi`, and `mu * w`, `phi / w` under precision weights).

</details>

## Limitations

- Against global pseudobulk on well-mixed donor nulls (e.g. Smillie 2019 UC: edgeR 0 vs Isocline 27 FDR calls; Kang control: edgeR 5.84% is nominal), Isocline's primary advantage is sub-cluster and continuous-gradient resolution without manual clustering, while against single-cell tests its advantage is donor-level calibration.
- On oracle-integrated coordinates, Leiden cluster-level `edgeR-QLF` matches Isocline on gradients and rare niches (100% / 100%), whereas on unintegrated textbook PCA donor effects split Leiden clusters (0/15 clusters testable vs Isocline 96.7% / 71.7%).
- The random-intercept model assumes equal within-donor correlation rather than nested random slopes such as `(1 + time | donor)`, with 6.46% mean null FPR on unbalanced ICC = 0.8 tests.
- Under severe donor imbalance (e.g. 2v10 or 3v300), Bell–McCaffrey cuts overall null FPR (2v10: 13.8% → 7.5–8.2%), though abundant high-variance genes remain somewhat liberal (16–23.5% at 2v10) and extreme few-vs-many (3v300) still caps `d0` at 100.
- On unintegrated Myocarditis (1 split), raw p < 0.05 is 11.39% with 29 FDR calls (down from 108 in v0.3.0). On rare-1% `basis="auto"`, recall is 60.0% (95.0% oracle) and 56-cell 5-seed recall is 81.0%.
- In sparse blocked bulk where only 1–10 genes span every block, donor `kappa4` is noisy across seeds (null FPR stays 4.0–6.0%). Quadratic pure-DA nulls show 32.0% FPR (v0.3.0) and one-donor 100× bulk bursts reach ~9% raw p < 0.05 (0 BH).
- End-to-end `de()` was run up to 10M cells; the 50M-cell numbers profile only the streaming kernels, and CUDA accelerates only the Firth IRLS kernel.

<details><summary>Full limitations and fixed internal constants</summary>

1. **Random-intercept scope:** the exchangeable Fuller–Battese GLS Wald model assumes equal within-block correlation across replicates of a donor (`block="donor"`), like `limma::duplicateCorrelation`, rather than nested random slopes.
2. **All-zero block exclusion vs explicit `+ patient`:** in v0.3.1, `block="patient"` excludes all-zero patient blocks per gene (zero conditional likelihood), whereas explicit `+ patient` keeps Firth pseudo-counts on empty blocks, so sparse patient-restricted genes intentionally differ between the two.
3. **Unintegrated clinical biopsies:** single-split null checks are shown for Smillie UC (4.39%, 27 FDR) and Myocarditis; Kang control reports 4 random 4v4 donor splits (mean 2.28%, 3–6 FDR/split).
4. **Within-stratum curvature:** on extreme confounded gradients (slope 1.5 with strong composition shift), piecewise-constant strata leave 44/50 gradient-null FDR calls (v0.3.0; background null FPR 9.0%).
5. **50M-cell and CUDA scope:** 5.43 GB (K = 36) profiles the accumulator and 3-pass PCA on a repeated 100k CSR template; end-to-end `isocline.de()` ran live up to 10M cells (5.02 GB). `backend="cuda"` accelerates only `solve_firth_qlf`.
6. **Numerical safeguards:** `eta in [-25, 25]`, leverage `h in [0, 0.999]`, `df_eff >= 0.5`, IRLS `max_iter = 25` (60 for block-Schur, step tol 1e-8 / 1e-7), SQUAREM `max_cycles = 20`, 121 × 91 NB moment table (`log10(mu) in [-6, 6]`, `log10(phi) in [-6, 3]`), non-integer check stride 64 (> 5% warning).
7. **Manifold and EB constants:** complete donor graph `Da <= 32`, doubling-stride expander above; top-2,000 within-donor variable genes (`max_comps = 50` Gavish–Donoho); 1D Ward bisection (`max_axes = 5`, `min_leaf_cells = max(2*(p+1), 2*D)`, `min_split_cells = max(2*(p+1), 10*D, N//200)`, Ashman's D ≥ 6.0 split / < 6.0 rejoin, `max_strata = 128`, up to 6 smooth modes λ < 0.95); `psi_cell` clip 500.0; `mu^2 / (mu^2 + 25)` weighting in EB and donor kurtosis (`d0 in [0.5, 100]`, 98% Winsorization, `kappa4 in [0, 20]`).

</details>

## Citation

If you use Isocline in published work, please cite [`CITATION.cff`](CITATION.cff) or:

> Tarashansky, A. (2026). *Isocline: Donor-aware continuous single-cell and bulk differential expression with zero public-API tuning knobs.* MIT License. https://github.com/openevidence/isocline

```bibtex
@software{tarashansky2026isocline,
  author  = {Tarashansky, Alexander},
  title   = {Isocline: Zero-Tuning Donor-Aware Continuous Single-Cell and Bulk Differential Expression},
  year    = {2026},
  version = {0.3.1},
  url     = {https://github.com/openevidence/isocline},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
