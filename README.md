# Isocline v0.3.3

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/isocline/blob/main/paper/ISOCLINE.pdf)

https://github.com/user-attachments/assets/42aa9c49-63d6-4386-b755-67e4f73e2cb3

**Donor-aware continuous single-cell, mixed/blocked, and bulk RNA-seq differential expression with zero public-API tuning knobs.**

Cell-level DE tests (Wilcoxon, t-test, hurdle models) ignore donor structure and yield 20–82% false positives on donor-shuffled nulls. Global pseudobulk (DESeq2, edgeR, limma-voom) stays calibrated across donors (and still leads Isocline 0.3.3 on purified-cell-type bulk concordance, bulk point-null power, zero residual depth-shift calls, and wall-clock speed; see Benchmarks and Known limitations), while erasing continuous gradients and rare niches without upstream integration and clustering.

Isocline handles bulk RNA-seq, paired and repeated-measures cohorts, discrete cell-type DE and cluster-free continuous manifold DE with one donor-level count model. It supports design formulas (`~ condition + batch + sex + age`), arbitrary contrasts, `TREAT` fold-change thresholds, per-gene offsets and weights, and out-of-core `.h5ad`, Zarr and Dask inputs.

![Null calibration and compositional closure](figures/fig1_calibration_and_closure.png)


## What's new in v0.3.3

- **Full-length non-UMI calibration (Smart-seq2):** Estimates read-amplification scale (`kappa_amp`) continuously via pair-zero-weighted low-occupancy Fano dispersion (near 1.0 on UMI and bulk/split-bulk counts, ~896 on Smart-seq2), propagates donor `kappa` into joint global tests, and raises Firth IRLS `max_iter` to 100 (120 block-Schur). On Tabula Muris Senis Smart-seq2 aging muscle (5 donor permutations), false calls drop from 5,179.6 / 14,485 (max 5,712) in v0.3.2 to **0.0 / 14,485** (max 0; pseudobulk `edgeR-QLF` calls 102.2), and real aging-contrast non-convergence drops from 1,784 to **2**.
- **Between-group sequencing-depth calibration & structureless basis:** Replaces `log1p` auto-PCA with 3-pass streaming Grassmannian CS-decomposition empirical-NB Pearson PCA (uniform unit-sphere normalization at every retained rank `n >= 1`, mapping 1-axis embeddings onto two depth-invariant strata), discrete-deviance CR2 global sandwich variance, and median-rate harmonic-mean Stage B weighting. On full 15,170-cell Kong depth thinning (both A-vs-B and B-vs-A orders), false calls drop from 503 / 1,079 / 6,563 to **1 / 2 / 3** at 3× / 5× / 20× (frozen eval full mode 5×: 1,132 to **4**), 2-cell-type 1D depth thinning drops from 4 to **0**, and structureless Poisson strata collapse from 15 / 76 / 128 to **1 / 1 / 1**.
- **Rotation-invariant smooth modes & cleanup:** Replaces signed smooth eigenmodes with `O(m)`-rotation-invariant eigenvalue-block F-tests, removes two unused internal helpers, and validates `phi_cell_override` shape and finiteness.

### v0.3.3 vs v0.3.2 verified comparison

| Benchmark | v0.3.2 | v0.3.3 | Change |
|---|---:|---:|---:|
| TMS Smart-seq2 5-perm donor null (mean / max BH FP) | 5,179.6 / 5,712 | **0.0 / 0** | Eliminated |
| TMS Smart-seq2 real aging non-convergence | 1,784 | **2** | 892× drop |
| Full Kong 15k 3× depth-shift null (A-vs-B / B-vs-A) | 503 / 503 | **1 / 1** | 503× drop |
| Full Kong 15k 5× depth-shift null (A-vs-B / B-vs-A) | 1,079 / 1,079 | **2 / 2** | 540× drop |
| Full Kong 15k 20× depth-shift null (A-vs-B / B-vs-A) | 6,563 / 6,563 | **3 / 3** | 2,188× drop |
| Frozen eval full mode 5× depth null (A-vs-B / B-vs-A) | 1,132 / 1,132 | **4 / 4** | 283× drop |
| Kong 6k 3× / 5× / 20× depth null (both orders) | 201 / 425 / 1,525 | **2 / 4 / 7** | 100–218× drop |
| 2-cell-type 1D depth null (1-marked 12r / both-marked 16r) | 4 / 59 | **0 / 0** | 0 across all 28 runs |
| Structureless Poisson strata (N = 2k / 10k / 150k) | 15 / 76 / 128 | **1 / 1 / 1** | Exact K = 1 |
| SEQC / MAQC-III 613 TaqMan AUROC | 0.9399 | **0.9406** | +0.0007 (#1) |
| Schurch 12v12 T = 0.0 AUROC / TPR | 0.8813 / 0.4325 | **0.8923 / 0.4396** | +1.1 / +0.7 pp |
| Schurch WT-vs-WT 12v12 null (5-split max BH FP) | 0 | **0** | Exact zero |
| `muscat` cluster-free AUPRC / TPR / FDP | 0.9114 / 0.6500 / 0.0152 | **0.9169 / 0.6800 / 0.0049** | Better on all 3 |
| `muscat` opposite-sign `db` TPR | 0.4182 | **0.4727** | +5.5 pp |
| Wilk 3-perm UMI donor null (mean BH FP / wall s) | 6.0 / 128.75 | **1.67 / 135.02** | 3.6× fewer FP |
| Kong 3-perm UMI donor null (mean BH FP / wall s) | 6.33 / 171.82 | **4.67 / 193.09** | Fewer FP, +12% time |
| Squair 5 purified-cell-type mean AUCC@500 / max nonconv | 0.2204 / 292 | **0.1896 / 5** | −3.1 pp AUCC, 58× less nonconv |
| Bottomly 2011 bulk calls (FDR < 0.05) | 751 | **749** | −2 calls |
| Frozen eval full mode wall time / peak RSS | 224.0 s / 2,385.4 MB | **245.81 s / 2,373.0 MB** | +9.7% time, −12 MB RAM |
| 3× compositional-shift pure-DA null (A-vs-B / B-vs-A) | 28 / 28 | **2 / 2** | 14× drop |
| Kang 2018 IFN-β (`basis="auto"`, `block="replicate"`) sig / nonconv | 1,165 / 8 | **1,967 / 0** | +69% sig, 0 nonconv |
| Kang 2018 PBMC control 4v4 donor-shuffle (split 0 BH FP) | 6 | **2** | 3× drop |
| GSE52778 paired Airway (`block="donor"`) sig / qPCR markers | 4,675 / 8 | **4,485 / 8** | −190 calls, 8/8 qPCR |
| Haber 2017 *Salmonella* intestine (2v4) sig / local-only | 966 / 60 | **199 / 16** | −79% calls (2v4 unbalanced) |

## Known limitations (v0.3.3)

- **Residual between-group depth-shift false calls vs. pseudobulk `edgeR-QLF`:** Although v0.3.3 cuts depth-shift false calls by 100–2,188×, small residual counts remain: **1 / 2 / 3** on full 15,170-cell Kong (`3× / 5× / 20×`, both orders), **4 / 4** in frozen eval full mode (`5×`), and **2 / 4 / 7** on 6,000-cell Kong (`3× / 5× / 20×`), compared with **0** for pseudobulk `edgeR-QLF` (and 2 for `DESeq2`). On Tabula Muris Senis Smart-seq2, v0.3.3 reaches **0.0** mean (max **0**) across 5 permutations and **2** non-converged genes on the real aging contrast (vs. pseudobulk `edgeR-QLF` 102.2 permutation calls). Reaching zero across every depth ratio is the top next-cycle priority.
- **Purified single-cell-type bulk concordance (Squair 2021):** On the 5 verified paired studies (tie-broken AUCC@500 vs. bulk `edgeR`), Isocline v0.3.3 drops from 0.2204 in v0.3.2 to **0.1896** (`Hagai2018_mouse-pic` 0.3576 → 0.2296 and `Hagai2018_mouse-lps` 0.4526 → 0.3877, while `CanoGamez2020_memory-iTreg` improves 0.1190 → 0.1539, `Angelidis2019_pneumo` improves 0.0714 → 0.0850, and max non-convergence drops 292 → 5), behind pseudobulk `edgeR-LRT` (0.277), `edgeR-QLF` (0.273), `DESeq2` (0.264), `limma-trend` (0.255), and `limma-voom` (0.242).
- **Bulk RNA-seq point-null power (Schurch 2016 & Bottomly 2011):** On Schurch 12v12 (`T = 0.0`), Isocline v0.3.3 TPR is **0.4396** vs. **0.798–0.803** for R incumbents; on Bottomly 2011 (`v0.3.2` open benchmark), consensus recall is 0.741 vs. 0.992–1.000 (`v0.3.3` calls 749 vs. 751 on the ReCount table).
- **Real UMI scRNA donor-permutation rate and runtime vs. pseudobulk `edgeR-QLF`:** On matched 3-permutation UMI nulls, v0.3.3 cuts false calls to **1.67** (max 3, **135.02 s**) on Wilk and **4.67** (max 9, **193.09 s**) on Kong vs. v0.3.2 (6.0 / 128.75 s and 6.33 / 171.82 s), still above pseudobulk `edgeR-QLF` (0.2 / 3.3 s and 0.1 / 2.8 s on the 10-perm open benchmark).

- **Condition-exclusive cell state (one-condition-only program, 80 markers, 3 seeds):** On a synthetic cell state present in only one condition (no within-state expression change), v0.3.3 calls **8, 8, 7** of 80 program genes at 0% vs. 30% (v0.3.2: 6, 6, 7), **34, 27, 17** at 0% vs. 10% (v0.3.2: 32, 9, 2), **10, 10, 10** at 30% vs. 0% (v0.3.2: 8, 34, 5), and **0, 0, 0** at 0.5% vs. 30% (v0.3.2: 8, 0, 0).
- **Small unbalanced cohorts & single-cell runtime:** On Haber 2017 *Salmonella* (4 Control vs. 2 *Salmonella* mice), v0.3.3 calls **199** genes (16 local-only, 0 nonconv) vs. 966 (60 local-only) in v0.3.2; on Kang 2018 IFN-β `basis="auto"`, wall time increases from 75.6 s to **141.1 s** while calls rise from 1,165 to 1,967 (12/12 ISGs, nonconv 8 → 0).

## Earlier releases (v0.3.1)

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

### Independent Open Benchmark (v0.3.2, Audited)

On the independent open benchmark (`isocline==0.3.2` from PyPI, default `isocline.bulk(..., formula='~ group')` and `isocline.de(..., basis='auto')`, exact matched-basis scoring):

- **Wins — SEQC / MAQC-III TaqMan qPCR truth set (613 genes, 530 DE / 83 negative):** First on AUROC (**0.9399** vs. R incumbents 0.9173–0.9337), lowest FDP (**0.062** vs. 0.100–0.103), and highest tie-broken AUCC@200 (**0.795** vs. `edgeR-LRT` 0.759, `edgeR-QLF` 0.652, `DESeq2` 0.505); slightly lower TPR (0.977 vs. 0.987) and tied AUPRC (0.9857 vs. `edgeR-LRT` 0.9866).
- **Wins — Schurch 2016 WT-vs-WT bulk null (50 splits):** **0.00 of 6,530** (max 0, 0/25 splits > 0) on both 6v6 and 12v12, whereas on 12v12 all 5 R incumbents have 2/25 tail bursts (`DESeq2` mean 80.60, max 1,268; `edgeR-QLF` mean 35.76, max 886; `limma-voom` mean 38.84, max 964).
- **Wins — 3× compositional-shift pure-DA null (vs. global pseudobulk):** **31 of 19,049 (0.16%)** false positives vs. global pseudobulk `DESeq2` **5,647 of 19,049** and `edgeR-QLF` **6,588 of 19,049** (per-cell-type pseudobulk not run here).
- **Wins — `muscat` multi-subpopulation benchmark (single simulation, 1,157 genes, cluster-free):** AUPRC 0.911, TPR 0.650, FDP 0.0152 (3/857 null FPs), beating all 5 global pseudobulk methods in every category — including opposite-sign `db` (**0.42** vs. 0.05–0.13) — and beating oracle cluster-level `edgeR-QLF` on `db` (**0.42** vs. 0.27; overall oracle TPR 0.667, FDP 0.0000).
- **Wins — Determinism & invariants:** Deterministic (no RNG; 0/13,319 flips across 5 seeds), row/column shuffle invariant (max |dp| 1.88e-10 / 1.54e-10, 0/3,000 flips), and passes wide-input D = 32,768 / 36,601 on CPU (9.1–11.3 s) and CUDA H100 (14.8–17.6 s, 41 MB VRAM); Poisson-redraw Wilk null 0 / 0 both orders.
- **Losses — Purified single-cell-type bulk concordance (Squair 2021, 5 verified paired studies, tie-broken AUCC@500 vs. bulk `edgeR`):** Isocline scores **0.217**, behind every pseudobulk method: `edgeR-LRT` 0.277, `edgeR-QLF` 0.273, `DESeq2` 0.264, `limma-trend` 0.255, and `limma-voom` 0.242 (ahead of cell-level Wilcoxon 0.212; 114 non-converged genes on `CanoGamez2020_memory-iTreg`, AUROC 0.490).
- **Losses — Bulk RNA-seq power under point-null truth (Schurch 2016 & Bottomly 2011):** On Schurch 12v12 (`T = 0.0`, 5,080 consensus DE genes), Isocline TPR is **0.432** (AUROC 0.881) vs. **0.798–0.803** (AUROC 0.932–0.938, FDP 0.020–0.023) for all 5 R incumbents (roughly half the power). On Bottomly 2011 (3,394 3-way consensus DE genes), Isocline recovers **0.741** (2,589 calls) vs. **0.992–1.000** for `DESeq2`/`edgeR`/`limma`.

---


### Mathematical invariants and v0.3.1 fixes

| Benchmark | Earlier release | v0.3.1 | Change |
|---|---:|---:|---:|
| Kang 2018 IFN-β non-convergence (`block="replicate"`) | 8,081 / 12,224 (v0.3.0) | **1 / 12,224** (0.0% med/stratum) | 8,081× drop |
| Kang 2018 IFN-β global `d0_global` / `kappa4` | 100.0 cap / 3.182 (v0.3.0) | **11.65 / 0.000** (12/12 ISGs) | Finite calibration |
| Unbalanced 2v10 / 3v9 Gaussian global null FPR | 13.8% / 8.7% (v0.3.0) | **7.5–8.2% / 6.5–6.8%** (κ₄ 0.11 / 0.13) | Bell–McCaffrey df |
| Unequal-depth synthetic NB gauge bias (20× depth, φ = 1.0; single-gene, see Known issues for 3×/5× scRNA thinning) | −2.747 log2FC (v0.2.0) | **−0.101 log2FC** | 27× lower bias |
| Scaled-NB deviance moments (k = 10, φ = 1.0) | −37.7% E / −87.1% V (v0.2.0) | **0.00% E / 0.00% V** | Exact invariance |
| Single-outlier collapse (2-cluster / gradient + outlier) | 17 → 1 / 12 → 1 (v0.2.0) | **20 → 21 / 13 → 14** | No collapse |
| Random-intercept `G_eff / G` (10 × 10, ICC = 0.8) | 0.0092 (v0.2.0) | **1.0000** (4.10% FPR) | 109× fixed |

### Null calibration and ground-truth recovery (v0.2.0 / v0.3.1 historical baselines)

False-positive rate on donor-shuffled nulls, with the number of genes at FDR < 0.05 in parentheses. Global pseudobulk sums all cells per donor (one total per donor); cluster pseudobulk runs R `edgeR-QLF` per default Leiden (`res = 1.0`) cluster with BH across cluster–gene tests. Cell-level comparators include Scanpy Wilcoxon and an in-house two-part hurdle test (not the R `MAST` package).

| Cohort / benchmark | Scale | v0.2.0 | v0.3.1 | Global PB / Cluster PB / In-house hurdle |
|---|---|---:|---:|---:|
| Kang 2018 PBMC control, 4 vs 4 (4 splits) | 12,315 × 11,077 | 2.69% (6, split 0) | **2.28% (3–6 / split)** | 5.84% (nominal, v0.3.0 split 0) / 5.21% (32, split 0) / 23.53% (v0.3.0 split 0) |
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

### Real biology (v0.2.0 / v0.3.1 historical baselines)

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

- Known issue (0.3.3): `lfsr` and `log2fc_shrunk` can fail when all fold changes are shifted slightly in one direction. In one report, 5 of 25 label shuffles of a real dataset called 93 to 100% of genes at `lfsr < 0.05`, and many shrunken fold changes had the wrong sign. Use `padj` and `log2fc` until this is fixed.
- Known issue (0.3.3): On small paired cohorts, passing `block="patient"` without a patient term in the formula can fall back to a random-intercept fit when a stratum has only one complete pair, producing false calls. Include the patient term in the formula for within-patient contrasts.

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
6. **Numerical safeguards:** `eta in [-25, 25]`, leverage `h in [0, 0.999]`, `df_eff >= 0.5`, IRLS `max_iter = 100` (120 for block-Schur, step tol 1e-8 / 1e-7), SQUAREM `max_cycles = 20`, 121 × 91 NB moment table (`log10(mu) in [-6, 6]`, `log10(phi) in [-6, 3]`), non-integer check stride 64 (> 5% warning).
7. **Manifold and EB constants:** complete donor graph `Da <= 32`, doubling-stride expander above; top-2,000 within-donor empirical-NB Pearson residual genes (`phi_glob` from top-quartile `0.75` expressed genes, Grassmannian CS union with pooled Gavish–Donoho rank up to `max_comps = 50`, uniform unit-sphere norm for all `n >= 1` (mapping 1-axis embeddings onto two strata)); 1D Ward bisection (`max_axes = 5`, `min_leaf_cells = max(2*(p+1), 2*D)`, `min_split_cells = max(2*(p+1), 10*D, N//200)`, Ashman's D ≥ 6.0 split / < 6.0 rejoin, `max_strata = 128`, up to 6 `O(m)` smooth eigenvalue blocks λ < 0.95, gap `1e-2`); pair-zero-weighted `(1 - p_det)^2` `kappa_amp` and `psi_cell` clip 500.0 (10-molecule shrinkage); `mu^2 / (mu^2 + 25)` weighting in Stage B, EB, and donor kurtosis (`d0 in [0.5, 100]`, 98% Winsorization, `kappa4 in [0, 20]`).

</details>

## Citation

If you use Isocline in published work, please cite [`CITATION.cff`](CITATION.cff) or:

> Tarashansky, A. (2026). *Isocline: Donor-aware continuous single-cell and bulk differential expression with zero public-API tuning knobs.* MIT License. https://github.com/openevidence/isocline

```bibtex
@software{tarashansky2026isocline,
  author  = {Tarashansky, Alexander},
  title   = {Isocline: Zero-Tuning Donor-Aware Continuous Single-Cell and Bulk Differential Expression},
  year    = {2026},
  version = {0.3.3},
  url     = {https://github.com/openevidence/isocline},
  license = {MIT}
}
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.
