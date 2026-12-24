# Isocline

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/ISOCLINE.pdf)

https://github.com/user-attachments/assets/42aa9c49-63d6-4386-b755-67e4f73e2cb3

**Donor-replicated differential expression for single-cell and bulk RNA-seq with zero tuning knobs.**

Isocline models single-cell cohorts as donor-replicated expression fields over an arm-blind cellular state geometry. It eliminates pseudoreplication, depth-confounded false calls, and composition bias without manual clustering or dataset-specific tuning.

---

## Key Capabilities

- **Zero tuning knobs:** Dispersion priors, effective degrees of freedom, unequal-depth shot noise, and unimodal state boundaries are inferred directly from the data.
- **Self-consistent heavy-tail moderation:** Estimates cross-gene empirical-Bayes priors before applying donor kurtosis deflation consistently to both posterior variance and degrees of freedom, slashing uneven-cohort and random-split false-call tails.
- **Companion dispersion testing at all scales:** Computes depth-invariant biological variance shifts (`pval_disp`, `padj_disp`) via fused Pass-2 or memory-bounded stratum tiling, lifting equal-mean bimodality recall 2.08x (4/349 real null splits: 0/240 TMS, 0/40 TMS 5x, 0/17 blood/gut, 1/24 missing stromal, 3/28 pancreas).
- **Arm-blind cellular geometry with native OpenMP refinement:** Combines donor-replicated valley testing with deterministic C++ Bartlett QDA leaf assignment and zero-copy sparse CSR sums, running 1.32x faster on 2-run 1M-cell (K=63) benchmarks and 1.28x–1.59x faster on single paired 500k/1M atlas runs with dispersion enabled.
- **Donor-clustered global inference for `strata_key=`:** Aggregates cross-state evidence via exact linear-contrast-invariant donor-clustered Wald tests, controlling patient-level pseudoreplication on pre-annotated cell types.
- **Scale-equivariant self-stopping effect shrinkage:** Normalizes effect estimates by median standard error before self-stopping projected SQUAREM asymmetric shrinkage, keeping predictor-unit rescaling (days vs seconds vs years) exact for power-of-two scales and within 1e-7 across arbitrary units.
- **General linear designs and nullable dtypes:** Supports arbitrary formulas, multi-row contrasts, TREAT thresholds, paired fixed-block and random-intercept blocking, and pandas nullable extension dtypes (`Int64`, `Float64`, `boolean`, `string`).

## Installation

```bash
pip install isocline
```

Requires Python 3.10+ with NumPy, SciPy, pandas, patsy, and statsmodels (plus optional `anndata` for `AnnData` inputs). On Linux x86-64 the bundled C++ OpenMP extension builds automatically with runtime AVX2 and AVX-512 dispatch; macOS, Windows, and ARM builds run the same deterministic scalar C++ path.

## Quick Start

```python
import anndata as ad
import isocline

adata = ad.read_h5ad("cohort.h5ad")
res = isocline.de(
    adata,
    donor_key="donor_id",
    formula="~ condition + sex",
    contrast="condition[T.disease]",
)
print(res.table[["gene", "log2fc", "padj", "padj_disp"]].head())
```

Pass `strata_key="cell_type"` for pre-annotated cell types, or `block="patient_id"` for paired and repeated-measures designs. For bulk RNA-seq count matrices, call `isocline.bulk(...)`. On single-cell 1-df contrasts with at least 4 donors, `isocline.de` also populates `pval_disp` and `padj_disp` (returning `NaN` on bulk, `q > 1`, or `< 4` donors).

---

## Benchmark Summary (v0.6.1 vs v0.7.0)

All v0.7.0 numbers below were measured from one compiled release wheel against live main (v0.6.1 + PR #10) on identical inputs, with the runtimes below paired in the same container (except the shrinkage step). Every table cell is generated programmatically from the release metrics file.

### Core Accuracy & Real-Data Calibration

| Benchmark | v0.6.1 | v0.7.0 | Notes |
|---|---:|---:|---|
| SEQC MAQC-III TaqMan AUROC | 0.9406 | 0.9405 | Parity (FDP 0.0632) |
| SEQC MAQC-III AUCC@200 | 0.7910 | 0.7911 | Parity on bulk RNA-seq |
| Schurch 12v12 TPR (T00) | 0.4396 | 0.4396 | AUPRC 0.9036, WT50 max 0 |
| Squair-5 mean AUCC@500 | 0.2521 | 0.2519 | Parity (edgeR-LRT 0.277) |
| muscat ptype=0.20 AUPRC | 0.9405 | 0.9404 | AUCC@200 1.0000, FDP 0.0000 |
| muscat ptype=0.20 mean TPR | 0.5900 | 0.5900 | Parity at zero false discoveries |
| muscat ptype=0.20 DB TPR (mean + disp) | 0.2167 | 0.4500 | 2.08x per gene-by-cell-type (n=60; 20.7% to 43.1% per-gene, 0 FPs/191 calls) |
| muscat legacy (ptype=0) AUPRC | 0.9635 | 0.9634 | TPR 0.7067, DB 0.5636, FDP 0 |
| Haber Salmonella gut (sig genes) | 909 | 707 | 8/8 markers; PyDESeq2 prec 31.1% vs 25.0% |
| Kang IFN-beta PBMC (sig genes) | 3796 | 3729 | 12/12 canonical ISGs |
| Airway bulk RNA-seq (sig genes) | 3738 | 3738 | 8/8 qPCR markers |
| TMS aging muscle (sig genes) | 205 | 147 | 78 PyDESeq2-supported (53.1%) |
| Kong IBD 12v6 (sig genes) | 854 | 810 | PyDESeq2 prec 92.7% vs 91.8% |
| Kong CD6 6v6 (sig genes) | 223 | 198 | PyDESeq2 prec 96.0% (190 supported) |
| TMS pancreas 10x state ARI | 0.8291 | 0.8448 | Higher state recovery (K=6) |

### Adversarial Nulls, Depth Shifts & Effect-Size Calibration

| Null / Stress Suite | v0.6.1 | v0.7.0 | Notes |
|---|---:|---:|---|
| TMS unconstrained 200 splits (mean / max) | 7.940 / 401 | 1.335 / 106 | 5.9x lower mean, 3.8x lower max |
| TMS pancreas 10x 28 unbalanced 2v6 nulls (mean / worst) | 10.86 / 132 | 4.75 / 78 | 0/28 above 100 FPs; 24/28 zero |
| TMS 5-perm mean (unstratified) | 5.20 | 2.20 | 2.4x reduction on Smart-seq2 |
| TMS balanced set A / B / C (mean FP) | 0.10 / 0.00 / 0.95 | 0.00 / 0.00 / 0.25 | Calibrated across all 60 balanced splits |
| TMS 5x depth 40-run auto (mean) | 0.075 | 0.000 | Zero pval_global false calls across 40 runs |
| Kong strata_key 9 perms (omni / global >0) | 2 / 6 | 0 / 0 | Controls donor pseudoreplication on strata_key |
| Wilk strata_key 8 perms (omni / global >0) | 7 / 6 | 4 / 2 | 3x fewer global false calls across 19 cell types |
| Companion dispersion 109 real nulls (>0) | 0 | 0 | 4/349 all real splits: 1/24 stromal, 3/28 pancreas |
| Extreme heavy-tail 220 nulls (>0) | 1 | 0 | t3, t4, t2.5 3v3, and ZINB t3 3v3 all zero |
| High-ICC r=0.99 10-seed block null (no cov, >0) | 5 | 0 | 0/10 on ~ g alone (covariate caveat below) |
| 1-pair + 12 / 20 singles block null (mean) | 0.12 / 0.15 | 0.00 / 0.03 | 1p+6s bulk 0.28; SC strata_key 0.03 |
| Wilk+Kong 17 donor perms (n>0) | 0 | 1 | 1 borderline gene (padj 0.0465) across 17 runs |
| Synthetic 5x depth shift (FP) | 0 | 0 | Zero in both arm orientations |
| Kong 15k 3x / 5x / 20x depth | 0 / 0 / 0 | 0 / 1 / 0 | Symmetric single-gene hit (CYBA) at 5x |
| Kong 6k 50x / 500x burst+5x | 0 / 0 | 0 / 0 | Zero in both orientations |
| Kong 5x x missing stromal (12 seeds, mean) | 312.67 | 282.25 | Max cut 3105 to 2906 |
| Diffuse vs tight cloud null (20 / 10 mean) | 7.20 / 10.10 | 1.70 / 0.90 | 4.2x lower across all 20 seeds (11.2x on first 10) |
| Arm-exclusive 3.0 SD diffuse cloud null (mean) | 3.25 | 10.50 | Higher mean on 3.0 SD arm-exclusive diffuse clouds |
| Opposed-sign 3.0 SD D=24 / 48 (of 480) | 50 / 101 | 27 / 22 | 4.6x lower at D=48 (2.5 SD D=48: 129 to 82) |
| Shifted-null lfsr 0.5..5.0 SE (%) | 0.0 | 0.0 | Zero at all shifts up to 5 SE |
| ASH predictor unit invariance (max dlfsr) | 0.8383 | 0.0000 | 0.0 dyadic; 2.2e-16 across 31.5M yr units |

### Runtime & Peak Memory (Paired v0.6.1 vs v0.7.0, 8 to 16 CPU Cores)

| Workload | v0.6.1 | v0.7.0 | Speedup & Peak RSS (VmHWM) |
|---|---:|---:|---|
| Core evaluation pack (3x median) | 111.78 s | 144.51 s | 0.77x; 2719.3 to 2845.0 MB |
| Kang IFN-beta PBMC (3x median) | 9.98 s | 11.10 s | 0.90x; 1067.1 to 1069.2 MB |
| Kong IBD 12v6 (3x median) | 29.42 s | 30.99 s | 0.95x; 1757.0 to 1757.1 MB |
| Kong CD6 6v6 (3x median) | 13.81 s | 14.93 s | 0.92x; 1765.3 to 1763.8 MB |
| Kong CD6 backed h5ad (same container) | 185.10 s | 179.62 s | Single paired run; 1891.8 to 2107.5 MB |
| TMS 20 balanced splits suite (3x median) | 98.05 s | 102.26 s | 0.96x; 735.9 to 748.3 MB |
| Haber gut runtime (3x median) | 25.96 s | 26.02 s | 1.00x; 2034.9 to 2000.0 MB |
| muscat ptype=0.20 (5x median) | 0.46 s | 0.52 s | 0.88x; 342.5 to 342.6 MB |
| 1M x 20k K=8 Fixture 1 (8c) | 20.06 s | 20.38 s | 0.98x; 6139.0 to 6252.4 MB |
| 2M x 20k K=8 Fixture 1 (8c, 1B nnz) | 33.68 s | 31.28 s | 1.08x faster; 10124.6 to 10229.0 MB |
| 1M x 20k Fixture 2 (8c, K=63) | 197.04 s | 149.26 s | 1.32x faster; 6315.9 to 6355.1 MB |
| 2M x 20k structureless 1B nnz (8c) | 17.49 s | 20.30 s | 0.86x; 9545.0 to 9547.0 MB |
| 500k x 20k D=200 K=40 atlas (16c) | 122.28 s | 95.69 s | 1.28x faster; 10043.0 to 10047.0 MB |
| 1.0M x 20k D=100 K=30 atlas (16c) | 140.29 s | 88.06 s | 1.59x faster; 11277.1 to 11276.3 MB |

---

## Master Benchmark Plates

![Figure 4: Isocline v0.7.0 calibration, companion dispersion, scale invariance, and million-cell scaling](figures/fig4_v070_breakthroughs.png)

*Isocline v0.7.0 against v0.6.1. (A) False calls when there is no real difference. (B) Changes found by adding the companion dispersion test. (C) Stability to predictor units and agreement with PyDESeq2. (D) Run time and peak memory. Orange marks where v0.7.0 is worse.*

*Figures 1–3 below preserve the locked v0.1.1 baseline overview plates alongside the v0.7.0 master plate above; exact v0.7.0 vs v0.6.1 numbers are reported in the tables above and in `CHANGELOG.md`.*

![Figure 1: Donor-replicated calibration and null control](figures/fig1_calibration_and_closure.png)

![Figure 2: Biological discovery and depth/composition robustness](figures/fig2_continuous_isoclines_and_biology.png)

![Figure 3: Blind held-out accuracy and million-cell scaling](figures/fig3_blind_heldout_and_scaling.png)

---

## Known Limitations & Tradeoffs

- **Calibration-versus-call-count trade:** Post-EB kurtosis moderation cuts TMS unconstrained nulls 5.9x and pancreas 2v6 nulls 2.3x, while trimming borderline calls on Haber (909 to 707, +6.1 pp precision), Kong IBD (854 to 810, +0.9 pp), Kong CD6 (223 to 198), and aging muscle (205 to 147).
- **Incumbent bulk and pseudobulk gaps:** On Squair-5, v0.7.0 reaches AUCC@500 0.2519 versus edgeR-LRT 0.277; on Schurch 12v12 yeast, T00 TPR is 0.4396 versus ~0.80 for edgeR and DESeq2 (at zero WT50 false calls).
- **Companion dispersion scope & union FDR:** `pval_disp`/`padj_disp` return `NaN` on bulk, `q > 1`, `< 4` donors (or `< 4` blocks), or between-block `block=` contrasts with within-block covariates, and unioning two 5% tests omits joint FWER control (0 FPs in 191 `muscat` calls; 4/349 real null splits and 1 on the 32k disc).
- **Dispersion mean-shift coupling:** On equal-CV2 simulations with strong 4x mean shifts at 12v12 donors, mean-variance coupling triggers ~2.5 false dispersion calls out of 119 shifted genes in 15/20 runs (0–1/20 at 6v6).
- **High-ICC repeated measures with covariates:** The 0/30 high-ICC (r~0.999) result holds for `~ group` alone; adding a continuous within-patient covariate still fires across ICC 0.78–0.999 (25/30 at 0.999, 22/30 at 0.984, 6/30 at 0.90, 5/30 at 0.78 vs 24/30–29/30 in v0.6.1). Bulk `1 pair + 6 singles` stays at mean 0.28.
- **`strata_key=` global tail & explicit-`basis` splits:** On 6 fresh gut shuffles with `strata_key=`, `padj` gave 0/6 false calls while unadjusted `pval_global` gave 25 calls in 1/6. On explicit `basis=`, the 2-GMM BIC split can also subdivide heavy-tailed or non-Gaussian clouds while keeping null DE calls at zero.
- **Other nonzero real-data nulls:** Annotated-type TMS 5-perm drops 146.8 to 120.8 (worst split 604); Wilk 3x depth stays at 5 calls; Kong 6k 20x depth stays at 1; default-path `pval_global` calls occur in 20/200 TMS (max 108) and 7/28 pancreas (max 27) splits.
- **Single-gene & shallow-donor edge nulls:** Across 17 Wilk+Kong perms, 1 borderline gene crosses 0.05 (ENSG00000262372, padj 0.0465); Kong 15k 5x calls CYBA symmetrically; the 3 main non-zero pancreas 2v6 splits pair one 2,133-cell donor with a 51–135-cell donor (1–3 cells in a stratum).
- **Missing stromal & small-cohort tails:** On Kong 5x depth with stromal cells deleted from controls, mean drops 312.7 to 282.2 (max 2,906); on Wilk 3v3 healthy splits, one subgroup split calls 103 genes while 9/10 sit at 0 to 2.
- **Diffuse & opposed-sign clouds:** Across 20 diffuse-vs-tight seeds false calls drop 4.2x (7.20 to 1.70), and D=48 opposed-sign errors drop 4.6x at 3.0 SD (101 to 22); however, 3.0 SD arm-exclusive diffuse clouds rise (3.25 to 10.50), D=12 opposed-sign rises (8 to 13), and 2.0 SD remains open.
- **Runtime & companion dispersion overhead:** Raising SQUAREM to 2,000 cycles slows the standalone ASH shrinkage step 1.90x (1,469 to 2,797 ms, separate containers) and adds ~33 s on the core pack (111.8 to 144.5 s); single paired backed Kong CD6 runs in 185.1 vs 179.6 s (+216 MB).
- **Large-atlas scaling notes:** In the batched run, v0.6.1 hit the 1,200 s cap on 500k D=200 K=40 while v0.7.0 took 65.6 s; the 122.3 to 95.7 s pair is a dedicated same-container run (10,043 to 10,047 MB), and smaller-state 1M/2M fixtures sit within 2-run range (bench JSON records spread 0.0 for n < 3 runs).
- **Open constants & geometry scope:** Legacy Ashman D gates are retired; 8 empirical constants and blocking thresholds remain honestly tracked for v0.8.0. Non-convex manifolds and steep step densities can still split; above 32 donors pairwise Hodge uses an O(D * G) star graph; random-intercept blocking assumes exchangeable correlation.

---

## Citation & License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See `CITATION.cff` for citation metadata.
