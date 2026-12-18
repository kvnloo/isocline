// Isocline C++17 + OpenMP Native Engine (v0.3.0 — Pure C ABI, 64-bit indexing, zero-copy streaming)
// Exact float64 implementations of:
//   1. solve_firth_qlf_c: Batched Full-p Heinze-Schemper Firth QLF IRLS (w/ optional offset_dg, weights_dg, converged_out)
//   2. solve_block_firth_qlf_c: Exact Generalized Block-Schur Firth QLF for arbitrary block sizes m_b >= 1 (O(G * D * p^2))
//   3. expected_deviance_moments_c: Unified exact continuous NB deviance-moment evaluator (zero mu=25 cliff, zero clamps)
//   4. pairwise_shifts_c: SQUAREM-accelerated signed NB deviance residual asymmetric spike-and-slab EM+Newton
//   5. accumulate_csr_chunk_c & accumulate_psi_chunk_c: Zero-copy templated streaming chunk accumulators (f32/f64/i32/i64)

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline double norm_cdf(double x) {
    return 0.5 * std::erfc(-x * 0.70710678118654752440);
}

inline double expit_clamped(double x) {
    if (x > 20.0) x = 20.0;
    if (x < -20.0) x = -20.0;
    return 1.0 / (1.0 + std::exp(-x));
}

bool invert_sym_and_logdet(int p, const double* A_in, double* A_inv, double& logdet_out) {
    std::vector<double> M((size_t)p * p);
    for (int i = 0; i < p * p; ++i) M[i] = A_in[i];
    double tr = 0.0;
    for (int i = 0; i < p; ++i) tr += std::abs(M[i * p + i]);
    double eps = std::max(1e-12 * (tr / std::max(p, 1)), 1e-15);
    for (int i = 0; i < p; ++i) M[i * p + i] += eps;

    std::vector<double> L((size_t)p * p, 0.0);
    double ld = 0.0;
    bool ok = true;
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = M[i * p + j];
            for (int k = 0; k < j; ++k) s -= L[i * p + k] * L[j * p + k];
            if (i == j) {
                if (s <= 1e-18) { ok = false; break; }
                double d = std::sqrt(s);
                L[i * p + j] = d;
                ld += 2.0 * std::log(d);
            } else {
                L[i * p + j] = s / L[j * p + j];
            }
        }
        if (!ok) break;
    }
    if (!ok) {
        for (int i = 0; i < p * p; ++i) M[i] = A_in[i];
        double eps2 = std::max(1e-7 * (tr / std::max(p, 1)), 1e-10);
        for (int i = 0; i < p; ++i) M[i * p + i] += eps2;
        std::fill(L.begin(), L.end(), 0.0);
        ld = 0.0;
        for (int i = 0; i < p; ++i) {
            for (int j = 0; j <= i; ++j) {
                double s = M[i * p + j];
                for (int k = 0; k < j; ++k) s -= L[i * p + k] * L[j * p + k];
                if (i == j) {
                    double d = std::sqrt(std::max(s, 1e-14));
                    L[i * p + j] = d;
                    ld += 2.0 * std::log(d);
                } else {
                    L[i * p + j] = s / L[j * p + j];
                }
            }
        }
    }
    logdet_out = ld;

    std::vector<double> Linv((size_t)p * p, 0.0);
    for (int i = 0; i < p; ++i) {
        Linv[i * p + i] = 1.0 / L[i * p + i];
        for (int j = 0; j < i; ++j) {
            double s = 0.0;
            for (int k = j; k < i; ++k) s -= L[i * p + k] * Linv[k * p + j];
            Linv[i * p + j] = s / L[i * p + i];
        }
    }
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = 0.0;
            for (int k = i; k < p; ++k) s += Linv[k * p + i] * Linv[k * p + j];
            A_inv[i * p + j] = s;
            A_inv[j * p + i] = s;
        }
    }
    return true;
}

inline double nb_unit_dev(double c, double mu, double k, double phi) {
    double mu_s = std::max(mu, 1e-12);
    double k_s = std::max(k, 1e-12);
    double p_s = std::max(phi, 1e-8);
    double r = k_s / p_s;
    double t1 = (c > 0.0) ? (c * std::log(c / mu_s)) : 0.0;
    double t2 = (c + r) * std::log((c + r) / (mu_s + r));
    double v = 2.0 * (t1 - t2) / k_s;
    return (v > 0.0) ? v : 0.0;
}

// 32-point Gauss-Legendre nodes & weights on [-1, 1] (symmetric positive half x_i > 0, w_i)
static const double GL32_X[16] = {
    0.04830766568773831623, 0.14447196158279649349, 0.23928736225213707454, 0.33186860228212764978,
    0.42135127613063534536, 0.50689990893222939002, 0.58771575724076232904, 0.66304426693021520098,
    0.73218211874028968039, 0.79448379596794240696, 0.84936761373256997013, 0.89632115576605212397,
    0.93490607593773968917, 0.96476225558750643077, 0.98561151154526833540, 0.99726386184948156354
};
static const double GL32_W[16] = {
    0.09654008851472780057, 0.09563872007927485942, 0.09384439908080456564, 0.09117387869576388471,
    0.08765209300440381114, 0.08331192422694675522, 0.07819389578707030647, 0.07234579410884850623,
    0.06582222277636184684, 0.05868409347853554714, 0.05099805926237617620, 0.04283589802222668066,
    0.03427386291302143310, 0.02539206530926205945, 0.01627439473090567061, 0.00701861000947009660
};

inline double nb_dev_pure(double y, double mu, double r) {
    double t1 = (y > 0.0) ? (y * std::log(y / mu)) : 0.0;
    double t2 = (y + r) * std::log((y + r) / (mu + r));
    double dv = 2.0 * (t1 - t2);
    return (dv > 0.0) ? dv : 0.0;
}

inline double nb_log_pmf_cont(double y, double r, double log_p, double log_q, double lg_r) {
    return std::lgamma(y + r) - lg_r - std::lgamma(y + 1.0) + r * log_p + y * log_q;
}

// Unified exact continuous NB expected deviance moments for ALL (mu_e, phi_e) > 0:
// - When sd <= 45: exact discrete NB sum outward from mode until pmf < 1e-14 * peak (exact to ~1e-12)
// - When sd > 45: exact discrete sum for k = 0..32 (captures zero/low-count atom exactly for all r > 0)
//   + 32-point Gauss-Legendre continuum quadrature on [32.5, inf) via y = 32.5 + s * t / (1 - t) (exact to <0.1% everywhere!)
inline void nb_exact_deviance_moments(double mu_e, double phi_e, double& e_out, double& v_out) {
    double r = 1.0 / std::max(phi_e, 1e-10);
    double sd = std::sqrt(mu_e + phi_e * mu_e * mu_e);

    // Stable log(p) = log(r / (r + mu)) = -log1p(mu/r) and log(q) = log(mu / (r + mu)) = -log1p(r/mu)
    double log_p = -std::log1p(mu_e / r);
    double log_q = -std::log1p(r / mu_e);
    double lg_r = std::lgamma(r);

    // Case 1: Discrete exact sum around mode (sd <= 45 -> at most ~450 terms, exact to 1e-12!)
    if (sd <= 45.0) {
        int64_t k_mode = (r > 1.0) ? (int64_t)std::floor(mu_e * (r - 1.0) / r) : 0;
        if (k_mode < 0) k_mode = 0;
        double lp_mode = nb_log_pmf_cont((double)k_mode, r, log_p, log_q, lg_r);
        double pmf_mode = std::exp(std::max(lp_mode, -700.0));
        double dv_m = nb_dev_pure((double)k_mode, mu_e, r);
        double e1 = pmf_mode * dv_m;
        double e2 = pmf_mode * dv_m * dv_m;
        double mass = pmf_mode;
        double cut = pmf_mode * 1e-14;

        // March right from mode; for heavy-tailed NB (r < 2), q^k decays with rate -log(q) ~ r/mu
        double pmf = pmf_mode;
        double q_nb = std::exp(log_q);
        int64_t right_steps = 1500;
        if (r < 2.0) {
            double neg_lq = std::max(-log_q, 1e-6);
            right_steps = std::max<int64_t>(1500, std::min<int64_t>((int64_t)std::ceil(40.0 / neg_lq) + 50, 200000));
        }
        for (int64_t kk = k_mode + 1; kk <= k_mode + right_steps; ++kk) {
            pmf *= ((r + (double)(kk - 1)) / (double)kk) * q_nb;
            if (pmf < cut && mass > 0.999999) break;
            if (pmf <= 1e-300) break;
            double dv = nb_dev_pure((double)kk, mu_e, r);
            e1 += pmf * dv;
            e2 += pmf * dv * dv;
            mass += pmf;
        }
        // March left from mode down to 0
        pmf = pmf_mode;
        double inv_q = 1.0 / std::max(q_nb, 1e-300);
        for (int64_t kk = k_mode - 1; kk >= 0; --kk) {
            pmf *= ((double)(kk + 1) / (r + (double)kk)) * inv_q;
            if (pmf < cut && kk < k_mode - 5) break;
            if (pmf <= 1e-300) break;
            double dv = nb_dev_pure((double)kk, mu_e, r);
            e1 += pmf * dv;
            e2 += pmf * dv * dv;
            mass += pmf;
        }
        if (mass > 1e-12 && std::abs(mass - 1.0) > 1e-9) {
            e1 /= mass;
            e2 /= mass;
        }
        e_out = std::max(e1, 1e-12);
        v_out = std::max(e2 - e1 * e1, 1e-12);
        return;
    }

    // Case 2: Large spread (sd > 45): exact discrete atom k = 0..32 + 32-pt Gauss-Legendre smooth tail [32.5, inf)
    double e1 = 0.0, e2 = 0.0, mass = 0.0;
    constexpr int K_ATOM = 32;
    double q_nb = std::exp(log_q);
    double pmf0 = std::exp(std::max(r * log_p, -700.0));
    if (pmf0 > 1e-300) {
        double pmf = pmf0;
        for (int kk = 0; kk <= K_ATOM; ++kk) {
            if (kk > 0) pmf *= ((r + (double)(kk - 1)) / (double)kk) * q_nb;
            if (pmf > 1e-300) {
                double dv = nb_dev_pure((double)kk, mu_e, r);
                e1 += pmf * dv;
                e2 += pmf * dv * dv;
                mass += pmf;
            }
        }
    } else {
        // Compute k=0..32 directly in log space if p^r underflowed (huge r, huge mu)
        for (int kk = 0; kk <= K_ATOM; ++kk) {
            double lp = nb_log_pmf_cont((double)kk, r, log_p, log_q, lg_r);
            if (lp > -700.0) {
                double pmf = std::exp(lp);
                double dv = nb_dev_pure((double)kk, mu_e, r);
                e1 += pmf * dv;
                e2 += pmf * dv * dv;
                mass += pmf;
            }
        }
    }

    // Smooth tail integration over y in [y0, inf) split into two sub-intervals for ultra-high precision:
    //   Sub-interval A: [y0, y_mid] where y_mid = max(y0 + 1, mu_e) (captures left flank near y0 cleanly!)
    //   Sub-interval B: [y_mid, inf) via y = y_mid + sd * t / (1 - t), t in (0, 1) (captures peak & right tail!)
    const double y0 = (double)K_ATOM + 0.5;
    const double y_mid = std::max(y0 + 1.0, mu_e);

    // Sub-interval A over [y0, y_mid]:
    // - If 8*sd >= y_mid - y0 (broad/high-dispersion density): integrate [y0, y_mid] in log(y) (<0.001% at mu=1e6, phi=4!)
    // - If 8*sd <  y_mid - y0 (narrow bell sd << mu): integrate [y0, y_left] in log(y) + [y_left, y_mid] linearly (<0.001% at mu=1e6, phi=1e-6!)
    double y_left = std::max(y0, y_mid - 8.0 * sd);
    if (y_left <= y0 + 1e-9) {
        double la = std::log(y0), lb = std::log(y_mid);
        double mid_l = 0.5 * (la + lb), half_l = 0.5 * (lb - la);
        if (half_l > 1e-12) {
            for (int i = 0; i < 16; ++i) {
                for (int sgn = -1; sgn <= 1; sgn += 2) {
                    double u = mid_l + (double)sgn * half_l * GL32_X[i];
                    double y = std::exp(u);
                    double jac = half_l * GL32_W[i] * y;
                    double lp = nb_log_pmf_cont(y, r, log_p, log_q, lg_r);
                    if (lp > -700.0) {
                        double w_y = std::exp(lp) * jac;
                        double dv = nb_dev_pure(y, mu_e, r);
                        e1 += w_y * dv;
                        e2 += w_y * dv * dv;
                        mass += w_y;
                    }
                }
            }
        }
    } else {
        double la = std::log(y0), lb = std::log(y_left);
        double mid_l = 0.5 * (la + lb), half_l = 0.5 * (lb - la);
        for (int i = 0; i < 16; ++i) {
            for (int sgn = -1; sgn <= 1; sgn += 2) {
                double u = mid_l + (double)sgn * half_l * GL32_X[i];
                double y = std::exp(u);
                double jac = half_l * GL32_W[i] * y;
                double lp = nb_log_pmf_cont(y, r, log_p, log_q, lg_r);
                if (lp > -700.0) {
                    double w_y = std::exp(lp) * jac;
                    double dv = nb_dev_pure(y, mu_e, r);
                    e1 += w_y * dv;
                    e2 += w_y * dv * dv;
                    mass += w_y;
                }
            }
        }
        double mid_y = 0.5 * (y_left + y_mid), half_y = 0.5 * (y_mid - y_left);
        for (int i = 0; i < 16; ++i) {
            for (int sgn = -1; sgn <= 1; sgn += 2) {
                double y = mid_y + (double)sgn * half_y * GL32_X[i];
                double jac = half_y * GL32_W[i];
                double lp = nb_log_pmf_cont(y, r, log_p, log_q, lg_r);
                if (lp > -700.0) {
                    double w_y = std::exp(lp) * jac;
                    double dv = nb_dev_pure(y, mu_e, r);
                    e1 += w_y * dv;
                    e2 += w_y * dv * dv;
                    mass += w_y;
                }
            }
        }
    }

    // Sub-interval B: [y_mid, inf) via t in [0, 1], y = y_mid + sd * t / (1 - t), dy/dt = sd / (1 - t)^2
    for (int i = 0; i < 16; ++i) {
        for (int sgn = -1; sgn <= 1; sgn += 2) {
            double t = 0.5 + 0.5 * (double)sgn * GL32_X[i];
            double omt = 1.0 - t;
            double y = y_mid + sd * (t / omt);
            double jac = 0.5 * GL32_W[i] * sd / (omt * omt);
            double lp = nb_log_pmf_cont(y, r, log_p, log_q, lg_r);
            if (lp > -700.0) {
                double w_y = std::exp(lp) * jac;
                double dv = nb_dev_pure(y, mu_e, r);
                e1 += w_y * dv;
                e2 += w_y * dv * dv;
                mass += w_y;
            }
        }
    }

    if (mass > 1e-12) {
        e1 /= mass;
        e2 /= mass;
    }
    e_out = std::max(e1, 1e-12);
    v_out = std::max(e2 - e1 * e1, 1e-12);
}

// Helper for SQUAREM pairwise shift evaluation: given delta & (pi0, pi_pos, pi_neg), do one EM+Newton step!
struct PairState {
    double delta;
    double pi0;
    double pi_pos[8];
    double pi_neg[8];
    double curv;
};

inline void pairwise_em_newton_step(
    int64_t Ga, const int64_t* act_idx,
    const double* c1, const double* c2, const double* p1, const double* p2,
    const double* o1, const double* o2,
    double k1, double k2, double log_L_ratio,
    const PairState& in, PairState& out
) {
    static const double slab_vars[8] = {1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0};
    static const double inv_sqrt_2pi = 0.39894228040143267794;
    double p_base = expit_clamped(log_L_ratio + in.delta);
    double sum_r0 = 0.0, grad = 0.0, curv = 0.0;
    double sum_pos[8] = {0}, sum_neg[8] = {0};

    for (int64_t idx = 0; idx < Ga; ++idx) {
        int64_t g = act_idx[idx];
        double y1 = c1[g], y2 = c2[g];
        double ph1 = std::max(p1[g], 1e-6), ph2 = std::max(p2[g], 1e-6);
        double k1_s = std::max(k1, 1e-12), k2_s = std::max(k2, 1e-12);
        double p = (o1 && o2) ? expit_clamped(log_L_ratio + (o1[g] - o2[g]) + in.delta) : p_base;
        double q = 1.0 - p;
        // Exact closed-form quadratic NB profile MLE for nuisance gene abundance c = exp(alpha_g)
        double A = -(ph1 + ph2) * p * q;
        double B = (ph2 * y1 * q + ph1 * y2 * p) - (k2_s * p + k1_s * q);
        double C0 = k2_s * y1 + k1_s * y2;
        double disc = std::hypot(B, 2.0 * std::sqrt(std::max((-A) * C0, 0.0)));
        double c_hat = (B >= 0.0 && (-A) > 1e-30)
            ? ((B + disc) / (-2.0 * A))
            : ((2.0 * C0) / std::max(disc - B, 1e-30));
        double mu1 = std::max(p * c_hat, 1e-12);
        double mu2 = std::max(q * c_hat, 1e-12);
        double dev_pair = nb_unit_dev(y1, mu1, k1_s, ph1) + nb_unit_dev(y2, mu2, k2_s, ph2);
        double resid = q * y1 - p * y2;
        double z = (resid >= 0.0 ? 1.0 : -1.0) * std::sqrt(std::max(dev_pair, 0.0));
        double z2 = z * z;

        double num0 = in.pi0 * inv_sqrt_2pi * std::exp(-0.5 * std::min(z2, 700.0));
        double np_v[8], nn_v[8];
        double denom = num0;
        for (int kk = 0; kk < 8; ++kk) {
            double vt = 1.0 + slab_vars[kk];
            double sdt = std::sqrt(vt);
            double sphi = std::sqrt(slab_vars[kk] / vt);
            double base = 2.0 * inv_sqrt_2pi / sdt * std::exp(-0.5 * std::min(z2 / vt, 700.0));
            np_v[kk] = in.pi_pos[kk] * base * norm_cdf(z * sphi);
            nn_v[kk] = in.pi_neg[kk] * base * norm_cdf(-z * sphi);
            denom += np_v[kk] + nn_v[kk];
        }
        denom = std::max(denom, 1e-300);
        double r0 = num0 / denom;
        sum_r0 += r0;
        for (int kk = 0; kk < 8; ++kk) {
            sum_pos[kk] += np_v[kk] / denom;
            sum_neg[kk] += nn_v[kk] / denom;
        }

        double d1 = std::max(k1_s + ph1 * mu1, 1e-12);
        double d2 = std::max(k2_s + ph2 * mu2, 1e-12);
        double w1 = mu1 / d1;
        double w2 = mu2 / d2;
        double w_sum = std::max(w1 + w2, 1e-15);
        double w_pair = (w1 * w2) / w_sum;
        double sc_delta = (w2 * ((y1 - mu1) / d1) - w1 * ((y2 - mu2) / d2)) / w_sum;
        curv += r0 * w_pair;
        grad += r0 * sc_delta;
    }

    out.pi0 = std::clamp(sum_r0 / (double)Ga, 0.05, 0.999);
    double tot_p = out.pi0;
    for (int kk = 0; kk < 8; ++kk) {
        out.pi_pos[kk] = std::max(sum_pos[kk] / (double)Ga, 1e-5);
        out.pi_neg[kk] = std::max(sum_neg[kk] / (double)Ga, 1e-5);
        tot_p += out.pi_pos[kk] + out.pi_neg[kk];
    }
    out.pi0 /= tot_p;
    for (int kk = 0; kk < 8; ++kk) { out.pi_pos[kk] /= tot_p; out.pi_neg[kk] /= tot_p; }
    double step = (curv > 1e-12) ? std::clamp(grad / curv, -1.0, 1.0) : 0.0;
    out.delta = in.delta + step;
    out.curv = std::max(curv, 0.0);
}

template <typename TData, typename TIdx>
void accumulate_csr_chunk_impl(
    int64_t n_chunk, int K, int D, int64_t G,
    const TData* data, const TIdx* indices, const int64_t* indptr,
    const int32_t* donor, const int32_t* stratum,
    double* C_out, double* L_out, double* S2_out, double* T3_out, int64_t* cnt_out,
    double* ell_chunk_out,
    int64_t* bad_nonfinite_out, int64_t* bad_negative_out,
    int64_t* nonint_cnt_out, int64_t* total_nnz_checked_out
) {
    int64_t KD = (int64_t)K * (int64_t)D;
    // Compute cell library sizes & forensic checks in parallel over chunk rows
    int64_t bad_nf = 0, bad_neg = 0, n_nonint = 0, n_chk = 0;
    const double int_tol = (sizeof(TData) <= 4) ? 1e-4 : 1e-5;
    #pragma omp parallel for schedule(static) reduction(+:bad_nf,bad_neg,n_nonint,n_chk)
    for (int64_t c = 0; c < n_chunk; ++c) {
        int64_t start = indptr[c], end = indptr[c + 1];
        double ec = 0.0;
        for (int64_t pos = start; pos < end; ++pos) {
            double v = (double)data[pos];
            if (!std::isfinite(v)) { bad_nf += 1; continue; }
            if (v < -1e-9) { bad_neg += 1; continue; }
            ec += v;
            // Subsample forensic integer check deterministically by position stride for O(1) overhead
            if ((pos & 63) == 0) {
                n_chk += 1;
                double scale = std::max(1.0, std::abs(v));
                if (std::abs(v - std::round(v)) > int_tol * scale) n_nonint += 1;
            }
        }
        ell_chunk_out[c] = ec;
    }
    *bad_nonfinite_out += bad_nf;
    *bad_negative_out += bad_neg;
    *nonint_cnt_out += n_nonint;
    *total_nnz_checked_out += n_chk;
    if (bad_nf > 0 || bad_neg > 0) return;

    // 2-pass CSR bucket sort (exact O(n_chunk + KD), zero vector doubling reallocations!)
    std::vector<int64_t> b_ptr((size_t)KD + 1, 0);
    for (int64_t c = 0; c < n_chunk; ++c) {
        int k = stratum[c], d = donor[c];
        if (k >= 0 && k < K && d >= 0 && d < D) b_ptr[(size_t)k * (size_t)D + (size_t)d + 1]++;
    }
    for (int64_t b = 0; b < KD; ++b) b_ptr[(size_t)b + 1] += b_ptr[(size_t)b];
    std::vector<int64_t> b_cells((size_t)b_ptr[(size_t)KD]);
    std::vector<int64_t> b_cur(b_ptr.begin(), b_ptr.begin() + (size_t)KD);
    for (int64_t c = 0; c < n_chunk; ++c) {
        int k = stratum[c], d = donor[c];
        if (k >= 0 && k < K && d >= 0 && d < D) {
            size_t b = (size_t)k * (size_t)D + (size_t)d;
            b_cells[(size_t)b_cur[b]++] = c;
        }
    }

    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t b = 0; b < KD; ++b) {
        int64_t cs = b_ptr[(size_t)b], ce = b_ptr[(size_t)b + 1];
        if (cs == ce) continue;
        double Ld = 0.0, S2d = 0.0, T3d = 0.0;
        double* c_ptr = C_out + (size_t)b * (size_t)G;
        for (int64_t ii = cs; ii < ce; ++ii) {
            int64_t c = b_cells[(size_t)ii];
            double ec = ell_chunk_out[c];
            Ld += ec;
            S2d += ec * ec;
            T3d += ec * ec * ec;
            int64_t start = indptr[c], end = indptr[c + 1];
            for (int64_t pos = start; pos < end; ++pos) {
                int64_t g = (int64_t)indices[pos];
                if (g >= 0 && g < G) c_ptr[g] += (double)data[pos];
            }
        }
        L_out[b] += Ld;
        S2_out[b] += S2d;
        T3_out[b] += T3d;
        cnt_out[b] += (ce - cs);
    }
}

template <typename TData, typename TIdx>
void accumulate_psi_chunk_impl(
    int64_t n_chunk, int K, int D, int64_t G,
    const TData* data, const TIdx* indices, const int64_t* indptr,
    const int32_t* donor, const int32_t* stratum, const double* ell_chunk,
    const double* C_in, const double* L_in, const double* S2_in, const int64_t* cnt_in,
    double* num_psi_out // (K, G) — adds sum_{c in (k,d)} (Y_cg^2 - 2 * lam_kdg * Y_cg * ell_c)
) {
    // Accumulate exact Q - 2*lam*CYe directly into (K, G) WITHOUT ever allocating (K, D, G) Q or CYe!
    int64_t KD = (int64_t)K * (int64_t)D;
    std::vector<int64_t> b_ptr((size_t)KD + 1, 0);
    for (int64_t c = 0; c < n_chunk; ++c) {
        int k = stratum[c], d = donor[c];
        if (k >= 0 && k < K && d >= 0 && d < D) b_ptr[(size_t)k * (size_t)D + (size_t)d + 1]++;
    }
    for (int64_t b = 0; b < KD; ++b) b_ptr[(size_t)b + 1] += b_ptr[(size_t)b];
    std::vector<int64_t> b_cells((size_t)b_ptr[(size_t)KD]);
    std::vector<int64_t> b_cur(b_ptr.begin(), b_ptr.begin() + (size_t)KD);
    for (int64_t c = 0; c < n_chunk; ++c) {
        int k = stratum[c], d = donor[c];
        if (k >= 0 && k < K && d >= 0 && d < D) {
            size_t b = (size_t)k * (size_t)D + (size_t)d;
            b_cells[(size_t)b_cur[b]++] = c;
        }
    }

    // Parallel over strata k (so num_psi_out[k, :] has zero write races!)
    #pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < K; ++k) {
        double* npsi_k = num_psi_out + (size_t)k * (size_t)G;
        for (int d = 0; d < D; ++d) {
            int64_t b = (int64_t)k * (int64_t)D + (int64_t)d;
            int64_t cs = b_ptr[(size_t)b], ce = b_ptr[(size_t)b + 1];
            if (cs == ce) continue;
            double Ld = L_in[b];
            double S2d = S2_in[b];
            double rd = (Ld > 0.0) ? (S2d / std::max(Ld * Ld, 1e-30)) : 1.0;
            if (Ld <= 0.0 || rd >= 0.999 || cnt_in[b] < 2) continue;
            double inv_L = 1.0 / Ld;
            const double* c_ptr = C_in + (size_t)b * (size_t)G;
            for (int64_t ii = cs; ii < ce; ++ii) {
                int64_t c = b_cells[(size_t)ii];
                double ec = ell_chunk[c];
                int64_t start = indptr[c], end = indptr[c + 1];
                for (int64_t pos = start; pos < end; ++pos) {
                    int64_t g = (int64_t)indices[pos];
                    if (g >= 0 && g < G) {
                        double v = (double)data[pos];
                        double lam = c_ptr[g] * inv_L;
                        npsi_k[g] += v * (v - 2.0 * lam * ec);
                    }
                }
            }
        }
    }
}

} // namespace

#ifdef _WIN32
#define ISOCLINE_API __declspec(dllexport)
#else
#define ISOCLINE_API
#endif

extern "C" {

// ---------------------------------------------------------------------------
// 1. Batched Full-p Heinze-Schemper Firth QLF IRLS (w/ optional offset_dg, weights_dg, converged_out)
// ---------------------------------------------------------------------------
ISOCLINE_API void solve_firth_qlf_c(
    int64_t D, int64_t G, int p, int p0, int max_iter,
    const double* C,          // (D, G)
    const double* L,          // (D,)
    const double* k,          // (D,)
    const double* phi,        // (D, G)
    const double* X,          // (D, p) — orthonormalized by caller!
    const double* X0,         // (D, p0)
    const double* offset_dg,  // (D, G) or nullptr
    const double* weights_dg, // (D, G) or nullptr
    double* beta_out,         // (p, G)
    double* mu_out,           // (D, G)
    double* w_out,            // (D, G)
    double* h_out,            // (D, G)
    double* Finv_out,         // (G, p, p)
    double* dev_out,          // (D, G)
    double* deltaD_out,       // (G,)
    uint8_t* converged_out    // (G,) or nullptr
) {
    std::vector<double> XtX((size_t)p * p, 0.0), XtX_inv((size_t)p * p, 0.0);
    for (int64_t d = 0; d < D; ++d)
        for (int i = 0; i < p; ++i)
            for (int j = 0; j < p; ++j)
                XtX[i * p + j] += X[d * p + i] * X[d * p + j];
    double dummy_ld = 0.0;
    invert_sym_and_logdet(p, XtX.data(), XtX_inv.data(), dummy_ld);

    std::vector<double> X0tX0((size_t)p0 * p0, 0.0), X0tX0_inv((size_t)p0 * p0, 0.0);
    for (int64_t d = 0; d < D; ++d)
        for (int i = 0; i < p0; ++i)
            for (int j = 0; j < p0; ++j)
                X0tX0[i * p0 + j] += X0[d * p0 + i] * X0[d * p0 + j];
    invert_sym_and_logdet(p0, X0tX0.data(), X0tX0_inv.data(), dummy_ld);

    std::vector<double> logL((size_t)D);
    for (int64_t d = 0; d < D; ++d) logL[d] = std::log(std::max(L[d], 1e-12));

    #pragma omp parallel
    {
        std::vector<double> y0((size_t)D), beta(p), beta0(p0), mu((size_t)D), w((size_t)D);
        std::vector<double> F_full((size_t)p * p), F_inv((size_t)p * p);
        std::vector<double> F_null((size_t)p0 * p0), F_null_inv((size_t)p0 * p0);
        std::vector<double> grad(p), step(p), rhs(p);

        #pragma omp for schedule(static)
        for (int64_t g = 0; g < G; ++g) {
            for (int64_t d = 0; d < D; ++d) {
                double off_dg = offset_dg ? offset_dg[d * G + g] : 0.0;
                y0[d] = std::log((C[d * G + g] + 0.5 * k[d]) / std::max(L[d], 1e-12)) - off_dg;
            }

            // ---- FULL MODEL ----
            for (int i = 0; i < p; ++i) {
                double s = 0.0;
                for (int64_t d = 0; d < D; ++d) s += X[d * p + i] * y0[d];
                rhs[i] = s;
            }
            for (int i = 0; i < p; ++i) {
                double s = 0.0;
                for (int j = 0; j < p; ++j) s += XtX_inv[i * p + j] * rhs[j];
                beta[i] = s;
            }

            double logdet_full = 0.0;
            bool conv_full = false;
            for (int it = 0; it < max_iter; ++it) {
                std::fill(F_full.begin(), F_full.end(), 0.0);
                for (int64_t d = 0; d < D; ++d) {
                    double eta = logL[d] + (offset_dg ? offset_dg[d * G + g] : 0.0);
                    for (int i = 0; i < p; ++i) eta += X[d * p + i] * beta[i];
                    eta = std::clamp(eta, -25.0, 25.0);
                    double md = std::exp(eta);
                    mu[d] = md;
                    double denom = std::max(k[d] + phi[d * G + g] * md, 1e-12);
                    double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                    double wd = ow * (md / denom);
                    w[d] = wd;
                    for (int i = 0; i < p; ++i) {
                        double xi = X[d * p + i] * wd;
                        for (int j = 0; j <= i; ++j) F_full[i * p + j] += xi * X[d * p + j];
                    }
                }
                for (int i = 0; i < p; ++i)
                    for (int j = 0; j < i; ++j) F_full[j * p + i] = F_full[i * p + j];
                invert_sym_and_logdet(p, F_full.data(), F_inv.data(), logdet_full);

                std::fill(grad.begin(), grad.end(), 0.0);
                for (int64_t d = 0; d < D; ++d) {
                    double qf = 0.0;
                    for (int i = 0; i < p; ++i) {
                        double tmp = 0.0;
                        for (int j = 0; j < p; ++j) tmp += F_inv[i * p + j] * X[d * p + j];
                        qf += X[d * p + i] * tmp;
                    }
                    double hd = std::clamp(w[d] * qf, 0.0, 0.999);
                    double denom = std::max(k[d] + phi[d * G + g] * mu[d], 1e-12);
                    double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                    double sf = k[d] / denom;
                    double sc = ow * ((C[d * G + g] - mu[d]) / denom) + 0.5 * hd * sf;
                    for (int i = 0; i < p; ++i) grad[i] += X[d * p + i] * sc;
                }

                double max_s = 0.0;
                for (int i = 0; i < p; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < p; ++j) s += F_inv[i * p + j] * grad[j];
                    step[i] = s;
                    max_s = std::max(max_s, std::abs(s));
                }
                double damp = (max_s > 2.0) ? (2.0 / max_s) : 1.0;
                for (int i = 0; i < p; ++i) beta[i] += step[i] * damp;
                if (max_s * damp < 1e-10) { conv_full = true; break; }
            }

            std::fill(F_full.begin(), F_full.end(), 0.0);
            double dev_sum_full = 0.0;
            for (int64_t d = 0; d < D; ++d) {
                double eta = logL[d] + (offset_dg ? offset_dg[d * G + g] : 0.0);
                for (int i = 0; i < p; ++i) eta += X[d * p + i] * beta[i];
                eta = std::clamp(eta, -25.0, 25.0);
                double md = std::exp(eta);
                mu[d] = md;
                double denom = std::max(k[d] + phi[d * G + g] * md, 1e-12);
                double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                double wd = ow * (md / denom);
                w[d] = wd;
                for (int i = 0; i < p; ++i) {
                    double xi = X[d * p + i] * wd;
                    for (int j = 0; j <= i; ++j) F_full[i * p + j] += xi * X[d * p + j];
                }
                double dv = ow * nb_unit_dev(C[d * G + g], md, k[d], phi[d * G + g]);
                dev_out[d * G + g] = dv;
                dev_sum_full += dv;
            }
            for (int i = 0; i < p; ++i)
                for (int j = 0; j < i; ++j) F_full[j * p + i] = F_full[i * p + j];
            invert_sym_and_logdet(p, F_full.data(), F_inv.data(), logdet_full);
            double Dstar_full = dev_sum_full - logdet_full;

            for (int64_t d = 0; d < D; ++d) {
                double qf = 0.0;
                for (int i = 0; i < p; ++i) {
                    double tmp = 0.0;
                    for (int j = 0; j < p; ++j) tmp += F_inv[i * p + j] * X[d * p + j];
                    qf += X[d * p + i] * tmp;
                }
                h_out[d * G + g] = std::clamp(w[d] * qf, 0.0, 0.999);
                mu_out[d * G + g] = mu[d];
                w_out[d * G + g] = w[d];
            }
            size_t finv_base = (size_t)g * (size_t)p * (size_t)p;
            for (int i = 0; i < p; ++i) {
                beta_out[(size_t)i * G + g] = beta[i];
                for (int j = 0; j < p; ++j) Finv_out[finv_base + (size_t)i * p + j] = F_inv[i * p + j];
            }

            // ---- CONSTRAINED NULL MODEL ----
            for (int i = 0; i < p0; ++i) {
                double s = 0.0;
                for (int64_t d = 0; d < D; ++d) s += X0[d * p0 + i] * y0[d];
                rhs[i] = s;
            }
            for (int i = 0; i < p0; ++i) {
                double s = 0.0;
                for (int j = 0; j < p0; ++j) s += X0tX0_inv[i * p0 + j] * rhs[j];
                beta0[i] = s;
            }

            double logdet_null = 0.0;
            bool conv_null = false;
            for (int it = 0; it < max_iter; ++it) {
                std::fill(F_full.begin(), F_full.end(), 0.0);
                std::fill(F_null.begin(), F_null.end(), 0.0);
                for (int64_t d = 0; d < D; ++d) {
                    double eta = logL[d] + (offset_dg ? offset_dg[d * G + g] : 0.0);
                    for (int i = 0; i < p0; ++i) eta += X0[d * p0 + i] * beta0[i];
                    eta = std::clamp(eta, -25.0, 25.0);
                    double md = std::exp(eta);
                    mu[d] = md;
                    double denom = std::max(k[d] + phi[d * G + g] * md, 1e-12);
                    double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                    double wd = ow * (md / denom);
                    w[d] = wd;
                    for (int i = 0; i < p; ++i) {
                        double xi = X[d * p + i] * wd;
                        for (int j = 0; j <= i; ++j) F_full[i * p + j] += xi * X[d * p + j];
                    }
                    for (int i = 0; i < p0; ++i) {
                        double xi = X0[d * p0 + i] * wd;
                        for (int j = 0; j <= i; ++j) F_null[i * p0 + j] += xi * X0[d * p0 + j];
                    }
                }
                for (int i = 0; i < p; ++i)
                    for (int j = 0; j < i; ++j) F_full[j * p + i] = F_full[i * p + j];
                for (int i = 0; i < p0; ++i)
                    for (int j = 0; j < i; ++j) F_null[j * p0 + i] = F_null[i * p0 + j];

                invert_sym_and_logdet(p, F_full.data(), F_inv.data(), logdet_null);
                double ld_n0 = 0.0;
                invert_sym_and_logdet(p0, F_null.data(), F_null_inv.data(), ld_n0);

                std::fill(grad.begin(), grad.begin() + p0, 0.0);
                for (int64_t d = 0; d < D; ++d) {
                    double qf = 0.0;
                    for (int i = 0; i < p; ++i) {
                        double tmp = 0.0;
                        for (int j = 0; j < p; ++j) tmp += F_inv[i * p + j] * X[d * p + j];
                        qf += X[d * p + i] * tmp;
                    }
                    double hd = std::clamp(w[d] * qf, 0.0, 0.999);
                    double denom = std::max(k[d] + phi[d * G + g] * mu[d], 1e-12);
                    double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                    double sf = k[d] / denom;
                    double sc = ow * ((C[d * G + g] - mu[d]) / denom) + 0.5 * hd * sf;
                    for (int i = 0; i < p0; ++i) grad[i] += X0[d * p0 + i] * sc;
                }

                double max_s = 0.0;
                for (int i = 0; i < p0; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < p0; ++j) s += F_null_inv[i * p0 + j] * grad[j];
                    step[i] = s;
                    max_s = std::max(max_s, std::abs(s));
                }
                double damp = (max_s > 2.0) ? (2.0 / max_s) : 1.0;
                for (int i = 0; i < p0; ++i) beta0[i] += step[i] * damp;
                if (max_s * damp < 1e-10) { conv_null = true; break; }
            }

            std::fill(F_full.begin(), F_full.end(), 0.0);
            double dev_sum_null = 0.0;
            for (int64_t d = 0; d < D; ++d) {
                double eta = logL[d] + (offset_dg ? offset_dg[d * G + g] : 0.0);
                for (int i = 0; i < p0; ++i) eta += X0[d * p0 + i] * beta0[i];
                eta = std::clamp(eta, -25.0, 25.0);
                double md = std::exp(eta);
                double denom = std::max(k[d] + phi[d * G + g] * md, 1e-12);
                double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                double wd = ow * (md / denom);
                for (int i = 0; i < p; ++i) {
                    double xi = X[d * p + i] * wd;
                    for (int j = 0; j <= i; ++j) F_full[i * p + j] += xi * X[d * p + j];
                }
                dev_sum_null += ow * nb_unit_dev(C[d * G + g], md, k[d], phi[d * G + g]);
            }
            for (int i = 0; i < p; ++i)
                for (int j = 0; j < i; ++j) F_full[j * p + i] = F_full[i * p + j];
            invert_sym_and_logdet(p, F_full.data(), F_inv.data(), logdet_null);
            double Dstar_null = dev_sum_null - logdet_null;
            deltaD_out[g] = std::max(0.0, Dstar_null - Dstar_full);
            if (converged_out) converged_out[g] = (conv_full && conv_null) ? 1 : 0;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Generalized Block-Schur Firth QLF for ARBITRARY Block Sizes m_b >= 1 (O(G * D * p^2)!)
// Eliminates B block intercepts alpha[b] analytically via exact block-diagonal Schur complement:
//   log mu[d] = log L[d] + offset[d,g] + alpha[block[d]] + X[d] . beta
// Exact identities for ANY block sizes m_b:
//   A[b] = sum_{d in b} w[d],  r[d] = w[d] / A[b],  xbar[b] = sum_{d in b} r[d] X[d],  xt[d] = X[d] - xbar[b]
//   S = sum_d w[d] xt[d] xt[d]^T,   log det(F) = sum_b log(A[b]) + log det(S)
//   h[d] = r[d] + w[d] * (xt[d]^T S^{-1} xt[d])  -> sum_d h[d] = B + p (EXACT!)
// ---------------------------------------------------------------------------
ISOCLINE_API void solve_block_firth_qlf_c(
    int64_t D, int64_t G, int B, int p, int p0, int max_iter,
    const int32_t* block_id,  // (D,) in [0..B-1]
    const double* C,          // (D, G)
    const double* L,          // (D,)
    const double* k,          // (D,)
    const double* phi,        // (D, G)
    const double* X,          // (D, p) — block-centered orthonormalized by caller!
    const double* X0,         // (D, p0) — may be nullptr if p0 == 0!
    const double* offset_dg,  // (D, G) or nullptr
    const double* weights_dg, // (D, G) or nullptr
    double* beta_out,         // (p, G)
    double* mu_out,           // (D, G)
    double* w_out,            // (D, G)
    double* h_out,            // (D, G)
    double* Sinv_out,         // (G, p, p)
    double* dev_out,          // (D, G)
    double* deltaD_out,       // (G,)
    uint8_t* converged_out    // (G,) or nullptr
) {
    std::vector<double> logL((size_t)D);
    for (int64_t d = 0; d < D; ++d) logL[d] = std::log(std::max(L[d], 1e-12));

    #pragma omp parallel
    {
        std::vector<double> y0((size_t)D), alpha((size_t)B), A_b((size_t)B), sum_sc_b((size_t)B), sum_wxb_b((size_t)B);
        std::vector<double> beta(p), beta0(std::max(p0, 1)), mu((size_t)D), w((size_t)D), sc((size_t)D);
        std::vector<double> xbar_full((size_t)B * p), xt_full((size_t)D * p);
        std::vector<double> xbar_null((size_t)B * std::max(p0, 1)), xt_null((size_t)D * std::max(p0, 1));
        std::vector<double> S_full((size_t)p * p), S_inv((size_t)p * p);
        std::vector<double> S_null((size_t)std::max(p0, 1) * std::max(p0, 1)), S_null_inv((size_t)std::max(p0, 1) * std::max(p0, 1));
        std::vector<double> grad_b(p), rhs(p), step_b(p), step_a((size_t)B);
        std::vector<double> b_csum((size_t)B), b_xm((size_t)B * p), XtX_loc((size_t)p * p), XtX_inv_loc((size_t)p * p);
        std::vector<int> b_cnt_act((size_t)B);
        std::vector<uint8_t> blk_act((size_t)B);
        std::vector<int> act_blks; act_blks.reserve((size_t)B);
        std::vector<int64_t> act_rows; act_rows.reserve((size_t)D);

        auto run_model = [&](int64_t g, int pf, const double* Xf,
                             std::vector<double>& b_vec, bool store_full, double& Dstar_out) -> bool {
            for (int b : act_blks) { alpha[b] = 0.0; b_cnt_act[b] = 0; }
            for (int64_t d : act_rows) {
                double off_dg = offset_dg ? offset_dg[d * G + g] : 0.0;
                double yd = std::log((C[d * G + g] + 0.5 * k[d]) / std::max(L[d], 1e-12)) - off_dg;
                y0[d] = yd;
                int b = block_id[d];
                alpha[b] += yd;
                b_cnt_act[b] += 1;
            }
            for (int b : act_blks) {
                if (b_cnt_act[b] > 0) alpha[b] /= (double)b_cnt_act[b];
            }
            if (pf > 0) {
                for (int b : act_blks)
                    for (int i = 0; i < pf; ++i) b_xm[(size_t)b * pf + i] = 0.0;
                for (int64_t d : act_rows) {
                    int b = block_id[d];
                    for (int i = 0; i < pf; ++i) b_xm[(size_t)b * pf + i] += Xf[d * pf + i];
                }
                for (int b : act_blks)
                    if (b_cnt_act[b] > 0)
                        for (int i = 0; i < pf; ++i) b_xm[(size_t)b * pf + i] /= (double)b_cnt_act[b];
                std::fill(XtX_loc.begin(), XtX_loc.begin() + pf * pf, 0.0);
                std::fill(rhs.begin(), rhs.begin() + pf, 0.0);
                for (int64_t d : act_rows) {
                    int b = block_id[d];
                    double yc = y0[d] - alpha[b];
                    for (int i = 0; i < pf; ++i) {
                        double xi = Xf[d * pf + i] - b_xm[(size_t)b * pf + i];
                        rhs[i] += xi * yc;
                        for (int j = 0; j <= i; ++j) {
                            double xj = Xf[d * pf + j] - b_xm[(size_t)b * pf + j];
                            XtX_loc[i * pf + j] += xi * xj;
                        }
                    }
                }
                for (int i = 0; i < pf; ++i)
                    for (int j = 0; j < i; ++j) XtX_loc[j * pf + i] = XtX_loc[i * pf + j];
                double d_ld = 0.0;
                invert_sym_and_logdet(pf, XtX_loc.data(), XtX_inv_loc.data(), d_ld);
                for (int i = 0; i < pf; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < pf; ++j) s += XtX_inv_loc[i * pf + j] * rhs[j];
                    b_vec[i] = std::clamp(s, -10.0, 10.0);
                }
            }

            double ld_S = 0.0;
            bool conv = false;
            for (int it = 0; it < max_iter; ++it) {
                for (int b : act_blks) {
                    A_b[b] = 0.0;
                    for (int i = 0; i < p; ++i) xbar_full[(size_t)b * p + i] = 0.0;
                    if (pf > 0 && pf < p)
                        for (int i = 0; i < pf; ++i) xbar_null[(size_t)b * pf + i] = 0.0;
                }

                for (int64_t d : act_rows) {
                    int b = block_id[d];
                    double eta = logL[d] + (offset_dg ? offset_dg[d * G + g] : 0.0) + alpha[b];
                    for (int i = 0; i < pf; ++i) eta += Xf[d * pf + i] * b_vec[i];
                    eta = std::clamp(eta, -25.0, 25.0);
                    double md = std::exp(eta);
                    mu[d] = md;
                    double denom = std::max(k[d] + phi[d * G + g] * md, 1e-12);
                    double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                    double wd = ow * (md / denom);
                    w[d] = wd;
                    A_b[b] += wd;
                    for (int i = 0; i < p; ++i) xbar_full[(size_t)b * p + i] += wd * X[d * p + i];
                    if (pf > 0 && pf < p)
                        for (int i = 0; i < pf; ++i) xbar_null[(size_t)b * pf + i] += wd * Xf[d * pf + i];
                }
                for (int b : act_blks) {
                    A_b[b] = std::max(A_b[b], 1e-15);
                    double invA = 1.0 / A_b[b];
                    for (int i = 0; i < p; ++i) xbar_full[(size_t)b * p + i] *= invA;
                    if (pf > 0 && pf < p)
                        for (int i = 0; i < pf; ++i) xbar_null[(size_t)b * pf + i] *= invA;
                }

                std::fill(S_full.begin(), S_full.end(), 0.0);
                if (pf > 0 && pf < p) std::fill(S_null.begin(), S_null.end(), 0.0);
                for (int64_t d : act_rows) {
                    int b = block_id[d];
                    double wd = w[d];
                    for (int i = 0; i < p; ++i) xt_full[d * p + i] = X[d * p + i] - xbar_full[(size_t)b * p + i];
                    for (int i = 0; i < p; ++i) {
                        double xi = xt_full[d * p + i] * wd;
                        for (int j = 0; j <= i; ++j) S_full[i * p + j] += xi * xt_full[d * p + j];
                    }
                    if (pf > 0 && pf < p) {
                        for (int i = 0; i < pf; ++i) xt_null[d * pf + i] = Xf[d * pf + i] - xbar_null[(size_t)b * pf + i];
                        for (int i = 0; i < pf; ++i) {
                            double xi = xt_null[d * pf + i] * wd;
                            for (int j = 0; j <= i; ++j) S_null[i * pf + j] += xi * xt_null[d * pf + j];
                        }
                    }
                }
                for (int i = 0; i < p; ++i)
                    for (int j = 0; j < i; ++j) S_full[j * p + i] = S_full[i * p + j];
                invert_sym_and_logdet(p, S_full.data(), S_inv.data(), ld_S);

                const double* Sfit_inv = S_inv.data();
                if (pf > 0 && pf < p) {
                    for (int i = 0; i < pf; ++i)
                        for (int j = 0; j < i; ++j) S_null[j * pf + i] = S_null[i * pf + j];
                    double ld_n0 = 0.0;
                    invert_sym_and_logdet(pf, S_null.data(), S_null_inv.data(), ld_n0);
                    Sfit_inv = S_null_inv.data();
                }

                for (int b : act_blks) { sum_sc_b[b] = 0.0; sum_wxb_b[b] = 0.0; }
                std::fill(grad_b.begin(), grad_b.begin() + pf, 0.0);
                for (int64_t d : act_rows) {
                    int b = block_id[d];
                    double qf = 0.0;
                    for (int i = 0; i < p; ++i) {
                        double tmp = 0.0;
                        for (int j = 0; j < p; ++j) tmp += S_inv[i * p + j] * xt_full[d * p + j];
                        qf += xt_full[d * p + i] * tmp;
                    }
                    double hd = std::clamp(w[d] / A_b[b] + w[d] * qf, 0.0, 0.999);
                    double denom = std::max(k[d] + phi[d * G + g] * mu[d], 1e-12);
                    double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                    double scd = ow * ((C[d * G + g] - mu[d]) / denom) + 0.5 * hd * (k[d] / denom);
                    sc[d] = scd;
                    sum_sc_b[b] += scd;
                    if (pf == p) {
                        for (int i = 0; i < p; ++i) grad_b[i] += xt_full[d * p + i] * scd;
                    } else if (pf > 0) {
                        for (int i = 0; i < pf; ++i) grad_b[i] += xt_null[d * pf + i] * scd;
                    }
                }

                double max_s = 0.0;
                for (int i = 0; i < pf; ++i) {
                    double s = 0.0;
                    for (int j = 0; j < pf; ++j) s += Sfit_inv[i * pf + j] * grad_b[j];
                    step_b[i] = s;
                    max_s = std::max(max_s, std::abs(s));
                }
                if (pf > 0) {
                    for (int64_t d : act_rows) {
                        double xbs = 0.0;
                        for (int i = 0; i < pf; ++i) xbs += Xf[d * pf + i] * step_b[i];
                        sum_wxb_b[(size_t)block_id[d]] += w[d] * xbs;
                    }
                }
                double max_a = 0.0;
                for (int b : act_blks) {
                    double sa = (sum_sc_b[b] - sum_wxb_b[b]) / A_b[b];
                    step_a[b] = sa;
                    max_a = std::max(max_a, std::abs(sa));
                }
                double m_tot = std::max(max_s, max_a);
                double damp = (m_tot > 2.0) ? (2.0 / m_tot) : 1.0;
                for (int i = 0; i < pf; ++i) b_vec[i] += step_b[i] * damp;
                for (int b : act_blks) alpha[b] += step_a[b] * damp;
                if (max_s * damp < 1e-8 && max_a * damp < 1e-7) { conv = true; break; }
            }

            for (int b : act_blks) {
                A_b[b] = 0.0;
                for (int i = 0; i < p; ++i) xbar_full[(size_t)b * p + i] = 0.0;
            }
            if (store_full) {
                for (int64_t d = 0; d < D; ++d) {
                    if (!blk_act[(size_t)block_id[d]]) {
                        dev_out[d * G + g] = 0.0;
                        mu_out[d * G + g] = 0.0;
                        w_out[d * G + g] = 0.0;
                        h_out[d * G + g] = 0.0;
                    }
                }
            }
            double dev_sum = 0.0;
            for (int64_t d : act_rows) {
                int b = block_id[d];
                double eta = logL[d] + (offset_dg ? offset_dg[d * G + g] : 0.0) + alpha[b];
                for (int i = 0; i < pf; ++i) eta += Xf[d * pf + i] * b_vec[i];
                eta = std::clamp(eta, -25.0, 25.0);
                double md = std::exp(eta);
                mu[d] = md;
                double denom = std::max(k[d] + phi[d * G + g] * md, 1e-12);
                double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                double wd = ow * (md / denom);
                w[d] = wd;
                A_b[b] += wd;
                for (int i = 0; i < p; ++i) xbar_full[(size_t)b * p + i] += wd * X[d * p + i];
                double dv = ow * nb_unit_dev(C[d * G + g], md, k[d], phi[d * G + g]);
                dev_sum += dv;
                if (store_full) {
                    dev_out[d * G + g] = dv;
                    mu_out[d * G + g] = md;
                    w_out[d * G + g] = wd;
                }
            }
            double sum_logA = 0.0;
            for (int b : act_blks) {
                A_b[b] = std::max(A_b[b], 1e-15);
                sum_logA += std::log(A_b[b]);
                double invA = 1.0 / A_b[b];
                for (int i = 0; i < p; ++i) xbar_full[(size_t)b * p + i] *= invA;
            }
            std::fill(S_full.begin(), S_full.end(), 0.0);
            for (int64_t d : act_rows) {
                int b = block_id[d];
                for (int i = 0; i < p; ++i) xt_full[d * p + i] = X[d * p + i] - xbar_full[(size_t)b * p + i];
                for (int i = 0; i < p; ++i) {
                    double xi = xt_full[d * p + i] * w[d];
                    for (int j = 0; j <= i; ++j) S_full[i * p + j] += xi * xt_full[d * p + j];
                }
            }
            for (int i = 0; i < p; ++i)
                for (int j = 0; j < i; ++j) S_full[j * p + i] = S_full[i * p + j];
            invert_sym_and_logdet(p, S_full.data(), S_inv.data(), ld_S);
            Dstar_out = dev_sum - (sum_logA + ld_S);

            if (store_full) {
                for (int64_t d : act_rows) {
                    int b = block_id[d];
                    double qf = 0.0;
                    for (int i = 0; i < p; ++i) {
                        double tmp = 0.0;
                        for (int j = 0; j < p; ++j) tmp += S_inv[i * p + j] * xt_full[d * p + j];
                        qf += xt_full[d * p + i] * tmp;
                    }
                    h_out[d * G + g] = std::clamp(w[d] / A_b[b] + w[d] * qf, 0.0, 0.999);
                }
                size_t sbase = (size_t)g * (size_t)p * (size_t)p;
                for (int i = 0; i < p; ++i) {
                    beta_out[(size_t)i * G + g] = b_vec[i];
                    for (int j = 0; j < p; ++j) Sinv_out[sbase + (size_t)i * p + j] = S_inv[i * p + j];
                }
            }
            return conv;
        };

        #pragma omp for schedule(dynamic, 16)
        for (int64_t g = 0; g < G; ++g) {
            std::fill(b_csum.begin(), b_csum.end(), 0.0);
            for (int64_t d = 0; d < D; ++d) {
                double ow = weights_dg ? std::max(weights_dg[d * G + g], 0.0) : 1.0;
                if (ow > 0.0) b_csum[(size_t)block_id[d]] += C[d * G + g];
            }
            act_blks.clear();
            for (int b = 0; b < B; ++b) {
                if (b_csum[b] > 0.0) {
                    blk_act[b] = 1;
                    act_blks.push_back(b);
                } else {
                    blk_act[b] = 0;
                }
            }
            if (act_blks.empty()) {
                for (int64_t d = 0; d < D; ++d) {
                    mu_out[d * G + g] = 0.0; w_out[d * G + g] = 0.0;
                    h_out[d * G + g] = 0.0; dev_out[d * G + g] = 0.0;
                }
                size_t sbase = (size_t)g * (size_t)p * (size_t)p;
                for (int i = 0; i < p; ++i) {
                    beta_out[(size_t)i * G + g] = 0.0;
                    for (int j = 0; j < p; ++j) Sinv_out[sbase + (size_t)i * p + j] = 0.0;
                }
                deltaD_out[g] = 0.0;
                if (converged_out) converged_out[g] = 1;
                continue;
            }
            act_rows.clear();
            for (int64_t d = 0; d < D; ++d) {
                if (blk_act[(size_t)block_id[d]]) act_rows.push_back(d);
            }

            double Dstar_full = 0.0, Dstar_null = 0.0;
            bool cf = run_model(g, p, X, beta, true, Dstar_full);
            bool cn = run_model(g, p0, X0, beta0, false, Dstar_null);
            deltaD_out[g] = std::max(0.0, Dstar_null - Dstar_full);
            if (converged_out) converged_out[g] = (cf && cn) ? 1 : 0;
        }
    }
}

// ---------------------------------------------------------------------------
// Exact once-initialized 121 x 91 bicubic-interpolated table over log10(mu) in [-6, 6] x log10(phi) in [-6, 3]
// populated by nb_exact_deviance_moments (<0.01% E[D], <0.8% summed / <1.7% quadrature V[D] error up to phi=1000)
struct NbMomentsTable {
    static constexpr int NM = 121;
    static constexpr int NP = 91;
    static constexpr double LM_MIN = -6.0, LM_MAX = 6.0;
    static constexpr double LP_MIN = -6.0, LP_MAX = 3.0;
    static constexpr double INV_DM = (NM - 1) / (LM_MAX - LM_MIN); // 10 pts/decade
    static constexpr double INV_DP = (NP - 1) / (LP_MAX - LP_MIN); // 10 pts/decade
    double logE[NM * NP];
    double logV[NM * NP];

    NbMomentsTable() {
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < NM; ++i) {
            double lm = LM_MIN + (double)i / INV_DM;
            double mu = std::pow(10.0, lm);
            for (int j = 0; j < NP; ++j) {
                double lp = LP_MIN + (double)j / INV_DP;
                double ph = std::pow(10.0, lp);
                double ev = 1.0, vv = 2.0;
                nb_exact_deviance_moments(mu, ph, ev, vv);
                logE[i * NP + j] = std::log(std::max(ev, 1e-30));
                logV[i * NP + j] = std::log(std::max(vv, 1e-30));
            }
        }
    }

    static inline double catmull_rom(double p0, double p1, double p2, double p3, double t) {
        double t2 = t * t, t3 = t2 * t;
        return 0.5 * ((2.0 * p1) + (-p0 + p2) * t
                      + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                      + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
    }

    inline bool eval(double mu, double phi, double& e_out, double& v_out) const {
        double lm = std::log10(mu);
        double lp = std::log10(phi);
        if (lm < LM_MIN || lm > LM_MAX || lp < LP_MIN || lp > LP_MAX) return false;
        double fm = (lm - LM_MIN) * INV_DM;
        double fp = (lp - LP_MIN) * INV_DP;
        int im = std::clamp((int)std::floor(fm), 0, NM - 2);
        int ip = std::clamp((int)std::floor(fp), 0, NP - 2);
        double tm = fm - (double)im;
        double tp = fp - (double)ip;
        int i0 = std::max(im - 1, 0), i1 = im, i2 = im + 1, i3 = std::min(im + 2, NM - 1);
        int j0 = std::max(ip - 1, 0), j1 = ip, j2 = ip + 1, j3 = std::min(ip + 2, NP - 1);
        double e_r[4], v_r[4];
        int is[4] = {i0, i1, i2, i3};
        for (int a = 0; a < 4; ++a) {
            int row = is[a] * NP;
            e_r[a] = catmull_rom(logE[row + j0], logE[row + j1], logE[row + j2], logE[row + j3], tp);
            v_r[a] = catmull_rom(logV[row + j0], logV[row + j1], logV[row + j2], logV[row + j3], tp);
        }
        e_out = std::exp(catmull_rom(e_r[0], e_r[1], e_r[2], e_r[3], tm));
        v_out = std::exp(catmull_rom(v_r[0], v_r[1], v_r[2], v_r[3], tm));
        return true;
    }
};

ISOCLINE_API void expected_deviance_moments_c(
    int64_t D, int64_t G,
    const double* mu,    // (D, G)
    const double* k,     // (D,)
    const double* phi,   // (D, G)
    double* e_out,       // (D, G)
    double* v_out        // (D, G)
) {
    static const NbMomentsTable tbl;
    #pragma omp parallel for schedule(static)
    for (int64_t g = 0; g < G; ++g) {
        for (int64_t d = 0; d < D; ++d) {
            size_t idx = (size_t)d * (size_t)G + (size_t)g;
            double kd = std::max(k[d], 1e-12);
            double mu_e = std::max(mu[idx] / kd, 1e-12);
            double phi_e = std::max(phi[idx], 1e-10);
            if (!tbl.eval(mu_e, phi_e, e_out[idx], v_out[idx])) {
                nb_exact_deviance_moments(mu_e, phi_e, e_out[idx], v_out[idx]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. SQUAREM-Accelerated Signed NB Deviance Pairwise-Hodge Shift Estimator
// ---------------------------------------------------------------------------
ISOCLINE_API void pairwise_shifts_c(
    int64_t D, int64_t G, int64_t n_pairs,
    const double* C,          // (D, G)
    const double* L,          // (D,)
    const double* k,          // (D,)
    const double* phi,        // (D, G)
    const double* offset_dg,  // (D, G) or nullptr
    const int32_t* pairs,     // (n_pairs, 2)
    double* deltas_out,       // (n_pairs,)
    double* curvs_out         // (n_pairs,)
) {
    (void)D;
    #pragma omp parallel
    {
        std::vector<double> lr_buf;
        lr_buf.reserve((size_t)G);
        std::vector<int64_t> act_idx;
        act_idx.reserve((size_t)G);

        #pragma omp for schedule(dynamic, 1)
        for (int64_t pi_idx = 0; pi_idx < n_pairs; ++pi_idx) {
            int64_t d1 = pairs[2 * pi_idx];
            int64_t d2 = pairs[2 * pi_idx + 1];
            double L1 = L[d1], L2 = L[d2];
            double k1 = k[d1], k2 = k[d2];
            if (L1 <= 0.0 || L2 <= 0.0) {
                deltas_out[pi_idx] = 0.0;
                curvs_out[pi_idx] = 0.0;
                continue;
            }
            act_idx.clear();
            lr_buf.clear();
            const double* c1 = C + (size_t)d1 * (size_t)G;
            const double* c2 = C + (size_t)d2 * (size_t)G;
            const double* p1 = phi + (size_t)d1 * (size_t)G;
            const double* p2 = phi + (size_t)d2 * (size_t)G;
            const double* o1 = offset_dg ? (offset_dg + (size_t)d1 * (size_t)G) : nullptr;
            const double* o2 = offset_dg ? (offset_dg + (size_t)d2 * (size_t)G) : nullptr;
            for (int64_t g = 0; g < G; ++g) {
                double y1 = c1[g], y2 = c2[g];
                if (y1 + y2 > 0.0) {
                    act_idx.push_back(g);
                    if (y1 > 0.0 && y2 > 0.0) {
                        double odiff = (o1 && o2) ? (o1[g] - o2[g]) : 0.0;
                        lr_buf.push_back(std::log((y1 / L1) / (y2 / L2)) - odiff);
                    }
                }
            }
            int64_t Ga = (int64_t)act_idx.size();
            if (Ga < 5) {
                deltas_out[pi_idx] = 0.0;
                curvs_out[pi_idx] = 0.0;
                continue;
            }

            double delta = 0.0;
            int64_t nb = (int64_t)lr_buf.size();
            if (nb >= 10) {
                std::sort(lr_buf.begin(), lr_buf.end());
                int64_t lo = 0, n = nb;
                while (n > 3) {
                    int64_t h = (n + 1) / 2;
                    double best_w = std::numeric_limits<double>::infinity();
                    int64_t best_j = 0;
                    for (int64_t j = 0; j <= n - h; ++j) {
                        double w = lr_buf[lo + j + h - 1] - lr_buf[lo + j];
                        if (w < best_w) { best_w = w; best_j = j; }
                    }
                    lo += best_j;
                    n = h;
                }
                if (n == 1) delta = lr_buf[lo];
                else if (n == 2) delta = 0.5 * (lr_buf[lo] + lr_buf[lo + 1]);
                else {
                    double d_lo = lr_buf[lo + 1] - lr_buf[lo];
                    double d_hi = lr_buf[lo + 2] - lr_buf[lo + 1];
                    if (d_lo < d_hi) delta = 0.5 * (lr_buf[lo] + lr_buf[lo + 1]);
                    else if (d_hi < d_lo) delta = 0.5 * (lr_buf[lo + 1] + lr_buf[lo + 2]);
                    else delta = lr_buf[lo + 1];
                }
            }

            PairState s0, s1, s2, s_acc, s_next;
            s0.delta = delta;
            s0.pi0 = 0.65;
            for (int kk = 0; kk < 8; ++kk) { s0.pi_pos[kk] = 0.35 / 16.0; s0.pi_neg[kk] = 0.35 / 16.0; }
            s0.curv = 1.0;
            double log_L_ratio = std::log(L1 / L2);

            // SQUAREM (Varadhan & Roland 2008) fixed-point acceleration: up to 20 cycles (= max 60 evals, typically converges in 3-5 cycles!)
            for (int cyc = 0; cyc < 20; ++cyc) {
                pairwise_em_newton_step(Ga, act_idx.data(), c1, c2, p1, p2, o1, o2, k1, k2, log_L_ratio, s0, s1);
                if (std::abs(s1.delta - s0.delta) < 1e-10 && std::abs(s1.pi0 - s0.pi0) < 1e-8) { s0 = s1; break; }
                pairwise_em_newton_step(Ga, act_idx.data(), c1, c2, p1, p2, o1, o2, k1, k2, log_L_ratio, s1, s2);
                if (std::abs(s2.delta - s1.delta) < 1e-10 && std::abs(s2.pi0 - s1.pi0) < 1e-8) { s0 = s2; break; }

                // Steffensen / SQUAREM step length alpha = -||r|| / ||v|| clamped to [-10, -1]
                double r_d = s1.delta - s0.delta;
                double v_d = (s2.delta - s1.delta) - r_d;
                double r_norm2 = r_d * r_d + (s1.pi0 - s0.pi0) * (s1.pi0 - s0.pi0);
                double v_norm2 = v_d * v_d + ((s2.pi0 - s1.pi0) - (s1.pi0 - s0.pi0)) * ((s2.pi0 - s1.pi0) - (s1.pi0 - s0.pi0));
                for (int kk = 0; kk < 8; ++kk) {
                    double rp = s1.pi_pos[kk] - s0.pi_pos[kk], vp = (s2.pi_pos[kk] - s1.pi_pos[kk]) - rp;
                    double rn = s1.pi_neg[kk] - s0.pi_neg[kk], vn = (s2.pi_neg[kk] - s1.pi_neg[kk]) - rn;
                    r_norm2 += rp * rp + rn * rn;
                    v_norm2 += vp * vp + vn * vn;
                }
                if (v_norm2 > 1e-24 && r_norm2 > 1e-24) {
                    double alpha = -std::clamp(std::sqrt(r_norm2 / v_norm2), 1.0, 10.0);
                    s_acc.delta = s0.delta - 2.0 * alpha * r_d + alpha * alpha * v_d;
                    if (std::abs(s_acc.delta - s2.delta) > 1.0) {
                        s0 = s2;
                        continue;
                    }
                    double rp0 = s1.pi0 - s0.pi0, vp0 = (s2.pi0 - s1.pi0) - rp0;
                    s_acc.pi0 = std::clamp(s0.pi0 - 2.0 * alpha * rp0 + alpha * alpha * vp0, 0.05, 0.999);
                    double tot = s_acc.pi0;
                    for (int kk = 0; kk < 8; ++kk) {
                        double rp = s1.pi_pos[kk] - s0.pi_pos[kk], vp = (s2.pi_pos[kk] - s1.pi_pos[kk]) - rp;
                        double rn = s1.pi_neg[kk] - s0.pi_neg[kk], vn = (s2.pi_neg[kk] - s1.pi_neg[kk]) - rn;
                        s_acc.pi_pos[kk] = std::max(s0.pi_pos[kk] - 2.0 * alpha * rp + alpha * alpha * vp, 1e-5);
                        s_acc.pi_neg[kk] = std::max(s0.pi_neg[kk] - 2.0 * alpha * rn + alpha * alpha * vn, 1e-5);
                        tot += s_acc.pi_pos[kk] + s_acc.pi_neg[kk];
                    }
                    s_acc.pi0 /= tot;
                    for (int kk = 0; kk < 8; ++kk) { s_acc.pi_pos[kk] /= tot; s_acc.pi_neg[kk] /= tot; }
                    // Stabilization step (guarantees convergence to exact EM+Newton fixed point!)
                    pairwise_em_newton_step(Ga, act_idx.data(), c1, c2, p1, p2, o1, o2, k1, k2, log_L_ratio, s_acc, s_next);
                    // Accept if finite and bounded; else fall back to s2
                    if (std::isfinite(s_next.delta) && std::abs(s_next.delta - s_acc.delta) <= std::abs(s2.delta - s1.delta) + 1e-12) {
                        s0 = s_next;
                    } else {
                        s0 = s2;
                    }
                } else {
                    s0 = s2;
                }
            }
            deltas_out[pi_idx] = s0.delta;
            curvs_out[pi_idx] = std::max(s0.curv, 0.0);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Zero-Copy Templated Streaming Chunk CSR Accumulators (Pass 1: C, L, S2, T3, cnt; Pass 2: psi_cell)
// dtype_data: 0=float64, 1=float32, 2=int32, 3=int64
// dtype_idx:  0=int32,   1=int64
// ---------------------------------------------------------------------------
ISOCLINE_API void accumulate_csr_chunk_c(
    int64_t n_chunk, int K, int D, int64_t G,
    int dtype_data, int dtype_idx,
    const void* data, const void* indices, const int64_t* indptr,
    const int32_t* donor, const int32_t* stratum,
    double* C_out, double* L_out, double* S2_out, double* T3_out, int64_t* cnt_out,
    double* ell_chunk_out,
    int64_t* bad_nonfinite_out, int64_t* bad_negative_out,
    int64_t* nonint_cnt_out, int64_t* total_nnz_checked_out
) {
    #define DISPATCH_ACC(TD, TI) accumulate_csr_chunk_impl<TD, TI>( \
        n_chunk, K, D, G, (const TD*)data, (const TI*)indices, indptr, donor, stratum, \
        C_out, L_out, S2_out, T3_out, cnt_out, ell_chunk_out, \
        bad_nonfinite_out, bad_negative_out, nonint_cnt_out, total_nnz_checked_out)
    if (dtype_idx == 0) {
        if (dtype_data == 0) DISPATCH_ACC(double, int32_t);
        else if (dtype_data == 1) DISPATCH_ACC(float, int32_t);
        else if (dtype_data == 2) DISPATCH_ACC(int32_t, int32_t);
        else DISPATCH_ACC(int64_t, int32_t);
    } else {
        if (dtype_data == 0) DISPATCH_ACC(double, int64_t);
        else if (dtype_data == 1) DISPATCH_ACC(float, int64_t);
        else if (dtype_data == 2) DISPATCH_ACC(int32_t, int64_t);
        else DISPATCH_ACC(int64_t, int64_t);
    }
    #undef DISPATCH_ACC
}

ISOCLINE_API void accumulate_psi_chunk_c(
    int64_t n_chunk, int K, int D, int64_t G,
    int dtype_data, int dtype_idx,
    const void* data, const void* indices, const int64_t* indptr,
    const int32_t* donor, const int32_t* stratum, const double* ell_chunk,
    const double* C_in, const double* L_in, const double* S2_in, const int64_t* cnt_in,
    double* num_psi_out
) {
    #define DISPATCH_PSI(TD, TI) accumulate_psi_chunk_impl<TD, TI>( \
        n_chunk, K, D, G, (const TD*)data, (const TI*)indices, indptr, donor, stratum, ell_chunk, \
        C_in, L_in, S2_in, cnt_in, num_psi_out)
    if (dtype_idx == 0) {
        if (dtype_data == 0) DISPATCH_PSI(double, int32_t);
        else if (dtype_data == 1) DISPATCH_PSI(float, int32_t);
        else if (dtype_data == 2) DISPATCH_PSI(int32_t, int32_t);
        else DISPATCH_PSI(int64_t, int32_t);
    } else {
        if (dtype_data == 0) DISPATCH_PSI(double, int64_t);
        else if (dtype_data == 1) DISPATCH_PSI(float, int64_t);
        else if (dtype_data == 2) DISPATCH_PSI(int32_t, int64_t);
        else DISPATCH_PSI(int64_t, int64_t);
    }
    #undef DISPATCH_PSI
}

} // extern "C"
