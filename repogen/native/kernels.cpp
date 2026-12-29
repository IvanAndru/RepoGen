// Native kernels for RepoGen's two hot loops, loaded by repogen/native/__init__.py.
// Build with `python -m repogen.native`.
//
// clump_many     : LD clumping of many genes in-process (one PLINK run per gene otherwise)
// spearman_many  : Spearman, XSum and top genes for every drug x tissue pair
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace {

// One variant as three bit planes: carries 2, 1 or 0 copies (missing = none).
struct Geno { std::vector<uint64_t> h2, h1, h0; };

// PLINK .bed 2-bit codes: 00 hom A1, 01 missing, 10 het, 11 hom A2
inline void unpack(const uint8_t* row, int ns, int words, Geno& g) {
    g.h2.assign(words, 0); g.h1.assign(words, 0); g.h0.assign(words, 0);
    for (int i = 0; i < ns; ++i) {
        const int c = (row[i >> 2] >> ((i & 3) << 1)) & 3;
        const uint64_t bit = uint64_t(1) << (i & 63);
        if (c == 0) g.h2[i >> 6] |= bit;
        else if (c == 2) g.h1[i >> 6] |= bit;
        else if (c == 3) g.h0[i >> 6] |= bit;
    }
}

inline int both(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
    int n = 0;
    for (size_t i = 0; i < a.size(); ++i) n += __builtin_popcountll(a[i] & b[i]);
    return n;
}

// Real roots of x^3 + a x^2 + b x + c, ascending.
inline int cubic(double a, double b, double c, double* r) {
    const double q = (a * a - 3 * b) / 9, u = (2 * a * a * a - 9 * a * b + 27 * c) / 54;
    if (u * u < q * q * q) {
        const double th = std::acos(std::max(-1.0, std::min(1.0, u / std::sqrt(q * q * q))));
        const double m = -2 * std::sqrt(q);
        r[0] = m * std::cos(th / 3) - a / 3;
        r[1] = m * std::cos((th + 2 * M_PI) / 3) - a / 3;
        r[2] = m * std::cos((th - 2 * M_PI) / 3) - a / 3;
        std::sort(r, r + 3);
        return 3;
    }
    const double A = -std::copysign(std::cbrt(std::fabs(u) + std::sqrt(std::max(0.0, u * u - q * q * q))), u);
    const double B = A == 0 ? 0 : q / A;
    r[0] = A + B - a / 3;
    if (std::fabs(A - B) > 1e-12 * std::fabs(A + B)) return 1;
    r[1] = -0.5 * (A + B) - a / 3;                 // double root
    if (r[1] < r[0]) std::swap(r[0], r[1]);
    return 2;
}

// r^2 between two variants from maximum-likelihood haplotype frequencies, the
// definition PLINK 1.9 --clump uses (not the genotype correlation). Only
// double heterozygotes have unknown phase; x is the share of haplotypes they
// add to 11 and 22, a root of a cubic, chosen by likelihood.
inline double r2(const Geno& a, const Geno& b) {
    const int n22 = both(a.h2, b.h2), n21 = both(a.h2, b.h1), n20 = both(a.h2, b.h0);
    const int n12 = both(a.h1, b.h2), n11 = both(a.h1, b.h1), n10 = both(a.h1, b.h0);
    const int n02 = both(a.h0, b.h2), n01 = both(a.h0, b.h1), n00 = both(a.h0, b.h0);
    const double tot = 2.0 * (n22 + n21 + n20 + n12 + n11 + n10 + n02 + n01 + n00);
    if (tot == 0) return std::numeric_limits<double>::quiet_NaN();
    const double k11 = 2 * n22 + n21 + n12, k12 = 2 * n20 + n21 + n10;
    const double k21 = 2 * n02 + n01 + n12, k22 = 2 * n00 + n01 + n10;
    const double f11 = k11 / tot, f12 = k12 / tot, f21 = k21 / tot, f22 = k22 / tot, h = n11 / tot;
    const double p1 = f11 + f12 + h, p2 = f21 + f22 + h, q1 = f11 + f21 + h, q2 = f12 + f22 + h;
    if (p1 <= 0 || p2 <= 0 || q1 <= 0 || q2 <= 0) return std::numeric_limits<double>::quiet_NaN();
    double x = 0;
    if (n11) {
        double s[5]; int m = 0; const double eps = 1e-10;
        if (f11 * f22 != 0 || f12 * f21 != 0) {
            double r[3];
            const int nr = cubic(0.5 * (f11 + f22 - f12 - f21 - 3 * h),
                                 0.5 * (f11 * f22 + f12 * f21 + h * (f12 + f21 - f11 - f22 + h)),
                                 -0.5 * h * f11 * f22, r);
            for (int i = 0; i < nr; ++i)
                if (r[i] > -eps && r[i] < h + eps) s[m++] = std::min(std::max(r[i], 0.0), h);
            if (!m) { s[m++] = 0; s[m++] = h; }
        } else {
            s[m++] = 0;
            if (f22 + eps < h + f21 && f21 + eps < h + f22) s[m++] = 0.5 * (h + f21 - f22);
            s[m++] = h;
        }
        auto lnl = [&](double v) {
            const double a1 = f11 + v, d1 = f22 + v, b1 = f12 + h - v, c1 = f21 + h - v;
            auto t = [](double k, double f) { return k > 0 ? k * std::log(f) : 0.0; };
            return t(f11, a1) + t(f22, d1) + t(f12, b1) + t(f21, c1) + t(h, a1 * d1 + b1 * c1);
        };
        x = s[0];
        if (m > 1) {
            double best = lnl(s[0]);
            for (int i = 1; i < m; ++i) { const double l = lnl(s[i]); if (l > best) { best = l; x = s[i]; } }
        }
    }
    const double D = f11 + x - p1 * q1;
    return D * D / (p1 * p2 * q1 * q2);
}

}  // namespace

extern "C" {

// SNPs of gene g are rows off[g]..off[g+1], strongest first. var_idx is the
// variant's row in the .bed (or -1 when the panel lacks it). keep[i] = 1 for
// index SNPs, exactly PLINK's greedy --clump.
void clump_many(const uint8_t* bed, int64_t bytes_per_var, int32_t ns,
                const int64_t* off, int32_t n_genes, const int64_t* var_idx,
                const int32_t* bp, double r2_thr, int32_t bp_radius,
                uint8_t* keep, int32_t threads) {
    const int words = (ns + 63) / 64;
    #pragma omp parallel num_threads(threads)
    {
        std::vector<Geno> gs;
        std::vector<int64_t> rows;
        std::vector<uint8_t> done;
        #pragma omp for schedule(dynamic, 8)
        for (int32_t g = 0; g < n_genes; ++g) {
            rows.clear();
            for (int64_t i = off[g]; i < off[g + 1]; ++i) {
                keep[i] = 0;
                if (var_idx[i] >= 0) rows.push_back(i);
            }
            const size_t k = rows.size();
            if (!k) continue;
            if (gs.size() < k) gs.resize(k);
            for (size_t j = 0; j < k; ++j) unpack(bed + var_idx[rows[j]] * bytes_per_var, ns, words, gs[j]);
            done.assign(k, 0);
            for (size_t a = 0; a < k; ++a) {
                if (done[a]) continue;
                keep[rows[a]] = 1;
                for (size_t b = a + 1; b < k; ++b) {
                    if (done[b]) continue;
                    if (std::abs(bp[rows[a]] - bp[rows[b]]) > bp_radius) continue;
                    if (r2(gs[a], gs[b]) > r2_thr) done[b] = 1;
                }
            }
        }
    }
}

// drug: nd x ng, dis/mask: nt x ng (columns = genes in ascending ID order).
// Each drug is sorted once; every tissue then ranks its gene subset with a
// linear walk over that order instead of sorting again.
void spearman_many(const double* drug, int32_t nd, int32_t ng,
                   const double* dis, const uint8_t* mask, int32_t nt,
                   int32_t topn, int32_t ntop, double* rho, double* xsum,
                   uint8_t* tie, int32_t* top, int32_t threads) {
    std::vector<double> u(size_t(nt) * ng, 0.0);   // centred, unit-norm disease ranks
    std::vector<int32_t> cnt(nt, 0);
    #pragma omp parallel for num_threads(threads)
    for (int32_t t = 0; t < nt; ++t) {
        std::vector<int32_t> o;
        for (int32_t g = 0; g < ng; ++g) if (mask[size_t(t) * ng + g]) o.push_back(g);
        const double* d = dis + size_t(t) * ng;
        std::sort(o.begin(), o.end(), [&](int a, int b) { return d[a] < d[b]; });
        const int n = int(o.size());
        cnt[t] = n;
        const double mean = 0.5 * (n + 1);
        double ss = 0;
        for (int i = 0; i < n;) {
            int j = i;
            while (j + 1 < n && d[o[j + 1]] == d[o[i]]) ++j;
            const double r = 0.5 * (i + j) + 1 - mean;
            for (int q = i; q <= j; ++q) { u[size_t(t) * ng + o[q]] = r; ss += r * r; }
            i = j + 1;
        }
        const double inv = 1.0 / std::sqrt(ss);
        for (int32_t g = 0; g < ng; ++g) u[size_t(t) * ng + g] *= inv;
    }

    #pragma omp parallel num_threads(threads)
    {
        std::vector<int32_t> ord(ng), aord(ng), sub(ng);
        #pragma omp for schedule(dynamic, 8)
        for (int32_t k = 0; k < nd; ++k) {
            const double* z = drug + size_t(k) * ng;
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return z[a] < z[b]; });
            std::iota(aord.begin(), aord.end(), 0);
            std::sort(aord.begin(), aord.end(),
                      [&](int a, int b) { return std::fabs(z[a]) > std::fabs(z[b]); });
            for (int32_t t = 0; t < nt; ++t) {
                const uint8_t* mk = mask + size_t(t) * ng;
                const double* d = dis + size_t(t) * ng;
                const double* ut = &u[size_t(t) * ng];
                const size_t out = size_t(t) * nd + k;
                int n = 0;
                for (int i = 0; i < ng; ++i) { sub[n] = ord[i]; n += mk[ord[i]]; }
                const double mean = 0.5 * (n + 1);
                double ss = 0, dot = 0;
                for (int i = 0; i < n;) {
                    int j = i;
                    while (j + 1 < n && z[sub[j + 1]] == z[sub[i]]) ++j;
                    const double r = 0.5 * (i + j) + 1 - mean;
                    for (int q = i; q <= j; ++q) dot += r * ut[sub[q]];
                    ss += r * r * (j - i + 1);
                    i = j + 1;
                }
                rho[out] = dot / std::sqrt(ss);

                // XSum over the topn largest |drug z|; tie=1 when the cut falls
                // inside a tie, so the caller can defer to the reference code.
                tie[out] = 0;
                if (n >= topn) {
                    double s = 0, last = 0; int got = 0, i = 0;
                    for (; i < ng && got < topn; ++i) {
                        const int g = aord[i];
                        if (!mk[g]) continue;
                        s += z[g] > 0 ? d[g] : (z[g] < 0 ? -d[g] : 0.0);
                        last = std::fabs(z[g]); ++got;
                    }
                    for (; i < ng; ++i) if (mk[aord[i]]) { tie[out] = std::fabs(z[aord[i]]) == last; break; }
                    xsum[out] = s;
                } else xsum[out] = std::numeric_limits<double>::quiet_NaN();

                // ntop genes by |disease z * drug z|, first gene wins a tie
                int32_t* tp = top + out * ntop;
                double best[64]; int m = 0;
                for (int g = 0; g < ng; ++g) {
                    if (!mk[g]) continue;
                    const double v = std::fabs(d[g] * z[g]);
                    if (m == ntop && !(v > best[m - 1])) continue;
                    int p = m < ntop ? m++ : m - 1;
                    while (p > 0 && v > best[p - 1]) { best[p] = best[p - 1]; tp[p] = tp[p - 1]; --p; }
                    best[p] = v; tp[p] = g;
                }
                for (int p = m; p < ntop; ++p) tp[p] = -1;
            }
        }
    }
}

}  // extern "C"
