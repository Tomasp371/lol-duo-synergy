// Joint log posterior and gradient for four-dimensional Bayesian drafts.
// One game likelihood, ten champions. Compiled locally by bayes.py.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr int D = 4;
constexpr int K = D * D;
double logistic(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// Parameter layout: side, three scale parameters, n strengths, n x D
// embeddings, D x D interaction matrix. All have standard normal priors.
template<bool gradient>
double evaluate(int n, int games, const int *picks, const double *target,
                const double *weight, const double *q, double *grad) {
    const double *strength = q + 4;
    const double *e = strength + n;
    const double *a = e + n * D;
    double *gs = grad + 4, *ge = gs + n, *ga = ge + n * D;
    const double beta = 0.2 * logistic(0.65 * q[1]);
    const double ally = 0.014 * logistic(q[2]);
    const double counter = 0.014 * logistic(q[3]);
    double w[K], gw[K] = {};
    for (int j = 0; j < K; ++j) {
        const double rev = a[(j % D) * D + j / D];
        w[j] = 0.5 * (ally * (a[j] + rev) + counter * (a[j] - rev));
    }
    // Combining the symmetric and skew scores gives
    // .5 (blue - red)' W (blue + red), minus the signed self terms.
    std::vector<double> linear(n), dl(n, 0.);
    for (int i = 0; i < n; ++i) {
        double self = 0.;
        for (int j = 0; j < D; ++j)
            for (int k = 0; k < D; ++k)
                self += e[i*D+j] * w[j*D+k] * e[i*D+k];
        linear[i] = beta * strength[i] - 0.5 * self;
    }
    double logp = 0.;
    for (int i = 0; i < 4 + n * (D + 1) + K; ++i) {
        logp -= 0.5 * q[i] * q[i];
        if (gradient) grad[i] = -q[i];
    }
    for (int row = 0; row < games; ++row) {
        const int *idx = picks + row * 10;
        double eta = 0.5 * q[0];
        double diff[D] = {}, total[D] = {};
        for (int i = 0; i < 5; ++i) {
            const int b = idx[i], r = idx[i+5];
            eta += linear[b] - linear[r];
            for (int j = 0; j < D; ++j) {
                diff[j] += e[b*D+j] - e[r*D+j];
                total[j] += e[b*D+j] + e[r*D+j];
            }
        }
        double v[D] = {}, u[D] = {};
        for (int j = 0; j < D; ++j) {
            for (int k = 0; k < D; ++k) {
                v[j] += w[j*D+k] * total[k];
                if (gradient) u[k] += w[j*D+k] * diff[j];
            }
            eta += 0.5 * diff[j] * v[j];
        }
        if (!gradient) {
            const double z = target[row] ? -eta : eta;
            logp -= weight[row] * (std::max(z, 0.) + std::log1p(std::exp(-std::abs(z))));
            continue;
        }
        const double residual = weight[row] * (target[row] - logistic(eta));
        grad[0] += 0.5 * residual;
        for (int j = 0; j < D; ++j) {
            for (int k = 0; k < D; ++k)
                gw[j*D+k] += 0.5 * residual * diff[j] * total[k];
            v[j] *= 0.5 * residual;
            u[j] *= 0.5 * residual;
        }
        for (int i = 0; i < 5; ++i) {
            const int b = idx[i], r = idx[i+5];
            dl[b] += residual;
            dl[r] -= residual;
            for (int j = 0; j < D; ++j) {
                ge[b*D+j] += u[j] + v[j];
                ge[r*D+j] += u[j] - v[j];
            }
        }
    }
    if (!gradient) return logp;
    for (int i = 0; i < n; ++i) {
        gs[i] += beta * dl[i];
        grad[1] += 0.65 * beta * (1. - beta / 0.2) * strength[i] * dl[i];
        for (int j = 0; j < D; ++j) {
            for (int k = 0; k < D; ++k) {
                gw[j*D+k] -= 0.5 * dl[i] * e[i*D+j] * e[i*D+k];
                ge[i*D+j] -= 0.5 * dl[i] * (w[j*D+k] + w[k*D+j]) * e[i*D+k];
            }
        }
    }
    for (int j = 0; j < K; ++j) {
        double rev = gw[(j % D) * D + j / D];
        double s = 0.5 * ally * (gw[j] + rev);
        double c = 0.5 * counter * (gw[j] - rev);
        ga[j] += s + c;
        grad[2] += s * a[j] * (1. - ally / 0.014);
        grad[3] += c * a[j] * (1. - counter / 0.014);
    }
    return logp;
}
}  // namespace

extern "C" double posterior(int n, int games, const int *picks, const double *target,
                            const double *weight, const double *q, double *grad, int derivative) {
    if (derivative) return evaluate<true>(n, games, picks, target, weight, q, grad);
    return evaluate<false>(n, games, picks, target, weight, q, grad);
}
