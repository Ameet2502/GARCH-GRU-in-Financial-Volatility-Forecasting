"""
3-state Gaussian Hidden Markov Model for market-regime classification.

The model is fit with `hmmlearn` (EM / Baum-Welch), but the per-timestep
regime probabilities that get fed into the neural network as features are
NOT hmmlearn's `predict_proba` output. `predict_proba` runs the full
forward-BACKWARD algorithm, i.e. it smooths each day's state probability
using the *entire* series, including days after it -- using that as a model
input would leak future information into a feature that is supposed to
predict future volatility (look-ahead bias).

Instead we implement the plain forward algorithm ourselves (filtering only):

    alpha_hat_1(j)   propto  pi(j) * b_j(x_1)
    alpha_hat_t(j)   propto  sum_i alpha_hat_{t-1}(i) * A(i,j) * b_j(x_t)

normalized to sum to 1 at every t. alpha_hat_t(j) = P(state_t = j | x_1..x_t)
uses only information available up to and including day t -- "live"/causal
regime probabilities, safe to use as a feature at day t for a target dated
after day t.

States are ordered by ascending mean of the feature used to fit the model
(by default: realized volatility) so that state 0 = Bullish/Calm (lowest
vol), state 1 = Neutral/Transition, state 2 = Bearish/Stress (highest vol) --
a fixed, interpretable labeling instead of the arbitrary label order EM
converges to.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from scipy.special import logsumexp


REGIME_NAMES = ["Bullish/Calm", "Neutral/Transition", "Bearish/Stress"]


@dataclass
class HMMRegimeModel:
    model: "object"          # fitted hmmlearn.hmm.GaussianHMM
    order: np.ndarray        # permutation mapping raw hmmlearn state -> ordered 0/1/2
    feature_mean: np.ndarray
    feature_std: np.ndarray

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (X - self.feature_mean) / self.feature_std

    def forward_filter(self, X: np.ndarray) -> np.ndarray:
        """Causal (filtering-only) regime probabilities, shape (T, 3), for
        REGIME_NAMES-ordered states. Uses hmmlearn's private
        `_compute_log_likelihood` for the per-state Gaussian log-density
        (stable, standard idiom for building custom forward/Viterbi passes
        on top of a fitted hmmlearn model), with a from-scratch Gaussian
        fallback if that method is unavailable in a future hmmlearn version.
        """
        Xs = self._standardize(np.asarray(X, dtype=np.float64))
        m = self.model
        try:
            logB = m._compute_log_likelihood(Xs)          # (T, K), raw hmmlearn state order
        except AttributeError:
            logB = _gaussian_log_likelihood(Xs, m.means_, m.covars_, m.covariance_type)

        logA = np.log(np.clip(m.transmat_, 1e-300, 1.0))    # (K,K) raw order
        log_pi = np.log(np.clip(m.startprob_, 1e-300, 1.0))  # (K,) raw order

        T, K = logB.shape
        log_alpha = np.empty((T, K))
        log_alpha[0] = log_pi + logB[0]
        log_alpha[0] -= logsumexp(log_alpha[0])
        for t in range(1, T):
            # log_alpha[t,j] = logsumexp_i(log_alpha[t-1,i] + logA[i,j]) + logB[t,j]
            prev = log_alpha[t - 1][:, None] + logA               # (K,K)
            log_alpha[t] = logsumexp(prev, axis=0) + logB[t]
            log_alpha[t] -= logsumexp(log_alpha[t])

        alpha = np.exp(log_alpha)                                 # (T, K) raw order
        return alpha[:, self.order]                                # reorder -> Calm/Neutral/Stress

    def decode_causal(self, X: np.ndarray) -> np.ndarray:
        """Hard regime label (argmax of the causal filtered probability) per
        timestep, 0/1/2 in REGIME_NAMES order."""
        return self.forward_filter(X).argmax(axis=1)


def _gaussian_log_likelihood(X, means, covars, covariance_type):
    T, D = X.shape
    K = means.shape[0]
    out = np.empty((T, K))
    for k in range(K):
        mean = means[k]
        if covariance_type == "diag":
            var = covars[k]
            cov = np.diag(var)
        elif covariance_type == "full":
            cov = covars[k]
        else:
            cov = covars[k] * np.eye(D)
        diff = X - mean
        prec = np.linalg.inv(cov)
        sign, logdet = np.linalg.slogdet(cov)
        maha = np.einsum("ti,ij,tj->t", diff, prec, diff)
        out[:, k] = -0.5 * (D * np.log(2 * np.pi) + logdet + maha)
    return out


def fit_hmm_regimes(feature: np.ndarray, n_states: int = 3, n_iter: int = 200,
                     random_state: int = 0, covariance_type: str = "diag") -> HMMRegimeModel:
    """Fit a Gaussian HMM to a 1-D (or multi-column) feature array (e.g. a
    realized-volatility series, or [return, realized_vol] jointly) and return
    an HMMRegimeModel with states permuted into REGIME_NAMES order (ranked by
    the mean of the FIRST feature column, ascending -> Calm/Neutral/Stress)."""
    from hmmlearn import hmm

    X = np.asarray(feature, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = (X - mu) / sd

    model = hmm.GaussianHMM(n_components=n_states, covariance_type=covariance_type,
                             n_iter=n_iter, random_state=random_state, tol=1e-4)
    model.fit(Xs)

    # order raw states by ascending mean of feature column 0 (vol proxy)
    order = np.argsort(model.means_[:, 0])
    return HMMRegimeModel(model=model, order=order, feature_mean=mu, feature_std=sd)
