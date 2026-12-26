"""A from-scratch sparse jump model (SJM) for regime identification.

Jump models (Bemporad et al.; Nystrup et al.) segment a multivariate time
series into a small number of persistent states by minimising, over state
sequences ``s_1..s_T`` and state centroids ``c_1..c_K``::

    sum_t  loss(x_t, c_{s_t})  +  lambda * #{t : s_t != s_{t-1}}

The jump penalty ``lambda`` prices every regime switch, which is what makes
the fitted states persistent rather than flickering with the noise.

The *sparse* jump model of Shu, Mulvey & Nie adds a second penalty that
shrinks the contribution of individual features towards zero, so the regime
identification concentrates on the subset of features that actually separate
the states (e.g. market volatility and momentum, rather than every factor
equally).  Here the sparsity is implemented as a per-feature weight updated
by soft-thresholding each feature's between-state separation, in the spirit
of Witten & Tibshirani's sparse clustering and the SJM feature-weighting
step.

Optimisation alternates between three closed-form / exact steps:

1. **Centroids** -- given a state sequence, each centroid is the mean of its
   assigned observations.
2. **Feature weights** -- given centroids, soft-threshold between-state
   separation per feature and renormalise (sparsity controlled by ``gamma``).
3. **State sequence** -- given centroids and weights, the optimal sequence is
   found *exactly* by dynamic programming (a Viterbi-style recursion) over
   the weighted fit loss plus the jump penalty.

State labels are ordered so that state ``K-1`` is the "riskiest" (largest
weighted centroid magnitude in standardised space); with ``K = 2``,
0 = calm and 1 = crisis.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


class SparseJumpModel:
    """Sparse jump model for persistent regime segmentation.

    Parameters
    ----------
    n_states : number of regimes K.
    jump_penalty : lambda, cost charged per regime switch.  Larger values
        give fewer, longer regimes.  The default suits a feature matrix
        whose per-period weighted distances are of order 1 (see
        :func:`factor_regime.data.regime_features`).
    sparsity : gamma, soft-threshold on per-feature between-state
        separation, expressed as a multiple of the *mean* separation
        across features.  ``0`` keeps all features equally weighted;
        larger values concentrate weight on fewer features.
    max_iter : maximum alternating-optimisation iterations.
    random_state : seed for the k-means initialisation.
    """

    def __init__(
        self,
        n_states: int = 2,
        jump_penalty: float = 10.0,
        sparsity: float = 0.5,
        max_iter: int = 100,
        random_state: int = 0,
    ):
        self.n_states = n_states
        self.jump_penalty = jump_penalty
        self.sparsity = sparsity
        self.max_iter = max_iter
        self.random_state = random_state

    # ------------------------------------------------------------------ #
    # internal steps
    # ------------------------------------------------------------------ #
    def _segment(self, X: np.ndarray, centroids: np.ndarray,
                 weights: np.ndarray) -> np.ndarray:
        """Exact optimal state sequence via dynamic programming.

        V[t, k] = weighted distance of x_t to centroid k
                  + min_j ( V[t-1, j] + lambda * [j != k] )
        """
        T, K = X.shape[0], self.n_states
        # Weighted squared distances: (T, K)
        dist = ((X[:, None, :] - centroids[None, :, :]) ** 2 * weights).sum(axis=2)
        V = np.empty((T, K))
        back = np.zeros((T, K), dtype=int)
        V[0] = dist[0]
        penalty = self.jump_penalty * (1.0 - np.eye(K))
        for t in range(1, T):
            trans = V[t - 1][:, None] + penalty          # (K_from, K_to)
            back[t] = np.argmin(trans, axis=0)
            V[t] = dist[t] + trans[back[t], np.arange(K)]
        labels = np.empty(T, dtype=int)
        labels[-1] = int(np.argmin(V[-1]))
        for t in range(T - 2, -1, -1):
            labels[t] = back[t + 1, labels[t + 1]]
        return labels

    def _update_centroids(self, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
        centroids = np.zeros((self.n_states, X.shape[1]))
        for k in range(self.n_states):
            members = X[labels == k]
            if len(members) == 0:  # re-seed an empty state at the worst-fit point
                resid = ((X - centroids[labels]) ** 2).sum(axis=1)
                centroids[k] = X[int(np.argmax(resid))]
            else:
                centroids[k] = members.mean(axis=0)
        return centroids

    def _update_weights(self, X: np.ndarray, labels: np.ndarray,
                        centroids: np.ndarray) -> np.ndarray:
        """Soft-threshold per-feature between-state separation."""
        grand_mean = X.mean(axis=0)
        separation = np.zeros(X.shape[1])
        for k in range(self.n_states):
            n_k = max(int((labels == k).sum()), 1)
            separation += n_k * (centroids[k] - grand_mean) ** 2
        separation /= X.shape[0]
        shrunk = np.maximum(separation - self.sparsity * separation.mean(), 0.0)
        if shrunk.sum() == 0:  # threshold killed everything: fall back to uniform
            return np.full(X.shape[1], 1.0 / X.shape[1])
        return shrunk / shrunk.sum()

    def _order_states(self, labels: np.ndarray, centroids: np.ndarray,
                      weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Relabel states so higher labels are 'riskier' (larger weighted
        centroid magnitude in standardised space)."""
        risk = np.sqrt((centroids ** 2 * weights).sum(axis=1))
        order = np.argsort(risk)                       # ascending risk
        remap = np.empty(self.n_states, dtype=int)
        remap[order] = np.arange(self.n_states)
        return remap[labels], centroids[order]

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray) -> "SparseJumpModel":
        """Fit the SJM to a (T, d) feature matrix (e.g. factor returns)."""
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        Z = (X - self.mean_) / self.scale_

        init = KMeans(n_clusters=self.n_states, n_init=10,
                      random_state=self.random_state).fit_predict(Z)
        labels = init
        weights = np.full(Z.shape[1], 1.0 / Z.shape[1])
        centroids = self._update_centroids(Z, labels)

        for _ in range(self.max_iter):
            weights = self._update_weights(Z, labels, centroids)
            new_labels = self._segment(Z, centroids, weights)
            if np.array_equal(new_labels, labels):
                labels = new_labels
                break
            labels = new_labels
            centroids = self._update_centroids(Z, labels)

        labels, centroids = self._order_states(labels, centroids, weights)
        self.labels_ = labels
        self.centroids_ = centroids
        self.feature_weights_ = weights
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Segment a new series with the fitted centroids and weights.

        Note the fitted state sequence for the training sample is available
        as ``labels_``; ``predict`` re-runs the dynamic program on whatever
        series is supplied, which is what a walk-forward evaluation uses on
        an expanding history window.
        """
        X = np.asarray(X, dtype=float)
        Z = (X - self.mean_) / self.scale_
        return self._segment(Z, self.centroids_, self.feature_weights_)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_
