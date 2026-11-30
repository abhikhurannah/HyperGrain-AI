"""Paired-data piecewise direct standardization on an identical wavelength grid."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.base import BaseEstimator, TransformerMixin


class PiecewiseDirectStandardization(BaseEstimator, TransformerMixin):
    def __init__(self, window=7, alpha=0.01):
        self.window = window
        self.alpha = alpha

    def _windows(self, X):
        if self.window % 2 != 1:
            raise ValueError("Transfer window must be odd")
        h = self.window // 2
        return sliding_window_view(
            np.pad(np.asarray(X, float), ((0, 0), (h, h)), mode="edge"),
            self.window,
            axis=1,
        )

    def fit(self, X, y):
        # y is paired MASTER-INSTRUMENT SPECTRA, not chemical reference targets.
        X = np.asarray(X, float)
        Y = np.asarray(y, float)
        if X.shape != Y.shape:
            raise ValueError(
                "Transfer requires paired spectra on exactly the same measured grid"
            )
        A = self._windows(X)
        self.source_mean_ = A.mean(0)
        self.source_scale_ = np.maximum(A.std(0), 1e-12)
        A = (A - self.source_mean_) / self.source_scale_
        self.master_mean_ = Y.mean(0)
        centered = Y - self.master_mean_
        lhs = (
            np.einsum("njk,njl->jkl", A, A)
            + self.alpha * np.eye(self.window)[None, :, :]
        )
        rhs = np.einsum("njk,nj->jk", A, centered)
        self.coefficients_ = np.linalg.solve(lhs, rhs[..., None])[..., 0]
        self.n_fit_samples_ = len(X)
        return self

    def transform(self, X):
        if not hasattr(self, "coefficients_"):
            raise RuntimeError("Fit paired calibration spectra first")
        A = (self._windows(X) - self.source_mean_) / self.source_scale_
        return np.einsum("njk,jk->nj", A, self.coefficients_) + self.master_mean_
