"""Training-only spectral/band selection with parent-safe noise augmentation."""

from itertools import product
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import detrend, savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_regression, mutual_info_regression
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from src.nutrition import regression, shuffled_group_folds, FoodSpectralTransform
from src.scientific_pipeline import metrics
from src.robustness import corrupt, spectral_scale


def snv(X):
    return (X - X.mean(1, keepdims=True)) / np.maximum(X.std(1, keepdims=True), 1e-12)


class ExtendedPreprocessing(TransformerMixin, BaseEstimator):
    def __init__(self, method="emsc2"):
        self.method = method

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.reference_ = X.mean(0).copy()
        self.n_fit_samples_ = len(X)
        x = np.linspace(-1, 1, X.shape[1])
        self.design_ = np.column_stack([self.reference_, np.ones_like(x), x, x * x])
        self.inverse_ = np.linalg.pinv(self.design_)
        if self.method.startswith("pca"):
            self.pca_ = PCA(
                n_components=int(self.method.split("_")[0][3:]), svd_solver="full"
            ).fit(X)
        return self

    def transform(self, X):
        X = np.asarray(X, float).copy()
        m = self.method
        if m.startswith("pca"):
            X = self.pca_.inverse_transform(self.pca_.transform(X))
            if m.endswith("snv"):
                return snv(X)
            if m.endswith("first"):
                return savgol_filter(X, 21, 3, deriv=1, axis=1)
            if m.endswith("msc"):
                transform = FoodSpectralTransform("msc")
                transform.reference_ = self.pca_.inverse_transform(
                    self.pca_.transform(self.reference_[None])
                )[0]
                return transform.transform(X)
            return X
        if m.startswith("emsc2"):
            # Fit each spectrum against a training mean plus constant/linear/quadratic baseline.
            coef = X @ self.inverse_.T
            slope = coef[:, :1]
            slope = np.where(np.abs(slope) < 1e-10, 1.0, slope)
            X = (X - coef[:, 1:] @ self.design_[:, 1:].T) / slope
            return savgol_filter(X, 21, 3, axis=1) if m.endswith("smooth") else X
        if m == "detrend_snv":
            return snv(savgol_filter(detrend(X, axis=1), 31, 3, axis=1))
        if m == "gaussian_snv":
            return snv(gaussian_filter1d(X, 3.0, axis=1, mode="reflect"))
        if m == "median_sg_snv":
            return snv(
                savgol_filter(
                    median_filter(X, size=(1, 5), mode="reflect"), 21, 3, axis=1
                )
            )
        raise ValueError(m)


class BandSelector(TransformerMixin, BaseEstimator):
    def __init__(self, method="all"):
        self.method = method

    def fit(self, X, y):
        p = X.shape[1]
        self.n_fit_samples_ = len(X)
        self.scores_ = np.nan_to_num(f_regression(X, y)[0], nan=0, posinf=0)
        m = self.method
        if m == "all":
            chosen = np.arange(p)
        elif m.startswith("f"):
            chosen = np.argsort(self.scores_, kind="stable")[-int(m[1:]) :]
        elif m == "mi20":
            self.scores_ = mutual_info_regression(X, y, random_state=2026)
            chosen = np.argsort(self.scores_, kind="stable")[-20:]
        elif m == "vip20":
            z = StandardScaler().fit_transform(X)
            pls = PLSRegression(n_components=min(8, p, len(X) - 1), scale=False).fit(
                z, StandardScaler().fit_transform(np.asarray(y).reshape(-1, 1))
            )
            T, W, Q = pls.x_scores_, pls.x_weights_, pls.y_loadings_
            strength = np.sum(T * T, axis=0) * np.sum(Q * Q, axis=0)
            self.scores_ = np.sqrt(
                p
                * ((W * W) / np.maximum(np.sum(W * W, axis=0), 1e-12) @ strength)
                / max(np.sum(strength), 1e-12)
            )
            chosen = np.argsort(self.scores_, kind="stable")[-20:]
        elif m == "interval28":
            intervals = [np.arange(i, min(i + 7, p)) for i in range(0, p, 7)]
            best = np.argsort(
                [self.scores_[a].mean() for a in intervals], kind="stable"
            )[-4:]
            chosen = np.concatenate([intervals[i] for i in best])
        elif m == "spaced20":
            chosen = []
            for i in np.argsort(-self.scores_, kind="stable"):
                if all(abs(int(i) - j) >= 4 for j in chosen):
                    chosen.append(int(i))
                if len(chosen) == 20:
                    break
        else:
            raise ValueError(m)
        self.indices_ = np.sort(chosen).astype(int)
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.indices_]


def augment(X, y, ids, count, seed, cfg):
    """Copies are generated only from the supplied measured training parents."""
    rng = np.random.default_rng(seed)
    parents = rng.integers(len(X), size=count)
    Z = X[parents].copy()
    fractions = np.resize(cfg["augmentation_fractions"], count)
    rng.shuffle(fractions)
    scale = spectral_scale(X)
    for fraction in cfg["augmentation_fractions"]:
        keep = fractions == fraction
        if keep.any():
            Z[keep] = corrupt(
                Z[keep],
                scale,
                fraction,
                seed + int(fraction * 1e6),
                cfg["baseline_fraction"],
            )
    return np.vstack([X, Z]), np.r_[y, y[parents]], np.asarray(ids)[parents], fractions


class SelectedNoiseModel:
    def __init__(self, spec, cfg):
        self.spec, self.cfg = spec, cfg

    def fit(self, X, y, ids, count=0, seed=11):
        self.preprocessing_ = ExtendedPreprocessing(self.spec["preprocessing"]).fit(X)
        A = self.preprocessing_.transform(X)
        self.selector_ = BandSelector(self.spec["bands"]).fit(A, y)
        self.scaler_ = StandardScaler().fit(self.selector_.transform(A))
        xx, yy, self.parent_ids_, self.fractions_ = augment(
            X, y, ids, count, seed, self.cfg
        )
        Z = self.scaler_.transform(
            self.selector_.transform(self.preprocessing_.transform(xx))
        )
        self.model_ = TransformedTargetRegressor(
            regressor=regression(self.spec["model"], self.spec["params"]),
            transformer=StandardScaler(),
        ).fit(Z, yy)
        self.fit_ids_ = np.asarray(ids).copy()
        return self

    def predict(self, X):
        A = self.scaler_.transform(
            self.selector_.transform(self.preprocessing_.transform(X))
        )
        return self.model_.predict(A).ravel()


def select(X, y, ids, cfg):
    """Every reference, denoiser and supervised band score is fitted within its fold."""
    folds = shuffled_group_folds(ids, cfg["seed"], cfg["folds"])
    cache = {}
    for fold, (a, b) in enumerate(folds):
        scale = spectral_scale(X[a])
        challenges = [
            corrupt(X[b], scale, f, cfg["seed"] + fold, cfg["baseline_fraction"])
            for f in cfg["noise_fractions"]
        ]
        for prep in cfg["preprocessing"]:
            pre = ExtendedPreprocessing(prep).fit(X[a])
            A = pre.transform(X[a])
            augmented = [
                augment(X[a], y[a], ids[a], round(len(a) * r), cfg["seed"] + fold, cfg)[
                    :2
                ]
                for r in cfg["selection_ratios"]
            ]
            transformed = [(pre.transform(xx), yy) for xx, yy in augmented]
            B = [pre.transform(z) for z in challenges]
            for band in cfg["bands"]:
                sel = BandSelector(band).fit(A, y[a])
                scaler = StandardScaler().fit(sel.transform(A))
                cache[(fold, prep, band)] = (
                    [(scaler.transform(sel.transform(z)), yy) for z, yy in transformed],
                    [scaler.transform(sel.transform(z)) for z in B],
                )
    board = []
    for prep, band, model in product(cfg["preprocessing"], cfg["bands"], cfg["models"]):
        squared, clean = [], []
        for fold, (a, b) in enumerate(folds):
            trains, challenges = cache[(fold, prep, band)]
            for A, yy in trains:
                reg = TransformedTargetRegressor(
                    regressor=regression(model["model"], model["params"]),
                    transformer=StandardScaler(),
                ).fit(A, yy)
                for i, z in enumerate(challenges):
                    err = (reg.predict(z).ravel() - y[b]) ** 2
                    squared.extend(err)
                    if i == 0:
                        clean.extend(err)
        board.append(
            dict(
                preprocessing=prep,
                bands=band,
                **model,
                robust_CV_MSE=float(np.mean(squared)),
                clean_CV_RMSE=float(np.sqrt(np.mean(clean)))
            )
        )
    best_clean = min(r["clean_CV_RMSE"] for r in board)
    eligible = [
        r
        for r in board
        if r["clean_CV_RMSE"] <= cfg["clean_RMSE_guard_factor"] * best_clean
    ]
    winner = min(eligible, key=lambda r: r["robust_CV_MSE"])
    membership = [
        {"fit_ids": ids[a].tolist(), "validation_ids": ids[b].tolist()}
        for a, b in folds
    ]
    return winner, board, membership
