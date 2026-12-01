import numpy as np
import pytest
from src.band_noise import (
    ExtendedPreprocessing,
    BandSelector,
    augment,
    SelectedNoiseModel,
)


@pytest.mark.parametrize(
    "method",
    [
        "pca8_snv",
        "pca16_raw",
        "pca20_snv",
        "pca20_first",
        "pca12_first",
        "pca20_msc",
        "emsc2",
        "emsc2_smooth",
        "detrend_snv",
        "gaussian_snv",
        "median_sg_snv",
    ],
)
def test_preprocessing_training_reference_and_shape(method):
    X = np.random.default_rng(2).normal(size=(35, 141)) + np.linspace(2, 8, 141)
    pre = ExtendedPreprocessing(method).fit(X[:25])
    np.testing.assert_allclose(pre.reference_, X[:25].mean(0))
    assert pre.transform(X[25:]).shape == (10, 141)
    assert np.isfinite(pre.transform(X[25:])).all()


def test_emsc_removes_known_multiplicative_polynomial_terms():
    x = np.linspace(-1, 1, 141)
    reference = np.sin(x * 8) + 3
    pre = ExtendedPreprocessing("emsc2").fit(np.tile(reference, (20, 1)))
    noisy = 1.7 * reference + 0.2 + 0.4 * x - 0.3 * x * x
    np.testing.assert_allclose(pre.transform(noisy[None])[0], reference, atol=1e-10)


@pytest.mark.parametrize(
    "method", ["all", "f20", "f50", "mi20", "vip20", "interval28", "spaced20"]
)
def test_bands_are_real_columns_and_training_only(method):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(50, 141))
    y = X[:, 17] * 4 + rng.normal(size=50) * 0.1
    selector = BandSelector(method).fit(X[:40], y[:40])
    assert selector.n_fit_samples_ == 40
    assert len(set(selector.indices_)) == len(selector.indices_)
    np.testing.assert_array_equal(
        selector.transform(X[40:]), X[40:][:, selector.indices_]
    )
    if method in ["f20", "f50", "mi20", "vip20", "spaced20"]:
        assert 17 in selector.indices_
    if method == "spaced20":
        assert np.min(np.diff(selector.indices_)) >= 4


def test_augmentation_preserves_parent_labels_and_measured_rows():
    X = np.arange(20 * 141, dtype=float).reshape(20, 141)
    y = np.arange(20) * 2.0
    ids = np.arange(20) + 100
    cfg = {
        "augmentation_fractions": [0.001, 0.003, 0.005, 0.01],
        "baseline_fraction": 0.002,
    }
    xx, yy, parents, fractions = augment(X, y, ids, 350, 11, cfg)
    assert xx.shape == (370, 141)
    np.testing.assert_array_equal(xx[:20], X)
    np.testing.assert_array_equal(yy[20:], y[parents - 100])
    assert set(parents) <= set(ids)
    assert set(fractions) == set(cfg["augmentation_fractions"])


def test_model_fits_band_scores_to_original_rows_before_augmentation():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(40, 141))
    y = X[:, 7] * 2
    cfg = {"augmentation_fractions": [0.001, 0.005], "baseline_fraction": 0.002}
    spec = {
        "preprocessing": "gaussian_snv",
        "bands": "f20",
        "model": "Ridge",
        "params": {"alpha": 1},
    }
    model = SelectedNoiseModel(spec, cfg).fit(X, y, np.arange(40), 150, 11)
    assert model.preprocessing_.n_fit_samples_ == 40
    assert model.selector_.n_fit_samples_ == 40
    assert model.scaler_.n_samples_seen_ == 40
    assert model.model_.regressor_.n_features_in_ == 20
    assert np.isfinite(model.predict(X[:3])).all()
