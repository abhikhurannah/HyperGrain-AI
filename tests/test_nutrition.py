from pathlib import Path
import json
import joblib, numpy as np, pandas as pd, pytest, yaml
from src.nutrition import (
    FoodSpectralTransform,
    build,
    grouped_metrics,
    load_task,
    search_fit,
    shuffled_group_folds,
)


@pytest.mark.parametrize(
    "task,column,expected_range",
    [("corn_starch", 3, (62.826, 66.472)), ("corn_oil", 1, (3.088, 3.832))],
)
def test_verified_corn_targets(task, column, expected_range):
    from scipy.io import loadmat

    d = load_task(task)
    raw = loadmat("data/external_verified/corn_verified.mat", simplify_cells=True)
    np.testing.assert_array_equal(d["y"], raw["propvals"]["data"][:, column])
    assert d["X"].shape == (80, 700) and len(d["train"]) == 64 and len(d["test"]) == 16
    np.testing.assert_allclose([d["y"].min(), d["y"].max()], expected_range)
    assert not set(d["groups"][d["train"]]) & set(d["groups"][d["test"]])


def test_tecator_raw_channel_and_reference_alignment():
    d = load_task("tecator_fat")
    assert d["X"].shape == (240, 100) and d["y"][0] == 22.5
    assert d["X"][0, 0] == pytest.approx(2.61776)
    assert len(d["train"]) == 158 and len(set(d["groups"][d["train"]])) == 136
    np.testing.assert_array_equal(d["test"], np.arange(172, 215))
    assert len(set(d["groups"][d["test"]])) == 42
    assert not set(d["groups"][d["train"]]) & set(d["groups"][d["test"]])
    for i in d["test"]:
        assert not any(np.array_equal(d["X"][i], d["X"][j]) for j in d["train"])
    text = Path("data/external_verified/tecator.txt").read_text()
    assert "permission note is attached" in text


@pytest.mark.parametrize(
    "name",
    [
        "raw",
        "snv",
        "msc",
        "sg_snv_11",
        "sg_snv_21",
        "sg_first_11",
        "sg_first_21",
        "sg_second_11",
        "multi_view_11",
        "wheat_first",
    ],
)
def test_generic_preprocessing_uses_fitting_statistics_only(name):
    d = load_task("corn_oil")
    X = d["X"]
    t = FoodSpectralTransform(name)
    with pytest.raises(RuntimeError):
        t.transform(X[:2])
    t.fit(X[:40])
    ref = t.reference_.copy()
    z = t.transform(X[40:44])
    np.testing.assert_array_equal(ref, t.reference_)
    assert (
        z.shape == (4, 2100 if name.startswith("multi_view") else 700)
        and np.isfinite(z).all()
    )


def test_fold_local_target_scaling_and_wavelength_selection():
    d = load_task("corn_oil")
    tr = d["train"]
    spec = dict(
        preprocessing="sg_first_21",
        features="select50",
        model="Ridge",
        params={"alpha": 0.1},
    )
    m = build(spec, 700).fit(d["X"][tr], d["y"][tr])
    assert m.transformer_.mean_[0] == pytest.approx(d["y"][tr].mean())
    assert m.regressor_.named_steps["spectral"].n_fit_samples_ == 64
    assert len(m.regressor_.named_steps["features"].get_support(indices=True)) == 50
    mean = m.transformer_.mean_.copy()
    m.predict(d["X"][d["test"]])
    np.testing.assert_array_equal(mean, m.transformer_.mean_)


def test_all_group_folds_exclude_related_validation_rows():
    d = load_task("tecator_fat")
    groups = d["groups"][d["train"]]
    first = shuffled_group_folds(groups, 2026, 3)
    second = shuffled_group_folds(groups, 2026, 3)
    for (a, b), (c, e) in zip(first, second):
        assert not set(groups[a]) & set(groups[b])
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, e)


def test_group_metrics_avoid_duplicate_test_weighting():
    result = grouped_metrics([1, 1, 3], [1, 1, 2], ["a", "a", "b"])
    assert result["RMSEP"] == pytest.approx(np.sqrt(0.5))


def test_small_full_selection_and_convex_oof_weights():
    cfg = yaml.safe_load(Path("configs/nutrition.yaml").read_text())
    cfg["preprocessing"] = ["raw"]
    cfg["features"] = ["all"]
    cfg["models"] = {
        "PLSR": {"n_components": [2]},
        "Ridge": {"alpha": [0.1]},
        "SVR": {"C": [10.0], "epsilon": [0.05], "gamma": ["scale"]},
    }
    d = load_task("corn_starch")
    tr = d["train"][:24]
    b, a, details, board = search_fit(
        d["X"][tr], d["y"][tr], d["groups"][tr], cfg, 2026, "raw"
    )
    assert len(board) == 3 and len(details["weights"]) == 3
    assert sum(details["weights"]) == pytest.approx(1) and min(details["weights"]) >= 0
    assert np.isfinite(a.predict(d["X"][d["test"]])).all()
    for fold in details["inner_folds"]:
        assert not set(fold["training_groups"]) & set(fold["validation_groups"])


@pytest.mark.parametrize(
    "task",
    ["wheat_protein", "wheat_moisture", "corn_starch", "corn_oil", "tecator_fat"],
)
def test_final_models_and_actual_inference(task, tmp_path):
    from scripts.predict_nutrition import predict_file

    d = load_task(task)
    a = joblib.load(f"outputs/nutrition_v1/checkpoints/{task}__final.joblib")
    assert not set(a["fit_groups"]) & set(d["groups"][d["test"]])
    np.testing.assert_allclose(a["after"].weights, np.maximum(a["after"].weights, 0))
    frame = pd.DataFrame(
        d["X"][d["test"][:2]], columns=[f"band_{i:03d}" for i in range(d["X"].shape[1])]
    )
    frame.to_csv(tmp_path / "input.csv", index=False)
    result = predict_file(task, tmp_path / "input.csv", tmp_path / "output.csv")
    np.testing.assert_allclose(
        result.prediction_source_units, a["after"].predict(d["X"][d["test"][:2]])
    )


def test_external_datasets_are_not_concatenated_with_wheat():
    a = load_task("wheat_protein")
    b = load_task("corn_starch")
    c = load_task("tecator_fat")
    assert (a["X"].shape[1], b["X"].shape[1], c["X"].shape[1]) == (141, 700, 100)
    assert not set(a["ids"]) & set(b["ids"]) and not set(b["ids"]) & set(c["ids"])


def test_piecewise_transfer_learns_from_paired_training_spectra():
    from src.calibration_transfer import PiecewiseDirectStandardization

    rng = np.random.default_rng(2026)
    master = rng.normal(size=(50, 30))
    secondary = master * 1.2 + 0.3
    transfer = PiecewiseDirectStandardization(window=3, alpha=0.0001).fit(
        secondary[:40], master[:40]
    )
    corrected = transfer.transform(secondary[40:])
    assert np.mean((corrected - master[40:]) ** 2) < 1e-6
    reference = transfer.master_mean_.copy()
    transfer.transform(secondary[40:] + 10)
    np.testing.assert_array_equal(reference, transfer.master_mean_)


def test_transfer_rejects_unpaired_spectral_grids():
    from src.calibration_transfer import PiecewiseDirectStandardization

    with pytest.raises(ValueError):
        PiecewiseDirectStandardization().fit(np.zeros((10, 20)), np.zeros((10, 21)))
    with pytest.raises(ValueError):
        PiecewiseDirectStandardization(window=4).fit(
            np.zeros((10, 20)), np.zeros((10, 20))
        )


def test_saved_transfer_excludes_heldout_sample_ids():
    d = load_task("corn_oil")
    for instrument in ["mp5spec", "mp6spec"]:
        a = joblib.load(
            f"outputs/nutrition_v1/checkpoints/corn_transfer_{instrument}.joblib"
        )
        assert set(a["fit_ids"]) == set(d["ids"][d["train"]])
        assert not set(a["fit_ids"]) & set(d["ids"][d["test"]])
        assert a["calibrator"].n_fit_samples_ == 64


def test_corn_prediction_applies_explicit_paired_calibration(tmp_path):
    from scripts.predict_nutrition import predict_file

    d = load_task("corn_starch")
    test = d["test"][:2]
    x = d["extras"]["mp5spec"][test]
    pd.DataFrame(x, columns=[f"band_{i:03d}" for i in range(700)]).to_csv(
        tmp_path / "input.csv", index=False
    )
    result = predict_file(
        "corn_starch",
        tmp_path / "input.csv",
        tmp_path / "output.csv",
        instrument="mp5spec",
    )
    model = joblib.load("outputs/nutrition_v1/checkpoints/corn_starch__final.joblib")[
        "after"
    ]
    cal = joblib.load("outputs/nutrition_v1/checkpoints/corn_transfer_mp5spec.joblib")[
        "calibrator"
    ]
    np.testing.assert_allclose(
        result.prediction_source_units, model.predict(cal.transform(x))
    )
    assert result.paired_transfer_applied.all()


@pytest.mark.parametrize(
    "task",
    ["wheat_protein", "wheat_moisture", "corn_starch", "corn_oil", "tecator_fat"],
)
def test_denoised_mode_fits_only_training_and_predicts(task, tmp_path):
    from scripts.predict_nutrition import predict_file

    d = load_task(task)
    a = joblib.load(
        f"outputs/nutrition_v1/robustness_mode/checkpoints/{task}__robust_final.joblib"
    )
    tr = d["train"]
    model = a["model"]
    denoiser = model.regressor_.named_steps["denoiser"]
    np.testing.assert_allclose(denoiser.model_.mean_, d["X"][tr].mean(0))
    assert denoiser.n_fit_samples_ == len(tr)
    assert not set(a["fit_groups"]) & set(d["groups"][d["test"]])
    X = d["X"][d["test"][:2]]
    pd.DataFrame(X, columns=[f"band_{i:03d}" for i in range(X.shape[1])]).to_csv(
        tmp_path / "input.csv", index=False
    )
    result = predict_file(
        task, tmp_path / "input.csv", tmp_path / "out.csv", mode="robust"
    )
    np.testing.assert_allclose(result.prediction_source_units, model.predict(X))
