import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml
from src.scientific_pipeline import (
    SpectralTransform,
    augment,
    fixed_split,
    fit_model,
    metrics,
)
from src.preprocessing import MSC


@pytest.fixture
def data():
    d = pd.read_csv("data/sensAIfood_Perten/Wheat_sensAIfood_Perten.csv")
    return d, d[[c for c in d if c.isdigit()]].to_numpy(float)


@pytest.fixture
def cfg():
    return yaml.safe_load(Path("configs/sample_scaling.yaml").read_text())


def test_measured_sample_count_and_unique_lots(data):
    d, x = data
    assert len(d) == 150 and d.ID.nunique() == 150 and x.shape == (150, 141)


def test_fixed_holdout_and_nested_subsets(data, cfg):
    d, x = data
    tr, te = fixed_split(d.ID.to_numpy(), cfg["split_seed"])
    frozen = set(d.ID.iloc[te])
    assert len(te) == 30 and len(tr) == 120
    for seed in cfg["seeds"]:
        order = np.random.default_rng(seed).permutation(tr)
        previous = set()
        for n in cfg["subset_sizes"]:
            current = set(d.ID.iloc[order[:n]])
            assert previous <= current and not current & frozen
            previous = current
        assert (
            set(d.ID.iloc[fixed_split(d.ID.to_numpy(), cfg["split_seed"])[1]]) == frozen
        )


def test_repeated_lot_rejected():
    with pytest.raises(ValueError):
        fixed_split(["a", "a", "b"], 42)


@pytest.mark.parametrize(
    "method",
    [
        "mild_noise",
        "moderate_noise",
        "offset",
        "tilt",
        "noise_baseline",
        "mixup",
        "combined",
        "intensity",
    ],
)
def test_augmentation_provenance_alignment_no_test_parents(data, cfg, method):
    d, x = data
    tr, te = fixed_split(d.ID.to_numpy(), 2026)
    y = d.Protein.to_numpy()
    ids = d.ID.to_numpy()
    z, v, p = augment(x[tr], y[tr], ids[tr], method, 2, 11, cfg["augmentation"])
    assert len(z) == 360 and len(p) == 240
    assert not set(p.parent_id) & set(ids[te]) and not set(p.parent2_id) & set(ids[te])
    lookup = dict(zip(ids, y))
    expected = p.alpha * p.parent_id.map(lookup) + (1 - p.alpha) * p.parent2_id.map(
        lookup
    )
    np.testing.assert_allclose(v[120:], expected)
    np.testing.assert_array_equal(z[:120], x[tr])
    np.testing.assert_array_equal(v[:120], y[tr])
    z2, v2, p2 = augment(x[tr], y[tr], ids[tr], method, 2, 11, cfg["augmentation"])
    np.testing.assert_array_equal(z, z2)
    pd.testing.assert_frame_equal(p, p2)


def test_preprocessing_training_reference_only(data):
    d, x = data
    t = SpectralTransform("msc").fit(x[:40])
    saved = t.reference_.copy()
    t.transform(x[40:] + 20)
    np.testing.assert_array_equal(saved, t.reference_)
    assert t.n_fit_samples_ == 40
    with pytest.raises(RuntimeError):
        MSC().transform(x)


def test_metrics_definition():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([2.0, 2.0, 2.0])
    m = metrics(y, p)
    assert m["RMSEP"] == pytest.approx(np.sqrt(2 / 3)) and m["Rp2"] == pytest.approx(0)
    assert m["MAE"] == pytest.approx(2 / 3) and m["Bias"] == 0
    assert m["RPD"] == pytest.approx(np.std(y, ddof=1) / np.sqrt(2 / 3))
    assert np.isinf(metrics(y, y)["RPD"])


@pytest.mark.parametrize("target", ["Protein", "Moisture"])
@pytest.mark.parametrize("model", ["PLSR", "Ridge", "SVR", "CNN"])
def test_training_both_targets(data, cfg, target, model):
    d, x = data
    cfg["cnn"]["epochs"] = 2
    predict, artifact, history, p, details = fit_model(
        x[:30],
        d[target].to_numpy()[:30],
        d.ID.to_numpy()[:30],
        model,
        cfg["preprocessing"][target.lower()],
        11,
        cfg,
    )
    assert np.isfinite(predict(x[30:35])).all()
    if model == "CNN":
        assert not set(artifact["fit_parent_ids"]) & set(
            artifact["validation_parent_ids"]
        )
    else:
        assert artifact.named_steps["spectral"].n_fit_samples_ == 30
        np.testing.assert_allclose(
            artifact.named_steps["spectral"].reference_, x[:30].mean(axis=0)
        )
        np.testing.assert_allclose(
            artifact.named_steps["scale"].mean_,
            artifact.named_steps["spectral"].transform(x[:30]).mean(axis=0),
        )
        assert "selected_indices_" not in vars(
            artifact.named_steps["spectral"]
        )  # full-spectrum, no selector


def test_historical_csv_preserved():
    for name in ["benchmark_results.csv", "sample_size_comparison.csv"]:
        assert (Path("outputs") / name).read_bytes() == (
            Path("outputs/historical") / name
        ).read_bytes()


def test_dashboard_missing_and_complete(monkeypatch, tmp_path):
    import app

    monkeypatch.setattr(app, "ROOT", tmp_path)
    assert app.load_results()["status"] == "pending"
    p = tmp_path / "outputs/corrected"
    p.mkdir(parents=True)
    (p / "dashboard.json").write_text('{"metadata":{},"summary":[]}')
    assert app.load_results()["status"] == "complete"
    html = Path("index.html").read_text()
    assert "fetch('/api/results')" in html and "Math.random" not in html


def test_executed_outputs_if_complete(data, cfg):
    out = Path("outputs/corrected")
    if not (out / "experiment_metadata.csv").exists():
        pytest.skip("Full experiment still running")
    split = json.loads((out / "split.json").read_text())
    for target in ["protein", "moisture"]:
        p = pd.read_csv(out / f"predictions_{target}.csv")
        assert set(p.sample_id) == set(split["test_ids"])
        assert p.groupby("run_id").size().eq(30).all()
        for prefix in ["genuine_learning_curve", "augmentation_comparison"]:
            f = pd.read_csv(out / f"{prefix}_{target}.csv")
            assert {
                "seed",
                "real_training_samples",
                "synthetic_training_samples",
                "fixed_test_samples",
                "Rp2",
                "RMSEP",
                "MAE",
                "RPD",
                "RPIQ",
                "Bias",
            } <= set(f)
            assert f.fixed_test_samples.eq(30).all() and set(f.seed) == set(
                cfg["seeds"]
            )
    assert (
        pd.read_csv(out / "genuine_learning_curve_protein.csv")
        .synthetic_training_samples.eq(0)
        .all()
    )
    provenance = pd.read_csv(out / "augmentation_provenance.csv")
    assert not set(provenance.parent_id) & set(split["test_ids"])
    assert set(provenance.parent_id) <= set(split["train_ids"])


def test_wavelength_shift_within_documented_tolerance(data, cfg):
    d, x = data
    z, y, p = augment(
        x[:30],
        d.Protein.to_numpy()[:30],
        d.ID.to_numpy()[:30],
        "wavelength_shift",
        1,
        11,
        cfg["augmentation"],
    )
    assert (abs(p.wavelength_shift_nm) <= 0.05).all()
    lookup = dict(zip(d.ID, d.Protein))
    np.testing.assert_allclose(y[30:], p.parent_id.map(lookup))
    assert np.isfinite(z).all()


def test_checkpoint_transfer_avoids_shared_memory(data, cfg):
    import pickle
    from src.scientific_pipeline import execute_fit

    d, x = data
    cfg["cnn"]["epochs"] = 2
    task = (
        "fixture",
        np.arange(30),
        "none",
        0,
        11,
        "protein",
        "CNN",
        x,
        d.Protein.to_numpy(),
        d.ID.to_numpy(),
        np.arange(30, 35),
        cfg,
        "/private/tmp/nonexistent_hypergrain_fixture",
        {},
    )
    run_id, p, checkpoint, history, provenance, details = execute_fit(task)
    checkpoint = pickle.loads(checkpoint)
    assert len(p) == 5 and len(checkpoint["state_dict"]) > 0 and len(history) == 2


def test_nested_validation_excludes_final_holdout():
    out = Path("outputs/nested_training_cv")
    if not (out / "nested_cv_metrics.csv").exists():
        pytest.skip("Nested diagnostic not yet executed")
    split = json.loads(Path("outputs/corrected/split.json").read_text())
    folds = json.loads((out / "fold_ids.json").read_text())
    seen = []
    for fold in folds:
        assert not set(fold["train_ids"]) & set(fold["validation_ids"])
        assert not (set(fold["train_ids"]) | set(fold["validation_ids"])) & set(
            split["test_ids"]
        )
        seen += fold["validation_ids"]
    assert len(seen) == len(set(seen)) == 120
    table = pd.read_csv(out / "nested_cv_metrics.csv")
    assert len(table) == 24 and {"R2CV", "RMSECV"} <= set(table)


def test_all_historical_figures_preserved():
    for p in Path("outputs/historical").glob("*.png"):
        assert p.read_bytes() == (Path("outputs") / p.name).read_bytes()


def test_supplement_outputs_if_complete():
    out = Path("outputs/wavelength_shift_supplement")
    if not (out / "experiment_metadata.csv").exists():
        pytest.skip("Supplement still running")
    frame = pd.read_csv(out / "sample_size_comparison.csv")
    assert len(frame) == 320 and frame.fixed_test_samples.eq(30).all()
    p = pd.read_csv(out / "augmentation_provenance.csv")
    assert p.wavelength_shift_nm.abs().le(0.05).all()
    assert json.loads((out / "split.json").read_text()) == json.loads(
        Path("outputs/corrected/split.json").read_text()
    )


def test_publication_figures_resolution():
    from PIL import Image

    files = list(Path("outputs/publication_figures").glob("*.png"))
    if not files:
        pytest.skip("Publication rendering pending")
    assert len(files) >= 13
    for file in files:
        with Image.open(file) as image:
            assert image.width >= 1500 and image.height >= 1000
            assert min(image.info["dpi"]) >= 299
