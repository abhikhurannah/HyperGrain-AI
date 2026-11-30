import copy
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from src.robustness import (
    RobustSpectralTransform,
    build,
    corrupt,
    expanded,
    select_pipeline,
    spectral_scale,
)


@pytest.fixture
def real_data():
    d = pd.read_csv("data/sensAIfood_Perten/Wheat_sensAIfood_Perten.csv")
    return d, d[[c for c in d if c.isdigit()]].to_numpy(float)


@pytest.mark.parametrize(
    "method",
    [
        "raw",
        "snv",
        "msc",
        "sg_snv_15",
        "sg_snv_25",
        "sg_d1_25",
        "sg_d2_25",
        "detrend_sg_snv",
    ],
)
def test_transform_training_reference_and_shape(real_data, method):
    d, x = real_data
    t = RobustSpectralTransform(method)
    with pytest.raises(RuntimeError):
        t.transform(x[30:35])
    t.fit(x[:30])
    reference = t.reference_.copy()
    z = t.transform(x[30:35] + 0.01)
    assert z.shape == (5, 141) and np.isfinite(z).all()
    np.testing.assert_array_equal(reference, t.reference_)


def test_smoothing_reduces_added_noise(real_data):
    _, x = real_data
    noisy = corrupt(x, spectral_scale(x), 0.005, 11, baseline_fraction=0)
    t = RobustSpectralTransform("sg_snv_25").fit(x[:30])
    s = RobustSpectralTransform("snv").fit(x[:30])
    assert np.mean((t.transform(noisy) - t.transform(x)) ** 2) < np.mean(
        (s.transform(noisy) - s.transform(x)) ** 2
    )


def test_nested_synthetic_prefix_and_duplicate_control(real_data):
    d, x = real_data
    y = d.Protein.to_numpy()
    ids = d.ID.to_numpy()
    for method in ["duplicate_control", "mild_noise", "moderate_noise"]:
        a, b, p = expanded(x[:120], y[:120], ids[:120], 150, method, 11)
        c, e, q = expanded(x[:120], y[:120], ids[:120], 350, method, 11)
        np.testing.assert_array_equal(a, c[:270])
        np.testing.assert_array_equal(b, e[:270])
        pd.testing.assert_frame_equal(p, q.iloc[:150])
        assert set(p.parent_id) <= set(ids[:120])
        np.testing.assert_array_equal(p.target, p.parent_id.map(dict(zip(ids, y))))
        if method == "duplicate_control":
            np.testing.assert_array_equal(
                a[120:],
                (
                    x[d.ID.get_indexer(p.parent_id)]
                    if hasattr(d.ID, "get_indexer")
                    else d.set_index("ID")
                    .loc[p.parent_id, [c for c in d if c.isdigit()]]
                    .to_numpy()
                ),
            )


def test_select_pipeline_never_receives_or_uses_holdout(real_data):
    d, x = real_data
    cfg = yaml.safe_load(Path("configs/robustness.yaml").read_text())
    cfg["preprocessing"] = ["sg_snv_15"]
    cfg["model_grids"] = {"Ridge": {"alpha": [1]}}
    model, winner, rows = select_pipeline(
        x[:30], d.Protein.to_numpy()[:30], d.ID.to_numpy()[:30], cfg, 11
    )
    assert model.named_steps["spectral"].n_fit_samples_ == 30
    np.testing.assert_allclose(model.named_steps["spectral"].reference_, x[:30].mean(0))
    assert len(rows) == 1 and np.isfinite(model.predict(x[30:35])).all()


def test_final_outputs_and_portable_checkpoints(real_data):
    out = Path("outputs/robustness_v2")
    if not (out / "metadata.json").exists():
        pytest.skip("Robustness experiment still running")
    split = json.loads((out / "split.json").read_text())
    p = pd.read_csv(out / "predictions.csv")
    d, x = real_data
    assert set(p.sample_id) == set(split["test_ids"])
    lookup = d.set_index("ID")
    for target, g in p.groupby("target"):
        np.testing.assert_allclose(
            g.actual, lookup.loc[g.sample_id, target.capitalize()]
        )
    for target in ["protein", "moisture"]:
        a = joblib.load(out / "checkpoints" / f"final_{target}.joblib")
        assert not set(a["fit_parent_ids"]) & set(split["test_ids"])
        assert np.isfinite(a["model"].predict(x[:4])).all()
    members = pd.read_csv(out / "training_ids.csv")
    assert not set(members.sample_id) & set(split["test_ids"])
    provenance = pd.read_csv(out / "augmentation_provenance.csv")
    assert set(provenance.parent_id) <= set(split["train_ids"])


@pytest.mark.parametrize("mode", ["accuracy", "robust"])
def test_real_prediction_command_uses_saved_models(real_data, tmp_path, mode):
    from scripts.predict_quality import predict_csv

    d, x = real_data
    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "predicted.csv"
    d.iloc[:3].to_csv(input_path, index=False)
    result = predict_csv(input_path, output_path, mode)
    assert len(result) == 3 and result["mode"].eq(mode).all()
    assert (
        np.isfinite(result[["predicted_protein_percent", "predicted_moisture_percent"]])
        .all()
        .all()
    )
    assert output_path.exists()


def test_new_publication_plots_and_accuracy_controls():
    from PIL import Image

    out = Path("outputs/robustness_v2")
    files = list((out / "publication_figures").glob("*.png"))
    assert len(files) >= 8
    for file in files:
        with Image.open(file) as im:
            assert min(im.info["dpi"]) >= 299 and im.width >= 1500
    a = pd.read_csv(out / "accuracy_augmentation.csv")
    assert len(a) == 4920
    assert set(a.nominal_total_N) == {300, 500} and set(a.augmentation) == {
        "duplicate_control",
        "mild_noise",
        "moderate_noise",
    }
    c = pd.read_csv(out / "model_comparison.csv")
    assert set(c.model) == {
        "AccuracySelected",
        "PLSR",
        "Ridge",
        "SVR",
        "PCR",
        "ExtraTrees",
        "KernelRidge",
    }
