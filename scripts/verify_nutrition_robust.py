from pathlib import Path
import sys, json
import joblib, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nutrition import ROOT, load_task, grouped_metrics

OUT = ROOT / "outputs/nutrition_v1/robustness_mode"
rows = pd.read_csv(OUT / "metrics.csv")
pred = pd.read_csv(OUT / "predictions.csv")
checked = 0
for r in rows.to_dict("records"):
    d = load_task(r["task"])
    a = joblib.load(OUT / "checkpoints" / f"{r['run_id']}.joblib")
    tr = np.flatnonzero(np.isin(d["ids"], a["fit_ids"]))
    test = (
        d["train"][~np.isin(d["groups"][d["train"]], a["fit_groups"])]
        if r["study"] == "nested_cv"
        else (
            d["extras"]["fat_extrapolation_E1"]
            if r["study"] == "fat_extrapolation_E1"
            else d["test"]
        )
    )
    assert not set(d["groups"][tr]) & set(d["groups"][test])
    X = d["X"][test]
    if "transfer_" in r["study"]:
        instrument = r["study"].split("transfer_")[1]
        X = d["extras"][instrument][test]
        if r["study"].startswith("paired_"):
            X = joblib.load(
                ROOT
                / f"outputs/nutrition_v1/checkpoints/corn_transfer_{instrument}.joblib"
            )["calibrator"].transform(X)
    if r["noise_fraction"]:
        scale = np.median(np.ptp(d["X"][tr], axis=1))
        X = X + np.random.default_rng(r["noise_seed"]).normal(
            0, scale * r["noise_fraction"], X.shape
        )
    p = a["model"].predict(X).ravel()
    g = pred[
        (pred.run_id == r["run_id"])
        & (pred.study == r["study"])
        & (pred.noise_fraction == r["noise_fraction"])
        & (pred.noise_seed == r["noise_seed"])
    ]
    assert g.sample_id.tolist() == d["ids"][test].tolist()
    np.testing.assert_allclose(g.actual, d["y"][test], atol=1e-12)
    np.testing.assert_allclose(g.predicted, p, rtol=1e-9, atol=1e-9)
    for key, value in grouped_metrics(d["y"][test], p, d["groups"][test]).items():
        np.testing.assert_allclose(r[key], value, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(
        a["model"].regressor_.named_steps["denoiser"].model_.mean_, d["X"][tr].mean(0)
    )
    np.testing.assert_allclose(a["model"].transformer_.mean_, [d["y"][tr].mean()])
    checked += 1
(OUT / "verification.json").write_text(
    json.dumps(
        dict(
            status="passed",
            metric_rows_recomputed=checked,
            all_predictions_reconstructed=True,
            fit_groups_exclude_test=True,
            raw_PCA_and_target_scaling_fit_on_training_only=True,
        ),
        indent=2,
    )
)
print("Verified denoised robustness evaluations:", checked)
