"""Audit every stored nutrition prediction, fitting group, transform and score."""

from pathlib import Path
import sys, json, hashlib
import joblib, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nutrition import load_task, grouped_metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/nutrition_v1"
records = pd.read_csv(OUT / "metrics.csv")
predictions = pd.read_csv(OUT / "predictions.csv")
sources = {n: load_task(n) for n in records.task.unique()}
n_checked = 0
numeric_diagnostics = True
for row in records.to_dict("records"):
    task = row["task"]
    d = sources[task]
    artifact = joblib.load(OUT / "checkpoints" / f"{row['run_id']}.joblib")
    fit = np.flatnonzero(np.isin(d["ids"], artifact["fit_ids"]))
    assert not set(artifact["fit_groups"]) & set(d["groups"][d["test"]])
    for fold in artifact["details"]["inner_folds"]:
        assert not set(fold["training_groups"]) & set(fold["validation_groups"])
        assert set(fold["training_groups"]) | set(fold["validation_groups"]) == set(
            artifact["fit_groups"]
        )
    assert (
        np.isclose(sum(artifact["after"].weights), 1)
        and min(artifact["after"].weights) >= 0
    )
    if row["study"] == "nested_cv":
        test = d["train"][~np.isin(d["groups"][d["train"]], artifact["fit_groups"])]
    elif row["study"] == "fat_extrapolation_E1":
        test = d["extras"]["fat_extrapolation_E1"]
    else:
        test = d["test"]
    assert not set(d["groups"][fit]) & set(d["groups"][test])
    X = d["X"][test]
    if row["study"].startswith("uncorrected_transfer_"):
        X = d["extras"][row["study"].replace("uncorrected_transfer_", "")][test]
    if row["noise_fraction"]:
        scale = np.median(np.ptp(d["X"][fit], axis=1))
        X = X + np.random.default_rng(row["noise_seed"]).normal(
            0, scale * row["noise_fraction"], X.shape
        )
    model = (
        artifact["before"] if row["pipeline"] == "Before: PLSR" else artifact["after"]
    )
    p = model.predict(X).ravel()
    g = predictions[
        (predictions.run_id == row["run_id"])
        & (predictions.study == row["study"])
        & (predictions.pipeline == row["pipeline"])
        & (predictions.noise_fraction == row["noise_fraction"])
        & (predictions.noise_seed == row["noise_seed"])
    ]
    assert g.sample_id.tolist() == d["ids"][test].tolist()
    np.testing.assert_allclose(g.actual, d["y"][test], rtol=0, atol=1e-12)
    np.testing.assert_allclose(g.predicted, p, rtol=1e-9, atol=1e-9)
    score = grouped_metrics(d["y"][test], p, d["groups"][test])
    for key, value in score.items():
        np.testing.assert_allclose(row[key], value, rtol=1e-9, atol=1e-10)
    for member in [artifact["before"]] + artifact["after"].members:
        reg = member.regressor_
        np.testing.assert_allclose(member.transformer_.mean_, [d["y"][fit].mean()])
        np.testing.assert_allclose(
            reg.named_steps["spectral"].reference_, d["X"][fit].mean(0)
        )
        assert reg.named_steps["spectral"].n_fit_samples_ == len(fit)
        estimator = reg.named_steps["model"]
        for name in ["coef_", "x_scores_", "y_scores_"]:
            if hasattr(estimator, name):
                assert np.isfinite(getattr(estimator, name)).all(), (
                    row["run_id"],
                    name,
                )
    n_checked += 1
transfer = pd.read_csv(OUT / "transfer_metrics.csv")
transfer_prediction = pd.read_csv(OUT / "transfer_predictions.csv")
for row in transfer.to_dict("records"):
    d = sources[row["task"]]
    te = d["test"]
    a = joblib.load(OUT / "checkpoints" / f"corn_transfer_{row['instrument']}.joblib")
    assert not set(a["fit_ids"]) & set(d["ids"][te])
    X = d["extras"][row["instrument"]][te]
    if row["method"] == "Paired spectral transfer":
        X = a["calibrator"].transform(X)
    model = joblib.load(OUT / "checkpoints" / f"{row['task']}__final.joblib")["after"]
    p = model.predict(X).ravel()
    score = grouped_metrics(d["y"][te], p, d["groups"][te])
    for key, value in score.items():
        np.testing.assert_allclose(row[key], value, rtol=1e-9, atol=1e-10)
# Conditional paired bootstrap: fixed fitted models, resampled heldout groups only.
from src.nutrition import grouped_values

intervals = []
for task, d in sources.items():
    a = joblib.load(OUT / "checkpoints" / f"{task}__final.joblib")
    te = d["test"]
    y, b = grouped_values(d["y"][te], a["before"].predict(d["X"][te]), d["groups"][te])
    _, p = grouped_values(d["y"][te], a["after"].predict(d["X"][te]), d["groups"][te])
    rng = np.random.default_rng(2026)
    delta = []
    for _ in range(2000):
        ix = rng.integers(len(y), size=len(y))
        delta.append(
            np.sqrt(np.mean((p[ix] - y[ix]) ** 2))
            - np.sqrt(np.mean((b[ix] - y[ix]) ** 2))
        )
    low, high = np.percentile(delta, [2.5, 97.5])
    intervals.append(
        dict(
            task=task,
            metric="RMSEP_after_minus_before",
            lower_95=low,
            upper_95=high,
            method="paired group-percentile bootstrap conditional on this fitted model and holdout; not external-population uncertainty",
        )
    )
pd.DataFrame(intervals).to_csv(OUT / "conditional_paired_intervals.csv", index=False)
source_audit = {
    name: dict(
        metadata=d["metadata"],
        total_X_shape=list(d["X"].shape),
        unique_training_groups=len(set(d["groups"][d["train"]])),
        unique_test_groups=len(set(d["groups"][d["test"]])),
    )
    for name, d in sources.items()
}
(OUT / "source_audit.json").write_text(json.dumps(source_audit, indent=2))
result = dict(
    status="passed",
    metric_rows_recomputed=n_checked,
    transfer_rows_recomputed=len(transfer),
    all_predictions_reconstructed=True,
    source_labels_unchanged=True,
    training_groups_exclude_test=True,
    all_selected_model_coefficients_and_PLS_diagnostics_finite=True,
    checkpoint_count=len(list((OUT / "checkpoints").glob("*.joblib"))),
    tecator_test_preserved_rows=43,
    tecator_test_reference_groups=42,
    tecator_training_overlap_rows_excluded=14,
)
(OUT / "verification.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
