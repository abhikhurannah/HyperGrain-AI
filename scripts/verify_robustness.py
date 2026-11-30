"""Independently recompute clean holdout metrics and check all V2 checkpoint IDs."""

from pathlib import Path
import sys, json
import joblib, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
OUT = Path("outputs/robustness_v2")
split = json.loads((OUT / "split.json").read_text())
source = pd.read_csv("data/sensAIfood_Perten/Wheat_sensAIfood_Perten.csv").set_index(
    "ID"
)
columns = [c for c in source if c.isdigit()]
audits = []
for pred_file, metric_file in [
    ("predictions.csv", "metrics.csv"),
    ("accuracy_augmentation_predictions.csv", "accuracy_augmentation.csv"),
]:
    p = pd.read_csv(OUT / pred_file)
    m = pd.read_csv(OUT / metric_file)
    assert set(p.sample_id) == set(split["test_ids"])
    for target, g in p.groupby("target"):
        np.testing.assert_allclose(
            g.actual, source.loc[g.sample_id, target.capitalize()], rtol=0, atol=1e-12
        )
    p["square_error"] = (p.predicted - p.actual) ** 2
    p["target_square"] = p.actual**2
    keys = ["run_id", "noise_fraction", "challenge_seed"]
    g = (
        p.groupby(keys)
        .agg(
            mse=("square_error", "mean"),
            sse=("square_error", "sum"),
            mean_target=("actual", "mean"),
            sum_square_target=("target_square", "sum"),
            count=("actual", "size"),
        )
        .reset_index()
    )
    g["RMSEP_check"] = np.sqrt(g.mse)
    g["Rp2_check"] = 1 - g.sse / (g.sum_square_target - g["count"] * g.mean_target**2)
    merged = m.merge(g, on=keys, validate="one_to_one")
    assert len(merged) == len(m)
    np.testing.assert_allclose(merged.RMSEP, merged.RMSEP_check, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(merged.Rp2, merged.Rp2_check, rtol=1e-9, atol=1e-9)
    audits.append(
        dict(
            file=pred_file, metric_rows_verified=len(m), reference_labels_unchanged=True
        )
    )
checked = 0
for path in (OUT / "checkpoints").glob("*.joblib"):
    a = joblib.load(path)
    assert set(a["fit_parent_ids"]) <= set(split["train_ids"])
    assert not set(a["fit_parent_ids"]) & set(split["test_ids"])
    assert np.isfinite(
        a["model"].predict(source.loc[split["test_ids"], columns].to_numpy())
    ).all()
    checked += 1
# Record sample-level accuracy-learning predictions from portable fitted checkpoints.
m = pd.read_csv(OUT / "accuracy_learning_curve.csv")
learning_predictions = []
for _, row in m.iterrows():
    a = joblib.load(OUT / "checkpoints" / f"accuracy_{row.run_id}.joblib")
    p = a["model"].predict(source.loc[split["test_ids"], columns].to_numpy()).ravel()
    y = source.loc[split["test_ids"], row.target.capitalize()].to_numpy()
    assert np.isclose(np.sqrt(np.mean((p - y) ** 2)), row.RMSEP)
    learning_predictions.extend(
        dict(run_id=row.run_id, sample_id=i, target=row.target, actual=v, predicted=w)
        for i, v, w in zip(split["test_ids"], y, p)
    )
pd.DataFrame(learning_predictions).to_csv(
    OUT / "accuracy_learning_predictions.csv", index=False
)
result = dict(
    status="passed",
    audits=audits,
    portable_checkpoints_verified=checked,
    accuracy_learning_fits_verified=len(m),
    test_IDs_unchanged=True,
    training_parents_exclude_test=True,
)
(OUT / "verification.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
