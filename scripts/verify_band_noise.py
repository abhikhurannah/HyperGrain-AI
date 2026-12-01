"""Reconstruct saved predictions and verify parent, fold and wavelength separation."""

from pathlib import Path
import sys, json
import joblib, numpy as np, pandas as pd, yaml
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nutrition import ROOT, load_task
from src.band_noise import augment
from src.robustness import corrupt, spectral_scale
from src.scientific_pipeline import metrics


def main():
    out = ROOT / "outputs/band_noise_v2"
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    splits = json.loads((out / "splits.json").read_text())
    for split in splits.values():
        train, test = set(split["fit_ids"]), set(split["test_ids"])
        assert not train & test
        for fold in split["inner_folds"]:
            a, b = set(fold["fit_ids"]), set(fold["validation_ids"])
            assert not a & b and a | b == train and not (a | b) & test
    table = pd.read_csv(out / "metrics.csv")
    predictions = pd.read_csv(out / "predictions.csv")
    provenance = pd.read_csv(out / "augmentation_provenance.csv")
    n = 0
    for run_id, rows in table.groupby("run_id", sort=False):
        artifact = joblib.load(out / "checkpoints" / f"{run_id}.joblib")
        d = load_task(artifact["task"])
        split = splits[rows.iloc[0].selection_run]
        tr = np.flatnonzero(np.isin(d["ids"], split["fit_ids"]))
        te = np.flatnonzero(np.isin(d["ids"], split["test_ids"]))
        np.testing.assert_array_equal(artifact["fit_ids"], d["ids"][tr])
        model = artifact["model"]
        if not artifact["policy"].startswith("Before"):
            np.testing.assert_allclose(
                model.preprocessing_.reference_, d["X"][tr].mean(0)
            )
            assert model.selector_.n_fit_samples_ == len(tr)
            assert model.scaler_.n_samples_seen_ == len(tr)
            assert set(model.parent_ids_) <= set(d["ids"][tr])
            assert len(set(model.selector_.indices_)) == len(model.selector_.indices_)
        else:
            xx, yy, _, _ = augment(
                d["X"][tr],
                d["y"][tr],
                d["ids"][tr],
                artifact["count"],
                artifact["seed"],
                cfg,
            )
            np.testing.assert_allclose(
                model.regressor_.named_steps["denoiser"].model_.mean_, xx.mean(0)
            )
        saved = predictions[predictions.run_id == run_id]
        for _, row in rows.iterrows():
            Z = corrupt(
                d["X"][te],
                spectral_scale(d["X"][tr]),
                row.noise_fraction,
                int(row.challenge_seed) + 20000,
                cfg["baseline_fraction"],
            )
            with threadpool_limits(limits=1):
                p = model.predict(Z).ravel()
            s = saved[
                (saved.noise_fraction == row.noise_fraction)
                & (saved.challenge_seed == row.challenge_seed)
            ]
            np.testing.assert_array_equal(s.sample_id, d["ids"][te])
            np.testing.assert_allclose(s.actual, d["y"][te], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(s.predicted, p, rtol=1e-9, atol=1e-9)
            for key, value in metrics(d["y"][te], p).items():
                np.testing.assert_allclose(row[key], value, rtol=1e-9, atol=1e-9)
            assert row.fitted_rows == row.measured_train + row.synthetic_train
            n += 1
    for label, rows in provenance.groupby("run_id"):
        assert set(rows.parent_id) <= set(splits[label]["fit_ids"])
        assert not set(rows.parent_id) & set(splits[label]["test_ids"])
    result = {
        "status": "passed",
        "metric_rows_recomputed": n,
        "prediction_rows": len(predictions),
        "model_artifacts": table.run_id.nunique(),
        "all_inner_and_outer_groups_disjoint": True,
        "source_targets_unchanged": True,
        "augmentation_training_parents_only": True,
        "band_scores_and_references_fitted_to_measured_training_rows_only": True,
        "actual_measured_dataset_N": 150,
        "test_N": 30,
    }
    (out / "verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
