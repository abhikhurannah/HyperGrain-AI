"""Independent source-label, metric and saved-checkpoint audit of every final prediction."""

import json
from pathlib import Path
import sys
import time
import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scientific_pipeline import CNN

started = time.time()
torch.set_num_threads(1)
source = pd.read_csv("data/sensAIfood_Perten/Wheat_sensAIfood_Perten.csv").set_index(
    "ID"
)
bands = [c for c in source if c.isdigit()]
checks = []
for root in ["outputs/corrected", "outputs/wavelength_shift_supplement"]:
    out = Path(root)
    runs = pd.read_csv(out / "sample_size_comparison.csv").set_index("run_id")
    split = json.loads((out / "split.json").read_text())
    checked = 0
    for target in ["protein", "moisture"]:
        predictions = pd.read_csv(out / f"predictions_{target}.csv")
        for run_id, g in predictions.groupby("run_id", sort=False):
            assert set(g.sample_id) == set(split["test_ids"]) and len(g) == 30
            actual = source.loc[g.sample_id, target.capitalize()].to_numpy()
            np.testing.assert_allclose(g.actual, actual, rtol=0, atol=1e-12)
            errors = g.predicted.to_numpy() - actual
            np.testing.assert_allclose(g.residual, errors, atol=1e-12)
            rmse = np.sqrt(np.mean(errors**2))
            r2 = 1 - np.sum(errors**2) / np.sum((actual - actual.mean()) ** 2)
            np.testing.assert_allclose(
                [rmse, r2, np.std(actual, ddof=1) / rmse],
                [
                    runs.loc[run_id, "RMSEP"],
                    runs.loc[run_id, "Rp2"],
                    runs.loc[run_id, "RPD"],
                ],
                rtol=1e-10,
            )
            artifact = joblib.load(out / "checkpoints" / f"{run_id}.joblib")
            X = source.loc[g.sample_id, bands].to_numpy()
            if g.model.iloc[0] == "CNN":
                assert not set(artifact["fit_parent_ids"]) & set(split["test_ids"])
                assert not set(artifact["validation_parent_ids"]) & set(
                    split["test_ids"]
                )
                assert not set(artifact["fit_parent_ids"]) & set(
                    artifact["validation_parent_ids"]
                )
                model = CNN()
                model.load_state_dict(artifact["state_dict"])
                model.eval()
                with torch.no_grad():
                    p = (
                        model(
                            torch.tensor(
                                artifact["scaler"].transform(
                                    artifact["transform"].transform(X)
                                ),
                                dtype=torch.float32,
                            )
                        ).numpy()
                        * artifact["y_std"]
                        + artifact["y_mean"]
                    )
                history = pd.read_csv(out / "checkpoints" / f"{run_id}_history.csv")
                details = json.loads(runs.loc[run_id, "details"])
                assert np.isclose(
                    history.validation_loss.min(),
                    details["validation_mse_standardized"],
                )
            else:
                p = artifact.predict(X).ravel()
            np.testing.assert_allclose(p, g.predicted, rtol=1e-6, atol=1e-6)
            checked += 1
    provenance = pd.read_csv(out / "augmentation_provenance.csv")
    assert set(provenance.parent_id) <= set(split["train_ids"]) and set(
        provenance.parent2_id
    ) <= set(split["train_ids"])
    assert not set(provenance.parent_id) & set(split["test_ids"])
    checks.append(
        dict(
            output=root,
            evaluations_verified=checked,
            all_source_labels_unchanged=True,
            all_metrics_recomputed=True,
            all_saved_checkpoint_predictions_matched=True,
            all_cnn_histories_best_loss_matched=True,
            training_only_parents=True,
        )
    )
result = dict(checks=checks, seconds=time.time() - started)
Path("outputs/independent_prediction_audit.json").write_text(
    json.dumps(result, indent=2)
)
print(json.dumps(result, indent=2))
