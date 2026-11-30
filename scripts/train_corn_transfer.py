"""Tune paired spectral transfer inside calibration rows, then test unseen sample IDs."""

from pathlib import Path
import sys, json
import joblib, numpy as np, pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nutrition import load_task, shuffled_group_folds, grouped_metrics
from src.calibration_transfer import PiecewiseDirectStandardization

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/nutrition_v1"
data = load_task("corn_starch")
tr = data["train"]
te = data["test"]
folds = shuffled_group_folds(data["groups"][tr], 2026, 3)
search = []
records = []
predictions = []
for instrument, source in data["extras"].items():
    candidates = []
    for window in [3, 7, 15]:
        for alpha in [0.0001, 0.01, 1.0]:
            squared = []
            for a, b in folds:
                with threadpool_limits(limits=1):
                    cal = PiecewiseDirectStandardization(window, alpha).fit(
                        source[tr[a]], data["X"][tr[a]]
                    )
                squared.extend(
                    np.mean(
                        (cal.transform(source[tr[b]]) - data["X"][tr[b]]) ** 2, axis=1
                    )
                )
            row = dict(
                instrument=instrument,
                window=window,
                alpha=alpha,
                paired_spectrum_CV_MSE=float(np.mean(squared)),
            )
            candidates.append(row)
            search.append(row)
    best = min(candidates, key=lambda r: r["paired_spectrum_CV_MSE"])
    cal = PiecewiseDirectStandardization(best["window"], best["alpha"]).fit(
        source[tr], data["X"][tr]
    )
    mapped = cal.transform(source[te])
    joblib.dump(
        dict(
            calibrator=cal,
            fit_ids=data["ids"][tr].tolist(),
            selection=best,
            source_instrument=instrument,
            master_instrument="m5spec",
        ),
        OUT / "checkpoints" / f"corn_transfer_{instrument}.joblib",
        compress=3,
    )
    for task in ["corn_starch", "corn_oil"]:
        d = load_task(task)
        model = joblib.load(OUT / "checkpoints" / f"{task}__final.joblib")["after"]
        for mode, z in [
            ("Uncorrected secondary instrument", source[te]),
            ("Paired spectral transfer", mapped),
        ]:
            p = model.predict(z).ravel()
            records.append(
                dict(
                    task=task,
                    instrument=instrument,
                    method=mode,
                    calibration_pairs=len(tr),
                    test_samples=len(te),
                    **grouped_metrics(d["y"][te], p, d["groups"][te]),
                )
            )
            predictions.extend(
                dict(
                    task=task,
                    instrument=instrument,
                    method=mode,
                    sample_id=i,
                    actual=float(a),
                    predicted=float(b),
                )
                for i, a, b in zip(d["ids"][te], d["y"][te], p)
            )
pd.DataFrame(search).to_csv(OUT / "transfer_training_cv.csv", index=False)
pd.DataFrame(records).to_csv(OUT / "transfer_metrics.csv", index=False)
pd.DataFrame(predictions).to_csv(OUT / "transfer_predictions.csv", index=False)
print(
    pd.DataFrame(records)[["task", "instrument", "method", "Rp2", "RMSEP"]]
    .round(4)
    .to_string(index=False)
)
