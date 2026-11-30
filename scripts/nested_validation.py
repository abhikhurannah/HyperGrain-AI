"""Training-only outer CV diagnostics; inner tuning never sees outer validation IDs."""

import argparse
import json
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scientific_pipeline import execute_fit, metrics


def main():
    cfg = yaml.safe_load(Path("configs/sample_scaling.yaml").read_text())
    split = json.loads(Path("outputs/corrected/split.json").read_text())
    df = pd.read_csv(cfg["data"])
    X = df[[c for c in df if c.isdigit()]].to_numpy(float)
    ids = df.ID.to_numpy()
    pool = np.flatnonzero(np.isin(ids, split["train_ids"]))
    seed = cfg["seeds"][0]
    tasks = []
    manifests = []
    out = Path("outputs/nested_training_cv")
    out.mkdir(exist_ok=True)
    for fold, (a, b) in enumerate(
        KFold(3, shuffle=True, random_state=seed).split(pool)
    ):
        tr, va = pool[a], pool[b]
        assert (
            not set(ids[tr]) & set(ids[va])
            and not set(ids[tr]) & set(split["test_ids"])
            and not set(ids[va]) & set(split["test_ids"])
        )
        manifests.append(
            dict(fold=fold, train_ids=ids[tr].tolist(), validation_ids=ids[va].tolist())
        )
        for target in ["protein", "moisture"]:
            for model in cfg["models"]:
                tasks.append(
                    (
                        f"nested_fold{fold}",
                        tr,
                        "none",
                        0,
                        seed,
                        target,
                        model,
                        X,
                        df[target.capitalize()].to_numpy(float),
                        ids,
                        va,
                        cfg,
                        str(out),
                        {},
                    )
                )
    rows = []
    predictions = []
    with ProcessPoolExecutor(max_workers=2) as executor:
        for task, result in zip(tasks, executor.map(execute_fit, tasks)):
            run_id, p, _, history, provenance, details = result
            study, tr, _, _, seed, target, model, _, y, _, va, _, _, _ = task
            score = metrics(y[va], p)
            score["R2CV"] = score.pop("Rp2")
            score["RMSECV"] = score.pop("RMSEP")
            rows.append(
                dict(
                    fold=study,
                    target=target,
                    model=model,
                    seed=seed,
                    outer_train=len(tr),
                    outer_validation=len(va),
                    details=json.dumps(details),
                    **score,
                )
            )
            predictions.extend(
                dict(
                    fold=study,
                    target=target,
                    model=model,
                    sample_id=i,
                    actual=float(a),
                    predicted=float(b),
                )
                for i, a, b in zip(ids[va], y[va], p)
            )
    pd.DataFrame(rows).to_csv(out / "nested_cv_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "predictions.csv", index=False)
    (out / "fold_ids.json").write_text(json.dumps(manifests, indent=2))
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    print(f"Completed {len(rows)} training-only outer fits", flush=True)


if __name__ == "__main__":
    main()
