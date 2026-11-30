"""Apply the prespecified N/noise factorial to the clean-CV-selected pipelines."""

from pathlib import Path
import sys, json
import joblib, numpy as np, pandas as pd, yaml
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.robustness import build, expanded, corrupt, spectral_scale
from src.scientific_pipeline import metrics

OUT = Path("outputs/robustness_v2")
cfg = yaml.safe_load((OUT / "config.yaml").read_text())
split = json.loads((OUT / "split.json").read_text())
d = pd.read_csv(cfg["data"])
ids = d.ID.to_numpy()
X = d[[c for c in d if c.isdigit()]].to_numpy()
tr = np.flatnonzero(np.isin(ids, split["train_ids"]))
te = np.flatnonzero(np.isin(ids, split["test_ids"]))
selections = json.loads((OUT / "comparison_selections.json").read_text())
records = []
predictions = []
for target in ["protein", "moisture"]:
    spec = next(
        s
        for s in selections
        if s["target"] == target and s["comparison_label"] == "AccuracySelected"
    )
    y = d[target.capitalize()].to_numpy()
    for seed in cfg["seeds"]:
        for method in cfg["augmentation_methods"]:
            for count in cfg["synthetic_counts"][1:]:
                xx, yy, p = expanded(X[tr], y[tr], ids[tr], count, method, seed)
                assert not set(p.parent_id) & set(ids[te])
                with threadpool_limits(limits=1):
                    model = build(spec, seed).fit(xx, yy)
                label = f"accuracy_aug_{target}_{method}_{count}_{seed}"
                joblib.dump(
                    dict(model=model, selection=spec, fit_parent_ids=ids[tr].tolist()),
                    OUT / "checkpoints" / f"{label}.joblib",
                    compress=3,
                )
                for fraction in cfg["noise_test_fractions"]:
                    for challenge_seed in ([0] if fraction == 0 else cfg["seeds"]):
                        z = corrupt(
                            X[te],
                            spectral_scale(X[tr]),
                            fraction,
                            challenge_seed + 20000,
                            cfg["baseline_fraction"],
                        )
                        prediction = model.predict(z).ravel()
                        records.append(
                            dict(
                                run_id=label,
                                target=target,
                                model="AccuracySelected",
                                study="accuracy_augmentation",
                                seed=seed,
                                challenge_seed=challenge_seed,
                                noise_fraction=fraction,
                                augmentation=method,
                                nominal_total_N=150 + count,
                                synthetic_training_samples=count,
                                real_training_samples=120,
                                selected_model=spec["model"],
                                preprocessing=spec["preprocessing"],
                                **metrics(y[te], prediction),
                            )
                        )
                        predictions.extend(
                            dict(
                                run_id=label,
                                target=target,
                                sample_id=i,
                                actual=a,
                                predicted=b,
                                noise_fraction=fraction,
                                challenge_seed=challenge_seed,
                                seed=seed,
                            )
                            for i, a, b in zip(ids[te], y[te], prediction)
                        )
pd.DataFrame(records).to_csv(OUT / "accuracy_augmentation.csv", index=False)
pd.DataFrame(predictions).to_csv(
    OUT / "accuracy_augmentation_predictions.csv", index=False
)
print(f"Completed {len(records)} accuracy-mode N/noise evaluations")
