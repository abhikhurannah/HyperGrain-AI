"""A separate denoising-first pipeline tuned on clean/noisy training validation groups."""

from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import json, time
import joblib, numpy as np, pandas as pd, yaml
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from src.nutrition import (
    ROOT,
    FoodSpectralTransform,
    regression,
    load_task,
    shuffled_group_folds,
    grouped_metrics,
)


class RawPCADenoiser(BaseEstimator, TransformerMixin):
    def __init__(self, rank=8):
        self.rank = rank

    def fit(self, X, y=None):
        self.model_ = PCA(n_components=self.rank, svd_solver="full").fit(X)
        self.n_fit_samples_ = len(X)
        return self

    def transform(self, X):
        return self.model_.inverse_transform(self.model_.transform(X))


def build_robust(spec):
    return TransformedTargetRegressor(
        regressor=Pipeline(
            [
                ("denoiser", RawPCADenoiser(spec["rank"])),
                ("spectral", FoodSpectralTransform(spec["preprocessing"])),
                ("scale", StandardScaler()),
                ("model", regression(spec["model"], spec["params"])),
            ]
        ),
        transformer=StandardScaler(),
    )


def fit_robust(X, y, groups, cfg, seed):
    folds = shuffled_group_folds(groups, seed, cfg["inner_folds"])
    boards = []
    ranks = [r for r in cfg["ranks"] if r < min(len(a) for a, b in folds)]
    cached = {}
    for fold, (a, b) in enumerate(folds):
        pca = PCA(n_components=max(ranks), svd_solver="full").fit(X[a])
        scale = np.median(np.ptp(X[a], axis=1))
        rng = np.random.default_rng(40000 + seed + fold)
        noise = rng.normal(0, 1, X[b].shape)
        for rank in ranks:
            components = pca.components_[:rank]

            def denoise(Z):
                return (Z - pca.mean_) @ components.T @ components + pca.mean_

            train = denoise(X[a])
            copies = [
                denoise(X[b] + noise * scale * fraction)
                for fraction in cfg["validation_noise"]
            ]
            for prep in cfg["preprocessing"]:
                transform = FoodSpectralTransform(prep).fit(train)
                scaler = StandardScaler().fit(transform.transform(train))
                A = scaler.transform(transform.transform(train))
                B = [scaler.transform(transform.transform(z)) for z in copies]
                cached[(fold, rank, prep)] = (A, B)
    for rank in ranks:
        for prep in cfg["preprocessing"]:
            for name, grid in cfg["models"].items():
                for values in product(*grid.values()):
                    params = dict(zip(grid, values))
                    if params.get("n_components", 1) > rank:
                        continue
                    by_noise = [np.empty(len(y)) for _ in cfg["validation_noise"]]
                    for fold, (a, b) in enumerate(folds):
                        A, B = cached[(fold, rank, prep)]
                        model = TransformedTargetRegressor(
                            regressor=regression(name, params),
                            transformer=StandardScaler(),
                        ).fit(A, y[a])
                        for i, z in enumerate(B):
                            by_noise[i][b] = model.predict(z).ravel()
                    errors = [grouped_metrics(y, p, groups)["RMSEP"] for p in by_noise]
                    boards.append(
                        dict(
                            rank=rank,
                            preprocessing=prep,
                            model=name,
                            params=params,
                            clean_CV_RMSE=errors[0],
                            robust_CV_MSE=float(np.mean(np.asarray(errors) ** 2)),
                        )
                    )
    best_clean = min(r["clean_CV_RMSE"] for r in boards)
    eligible = [
        r
        for r in boards
        if r["clean_CV_RMSE"] <= cfg["clean_RMSE_guard_factor"] * best_clean
    ]
    winner = min(eligible, key=lambda r: r["robust_CV_MSE"])
    model = build_robust(winner).fit(X, y)
    return model, winner, boards


def worker(args):
    task, train, seed, label, cfg = args
    d = load_task(task)
    with threadpool_limits(limits=1):
        return label, fit_robust(
            d["X"][train], d["y"][train], d["groups"][train], cfg, seed
        )


def run(config="configs/nutrition_robust.yaml"):
    cfg = yaml.safe_load((ROOT / config).read_text())
    out = ROOT / cfg["output"]
    out.mkdir(exist_ok=True)
    if (out / "metadata.json").exists():
        raise FileExistsError("Completed robustness run exists")
    start = time.time()
    tasks = [
        "wheat_protein",
        "wheat_moisture",
        "corn_starch",
        "corn_oil",
        "tecator_fat",
    ]
    jobs = []
    mapping = {}
    for task in tasks:
        d = load_task(task)
        tr = d["train"]
        label = task + "__robust_final"
        jobs.append((task, tr, cfg["seed"], label, cfg))
        mapping[label] = (task, tr, d["test"], "final")
        for fold, (a, b) in enumerate(
            shuffled_group_folds(d["groups"][tr], cfg["seed"], cfg["outer_folds"])
        ):
            label = task + f"__robust_outer_{fold}"
            jobs.append((task, tr[a], cfg["seed"], label, cfg))
            mapping[label] = (task, tr[a], tr[b], "nested_cv")
    (out / "checkpoints").mkdir(exist_ok=True)
    records = []
    predictions = []
    selections = {}
    boards = []

    def evaluate(model, d, train, test, label, study, X, fraction=0.0, noise_seed=0):
        p = model.predict(X).ravel()
        records.append(
            dict(
                task=d["task"],
                run_id=label,
                study=study,
                pipeline="Denoised robust pipeline",
                noise_fraction=fraction,
                noise_seed=noise_seed,
                training_rows=len(train),
                training_groups=len(set(d["groups"][train])),
                test_rows=len(test),
                test_groups=len(set(d["groups"][test])),
                **grouped_metrics(d["y"][test], p, d["groups"][test]),
            )
        )
        predictions.extend(
            dict(
                task=d["task"],
                run_id=label,
                study=study,
                sample_id=i,
                group_id=g,
                noise_fraction=fraction,
                noise_seed=noise_seed,
                actual=a,
                predicted=b,
            )
            for i, g, a, b in zip(d["ids"][test], d["groups"][test], d["y"][test], p)
        )

    with ProcessPoolExecutor(max_workers=cfg["workers"]) as executor:
        for i, (label, (model, winner, table)) in enumerate(executor.map(worker, jobs)):
            task, tr, te, study = mapping[label]
            d = load_task(task)
            assert not set(d["groups"][tr]) & set(d["groups"][te])
            selections[label] = winner
            boards.extend(
                dict(run_id=label, **{**r, "params": json.dumps(r["params"])})
                for r in table
            )
            joblib.dump(
                dict(
                    model=model,
                    selection=winner,
                    fit_ids=d["ids"][tr].tolist(),
                    fit_groups=sorted(set(d["groups"][tr])),
                    task=task,
                    schema=dict(n_bands=d["X"].shape[1], units=d["metadata"]["units"]),
                ),
                out / "checkpoints" / f"{label}.joblib",
                compress=3,
            )
            evaluate(model, d, tr, te, label, study, d["X"][te])
            if study == "final":
                scale = np.median(np.ptp(d["X"][tr], axis=1))
                for fraction in cfg["validation_noise"][1:]:
                    for seed in cfg["noise_seeds"]:
                        evaluate(
                            model,
                            d,
                            tr,
                            te,
                            label,
                            "noise_stress",
                            d["X"][te]
                            + np.random.default_rng(seed).normal(
                                0, scale * fraction, d["X"][te].shape
                            ),
                            fraction,
                            seed,
                        )
                if task == "tecator_fat":
                    te = d["extras"]["fat_extrapolation_E1"]
                    evaluate(
                        model, d, tr, te, label, "fat_extrapolation_E1", d["X"][te]
                    )
                if task.startswith("corn_"):
                    for instrument, z in d["extras"].items():
                        test = d["test"]
                        evaluate(
                            model,
                            d,
                            tr,
                            test,
                            label,
                            "uncorrected_transfer_" + instrument,
                            z[test],
                        )
                        cal = joblib.load(
                            ROOT
                            / f"outputs/nutrition_v1/checkpoints/corn_transfer_{instrument}.joblib"
                        )["calibrator"]
                        evaluate(
                            model,
                            d,
                            tr,
                            test,
                            label,
                            "paired_transfer_" + instrument,
                            cal.transform(z[test]),
                        )
            print(
                f"{i+1}/{len(jobs)} denoised searches: {label} -> {winner}", flush=True
            )
    pd.DataFrame(records).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(boards).to_csv(out / "training_cv_candidates.csv", index=False)
    (out / "selected_pipelines.json").write_text(json.dumps(selections, indent=2))
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    (out / "metadata.json").write_text(
        json.dumps(
            dict(
                seconds=time.time() - start,
                selection="clean/noisy group CV with prespecified 1.5x clean-CV guard",
                test_selection=False,
                synthetic_training_rows=0,
            ),
            indent=2,
        )
    )
    print("Denoised robustness mode complete", flush=True)
