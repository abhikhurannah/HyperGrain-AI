"""Training-only robust pipeline selection, nested CV and frozen-holdout stress tests."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import hashlib
import json
import time
import joblib
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, detrend
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
import yaml
from src.scientific_pipeline import metrics


class RobustSpectralTransform(BaseEstimator, TransformerMixin):
    def __init__(self, method="sg_snv_25"):
        self.method = method

    def fit(self, X, y=None):
        self.reference_ = np.asarray(X).mean(axis=0).copy()
        self.n_fit_samples_ = len(X)
        return self

    def transform(self, X):
        if not hasattr(self, "reference_"):
            raise RuntimeError("Fit on training data first")
        X = np.asarray(X, float).copy()
        method = self.method
        if method == "raw":
            return X
        if method == "msc":
            coefficients = np.array([np.polyfit(self.reference_, row, 1) for row in X])
            return (X - coefficients[:, 1, None]) / np.where(
                abs(coefficients[:, 0, None]) < 1e-12, 1, coefficients[:, 0, None]
            )
        if method == "detrend_sg_snv":
            X = detrend(X, axis=1, type="linear")
        if method.startswith("sg_") or method == "detrend_sg_snv":
            window = 15 if method == "sg_snv_15" else 25
            deriv = 1 if method == "sg_d1_25" else 2 if method == "sg_d2_25" else 0
            X = savgol_filter(X, window, 3, deriv=deriv, delta=5, axis=1)
            if deriv:
                return X
        if method in ["snv", "sg_snv_15", "sg_snv_25", "detrend_sg_snv"]:
            return (X - X.mean(1, keepdims=True)) / np.maximum(
                X.std(1, keepdims=True), 1e-12
            )
        raise ValueError(method)


def spectral_scale(X):
    return float(np.median(np.ptp(X, axis=1)))


def corrupt(X, scale, fraction, seed, baseline_fraction=0.002):
    """Generate challenge copies; scale is supplied by the measured fitting fold."""
    if fraction == 0:
        return np.asarray(X).copy()
    rng = np.random.default_rng(seed)
    offset = rng.normal(0, scale * baseline_fraction, (len(X), 1))
    tilt = rng.normal(0, scale * baseline_fraction, (len(X), 1))
    return (
        X
        + rng.normal(0, scale * fraction, X.shape)
        + offset
        + tilt * np.linspace(-1, 1, X.shape[1])
    )


def build(spec, seed):
    params = spec["params"].copy()
    family = spec["model"]
    steps = [
        ("spectral", RobustSpectralTransform(spec["preprocessing"])),
        ("scale", StandardScaler()),
    ]
    if family == "PLSR":
        model = PLSRegression(**params)
    elif family == "Ridge":
        model = Ridge(**params)
    elif family == "SVR":
        model = SVR(**params)
    elif family == "KernelRidge":
        model = KernelRidge(kernel="rbf", **params)
    elif family == "ExtraTrees":
        model = ExtraTreesRegressor(
            n_estimators=64, random_state=seed, n_jobs=1, **params
        )
    elif family == "PCR":
        steps.append(
            ("pca", PCA(n_components=params.pop("n_components"), svd_solver="full"))
        )
        model = Ridge(**params)
    else:
        raise ValueError(family)
    return Pipeline(steps + [("model", model)])


def candidates(cfg, min_fold):
    for prep in cfg["preprocessing"]:
        for name, grid in cfg["model_grids"].items():
            for values in product(*grid.values()):
                params = dict(zip(grid, values))
                if params.get("n_components", 1) >= min_fold:
                    continue
                yield dict(model=name, preprocessing=prep, params=params)


def select_pipeline(X, y, ids, cfg, seed):
    """No test arguments: select whole pipeline by training-fold clean/noisy MSE."""
    if len(set(ids)) != len(ids):
        raise ValueError("Measured parents must be unique")
    folds = list(KFold(cfg["cv_folds"], shuffle=True, random_state=seed).split(X))
    validation = []
    for fold, (a, b) in enumerate(folds):
        scale = spectral_scale(X[a])
        validation.append(
            [
                (
                    fraction,
                    corrupt(
                        X[b],
                        scale,
                        fraction,
                        seed + 10000 + fold,
                        cfg["baseline_fraction"],
                    ),
                )
                for fraction in cfg["validation_noise_fractions"]
            ]
        )
    leaderboard = []
    for candidate in candidates(cfg, min(len(a) for a, b in folds)):
        errors = {float(f): [] for f in cfg["validation_noise_fractions"]}
        for (a, b), conditions in zip(folds, validation):
            model = build(candidate, seed).fit(X[a], y[a])
            for fraction, z in conditions:
                errors[fraction].extend((model.predict(z).ravel() - y[b]) ** 2)
        objective = float(np.mean([np.mean(v) for v in errors.values()]))
        leaderboard.append(
            dict(
                **candidate,
                objective_MSE=objective,
                clean_RMSECV=float(np.sqrt(np.mean(errors[0.0]))),
                stress_RMSECV=float(np.sqrt(np.mean(errors[max(errors)]))),
            )
        )
    winner = min(leaderboard, key=lambda r: r["objective_MSE"])
    model = build(winner, seed).fit(X, y)
    return model, winner, leaderboard


def expanded(X, y, ids, count, method, seed, maximum=350):
    if count == 0:
        return X.copy(), y.copy(), pd.DataFrame()
    rng = np.random.default_rng(seed)
    parent = rng.integers(len(X), size=maximum)
    fraction = {"duplicate_control": 0.0, "mild_noise": 0.001, "moderate_noise": 0.005}[
        method
    ]
    z = X[parent].copy() + rng.normal(
        0, spectral_scale(X) * fraction, (maximum, X.shape[1])
    )
    p = pd.DataFrame(
        dict(
            parent_id=ids[parent[:count]],
            method=method,
            seed=seed,
            noise_fraction=fraction,
            noise_sd=spectral_scale(X) * fraction,
            target=y[parent[:count]],
        )
    )
    return np.vstack([X, z[:count]]), np.r_[y, y[parent[:count]]], p


def selection_task(task):
    X, y, ids, cfg, seed, label = task
    with threadpool_limits(limits=1):
        model, winner, table = select_pipeline(X, y, ids, cfg, seed)
    return label, model, winner, table


def run(config):
    start = time.time()
    cfg = yaml.safe_load(Path(config).read_text())
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metadata.json").exists():
        raise FileExistsError("Use a fresh output directory")
    df = pd.read_csv(cfg["data"])
    bands = sorted([c for c in df if c.isdigit()], key=float)
    X = df[bands].to_numpy(float)
    ids = df.ID.to_numpy()
    split = json.loads(Path(cfg["split_manifest"]).read_text())
    assert (
        hashlib.sha256(Path(cfg["data"]).read_bytes()).hexdigest()
        == split["data_sha256"]
    )
    tr = np.flatnonzero(np.isin(ids, split["train_ids"]))
    te = np.flatnonzero(np.isin(ids, split["test_ids"]))
    assert len(tr) == 120 and len(te) == 30 and not set(ids[tr]) & set(ids[te])
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    (out / "split.json").write_text(json.dumps(split, indent=2))
    checkpoint = out / "checkpoints"
    checkpoint.mkdir(exist_ok=True)
    tasks = []
    mapping = {}
    for target in ["protein", "moisture"]:
        y = df[target.capitalize()].to_numpy(float)
        for fold, (a, b) in enumerate(
            KFold(
                cfg["outer_folds"], shuffle=True, random_state=cfg["selection_seed"]
            ).split(tr)
        ):
            label = f"nested_{target}_{fold}"
            tasks.append(
                (X[tr[a]], y[tr[a]], ids[tr[a]], cfg, cfg["selection_seed"], label)
            )
            mapping[label] = ("nested", target, tr[a], tr[b], cfg["selection_seed"])
        label = f"final_{target}"
        tasks.append((X[tr], y[tr], ids[tr], cfg, cfg["selection_seed"], label))
        mapping[label] = ("final", target, tr, te, cfg["selection_seed"])
        for seed in cfg["seeds"]:
            order = np.random.default_rng(seed).permutation(tr)
            for n in cfg["subset_sizes"]:
                subset = np.sort(order[:n])
                label = f"learning_{target}_{seed}_{n}"
                tasks.append((X[subset], y[subset], ids[subset], cfg, seed, label))
                mapping[label] = ("learning", target, subset, te, seed)
    records = []
    predictions = []
    nested = []
    leaderboards = []
    selected = {}
    provenance = []
    members = []

    def evaluate(
        model,
        target,
        test,
        train,
        label,
        study,
        seed,
        model_label="RobustSelected",
        **extra,
    ):
        y = df[target.capitalize()].to_numpy(float)
        for fraction in cfg["noise_test_fractions"]:
            for challenge_seed in ([0] if fraction == 0 else cfg["seeds"]):
                z = corrupt(
                    X[test],
                    spectral_scale(X[train]),
                    fraction,
                    challenge_seed + 20000,
                    cfg["baseline_fraction"],
                )
                p = model.predict(z).ravel()
                row = dict(
                    run_id=label,
                    target=target,
                    model=model_label,
                    study=study,
                    seed=seed,
                    noise_fraction=fraction,
                    challenge_seed=challenge_seed,
                    real_training_samples=len(train),
                    test_samples=len(test),
                    **extra,
                    **metrics(y[test], p),
                )
                records.append(row)
                predictions.extend(
                    dict(
                        run_id=label,
                        target=target,
                        study=study,
                        model=model_label,
                        sample_id=i,
                        actual=a,
                        predicted=b,
                        noise_fraction=fraction,
                        challenge_seed=challenge_seed,
                        seed=seed,
                    )
                    for i, a, b in zip(ids[test], y[test], p)
                )

    with ProcessPoolExecutor(max_workers=cfg["workers"]) as executor:
        for number, (label, model, winner, table) in enumerate(
            executor.map(selection_task, tasks)
        ):
            study, target, train, test, seed = mapping[label]
            y = df[target.capitalize()].to_numpy(float)
            winner = dict(run_id=label, **winner)
            selected[label] = winner
            for row in table:
                leaderboards.append(
                    {**row, "run_id": label, "params": json.dumps(row["params"])}
                )
            joblib.dump(
                dict(model=model, selection=winner, fit_parent_ids=ids[train].tolist()),
                checkpoint / f"{label}.joblib",
                compress=3,
            )
            members.extend(dict(run_id=label, sample_id=i) for i in ids[train])
            if study == "nested":
                for fraction in cfg["validation_noise_fractions"]:
                    z = corrupt(
                        X[test],
                        spectral_scale(X[train]),
                        fraction,
                        30000 + number,
                        cfg["baseline_fraction"],
                    )
                    nested.append(
                        dict(
                            run_id=label,
                            target=target,
                            noise_fraction=fraction,
                            **metrics(y[test], model.predict(z).ravel()),
                        )
                    )
            else:
                evaluate(
                    model,
                    target,
                    test,
                    train,
                    label,
                    study,
                    seed,
                    selected_model=winner["model"],
                    preprocessing=winner["preprocessing"],
                    synthetic_training_samples=0,
                    nominal_total_N=len(train) + len(te),
                )
                if study == "final":
                    # Baseline selected by its original clean training CV, not test performance.
                    from src.scientific_pipeline import fit_model

                    original = yaml.safe_load(
                        Path("configs/sample_scaling.yaml").read_text()
                    )
                    predict, baseline, _, _, _ = fit_model(
                        X[tr],
                        y[tr],
                        ids[tr],
                        "PLSR",
                        original["preprocessing"][target],
                        cfg["selection_seed"],
                        original,
                    )
                    evaluate(
                        baseline,
                        target,
                        te,
                        tr,
                        f"baseline_{target}",
                        "baseline",
                        cfg["selection_seed"],
                        model_label="OriginalPLSR",
                        selected_model="PLSR",
                        preprocessing=original["preprocessing"][target],
                        synthetic_training_samples=0,
                        nominal_total_N=150,
                    )
                    joblib.dump(
                        dict(model=baseline, fit_parent_ids=ids[tr].tolist()),
                        checkpoint / f"baseline_{target}.joblib",
                        compress=3,
                    )
                    for seed in cfg["seeds"]:
                        for method in cfg["augmentation_methods"]:
                            for count in cfg["synthetic_counts"][1:]:
                                xx, yy, prov = expanded(
                                    X[tr], y[tr], ids[tr], count, method, seed
                                )
                                assert not set(prov.parent_id) & set(ids[te])
                                augmented = build(winner, seed).fit(xx, yy)
                                run_id = f"aug_{target}_{method}_{count}_{seed}"
                                prov["run_id"] = run_id
                                provenance.append(prov)
                                # Clean holdout and challenge copies: original labels/IDs remain unchanged.
                                evaluate(
                                    augmented,
                                    target,
                                    te,
                                    tr,
                                    run_id,
                                    "augmentation",
                                    seed,
                                    selected_model=winner["model"],
                                    preprocessing=winner["preprocessing"],
                                    synthetic_training_samples=count,
                                    nominal_total_N=150 + count,
                                    augmentation=method,
                                )
                                joblib.dump(
                                    dict(
                                        model=augmented,
                                        fit_parent_ids=ids[tr].tolist(),
                                        selection=winner,
                                    ),
                                    checkpoint / f"{run_id}.joblib",
                                    compress=3,
                                )
            print(
                f'{number+1}/{len(tasks)} pipeline searches complete: {label} -> {winner["preprocessing"]} + {winner["model"]}',
                flush=True,
            )
    result = pd.DataFrame(records)
    result.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(nested).to_csv(out / "nested_cv.csv", index=False)
    pd.DataFrame(leaderboards).to_csv(out / "training_cv_leaderboard.csv", index=False)
    pd.DataFrame(members).to_csv(out / "training_ids.csv", index=False)
    pd.concat(provenance).to_csv(out / "augmentation_provenance.csv", index=False)
    (out / "selected_pipelines.json").write_text(json.dumps(selected, indent=2))
    group = [
        "target",
        "study",
        "model",
        "real_training_samples",
        "synthetic_training_samples",
        "nominal_total_N",
        "noise_fraction",
        "selected_model",
        "preprocessing",
    ]
    result["augmentation"] = result.get("augmentation", "none").fillna("none")
    group.append("augmentation")
    summary = (
        result.groupby(group)[["Rp2", "RMSEP", "MAE", "RPD", "Bias"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["_".join(c).rstrip("_") for c in summary.columns]
    summary.to_csv(out / "summary.csv", index=False)
    metadata = dict(
        seconds=time.time() - start,
        selection_uses_final_test=False,
        prior_holdout_already_exposed=True,
        selection_objective=cfg["selection_objective"],
        original_samples=150,
        fixed_test_samples=30,
        searches=len(tasks),
        evaluation_rows=len(result),
        candidate_count=len(table),
        source_hash=split["data_sha256"],
        caveat="Exploratory iteration on an already reported holdout; external confirmation required. Challenge spectra are simulated copies, not new measured lots.",
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (out / "dashboard.json").write_text(
        json.dumps(
            dict(metadata=metadata, summary=summary.fillna(0).to_dict("records")),
            indent=2,
        )
    )
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/robustness.yaml")
    from src.robustness import run as canonical_run

    canonical_run(p.parse_args().config)
