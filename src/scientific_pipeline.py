"""Fixed measured holdout; training-only tuning and augmentation. Run via main.py."""

import argparse
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import platform
import pickle
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import (
    KFold,
    GroupShuffleSplit,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from torch import nn

METRICS = ["Rp2", "RMSEP", "MAE", "RPD", "RPIQ", "Bias"]


def metrics(y, p):
    y, p = np.asarray(y).ravel(), np.asarray(p).ravel()
    if y.shape != p.shape or len(y) < 2 or not np.isfinite(p).all():
        raise ValueError("Invalid prediction alignment")
    e = p - y
    rmse = np.sqrt(np.mean(e**2))
    return dict(
        Rp2=r2_score(y, p),
        RMSEP=rmse,
        MAE=np.mean(abs(e)),
        RPD=np.std(y, ddof=1) / rmse if rmse else float("inf"),
        RPIQ=np.subtract(*np.percentile(y, [75, 25])) / rmse if rmse else float("inf"),
        Bias=e.mean(),
    )


class SpectralTransform(BaseEstimator, TransformerMixin):
    def __init__(self, method="snv"):
        self.method = method

    def fit(self, X, y=None):
        self.reference_ = np.mean(X, axis=0).copy()
        self.n_fit_samples_ = len(X)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if self.method == "snv":
            return (X - X.mean(1, keepdims=True)) / np.maximum(
                X.std(1, keepdims=True), 1e-12
            )
        if self.method == "1st":
            return savgol_filter(X, 11, 2, deriv=1, delta=5, axis=1)
        if self.method == "msc":
            coefficients = np.array([np.polyfit(self.reference_, row, 1) for row in X])
            return (X - coefficients[:, 1, None]) / np.where(
                abs(coefficients[:, 0, None]) < 1e-12, 1, coefficients[:, 0, None]
            )
        if self.method == "raw":
            return X.copy()
        raise ValueError(self.method)


def fixed_split(ids, seed):
    ids = np.asarray(ids)
    if len(set(ids)) != len(ids):
        raise ValueError(
            "Repeated lot IDs require explicit aggregated lot-level protocol; refusing row split"
        )
    tr, te = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(
            ids, groups=ids
        )
    )
    assert not set(ids[tr]) & set(ids[te])
    return tr, te


def augment(X, y, ids, method, ratio, seed, settings):
    """Input must contain exclusively this training fold's measured parents."""
    allowed = {
        "mild_noise",
        "moderate_noise",
        "offset",
        "tilt",
        "noise_baseline",
        "mixup",
        "combined",
        "intensity",
        "wavelength_shift",
    }
    if method not in allowed or ratio < 0 or not (len(X) == len(y) == len(ids)):
        raise ValueError("Invalid augmentation method, ratio or label/ID alignment")
    rng = np.random.default_rng(seed)
    n = int(len(X) * ratio)
    a = rng.integers(len(X), size=n)
    b = rng.integers(len(X), size=n)
    alpha = rng.uniform(0.2, 0.8, size=n) if method == "mixup" else np.ones(n)
    Z = alpha[:, None] * X[a] + (1 - alpha[:, None]) * X[b]
    labels = alpha * y[a] + (1 - alpha) * y[b]
    scale = float(np.median(np.ptp(X, axis=1)))
    noise_sd = (
        scale
        * settings[
            "moderate_fraction" if method == "moderate_noise" else "mild_fraction"
        ]
        if method in ["mild_noise", "moderate_noise", "noise_baseline", "combined"]
        else 0.0
    )
    offset = (
        rng.normal(0, scale * settings["baseline_fraction"], n)
        if method in ["offset", "noise_baseline", "combined"]
        else np.zeros(n)
    )
    tilt = (
        rng.normal(0, scale * settings["baseline_fraction"], n)
        if method in ["tilt", "noise_baseline", "combined"]
        else np.zeros(n)
    )
    intensity = (
        rng.normal(1, settings["intensity_sd"], n)
        if method in ["intensity", "combined"]
        else np.ones(n)
    )
    shifts = (
        rng.uniform(
            -settings.get("wavelength_shift_bound_nm", 0.05),
            settings.get("wavelength_shift_bound_nm", 0.05),
            n,
        )
        if method == "wavelength_shift"
        else np.zeros(n)
    )
    if method == "wavelength_shift":
        wavelengths = np.arange(X.shape[1]) * 5.0 + 950.0
        Z = np.array(
            [
                np.interp(wavelengths + shift, wavelengths, row)
                for row, shift in zip(Z, shifts)
            ]
        )
    Z = (
        Z * intensity[:, None]
        + rng.normal(0, noise_sd, Z.shape)
        + offset[:, None]
        + tilt[:, None] * np.linspace(-1, 1, X.shape[1])
    )
    provenance = pd.DataFrame(
        dict(
            parent_id=np.asarray(ids)[a],
            parent2_id=np.asarray(ids)[b],
            alpha=alpha,
            method=method,
            seed=seed,
            noise_sd=noise_sd,
            offset=offset,
            tilt=tilt,
            intensity=intensity,
            wavelength_shift_nm=shifts,
            target=labels,
        )
    )
    assert set(provenance.parent_id) <= set(ids) and set(provenance.parent2_id) <= set(
        ids
    )
    return np.vstack([X, Z]), np.r_[y, labels], provenance


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
            nn.Linear(256, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x[:, None, :]).flatten()


def fit_model(X, y, ids, name, method, seed, cfg, aug_method="none", ratio=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    history = []

    def expanded(a, b, c):
        return (
            augment(a, b, c, aug_method, ratio, seed, cfg["augmentation"])
            if ratio
            else (a, b, pd.DataFrame())
        )

    if name == "CNN":
        # Split measured parents BEFORE augmentation and fit all statistics on subtraining only.
        a, b = train_test_split(
            np.arange(len(X)),
            test_size=cfg["cnn"]["validation_fraction"],
            random_state=seed,
        )
        xx, yy, prov = expanded(X[a], y[a], ids[a])
        transform = SpectralTransform(method).fit(xx)
        scaler = StandardScaler().fit(transform.transform(xx))
        tx = torch.tensor(
            scaler.transform(transform.transform(xx)), dtype=torch.float32
        )
        vx = torch.tensor(
            scaler.transform(transform.transform(X[b])), dtype=torch.float32
        )
        mean, std = float(yy.mean()), max(float(yy.std()), 1e-8)
        ty = torch.tensor((yy - mean) / std, dtype=torch.float32)
        vy = torch.tensor((y[b] - mean) / std, dtype=torch.float32)
        model = CNN()
        opt = torch.optim.Adam(
            model.parameters(),
            lr=cfg["cnn"]["lr"],
            weight_decay=cfg["cnn"]["weight_decay"],
        )
        best = float("inf")
        stale = 0
        state = None
        generator = torch.Generator().manual_seed(seed)
        for epoch in range(cfg["cnn"]["epochs"]):
            model.train()
            losses = []
            for batch in torch.randperm(len(tx), generator=generator).split(
                cfg["cnn"]["batch_size"]
            ):
                opt.zero_grad()
                loss = nn.functional.mse_loss(model(tx[batch]), ty[batch])
                loss.backward()
                opt.step()
                losses.append(loss.item())
            model.eval()
            with torch.no_grad():
                val = nn.functional.mse_loss(model(vx), vy).item()
            history.append(
                dict(
                    epoch=epoch + 1, training_loss=np.mean(losses), validation_loss=val
                )
            )
            if val < best - 1e-7:
                best = val
                state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
            if stale >= cfg["cnn"]["patience"]:
                break
        model.load_state_dict(state)
        model.eval()
        artifact = dict(
            state_dict=state,
            transform=transform,
            scaler=scaler,
            y_mean=mean,
            y_std=std,
            architecture="CNN 1-16-32; kernels 7,5; pool8; dense32; dropout0.2",
            fit_parent_ids=ids[a].tolist(),
            validation_parent_ids=ids[b].tolist(),
        )

        def predict(z):
            with torch.no_grad():
                return (
                    model(
                        torch.tensor(
                            scaler.transform(transform.transform(z)),
                            dtype=torch.float32,
                        )
                    ).numpy()
                    * std
                    + mean
                )

        return (
            predict,
            artifact,
            history,
            prov,
            dict(
                validation_mse_standardized=best,
                epochs=len(history),
                measured_fit=len(a),
                measured_validation=len(b),
            ),
        )
    # Tune on measured fold validation: synthetics are regenerated inside each fold.
    folds = list(KFold(cfg["cv_folds"], shuffle=True, random_state=seed).split(X))
    defaults = {
        "PLSR": {"n_components": [1, 2, 4, 6, 8, 12, 15]},
        "Ridge": {"alpha": [0.0001, 0.01, 1, 100]},
        "SVR": {"C": [1, 100], "gamma": ["scale", 0.001], "epsilon": [0.01, 0.1]},
    }
    if name not in defaults:
        raise ValueError(f"Unsupported model: {name}")
    grid = cfg.get("model_grids", {}).get(name, defaults[name])
    candidates = [dict(zip(grid, values)) for values in product(*grid.values())]
    if name == "PLSR":
        candidates = [
            p for p in candidates if p["n_components"] < min(len(a) for a, b in folds)
        ]

    def build(params):
        estimator = (
            PLSRegression(**params)
            if name == "PLSR"
            else Ridge(**params) if name == "Ridge" else SVR(**params)
        )
        return Pipeline(
            [
                ("spectral", SpectralTransform(method)),
                ("scale", StandardScaler()),
                ("model", estimator),
            ]
        )

    scores = []
    for params in candidates:
        errors = []
        for a, b in folds:
            xx, yy, _ = expanded(X[a], y[a], ids[a])
            estimator = build(params).fit(xx, yy)
            errors.extend((estimator.predict(X[b]).ravel() - y[b]) ** 2)
        scores.append(np.mean(errors))
    selected = candidates[int(np.argmin(scores))]
    xx, yy, prov = expanded(X, y, ids)
    estimator = build(selected).fit(xx, yy)
    return (
        lambda z: estimator.predict(z).ravel(),
        estimator,
        history,
        prov,
        dict(params=selected, inner_RMSE=float(np.sqrt(min(scores)))),
    )


def execute_fit(task):
    torch.set_num_threads(1)
    study, subset, aug, ratio, seed, target, name, X, y, ids, te, cfg, out, existing = (
        task
    )
    run_id = f"{study}_{len(subset)}_{aug}_{ratio}_{seed}_{target}_{name}"
    path = Path(out) / "checkpoints" / f"{run_id}.joblib"
    if path.exists() and run_id in existing:
        artifact = joblib.load(path)
        if name == "CNN":
            model = CNN()
            model.load_state_dict(artifact["state_dict"])
            model.eval()
            with torch.no_grad():
                prediction = (
                    model(
                        torch.tensor(
                            artifact["scaler"].transform(
                                artifact["transform"].transform(X[te])
                            ),
                            dtype=torch.float32,
                        )
                    ).numpy()
                    * artifact["y_std"]
                    + artifact["y_mean"]
                )
            # Preserve original subtraining order used by train_test_split.
            a, _ = train_test_split(
                np.arange(len(subset)),
                test_size=cfg["cnn"]["validation_fraction"],
                random_state=seed,
            )
            parents = subset[a]
        else:
            prediction = artifact.predict(X[te]).ravel()
            parents = subset
        provenance = (
            augment(
                X[parents],
                y[parents],
                ids[parents],
                aug,
                ratio,
                seed,
                cfg["augmentation"],
            )[2]
            if ratio
            else pd.DataFrame()
        )
        return (
            run_id,
            prediction,
            None,
            [],
            provenance,
            json.loads(existing[run_id]["details"]),
        )
    predict, artifact, history, provenance, details = fit_model(
        X[subset],
        y[subset],
        ids[subset],
        name,
        cfg["preprocessing"][target],
        seed,
        cfg,
        aug,
        ratio,
    )
    return run_id, predict(X[te]), pickle.dumps(artifact), history, provenance, details


def run(config):
    started = time.time()
    cfg = yaml.safe_load(Path(config).read_text())
    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "experiment_metadata.csv").exists():
        raise FileExistsError(
            "Choose a new output directory; completed runs are immutable"
        )
    if (
        cfg["split_strategy"] != "random_group_holdout"
        or cfg["feature_selection"] != "none"
    ):
        raise ValueError("Unsupported split or feature selection protocol")
    df = pd.read_csv(cfg["data"])
    bands = sorted([c for c in df if c.replace(".", "", 1).isdigit()], key=float)
    X = df[bands].to_numpy(float)
    ids = df.ID.to_numpy()
    assert X.shape == (150, 141) and np.isfinite(X).all()
    assert np.array_equal(
        np.asarray(bands, float), np.arange(950, 1651, 5)
    ), "Unexpected wavelength grid"
    tr, te = fixed_split(ids, cfg["split_seed"])
    assert len(tr) == 120 and len(te) == 30
    digest = hashlib.sha256(Path(cfg["data"]).read_bytes()).hexdigest()
    split = dict(
        train_ids=ids[tr].tolist(),
        test_ids=ids[te].tolist(),
        strategy=cfg["split_strategy"],
        seed=cfg["split_seed"],
        data_sha256=digest,
    )
    if (out / "config.yaml").exists():
        old = yaml.safe_load((out / "config.yaml").read_text())
        assert {k: v for k, v in old.items() if k != "workers"} == {
            k: v for k, v in cfg.items() if k != "workers"
        }, "Resume configuration changed; choose a fresh output directory"
        assert (
            json.loads((out / "split.json").read_text()) == split
        ), "Resume dataset or split changed"
    (out / "split.json").write_text(json.dumps(split, indent=2))
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    records = []
    predictions = []
    all_prov = []
    jobs = []
    for seed in cfg["seeds"]:
        order = np.random.default_rng(seed).permutation(tr)
        for n in cfg["subset_sizes"]:
            jobs.append(("learning_curve", order[:n], "none", 0, seed))
        jobs.append(("augmentation", tr, "none", 0, seed))
        for method in cfg["augmentation"]["methods"]:
            for ratio in cfg["augmentation"]["ratios"]:
                jobs.append(("augmentation", tr, method, ratio, seed))
    progress = out / "metrics_in_progress.csv"
    existing = (
        {row["run_id"]: row for row in pd.read_csv(progress).to_dict("records")}
        if progress.exists()
        else {}
    )
    tasks = []
    for study, subset, aug, ratio, seed in jobs:
        for target in ["protein", "moisture"]:
            y = df[target.capitalize()].to_numpy(float)
            for name in cfg["models"]:
                tasks.append(
                    (
                        study,
                        subset,
                        aug,
                        ratio,
                        seed,
                        target,
                        name,
                        X,
                        y,
                        ids,
                        te,
                        cfg,
                        str(out),
                        existing,
                    )
                )
    with ProcessPoolExecutor(max_workers=cfg.get("workers", 4)) as executor:
        for step, (task, result) in enumerate(
            zip(tasks, executor.map(execute_fit, tasks, chunksize=1))
        ):
            study, subset, aug, ratio, seed, target, name, _, y, _, _, _, _, _ = task
            run_id, p, artifact, history, prov, details = result
            score = metrics(y[te], p)
            if len(prov):
                assert not set(prov.parent_id) & set(ids[te]) and not set(
                    prov.parent2_id
                ) & set(ids[te])
                prov["run_id"] = run_id
                all_prov.append(prov)
            fit_real = details.get("measured_fit", len(subset))
            row = dict(
                run_id=run_id,
                study=study,
                target=target,
                model=name,
                seed=seed,
                real_training_samples=len(subset),
                real_fitting_samples=fit_real,
                validation_samples=details.get("measured_validation", 0),
                synthetic_training_samples=len(prov),
                total_training_samples=len(subset) + len(prov),
                total_fitting_samples=fit_real + len(prov),
                fixed_test_samples=len(te),
                augmentation=aug,
                ratio=ratio,
                details=json.dumps(details),
                **score,
            )
            records.append(row)
            predictions.extend(
                dict(
                    run_id=run_id,
                    target=target,
                    model=name,
                    sample_id=i,
                    actual=float(a),
                    predicted=float(b),
                    residual=float(b - a),
                    study=study,
                    real_training_samples=len(subset),
                    augmentation=aug,
                    ratio=ratio,
                    seed=seed,
                )
                for i, a, b in zip(ids[te], y[te], p)
            )
            checkpoint = out / "checkpoints"
            checkpoint.mkdir(exist_ok=True)
            if artifact is not None:
                joblib.dump(
                    pickle.loads(artifact), checkpoint / f"{run_id}.joblib", compress=3
                )
            if history:
                pd.DataFrame(history).to_csv(
                    checkpoint / f"{run_id}_history.csv", index=False
                )
            pd.DataFrame(records).to_csv(progress, index=False)
            if (step + 1) % 8 == 0:
                print(f"{(step+1)//8}/{len(jobs)} conditions finished", flush=True)
    results = pd.DataFrame(records)
    pred = pd.DataFrame(predictions)
    results.to_csv(out / "sample_size_comparison.csv", index=False)
    for target in ["protein", "moisture"]:
        results[
            (results.target == target) & (results.study == "learning_curve")
        ].to_csv(out / f"genuine_learning_curve_{target}.csv", index=False)
        results[(results.target == target) & (results.study == "augmentation")].to_csv(
            out / f"augmentation_comparison_{target}.csv", index=False
        )
        pred[pred.target == target].to_csv(
            out / f"predictions_{target}.csv", index=False
        )
    pred.to_csv(out / "residual_analysis.csv", index=False)
    (
        pd.concat(all_prov, ignore_index=True).to_csv(
            out / "augmentation_provenance.csv", index=False
        )
        if all_prov
        else None
    )
    grouping = [
        "study",
        "target",
        "model",
        "real_training_samples",
        "real_fitting_samples",
        "validation_samples",
        "synthetic_training_samples",
        "total_fitting_samples",
        "fixed_test_samples",
        "augmentation",
        "ratio",
    ]
    summary = results.groupby(grouping)[METRICS].agg(["mean", "std"]).reset_index()
    summary.columns = [
        "_".join(c).rstrip("_") if isinstance(c, tuple) else c for c in summary.columns
    ]
    summary.to_csv(out / "summary.csv", index=False)
    metadata = dict(
        data_sha256=digest,
        original_samples=len(df),
        train_samples=len(tr),
        test_samples=len(te),
        seconds=time.time() - started,
        python=platform.python_version(),
        platform=platform.platform(),
        torch=torch.__version__,
        numpy=np.__version__,
        seeds=json.dumps(cfg["seeds"]),
        split=json.dumps(split),
        configuration=json.dumps(cfg),
    )
    pd.DataFrame([metadata]).to_csv(out / "experiment_metadata.csv", index=False)
    (out / "dashboard.json").write_text(
        json.dumps(
            dict(metadata=metadata, summary=summary.fillna(0).to_dict("records")),
            indent=2,
        )
    )
    from src.scientific_plots import generate

    generate(out, X[tr], np.asarray(bands, float), cfg)
    print(f"Completed {len(results)} fits in {time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sample_scaling.yaml")
    run(parser.parse_args().config)
