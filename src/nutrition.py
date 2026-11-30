"""New food-composition pipelines: grouped validation, target scaling and OOF ensembles."""

from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import hashlib, json, time
import joblib, numpy as np, pandas as pd, yaml
from scipy.io import loadmat
from scipy.signal import savgol_filter
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from src.scientific_pipeline import metrics

ROOT = Path(__file__).resolve().parents[1]


class FoodSpectralTransform(BaseEstimator, TransformerMixin):
    def __init__(self, method="raw"):
        self.method = method

    def fit(self, X, y=None):
        self.reference_ = np.asarray(X).mean(0).copy()
        self.n_fit_samples_ = len(X)
        return self

    def transform(self, X):
        if not hasattr(self, "reference_"):
            raise RuntimeError("Fit training reference first")
        X = np.asarray(X, float).copy()
        m = self.method
        if m == "raw":
            return X
        if m == "snv":
            return (X - X.mean(1, keepdims=True)) / np.maximum(
                X.std(1, keepdims=True), 1e-12
            )
        if m == "msc":
            coefficients = np.array([np.polyfit(self.reference_, r, 1) for r in X])
            return (X - coefficients[:, 1, None]) / np.where(
                abs(coefficients[:, 0, None]) < 1e-12, 1, coefficients[:, 0, None]
            )
        if m == "wheat_first":
            return savgol_filter(X, 11, 2, deriv=1, delta=1, axis=1)
        window = int(m.rsplit("_", 1)[1])
        smooth = savgol_filter(X, window, 3, axis=1)
        if m.startswith("sg_snv"):
            return (smooth - smooth.mean(1, keepdims=True)) / np.maximum(
                smooth.std(1, keepdims=True), 1e-12
            )
        if m.startswith("sg_first"):
            return savgol_filter(X, window, 3, deriv=1, delta=1, axis=1)
        if m.startswith("sg_second"):
            return savgol_filter(X, window, 3, deriv=2, delta=1, axis=1)
        if m.startswith("multi_view"):
            return np.hstack(
                [
                    smooth,
                    savgol_filter(X, window, 3, deriv=1, axis=1),
                    savgol_filter(X, window, 3, deriv=2, axis=1),
                ]
            )
        raise ValueError(m)


class DimensionScaledGP(RegressorMixin, BaseEstimator):
    def __init__(self, length_factor=1.0, noise_alpha=0.001):
        self.length_factor = length_factor
        self.noise_alpha = noise_alpha

    def fit(self, X, y):
        self.model_ = GaussianProcessRegressor(
            kernel=RBF(self.length_factor * np.sqrt(X.shape[1])),
            alpha=self.noise_alpha,
            optimizer=None,
            normalize_y=False,
        ).fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


class ConvexOOFEnsemble(RegressorMixin, BaseEstimator):
    """Weights learned from training-only out-of-fold predictions, never holdout labels."""

    def __init__(self, members=None, weights=None):
        self.members = members
        self.weights = weights

    def predict(self, X):
        return np.column_stack(
            [m.predict(X).ravel() for m in self.members]
        ) @ np.asarray(self.weights)


def load_task(name):
    if name.startswith("wheat_"):
        d = pd.read_csv(ROOT / "data/sensAIfood_Perten/Wheat_sensAIfood_Perten.csv")
        cols = sorted([c for c in d if c.isdigit()], key=float)
        ids = d.ID.to_numpy()
        split = json.loads((ROOT / "outputs/corrected/split.json").read_text())
        tr = np.flatnonzero(np.isin(ids, split["train_ids"]))
        te = np.flatnonzero(np.isin(ids, split["test_ids"]))
        if (
            hashlib.sha256(
                (
                    ROOT / "data/sensAIfood_Perten/Wheat_sensAIfood_Perten.csv"
                ).read_bytes()
            ).hexdigest()
            != split["data_sha256"]
        ):
            raise ValueError("Wheat data changed relative to frozen split manifest")
        target = name.split("_", 1)[1]
        X = d[cols].to_numpy(float)
        y = d[target.capitalize()].to_numpy(float)
        return dict(
            task=name,
            dataset="wheat",
            target=target,
            X=X,
            y=y,
            ids=ids,
            groups=ids.copy(),
            train=tr,
            test=te,
            wavelengths=np.asarray(cols, float),
            baseline_prep="snv" if target == "protein" else "wheat_first",
            extras={},
            metadata=dict(
                rows=len(d),
                train_rows=len(tr),
                test_rows=len(te),
                units="original reported percentage scale; basis caveat retained",
                source="existing sensAIfood Perten CSV",
            ),
        )
    if name.startswith("corn_"):
        mat = loadmat(
            ROOT / "data/external_verified/corn_verified.mat", simplify_cells=True
        )
        labels = [str(v).strip().lower() for v in mat["propvals"]["label"][1, 0]]
        target = name.split("_", 1)[1]
        assert labels == ["moisture", "oil", "protein", "starch"]
        X = np.asarray(mat["m5spec"]["data"], float)
        y = mat["propvals"]["data"][:, labels.index(target)]
        wl = np.asarray(mat["m5spec"]["axisscale"][1, 0], float)
        ids = np.array([f"corn_{i+1:03d}" for i in range(80)])
        tr, te = next(
            GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=2026).split(
                X, groups=ids
            )
        )
        assert X.shape == (80, 700) and np.array_equal(wl, np.arange(1100, 2500, 2))
        extras = {
            key: np.asarray(mat[key]["data"], float) for key in ["mp5spec", "mp6spec"]
        }
        return dict(
            task=name,
            dataset="corn",
            target=target,
            X=X,
            y=y,
            ids=ids,
            groups=ids.copy(),
            train=tr,
            test=te,
            wavelengths=wl,
            baseline_prep="raw",
            extras=extras,
            metadata=dict(
                rows=80,
                train_rows=64,
                test_rows=16,
                units="source composition scale; percent convention, concentration basis/assays not specified in archive",
                source="https://eigenvector.com/resources/data-sets/",
                source_file="data/external_verified/corn_verified.mat",
                input_sha256=hashlib.sha256(
                    (ROOT / "data/external_verified/corn_verified.mat").read_bytes()
                ).hexdigest(),
                target_column=labels.index(target),
                row_identity="source row alignment; same 80 samples across instruments",
                signal="used as supplied; no optical conversion",
                redistribution="source downloadable; no explicit general redistribution license located; raw corn excluded from new delivery archive",
            ),
        )
    if name == "tecator_fat":
        text = (ROOT / "data/external_verified/tecator.txt").read_text()
        a = np.fromstring(
            text.rsplit("extrapolation_examples=25", 1)[1], sep=" "
        ).reshape(240, 125)
        X = a[:, :100]
        Y = a[:, 122:]
        ids = np.array([f"tecator_{i+1:03d}" for i in range(240)])
        groups = np.array(["reference_" + "|".join(map(str, row)) for row in Y])
        te = np.arange(172, 215)
        blocked = set(groups[te])
        tr = np.array([i for i in range(172) if groups[i] not in blocked])
        assert (
            len(tr) == 158
            and len(set(groups[tr])) == 136
            and not set(groups[tr]) & set(groups[te])
        )
        assert len(np.unique(X[:215], axis=0)) == 193
        for i in te:
            assert not any(np.array_equal(X[i], X[j]) for j in tr)
        return dict(
            task=name,
            dataset="tecator",
            target="fat",
            X=X,
            y=Y[:, 1],
            ids=ids,
            groups=groups,
            train=tr,
            test=te,
            wavelengths=np.linspace(850, 1050, 100),
            baseline_prep="raw",
            extras={"fat_extrapolation_E1": np.arange(215, 223)},
            metadata=dict(
                rows=240,
                original_interpolation_rows=215,
                train_rows=len(tr),
                train_groups=136,
                test_rows=43,
                test_groups=42,
                excluded_training_rows=[str(ids[i]) for i in range(172) if i not in tr],
                duplicate_rule="Conservative equal moisture/fat/protein reference-triplet group proxy; may merge distinct samples sharing recorded triplets. Remove calibration groups overlapping official test; group inner and outer CV. Preserve all 43 test rows and evaluate group means.",
                discarded_predictors="22 supplied PCA scores excluded; recompute transforms within fitting folds",
                units="fat percent determined by analytic chemistry",
                source="https://lib.stat.cmu.edu/datasets/tecator",
                input_sha256=hashlib.sha256(
                    (ROOT / "data/external_verified/tecator.txt").read_bytes()
                ).hexdigest(),
                permission="Public domain per source; redistribution requires the original permission note, retained in raw tecator.txt. Publication must acknowledge Tecator instrument/company; source also requests a preprint.",
                wavelength_note="Nominal plotting grid 850-1050nm; derivatives calculated per channel, no invented exact channel wavelengths",
            ),
        )
    raise ValueError(name)


def grouped_values(y, p, groups):
    frame = pd.DataFrame(
        dict(y=np.asarray(y).ravel(), p=np.asarray(p).ravel(), group=groups)
    )
    g = frame.groupby("group", sort=False)[["y", "p"]].mean()
    return g.y.to_numpy(), g.p.to_numpy()


def grouped_metrics(y, p, groups):
    a, b = grouped_values(y, p, groups)
    return metrics(a, b)


def shuffled_group_folds(groups, seed, k):
    unique = np.unique(groups)
    order = np.random.default_rng(seed).permutation(unique)
    mapping = {g: i for i, g in enumerate(order)}
    encoded = np.array([mapping[g] for g in groups])
    return list(GroupKFold(k).split(np.zeros(len(groups)), groups=encoded))


def feature_transform(name, p):
    if name == "all":
        return "passthrough"
    if name == "select50":
        return SelectKBest(f_regression, k=min(50, p))
    if name == "pca10":
        return PCA(n_components=10, svd_solver="full")
    raise ValueError(name)


def regression(name, params):
    if name == "PLSR":
        return PLSRegression(**params)
    if name == "Ridge":
        return Ridge(**params)
    if name == "SVR":
        return SVR(**params)
    if name == "KernelRidge":
        return KernelRidge(kernel="rbf", **params)
    if name == "GaussianProcess":
        return DimensionScaledGP(**params)
    raise ValueError(name)


def build(spec, n_input):
    transform = FoodSpectralTransform(spec["preprocessing"])
    n_features = n_input * (3 if spec["preprocessing"].startswith("multi_view") else 1)
    steps = [
        ("spectral", transform),
        ("scale", StandardScaler()),
        ("features", feature_transform(spec["features"], n_features)),
        ("model", regression(spec["model"], spec["params"])),
    ]
    return TransformedTargetRegressor(
        regressor=Pipeline(steps), transformer=StandardScaler()
    )


def search_fit(X, y, groups, cfg, seed, baseline_prep):
    folds = shuffled_group_folds(groups, seed, cfg["inner_folds"])
    min_rows = min(len(a) for a, b in folds)
    leaderboard = []
    oof = []
    for prep in cfg["preprocessing"]:
        prepared = []
        for a, b in folds:
            transform = FoodSpectralTransform(prep).fit(X[a])
            scaler = StandardScaler().fit(transform.transform(X[a]))
            prepared.append(
                (
                    scaler.transform(transform.transform(X[a])),
                    scaler.transform(transform.transform(X[b])),
                )
            )
        for feat in cfg["features"]:
            if feat == "pca10" and min_rows <= 10:
                continue
            cache = []
            for (a, b), (A, B) in zip(folds, prepared):
                transform = feature_transform(feat, A.shape[1])
                if transform == "passthrough":
                    cache.append((A, B))
                else:
                    transform.fit(A, y[a])
                    cache.append((transform.transform(A), transform.transform(B)))
            dimensions = cache[0][0].shape[1]
            for name, grid in cfg["models"].items():
                for values in product(*grid.values()):
                    params = dict(zip(grid, values))
                    if params.get("n_components", 1) > min(dimensions, min_rows - 1):
                        continue
                    predictions = np.empty(len(y))
                    for (a, b), (A, B) in zip(folds, cache):
                        model = TransformedTargetRegressor(
                            regressor=regression(name, params),
                            transformer=StandardScaler(),
                        ).fit(A, y[a])
                        predictions[b] = model.predict(B).ravel()
                    score = grouped_metrics(y, predictions, groups)["RMSEP"]
                    leaderboard.append(
                        dict(
                            preprocessing=prep,
                            features=feat,
                            model=name,
                            params=params,
                            inner_group_RMSE=float(score),
                        )
                    )
                    oof.append(predictions)
    baseline_indices = [
        i
        for i, s in enumerate(leaderboard)
        if s["preprocessing"] == baseline_prep
        and s["features"] == "all"
        and s["model"] == "PLSR"
    ]
    baseline_index = min(
        baseline_indices, key=lambda i: leaderboard[i]["inner_group_RMSE"]
    )
    family = []
    for name in cfg["models"]:
        indices = [i for i, s in enumerate(leaderboard) if s["model"] == name]
        family.append(min(indices, key=lambda i: leaderboard[i]["inner_group_RMSE"]))
    members = sorted(family, key=lambda i: leaderboard[i]["inner_group_RMSE"])[
        : cfg["ensemble_members"]
    ]
    z = np.column_stack([oof[i] for i in members])
    target, unused = grouped_values(y, y, groups)
    z_group = np.column_stack(
        [grouped_values(y, z[:, i], groups)[1] for i in range(len(members))]
    )
    scale = max(np.std(target), 1e-8)
    k = len(members)

    def objective(w):
        return np.mean(((z_group @ w - target) / scale) ** 2) + cfg[
            "ensemble_weight_penalty"
        ] * np.sum((w - 1 / k) ** 2)

    solution = minimize(
        objective,
        np.full(k, 1 / k),
        bounds=[(0, 1)] * k,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        method="SLSQP",
        options={"maxiter": 300, "ftol": 1e-10},
    )
    if not solution.success:
        raise RuntimeError(
            "OOF ensemble weight optimization failed: " + solution.message
        )
    fitted = [build(leaderboard[i], X.shape[1]).fit(X, y) for i in members]
    ensemble = ConvexOOFEnsemble(fitted, solution.x.tolist())
    baseline = build(leaderboard[baseline_index], X.shape[1]).fit(X, y)
    details = dict(
        ensemble_members=[leaderboard[i] for i in members],
        weights=solution.x.tolist(),
        baseline=leaderboard[baseline_index],
        inner_folds=[
            dict(
                training_groups=sorted(set(groups[a])),
                validation_groups=sorted(set(groups[b])),
            )
            for a, b in folds
        ],
        OOF_note="Family/config selection and ensemble weights use training OOF scores; those optimized scores are not unbiased performance estimates. Outer CV evaluates the whole procedure.",
    )
    return baseline, ensemble, details, leaderboard


def task_fit(args):
    name, indices, seed, label, cfg = args
    d = load_task(name)
    with threadpool_limits(limits=1):
        return label, search_fit(
            d["X"][indices],
            d["y"][indices],
            d["groups"][indices],
            cfg,
            seed,
            d["baseline_prep"],
        )


def run(config="configs/nutrition.yaml"):
    start = time.time()
    cfg = yaml.safe_load((ROOT / config).read_text())
    out = ROOT / cfg["output"]
    out.mkdir(exist_ok=True)
    if (out / "metadata.json").exists():
        raise FileExistsError(
            "Completed nutrition run is immutable; select another output directory"
        )
    names = [
        "wheat_protein",
        "wheat_moisture",
        "corn_starch",
        "corn_oil",
        "tecator_fat",
    ]
    datasets = {n: load_task(n) for n in names}
    jobs = []
    mapping = {}
    for name, d in datasets.items():
        tr = d["train"]
        groups = d["groups"]
        label = f"{name}__final"
        jobs.append((name, tr, cfg["seed"], label, cfg))
        mapping[label] = (name, "final", tr, d["test"], cfg["seed"])
        for fold, (a, b) in enumerate(
            shuffled_group_folds(groups[tr], cfg["seed"], cfg["outer_folds"])
        ):
            label = f"{name}__outer_{fold}"
            jobs.append((name, tr[a], cfg["seed"], label, cfg))
            mapping[label] = (name, "nested_cv", tr[a], tr[b], cfg["seed"])
        unique = np.unique(groups[tr])
        for seed in cfg["curve_seeds"]:
            order = np.random.default_rng(seed).permutation(unique)
            for n in cfg["curve_sizes"][d["dataset"]]:
                chosen = order[:n]
                indices = tr[np.isin(groups[tr], chosen)]
                label = f"{name}__learning_{seed}_{n}"
                jobs.append((name, indices, seed, label, cfg))
                mapping[label] = (name, "learning_curve", indices, d["test"], seed)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    (out / "dataset_manifests.json").write_text(
        json.dumps(
            {
                n: {
                    **d["metadata"],
                    "train_ids": d["ids"][d["train"]].tolist(),
                    "test_ids": d["ids"][d["test"]].tolist(),
                    "training_group_count": len(set(d["groups"][d["train"]])),
                    "test_group_count": len(set(d["groups"][d["test"]])),
                }
                for n, d in datasets.items()
            },
            indent=2,
        )
    )
    (out / "checkpoints").mkdir(exist_ok=True)
    records = []
    predictions = []
    all_boards = []
    selections = {}
    memberships = []

    def evaluate(
        model,
        d,
        fit,
        test,
        label,
        study,
        seed,
        model_name,
        spectra=None,
        noise=0.0,
        noise_seed=0,
    ):
        X = d["X"][test] if spectra is None else spectra
        p = model.predict(X).ravel()
        y = d["y"][test]
        score = grouped_metrics(y, p, d["groups"][test])
        records.append(
            dict(
                run_id=label,
                task=d["task"],
                dataset=d["dataset"],
                target=d["target"],
                study=study,
                pipeline=model_name,
                seed=seed,
                training_rows=len(fit),
                training_groups=len(set(d["groups"][fit])),
                test_rows=len(test),
                test_groups=len(set(d["groups"][test])),
                noise_fraction=noise,
                noise_seed=noise_seed,
                **score,
            )
        )
        predictions.extend(
            dict(
                run_id=label,
                task=d["task"],
                study=study,
                pipeline=model_name,
                sample_id=i,
                group_id=g,
                actual=float(a),
                predicted=float(b),
                noise_fraction=noise,
                noise_seed=noise_seed,
            )
            for i, g, a, b in zip(d["ids"][test], d["groups"][test], y, p)
        )

    with ProcessPoolExecutor(max_workers=cfg["workers"]) as executor:
        for number, (label, (before, after, details, board)) in enumerate(
            executor.map(task_fit, jobs)
        ):
            name, study, tr, te, seed = mapping[label]
            d = datasets[name]
            assert not set(d["groups"][tr]) & set(d["groups"][te])
            selections[label] = details
            all_boards.extend(
                dict(run_id=label, **{**row, "params": json.dumps(row["params"])})
                for row in board
            )
            memberships.extend(
                dict(run_id=label, sample_id=i, group_id=g)
                for i, g in zip(d["ids"][tr], d["groups"][tr])
            )
            artifact = dict(
                before=before,
                after=after,
                details=details,
                task=name,
                fit_ids=d["ids"][tr].tolist(),
                fit_groups=sorted(set(d["groups"][tr])),
                wavelengths=d["wavelengths"],
                schema=dict(
                    n_bands=d["X"].shape[1],
                    dataset=d["dataset"],
                    target=d["target"],
                    units=d["metadata"]["units"],
                ),
            )
            joblib.dump(artifact, out / "checkpoints" / f"{label}.joblib", compress=3)
            evaluate(before, d, tr, te, label, study, seed, "Before: PLSR")
            evaluate(after, d, tr, te, label, study, seed, "After: OOF ensemble")
            if study == "final":
                scale = float(np.median(np.ptp(d["X"][tr], axis=1)))
                for fraction in cfg["noise_fractions"][1:]:
                    for noise_seed in cfg["noise_seeds"]:
                        z = d["X"][te] + np.random.default_rng(noise_seed).normal(
                            0, scale * fraction, d["X"][te].shape
                        )
                        evaluate(
                            before,
                            d,
                            tr,
                            te,
                            label,
                            "noise_stress",
                            seed,
                            "Before: PLSR",
                            z,
                            fraction,
                            noise_seed,
                        )
                        evaluate(
                            after,
                            d,
                            tr,
                            te,
                            label,
                            "noise_stress",
                            seed,
                            "After: OOF ensemble",
                            z,
                            fraction,
                            noise_seed,
                        )
                if d["dataset"] == "corn":
                    for instrument, z in d["extras"].items():
                        evaluate(
                            before,
                            d,
                            tr,
                            te,
                            label,
                            "uncorrected_transfer_" + instrument,
                            seed,
                            "Before: PLSR",
                            z[te],
                        )
                        evaluate(
                            after,
                            d,
                            tr,
                            te,
                            label,
                            "uncorrected_transfer_" + instrument,
                            seed,
                            "After: OOF ensemble",
                            z[te],
                        )
                if d["dataset"] == "tecator":
                    extra = d["extras"]["fat_extrapolation_E1"]
                    assert not set(d["groups"][tr]) & set(d["groups"][extra])
                    evaluate(
                        before,
                        d,
                        tr,
                        extra,
                        label,
                        "fat_extrapolation_E1",
                        seed,
                        "Before: PLSR",
                    )
                    evaluate(
                        after,
                        d,
                        tr,
                        extra,
                        label,
                        "fat_extrapolation_E1",
                        seed,
                        "After: OOF ensemble",
                    )
            pd.DataFrame(records).to_csv(out / "metrics_in_progress.csv", index=False)
            print(f"{number+1}/{len(jobs)} searches completed: {label}", flush=True)
    pd.DataFrame(records).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(all_boards).to_csv(out / "training_cv_candidates.csv", index=False)
    pd.DataFrame(memberships).to_csv(out / "fitting_membership.csv", index=False)
    (out / "selected_pipelines.json").write_text(json.dumps(selections, indent=2))
    metadata = dict(
        tasks=names,
        searches=len(jobs),
        seconds=time.time() - start,
        targets_not_combined=True,
        synthetic_training_rows=0,
        target_normalization="StandardScaler fitted within each training fold",
        new_features="fold-local supervised wavelength selection or PCA; multiview spectral features; dimension-scaled GaussianProcess; convex training-OOF stacking",
        test_selection=False,
        tecator_groups="conservative reference-triplet proxy, not verified biological lot IDs",
        wheat_holdout_previously_exposed=True,
    )
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)
