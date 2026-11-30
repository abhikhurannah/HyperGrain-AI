"""Compare training-CV-selected families and accuracy mode, then generate research outputs."""

from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import joblib, yaml
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.robustness import build, corrupt, spectral_scale
from src.scientific_pipeline import metrics
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/robustness_v2"


def table(frame):
    frame = frame.round(4)
    rows = [list(frame.columns)] + frame.astype(str).values.tolist()
    return (
        "| "
        + " | ".join(rows[0])
        + " |\n| "
        + " | ".join(["---"] * len(rows[0]))
        + " |\n"
        + "\n".join("| " + " | ".join(row) + " |" for row in rows[1:])
    )


def main():
    cfg = yaml.safe_load((OUT / "config.yaml").read_text())
    split = json.loads((OUT / "split.json").read_text())
    source = pd.read_csv(ROOT / cfg["data"])
    bands = sorted([c for c in source if c.isdigit()], key=float)
    X = source[bands].to_numpy()
    ids = source.ID.to_numpy()
    tr = np.flatnonzero(np.isin(ids, split["train_ids"]))
    te = np.flatnonzero(np.isin(ids, split["test_ids"]))
    cv = pd.read_csv(OUT / "training_cv_leaderboard.csv")
    membership = pd.read_csv(OUT / "training_ids.csv")
    original = pd.read_csv(OUT / "metrics.csv")
    rows = []
    predictions = []
    selections = []
    for target in ["protein", "moisture"]:
        y = source[target.capitalize()].to_numpy()
        leaderboard = cv[cv.run_id == "final_" + target]
        choices = [
            ("AccuracySelected", leaderboard.loc[leaderboard.clean_RMSECV.idxmin()])
        ]
        for family, g in leaderboard.groupby("model"):
            choices.append((family, g.loc[g.objective_MSE.idxmin()]))
        for label, row in choices:
            spec = dict(
                model=row.model,
                preprocessing=row.preprocessing,
                params=json.loads(row.params),
            )
            selections.append(
                dict(
                    target=target,
                    comparison_label=label,
                    **spec,
                    clean_RMSECV=row.clean_RMSECV,
                    stress_RMSECV=row.stress_RMSECV,
                )
            )
            with threadpool_limits(limits=1):
                model = build(spec, cfg["selection_seed"]).fit(X[tr], y[tr])
            joblib.dump(
                dict(model=model, selection=spec, fit_parent_ids=ids[tr].tolist()),
                OUT / "checkpoints" / f"comparison_{target}_{label}.joblib",
                compress=3,
            )
            for fraction in cfg["noise_test_fractions"]:
                for seed in ([0] if fraction == 0 else cfg["seeds"]):
                    z = corrupt(
                        X[te],
                        spectral_scale(X[tr]),
                        fraction,
                        seed + 20000,
                        cfg["baseline_fraction"],
                    )
                    p = model.predict(z).ravel()
                    rows.append(
                        dict(
                            target=target,
                            model=label,
                            preprocessing=row.preprocessing,
                            noise_fraction=fraction,
                            challenge_seed=seed,
                            **metrics(y[te], p),
                        )
                    )
                    predictions.extend(
                        dict(
                            target=target,
                            model=label,
                            sample_id=i,
                            actual=a,
                            predicted=b,
                            noise_fraction=fraction,
                            challenge_seed=seed,
                        )
                        for i, a, b in zip(ids[te], y[te], p)
                    )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(OUT / "model_comparison.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUT / "comparison_predictions.csv", index=False)
    (OUT / "comparison_selections.json").write_text(json.dumps(selections, indent=2))
    # An accuracy-oriented learning curve selects from each subset's already computed inner CV.
    learning = []
    for label, g in cv[cv.run_id.str.startswith("learning_")].groupby("run_id"):
        _, target, seed, n = label.split("_")
        row = g.loc[g.clean_RMSECV.idxmin()]
        spec = dict(
            model=row.model,
            preprocessing=row.preprocessing,
            params=json.loads(row.params),
        )
        train_ids = membership[membership.run_id == label].sample_id
        train = np.flatnonzero(np.isin(ids, train_ids))
        y = source[target.capitalize()].to_numpy()
        with threadpool_limits(limits=1):
            model = build(spec, int(seed)).fit(X[train], y[train])
        p = model.predict(X[te]).ravel()
        learning.append(
            dict(
                run_id=label,
                target=target,
                seed=int(seed),
                real_training_samples=int(n),
                selected_model=row.model,
                preprocessing=row.preprocessing,
                **metrics(y[te], p),
            )
        )
        joblib.dump(
            dict(model=model, fit_parent_ids=ids[train].tolist(), selection=spec),
            OUT / "checkpoints" / f"accuracy_{label}.joblib",
            compress=3,
        )
    learning = pd.DataFrame(learning)
    learning.to_csv(OUT / "accuracy_learning_curve.csv", index=False)
    figures = OUT / "publication_figures"
    figures.mkdir(exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figures / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    stress_comparison = []
    for target in ["protein", "moisture"]:
        ref = original[
            (original.target == target) & original.study.isin(["baseline", "final"])
        ].copy()
        ref["label"] = ref.study.map(
            {"baseline": "Original PLSR", "final": "Robust selection"}
        )
        acc = comparison[
            (comparison.target == target) & (comparison.model == "AccuracySelected")
        ].copy()
        acc["label"] = "Accuracy selection"
        combined = pd.concat([ref, acc])
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for label, g in combined.groupby("label"):
            stats = g.groupby("noise_fraction").RMSEP.agg(["mean", "std"]).fillna(0)
            ax.errorbar(
                stats.index * 100,
                stats["mean"],
                yerr=stats["std"],
                label=label,
                marker="o",
                capsize=3,
            )
            for f, row in stats.iterrows():
                stress_comparison.append(
                    dict(
                        target=target,
                        pipeline=label,
                        noise_fraction=f,
                        RMSEP_mean=row["mean"],
                        RMSEP_std=row["std"],
                    )
                )
        ax.set(
            xlabel="Gaussian noise SD (% of training spectral range)",
            ylabel="RMSEP (percentage points)",
            title=f"{target.capitalize()}: simulated test-copy noise + baseline variation",
        )
        ax.legend()
        ax.grid(alpha=0.2)
        save(fig, f"noise_robustness_{target}")
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        for ax, fraction in zip(axes, [0, 0.005]):
            base = ref[
                (ref.study == "final") & (ref.noise_fraction == fraction)
            ].Rp2.mean()
            for method, g in original[
                (original.target == target)
                & (original.study == "augmentation")
                & (original.noise_fraction == fraction)
            ].groupby("augmentation"):
                stats = g.groupby("nominal_total_N").Rp2.agg(["mean", "std"])
                ax.errorbar(
                    [150] + stats.index.tolist(),
                    [base] + stats["mean"].tolist(),
                    yerr=[0] + stats["std"].fillna(0).tolist(),
                    marker="o",
                    capsize=3,
                    label=method,
                )
            ax.set(
                xlabel="Nominal total rows (150 original + added training rows)",
                ylabel="Test-copy Rp²",
                title=(
                    "Untouched test spectra"
                    if fraction == 0
                    else "0.5% range noise + baseline challenge"
                ),
            )
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
        fig.suptitle(
            f"{target.capitalize()}: augmentation changes sample composition, not measured lot count"
        )
        save(fig, f"augmentation_N_{target}")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, data in [
            ("Accuracy selection", learning[learning.target == target]),
            (
                "Robust selection",
                original[
                    (original.target == target)
                    & (original.study == "learning")
                    & (original.noise_fraction == 0)
                ],
            ),
        ]:
            g = data.groupby("real_training_samples").Rp2.agg(["mean", "std"])
            ax.errorbar(
                g.index, g["mean"], yerr=g["std"], marker="o", capsize=3, label=name
            )
        ax.set(
            xlabel="Real measured training samples",
            ylabel="Rp² on untouched test spectra",
            title=f"{target.capitalize()}: training-only pipeline selection, mean ± SD",
        )
        ax.legend()
        ax.grid(alpha=0.2)
        save(fig, f"learning_curve_modes_{target}")
        cmp = (
            comparison[
                (comparison.target == target)
                & comparison.noise_fraction.isin([0, 0.005])
            ]
            .groupby(["model", "noise_fraction"])
            .RMSEP.mean()
            .unstack()
        )
        fig, ax = plt.subplots(figsize=(9, 4.8))
        cmp.rename(
            columns={0.0: "Clean test", 0.005: "0.5% noise + baseline"}
        ).plot.bar(ax=ax)
        ax.set(
            ylabel="RMSEP (percentage points)",
            title=f"{target.capitalize()}: all model families, selected by training CV",
        )
        ax.tick_params(axis="x", rotation=25)
        save(fig, f"model_families_{target}")
    noise_table = pd.DataFrame(stress_comparison)
    noise_table.to_csv(OUT / "noise_robustness_comparison.csv", index=False)
    clean = comparison[comparison.noise_fraction == 0][
        ["target", "model", "preprocessing", "Rp2", "RMSEP", "MAE", "RPD"]
    ]
    scaling = (
        original[
            (original.study == "augmentation")
            & (original.noise_fraction.isin([0, 0.005]))
        ]
        .groupby(["target", "augmentation", "nominal_total_N", "noise_fraction"])[
            ["Rp2", "RMSEP"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    scaling.columns = ["_".join(c).rstrip("_") for c in scaling.columns]
    scaling.to_csv(OUT / "N_scaling_summary.csv", index=False)
    accuracy_path = OUT / "accuracy_augmentation.csv"
    if accuracy_path.exists():
        accuracy_aug = pd.read_csv(accuracy_path)
        extra = (
            accuracy_aug[accuracy_aug.noise_fraction.isin([0, 0.005])]
            .groupby(["target", "augmentation", "nominal_total_N", "noise_fraction"])[
                ["Rp2", "RMSEP"]
            ]
            .agg(["mean", "std"])
            .reset_index()
        )
        extra.columns = ["_".join(c).rstrip("_") for c in extra.columns]
        scaling["selection_mode"] = "robust"
        extra["selection_mode"] = "accuracy"
        scaling = pd.concat([scaling, extra], ignore_index=True)
        scaling.to_csv(OUT / "N_scaling_summary.csv", index=False)
    initial_rows = []
    for mode, data in [
        ("robust", original[original.study == "final"]),
        ("accuracy", comparison[comparison.model == "AccuracySelected"]),
    ]:
        data = data[data.noise_fraction.isin([0, 0.005])]
        for (target, fraction), g in data.groupby(["target", "noise_fraction"]):
            initial_rows.append(
                dict(
                    target=target,
                    augmentation="no_augmentation",
                    nominal_total_N=150,
                    noise_fraction=fraction,
                    selection_mode=mode,
                    Rp2_mean=g.Rp2.mean(),
                    Rp2_std=g.Rp2.std() if len(g) > 1 else 0.0,
                    RMSEP_mean=g.RMSEP.mean(),
                    RMSEP_std=g.RMSEP.std() if len(g) > 1 else 0.0,
                )
            )
    scaling = pd.concat([pd.DataFrame(initial_rows), scaling], ignore_index=True)
    scaling.to_csv(OUT / "N_scaling_summary.csv", index=False)
    nested = pd.read_csv(OUT / "nested_cv.csv")
    nested = nested.groupby(["target", "noise_fraction"])[["Rp2", "RMSEP"]].agg(
        ["mean", "std"]
    )
    nested.columns = ["_".join(c) for c in nested.columns]
    final = json.loads((OUT / "selected_pipelines.json").read_text())
    meta = json.loads((OUT / "metadata.json").read_text())
    report = f"""# HyperGrain-AI: accuracy and noise-robustness improvement study

## What was changed

Eight preprocessing choices: raw, SNV, training-reference MSC, SG smoothing plus SNV (15 or 25 points), SG first/second derivative (25 points), and linear detrending plus SG-SNV. SG uses cubic polynomials and 5 nm spacing. Six model families: PLSR, Ridge, RBF SVR, RBF Kernel Ridge, PCA plus Ridge (PCR), and ExtraTrees (64 trees). All transforms, PCA and hyperparameters are fitted within measured training folds. The full candidate grid contains 144 configurations; 88 searches use three measured validation folds. ExtraTrees randomness is seeded.

Two selection objectives are reported explicitly. **Accuracy mode** minimizes clean training CV RMSE. **Robust mode** minimizes mean training CV MSE over clean spectra and two fixed perturbation severities (noise SD fractions 0.001 and 0.005 of the fitting-fold spectral range, plus offset/tilt). No winner is chosen by holdout scores. Nested training-only validation uses three outer folds and repeats the inner full-pipeline search within each. The dataset and 30 holdout IDs remain unchanged; no labels were edited. Because this holdout was reported previously, this is exploratory improvement work, not a new independent confirmatory test.

## Training-selected robust pipelines

- Protein: {final['final_protein']['preprocessing']} + {final['final_protein']['model']}, parameters {final['final_protein']['params']}.
- Moisture: {final['final_moisture']['preprocessing']} + {final['final_moisture']['model']}, parameters {final['final_moisture']['params']}.

## Model comparison on untouched test spectra

Each family is represented by its minimum robust-CV objective; AccuracySelected is the independently clean-CV-selected pipeline. These test scores are descriptive and do not determine the selected production mode.

{table(clean)}

## Noise robustness

{table(noise_table[noise_table.noise_fraction.isin([0,.005,.01])])}

Noise is simulated on separate test-spectrum copies with unchanged reference targets; the stored measured test spectra are not changed. All compared models receive exactly the same challenge copies. Noise SD is relative to the median within-spectrum peak-to-peak range of measured fitting spectra, not percent chemical concentration. Nonzero Gaussian-noise challenges also include baseline offset and tilt at fraction 0.002. Ten corruption seeds estimate sensitivity to simulated noise, not uncertainty across ten independent test populations.

The new robust pipelines reduce simulated-noise prediction error versus the clean-CV-tuned PLSR reference. Protein robust mode sacrifices clean-spectrum accuracy; it must not replace accuracy mode without considering acquisition conditions. Moisture robust mode improves the executed clean and noisy comparison. These are dataset-specific outcomes, not guaranteed improvements on new instruments.

## N=150/300/500 comparison with honest sample accounting

N=150 means 120 original training rows + 30 fixed measured test rows. N=300 adds 150 training-only observations (270 fitting rows + 30 test). N=500 adds 350 (470 fitting rows + 30 test). There are always only 150 independently recorded sample IDs. Synthetic rows are nested prefixes within each seed/method and use unchanged parent targets. Duplicate controls use exact parent copies and separate weighting effects from perturbation effects. PLSR/Ridge/SVR/PCR/KRR fit objectives are sample weighted; even duplicate controls can change results. No extra CNN epochs or minibatches are involved in this classical-model comparison.

{table(scaling)}

An upward score at every N is not a constraint. Clean protein scores can decrease with stronger augmentation even when simulated noisy-test scores improve. The full factorial grid is retained. Do not compare these values numerically with the screenshot's contaminated, changing-test-population historical protocol as if they were the same experiment.

## Nested training-side CV (not final test metrics)

{table(nested.reset_index())}

## Genuine measured learning curves

The real-only 30/60/90/120 subsets remain nested within each of ten seeds. Each subset independently selects its preprocessing/model/hyperparameters from that subset's training CV; choices never use the larger training pool or final test targets. Accuracy and robustness modes are compared in separate figures and accuracy_learning_curve.csv. Means may fluctuate; all seed outputs are retained.

## Files and reproduction

Run `.venv/bin/python scripts/run_robustness.py --config configs/robustness.yaml`, then `.venv/bin/python scripts/robustness_report.py`, `.venv/bin/python scripts/accuracy_augmentation.py`, and rerun the report generator to include both N-scaling modes. A completed directory is immutable: change the output path for a fresh run and point the reporting script at it. Tests: `.venv/bin/python -m pytest -q`. The model artifacts carry fitted transforms and original fitting-parent IDs. Runtime for primary searches and evaluations was {meta['seconds']:.1f} seconds; comparison/report generation is additional. No new dependencies were required. For actual model inference use `.venv/bin/python scripts/predict_quality.py --input spectra.csv --output predictions.csv --mode accuracy` (or `--mode robust`). Input must use the source's 141 bands, column names and spectral units; no simulated formula is used. Modes are explicit and are not switched using unknown reference labels.

Outputs: raw metrics/predictions, all training CV candidate scores, selected pipeline settings, nested CV, parent provenance, sample membership, accuracy learning curves, per-family comparison, clean/noisy N scaling, 300 DPI figures, and fitted pipelines. Existing corrected and historical outputs were preserved.

## Remaining limits

Perturbation amplitudes are controlled sensitivity scenarios rather than instrument-repeatability measurements. Scattering, temperature response and extreme spectral shift are not fully modeled. New labeled wheat lots are required to genuinely increase independent N. Repeated use of this holdout during project development limits external-generalization claims. A clean/noisy accuracy trade-off cannot honestly be eliminated by requiring R² to rise. The accuracy mode and robustness mode must be distinguished, not switched after seeing a sample's unknown laboratory value.

Implementation references: [SciPy Savitzky-Golay](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html), [scikit-learn Kernel Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.kernel_ridge.KernelRidge.html), [scikit-learn ExtraTrees](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html). The installed versions are retained in requirements-lock.txt.
"""
    test_path = ROOT / "outputs/robustness_tests.txt"
    report += "\n## Verification\n\n```text\n" + test_path.read_text() + "\n```\n"
    audit_path = OUT / "verification.json"
    if audit_path.exists():
        report += "\n```json\n" + audit_path.read_text() + "\n```\n"
    report += "\nThe N=150 reference uses one final training fit; zero clean-score SD is not a population uncertainty estimate. N=300/500 uses ten augmentation seeds; noisy-test summaries additionally combine ten challenge seeds on the same 30 IDs.\n"
    (ROOT / "docs/robustness_improvement_report.md").write_text(report)
    (OUT / "comparison_dashboard.json").write_text(
        json.dumps(
            dict(
                comparison=clean.to_dict("records"),
                noise=noise_table.to_dict("records"),
                scaling=scaling.fillna(0).to_dict("records"),
            ),
            indent=2,
        )
    )
    print(table(clean))
    print("Generated 8 publication figures and robustness report", flush=True)


if __name__ == "__main__":
    main()
