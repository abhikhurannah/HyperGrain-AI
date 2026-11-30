"""Plots from executed predictions only; no manually entered performance values."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.scientific_pipeline import augment


def generate(out, X, wl, cfg):
    figures = (
        Path("outputs/publication_figures")
        if str(out) == "outputs/corrected"
        else Path(out) / "publication_figures"
    )
    figures.mkdir(exist_ok=True)
    s = pd.read_csv(out / "summary.csv")
    r = pd.read_csv(out / "residual_analysis.csv")
    plt.rcParams.update({"font.size": 10, "figure.dpi": 100})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figures / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    for target in ["protein", "moisture"]:
        for metric in ["Rp2", "RMSEP", "MAE", "RPD"]:
            if not ((s.target == target) & (s.study == "learning_curve")).any():
                continue
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for model, g in s[
                (s.target == target) & (s.study == "learning_curve")
            ].groupby("model"):
                ax.errorbar(
                    g.real_training_samples,
                    g[f"{metric}_mean"],
                    yerr=g[f"{metric}_std"],
                    marker="o",
                    capsize=3,
                    label=model,
                )
            ax.set(
                xlabel="Real measured training samples",
                ylabel=metric
                + (" (percentage points)" if metric in ["RMSEP", "MAE"] else ""),
                title=f"{target.capitalize()}: fixed 30-sample holdout, mean ± SD",
            )
            ax.legend()
            ax.grid(alpha=0.2)
            save(fig, f"learning_curve_{target}_{metric}")
        for ratio in cfg["augmentation"]["ratios"]:
            fig, ax = plt.subplots(figsize=(10, 5))
            g = s[
                (s.target == target)
                & (s.study == "augmentation")
                & ((s.ratio == ratio) | (s.ratio == 0))
            ]
            methods = ["none"] + cfg["augmentation"]["methods"]
            for model, rows in g.groupby("model"):
                rows = rows.set_index("augmentation").reindex(methods)
                ax.errorbar(
                    np.arange(len(methods)),
                    rows.RMSEP_mean,
                    yerr=rows.RMSEP_std,
                    marker="o",
                    capsize=2,
                    label=model,
                )
            ax.set_xticks(range(len(methods)), methods, rotation=30, ha="right")
            ax.set(
                ylabel="RMSEP (percentage points)",
                title=f"{target.capitalize()}: augmentation ratio {ratio}×; mean ± SD",
            )
            ax.legend()
            save(fig, f"augmentation_{target}_{ratio}x")
        baseline = r[
            (r.target == target)
            & (r.study == "augmentation")
            & (r.augmentation == "none")
        ]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for model, g in baseline.groupby("model"):
            # Show seed-averaged predictions on each fixed sample; retain all runs in CSV.
            mean = g.groupby("sample_id")[["actual", "predicted"]].mean()
            axes[0].scatter(mean.actual, mean.predicted, label=model, alpha=0.65)
            axes[1].hist(g.residual, bins=20, alpha=0.4, label=model, density=True)
        lo = min(baseline.actual.min(), baseline.predicted.min())
        hi = max(baseline.actual.max(), baseline.predicted.max())
        axes[0].plot([lo, hi], [lo, hi], "k--")
        axes[0].set(
            xlabel=f"Measured {target} (%)",
            ylabel=f"Predicted {target} (%)",
            title="No augmentation; seed-mean predictions",
        )
        axes[1].set(
            xlabel="Prediction minus reference (percentage points)",
            ylabel="Density",
            title="Residuals across all seeds",
        )
        axes[0].legend()
        axes[1].legend()
        save(fig, f"predicted_actual_residual_{target}")
    if (s.study == "learning_curve").any():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, target in zip(axes, ["protein", "moisture"]):
            for model in ["PLSR", "CNN"]:
                g = s[
                    (s.target == target)
                    & (s.study == "learning_curve")
                    & (s.model == model)
                ]
                ax.errorbar(
                    g.real_training_samples,
                    g.Rp2_mean,
                    yerr=g.Rp2_std,
                    label=model,
                    marker="o",
                    capsize=3,
                )
            ax.set(
                title=target.capitalize(),
                xlabel="Real measured training samples",
                ylabel="Test coefficient of determination (Rp²)",
            )
            ax.legend()
        save(fig, "PLSR_vs_CNN")
    count = len(cfg["augmentation"]["methods"])
    columns = min(3, count)
    rows = int(np.ceil(count / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.5 * columns, 3.5 * rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for ax, method in zip(axes.flat, cfg["augmentation"]["methods"]):
        z, _, _ = augment(
            X, np.arange(len(X)), np.arange(len(X)), method, 1, 11, cfg["augmentation"]
        )
        ax.plot(wl, X[:10].T, color="black", alpha=0.15)
        ax.plot(wl, z[len(X) : len(X) + 10].T, color="tab:orange", alpha=0.4)
        ax.set_title(method)
    for ax in list(axes.flat)[count:]:
        ax.axis("off")
    fig.supxlabel("Wavelength (nm)")
    fig.supylabel("Recorded spectral intensity (source units)")
    fig.suptitle("Measured (black) and exploratory synthetic (orange) training spectra")
    save(fig, "augmentation_spectral_overlays")
