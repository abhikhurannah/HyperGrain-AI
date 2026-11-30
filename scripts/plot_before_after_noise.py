"""Display saved before/after predictions on identical noisy copies of fixed test lots."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("outputs/robustness_v2")
pred = pd.read_csv(OUT / "predictions.csv")
scores = pd.read_csv(OUT / "metrics.csv")
pred = pred[pred.study.isin(["baseline", "final"])].copy()
scores = scores[scores.study.isin(["baseline", "final"])]
keys = ["target", "sample_id", "noise_fraction", "challenge_seed"]
before = pred[pred.study == "baseline"]
after = pred[pred.study == "final"]
paired = before[keys + ["actual", "predicted"]].merge(
    after[keys + ["actual", "predicted"]],
    on=keys,
    suffixes=("_before", "_after"),
    validate="one_to_one",
)
np.testing.assert_allclose(paired.actual_before, paired.actual_after)
paired = paired.rename(
    columns={
        "actual_before": "actual",
        "predicted_before": "before_plsr",
        "predicted_after": "after_robust",
    }
).drop(columns="actual_after")
paired.to_csv(OUT / "before_after_predictions_by_noise.csv", index=False)
summary = (
    scores.groupby(["target", "noise_fraction", "study"])[
        ["Rp2", "RMSEP", "MAE", "Bias"]
    ]
    .agg(["mean", "std"])
    .reset_index()
)
summary.columns = ["_".join(c).rstrip("_") for c in summary.columns]
summary.to_csv(OUT / "before_after_metrics_by_noise.csv", index=False)
plt.rcParams.update({"font.size": 10})
for target in ["protein", "moisture"]:
    p = pred[pred.target == target]
    s = summary[summary.target == target]
    levels = sorted(p.noise_fraction.unique())
    fig, axes = plt.subplots(2, len(levels), figsize=(18, 8), sharex=True, sharey=True)
    low = min(p.actual.min(), p.predicted.min())
    high = max(p.actual.max(), p.predicted.max())
    padding = (high - low) * 0.05
    low -= padding
    high += padding
    for column, fraction in enumerate(levels):
        for row, (study, label, color) in enumerate(
            [
                ("baseline", "Before: original PLSR", "#b83b37"),
                ("final", "After: robust pipeline", "#187b65"),
            ]
        ):
            ax = axes[row, column]
            g = p[(p.study == study) & (p.noise_fraction == fraction)]
            m = s[(s.study == study) & (s.noise_fraction == fraction)].iloc[0]
            ax.scatter(
                g.actual,
                g.predicted,
                s=14,
                alpha=0.7 if fraction == 0 else 0.24,
                color=color,
                edgecolors="none",
            )
            ax.plot([low, high], [low, high], "k--", linewidth=0.9)
            ax.set_xlim(p.actual.min() - 0.7, p.actual.max() + 0.7)
            ax.set_ylim(low, high)
            ax.grid(alpha=0.18)
            ax.text(
                0.04,
                0.96,
                f"Mean Rp² = {m.Rp2_mean:.3f}\nMean RMSEP = {m.RMSEP_mean:.3f} pp",
                transform=ax.transAxes,
                va="top",
                fontsize=9,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none"),
            )
            if row == 0:
                ax.set_title(
                    "No added noise"
                    if fraction == 0
                    else f"{fraction*100:g}% range noise\n+ baseline offset / tilt"
                )
            if column == 0:
                ax.set_ylabel(label + "\nPredicted " + target + " (%)")
            if row == 1:
                ax.set_xlabel("Laboratory reference (%)")
    fig.suptitle(
        f"{target.capitalize()}: before and after model improvement on the same 30 test IDs",
        fontsize=15,
        y=0.99,
    )
    fig.text(
        0.5,
        0.015,
        "Identical axes across panels. Nonzero noise: ten simulated corruption seeds on the same measured test spectra; labels unchanged.\nNoise SD is a fraction of training spectral range. Dashed line = perfect prediction. Metrics average per-seed scores.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    path = OUT / "publication_figures" / f"before_after_predictions_{target}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
print(
    summary[["target", "noise_fraction", "study", "Rp2_mean", "RMSEP_mean"]]
    .round(4)
    .to_string(index=False)
)
print(
    f"Paired {len(paired)} saved before/after predictions; no retraining or test selection."
)
