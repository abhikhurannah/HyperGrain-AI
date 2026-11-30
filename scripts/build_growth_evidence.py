"""Generate a matched before/after learning-curve comparison for the implementation report."""

from pathlib import Path
import sys, json
import numpy as np, pandas as pd, yaml
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scientific_pipeline import fit_model, metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/implementation_report"
OUT.mkdir(exist_ok=True)
source = pd.read_csv(ROOT / "data/sensAIfood_Perten/Wheat_sensAIfood_Perten.csv")
X = source[[c for c in source if c.isdigit()]].to_numpy()
ids = source.ID.to_numpy()
split = json.loads((ROOT / "outputs/corrected/split.json").read_text())
test = np.flatnonzero(np.isin(ids, split["test_ids"]))
new = pd.read_csv(ROOT / "outputs/robustness_v2/accuracy_learning_curve.csv")
membership = pd.read_csv(ROOT / "outputs/robustness_v2/training_ids.csv")
cfg = yaml.safe_load((ROOT / "configs/sample_scaling.yaml").read_text())
rows = []
predictions = []
for _, row in new.iterrows():
    train = np.flatnonzero(
        np.isin(ids, membership[membership.run_id == row.run_id].sample_id)
    )
    y = source[row.target.capitalize()].to_numpy()
    assert len(train) == row.real_training_samples and not set(ids[train]) & set(
        ids[test]
    )
    with threadpool_limits(limits=1):
        predict, _, _, _, details = fit_model(
            X[train],
            y[train],
            ids[train],
            "PLSR",
            cfg["preprocessing"][row.target],
            int(row.seed),
            cfg,
        )
    p = predict(X[test])
    rows.append(
        dict(
            target=row.target,
            seed=row.seed,
            real_training_samples=len(train),
            pipeline="Before: original PLSR",
            **metrics(y[test], p)
        )
    )
    rows.append(
        dict(
            target=row.target,
            seed=row.seed,
            real_training_samples=len(train),
            pipeline="After: accuracy selection",
            **{k: row[k] for k in ["Rp2", "RMSEP", "MAE", "RPD", "RPIQ", "Bias"]}
        )
    )
    predictions.extend(
        dict(target=row.target, run_id=row.run_id, sample_id=i, actual=a, predicted=b)
        for i, a, b in zip(ids[test], y[test], p)
    )
raw = pd.DataFrame(rows)
raw.to_csv(OUT / "matched_learning_curve_runs.csv", index=False)
pd.DataFrame(predictions).to_csv(OUT / "matched_baseline_predictions.csv", index=False)
s = (
    raw.groupby(["target", "real_training_samples", "pipeline"])[
        ["Rp2", "RMSEP", "MAE", "RPD", "RPIQ", "Bias"]
    ]
    .agg(["mean", "std"])
    .reset_index()
)
s.columns = ["_".join(c).rstrip("_") for c in s.columns]
s.to_csv(OUT / "matched_learning_curve_summary.csv", index=False)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for col, target in enumerate(["protein", "moisture"]):
    for row, metric in enumerate(["Rp2", "RMSEP"]):
        ax = axes[row, col]
        for pipeline, color, marker in [
            ("Before: original PLSR", "#b83b37", "o"),
            ("After: accuracy selection", "#187b65", "s"),
        ]:
            g = s[(s.target == target) & (s.pipeline == pipeline)].sort_values(
                "real_training_samples"
            )
            ax.errorbar(
                g.real_training_samples,
                g[metric + "_mean"],
                yerr=g[metric + "_std"],
                capsize=3,
                marker=marker,
                color=color,
                label=pipeline,
            )
        ax.set(
            xlabel="Real measured training samples",
            ylabel=(
                "Test coefficient of determination (R2)"
                if metric == "Rp2"
                else "RMSEP (percentage points)"
            ),
            title=target.capitalize() + " - " + metric,
        )
        ax.set_xticks([30, 60, 90, 120])
        ax.grid(alpha=0.2)
        if row == 0:
            ax.legend(fontsize=8)
fig.suptitle(
    "Growth with real samples: matched training subsets and fixed 30-sample test set",
    fontsize=13,
)
fig.tight_layout(rect=[0, 0.03, 1, 0.95])
fig.savefig(OUT / "measured_sample_growth.png", dpi=300, bbox_inches="tight")
plt.close(fig)
# Compact before/after noise graph using the already executed final models.
noise = pd.read_csv(
    ROOT / "outputs/robustness_v2/metric_comparison/before_after_all_metrics.csv"
)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, target in zip(axes, ["protein", "moisture"]):
    for model, color, marker in [
        ("Before: original PLSR", "#b83b37", "o"),
        ("After: robust model", "#187b65", "s"),
    ]:
        g = noise[(noise.target == target) & (noise.model == model)].sort_values(
            "noise_percent"
        )
        ax.errorbar(
            g.noise_percent,
            g.RMSEP_mean,
            yerr=g.RMSEP_std.fillna(0),
            color=color,
            marker=marker,
            capsize=3,
            label=model,
        )
    ax.set(
        title=target.capitalize(),
        xlabel="Added noise SD (% training spectral range)",
        ylabel="RMSEP (percentage points)",
    )
    ax.set_xticks([0, 0.1, 0.3, 0.5, 1])
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "before_after_noise_error.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(
    s[["target", "real_training_samples", "pipeline", "Rp2_mean", "RMSEP_mean"]]
    .round(4)
    .to_string(index=False)
)

# Show both clean and noisy nominal-N behavior, retaining duplicate controls.
scaling = pd.read_csv(ROOT / "outputs/robustness_v2/N_scaling_summary.csv")
scaling = scaling[scaling.selection_mode == "robust"]
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for col, target in enumerate(["protein", "moisture"]):
    for row, noise in enumerate([0, 0.005]):
        ax = axes[row, col]
        base = scaling[
            (scaling.target == target)
            & (scaling.noise_fraction == noise)
            & (scaling.nominal_total_N == 150)
        ].iloc[0]
        for method, color in [
            ("duplicate_control", "#63758b"),
            ("mild_noise", "#dd8a25"),
            ("moderate_noise", "#187b65"),
        ]:
            g = scaling[
                (scaling.target == target)
                & (scaling.noise_fraction == noise)
                & (scaling.augmentation == method)
            ].sort_values("nominal_total_N")
            ax.errorbar(
                [150] + g.nominal_total_N.tolist(),
                [base.Rp2_mean] + g.Rp2_mean.tolist(),
                yerr=[base.Rp2_std] + g.Rp2_std.tolist(),
                capsize=3,
                marker="o",
                color=color,
                label=method.replace("_", " "),
            )
        ax.set(
            xlabel="Nominal rows: 150 original + added training rows",
            ylabel="Test R2",
            title=target.capitalize()
            + (" - clean spectra" if noise == 0 else " - fixed 0.5% noise challenge"),
        )
        ax.set_xticks([150, 300, 500])
        ax.grid(alpha=0.2)
        if row == 0:
            ax.legend(fontsize=8)
fig.suptitle(
    "Added training observations: gains under noise can trade away clean accuracy",
    fontsize=13,
)
fig.tight_layout(rect=[0, 0.02, 1, 0.95])
fig.savefig(OUT / "synthetic_N_tradeoffs.png", dpi=300, bbox_inches="tight")
plt.close(fig)
