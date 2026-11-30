"""Create plots, summaries and a dashboard payload from executed nutrition experiments."""

from pathlib import Path
import sys, json
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nutrition import load_task

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/nutrition_v1"
FIG = OUT / "publication_figures"
FIG.mkdir(exist_ok=True)
metrics = pd.read_csv(OUT / "metrics.csv")
predictions = pd.read_csv(OUT / "predictions.csv")
final = metrics[metrics.study == "final"].copy()
final.to_csv(OUT / "final_comparison.csv", index=False)
LABELS = {
    "wheat_protein": "Wheat protein",
    "wheat_moisture": "Wheat moisture",
    "corn_starch": "Corn starch",
    "corn_oil": "Corn oil",
    "tecator_fat": "Tecator meat fat",
}
colors = {"Before: PLSR": "#b83b37", "After: OOF ensemble": "#187b65"}
plt.rcParams.update({"font.size": 11.5})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


for task in LABELS:
    p = predictions[(predictions.task == task) & (predictions.study == "final")]
    d = load_task(task)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    low = min(p.actual.min(), p.predicted.min())
    high = max(p.actual.max(), p.predicted.max())
    pad = (high - low) * 0.07
    for model, g in p.groupby("pipeline"):
        grouped = g.groupby("group_id")[["actual", "predicted"]].mean()
        score = final[(final.task == task) & (final.pipeline == model)].iloc[0]
        ax.scatter(
            grouped.actual,
            grouped.predicted,
            label=f"{model}\nR2={score.Rp2:.4f}, RMSEP={score.RMSEP:.4f}",
            color=colors[model],
            s=38,
            alpha=0.7,
        )
    ax.plot([low - pad, high + pad], [low - pad, high + pad], "k--", linewidth=1)
    ax.set(
        xlim=(low - pad, high + pad),
        ylim=(low - pad, high + pad),
        xlabel="Reference content (source units)",
        ylabel="Predicted content (source units)",
        title=LABELS[task] + " - fixed holdout",
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    save(fig, "predictions_" + task)
# External-target summary figure, one target per panel; no merging datasets.
fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
for ax, task in zip(axes, ["corn_starch", "corn_oil", "tecator_fat"]):
    p = predictions[(predictions.task == task) & (predictions.study == "final")]
    low = min(p.actual.min(), p.predicted.min())
    high = max(p.actual.max(), p.predicted.max())
    for model, g in p.groupby("pipeline"):
        grouped = g.groupby("group_id")[["actual", "predicted"]].mean()
        r = final[(final.task == task) & (final.pipeline == model)].iloc[0]
        ax.scatter(
            grouped.actual,
            grouped.predicted,
            s=26,
            alpha=0.7,
            color=colors[model],
            label=f"{model}: R2={r.Rp2:.3f}",
        )
    ax.plot([low, high], [low, high], "k--", linewidth=1)
    ax.set(
        title=LABELS[task],
        xlabel="Reference (source units)",
        ylabel="Prediction (source units)",
    )
    ax.legend(fontsize=10.5)
    ax.grid(alpha=0.2)
save(fig, "external_nutrient_predictions")
# Real measured rows/groups, nested subsets, full reselection inside each subset.
learning = metrics[metrics.study == "learning_curve"]
summary = (
    learning.groupby(["task", "pipeline", "training_groups"])[
        ["Rp2", "RMSEP", "MAE", "RPD", "RPIQ", "Bias"]
    ]
    .agg(["mean", "std"])
    .reset_index()
)
summary.columns = ["_".join(c).rstrip("_") for c in summary.columns]
summary.to_csv(OUT / "learning_curve_summary.csv", index=False)
fig, axes = plt.subplots(2, 3, figsize=(11, 7.5))
for ax, task in zip(axes.flat, LABELS):
    for model, g in summary[summary.task == task].groupby("pipeline"):
        g = g.sort_values("training_groups")
        ax.errorbar(
            g.training_groups,
            g.Rp2_mean,
            yerr=g.Rp2_std,
            capsize=3,
            marker="o",
            label=model,
            color=colors[model],
        )
    ax.set(title=LABELS[task], xlabel="Real training groups", ylabel="Holdout R2")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=10.5)
axes.flat[-1].axis("off")
fig.suptitle(
    "Measured-data learning curves: 3 subset seeds; no synthetic training rows",
    fontsize=14,
)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(FIG / "real_learning_curves.png", dpi=300, bbox_inches="tight")
plt.close(fig)
# All simulated noise levels retained, including unfavorable outcomes.
noise = metrics[metrics.study.isin(["final", "noise_stress"])]
ns = (
    noise.groupby(["task", "pipeline", "noise_fraction"])[["Rp2", "RMSEP", "MAE"]]
    .agg(["mean", "std"])
    .reset_index()
)
ns.columns = ["_".join(c).rstrip("_") for c in ns.columns]
ns.to_csv(OUT / "noise_summary.csv", index=False)
fig, axes = plt.subplots(2, 3, figsize=(11, 7.5))
for ax, task in zip(axes.flat, LABELS):
    for model, g in ns[ns.task == task].groupby("pipeline"):
        g = g.sort_values("noise_fraction")
        ax.errorbar(
            g.noise_fraction * 100,
            g.RMSEP_mean,
            yerr=g.RMSEP_std.fillna(0),
            marker="o",
            capsize=3,
            label=model,
            color=colors[model],
        )
    ax.set(
        title=LABELS[task],
        xlabel="Noise SD (% spectral range)",
        ylabel="RMSEP (source units)",
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=10.5)
axes.flat[-1].axis("off")
fig.suptitle(
    "Noise sensitivity on fixed test copies; five corruption seeds", fontsize=14
)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(FIG / "noise_sensitivity.png", dpi=300, bbox_inches="tight")
plt.close(fig)
nested = (
    metrics[metrics.study == "nested_cv"]
    .groupby(["task", "pipeline"])[["Rp2", "RMSEP"]]
    .agg(["mean", "std"])
    .reset_index()
)
nested.columns = ["_".join(c).rstrip("_") for c in nested.columns]
nested = nested.rename(
    columns={
        "Rp2_mean": "R2CV_mean",
        "Rp2_std": "R2CV_std",
        "RMSEP_mean": "RMSECV_mean",
        "RMSEP_std": "RMSECV_std",
    }
)
nested.to_csv(OUT / "nested_cv_summary.csv", index=False)
# Independent-family candidates were selected only by training CV; export their best configurations.
board = pd.read_csv(OUT / "training_cv_candidates.csv")
family = (
    board[board.run_id.str.endswith("__final")]
    .sort_values("inner_group_RMSE")
    .groupby(["run_id", "model"], as_index=False)
    .first()
)
family.to_csv(OUT / "best_training_CV_per_family.csv", index=False)
selection = json.loads((OUT / "selected_pipelines.json").read_text())
manifests = json.loads((OUT / "dataset_manifests.json").read_text())
meta = json.loads((OUT / "metadata.json").read_text())
verify = json.loads((OUT / "verification.json").read_text())
transfer = pd.read_csv(OUT / "transfer_metrics.csv")
extra = metrics[metrics.study == "fat_extrapolation_E1"]
extra.to_csv(OUT / "fat_extrapolation.csv", index=False)
results = []
for task in LABELS:
    b = final[(final.task == task) & (final.pipeline == "Before: PLSR")].iloc[0]
    a = final[(final.task == task) & (final.pipeline == "After: OOF ensemble")].iloc[0]
    results.append(
        dict(
            task=task,
            label=LABELS[task],
            before_R2=b.Rp2,
            after_R2=a.Rp2,
            before_RMSEP=b.RMSEP,
            after_RMSEP=a.RMSEP,
            RMSEP_reduction_percent=100 * (b.RMSEP - a.RMSEP) / b.RMSEP,
        )
    )
pd.DataFrame(results).to_csv(OUT / "improvement_summary.csv", index=False)
# Source notes are explicit: starch/oil/fat are not interchangeable total nutrient targets.
notes = dict(
    corn="Eigenvector/Cargill corn source: starch and oil references; one m5 spectrum per 80 source sample rows; 1100-2498 nm, 700 channels. Starch is a carbohydrate component, not total carbohydrate. Oil is not relabelled as total fat. Source basis and assay details are not supplied in the archive.",
    tecator="Tecator Infratec Food and Feed Analyzer, Tecator AB: 240 raw records, first 215 for interpolation plus 25 extrapolation records. Use first 100 raw absorbance channels only. Fat percentages are determined by analytical chemistry. Raw permission statement is preserved. Conservative reference-triplet grouping removes 14 overlapping calibration rows; official 43 test rows remain as 42 proxy groups.",
    wheat="Existing sensAIfood source is evaluated separately on the frozen 120/30 split. This holdout has been used in earlier project iterations; new scores are exploratory.",
    sources=[
        "https://eigenvector.com/resources/data-sets/",
        "https://lib.stat.cmu.edu/datasets/tecator",
        "https://www.software.eigenvector.com/docarchive/v78/calibration_transfer.html",
    ],
)
(OUT / "source_notes.json").write_text(json.dumps(notes, indent=2))
(OUT / "dashboard.json").write_text(
    json.dumps(
        dict(
            metadata=meta,
            labels=LABELS,
            final=final.to_dict("records"),
            improvement=results,
            selections={t: selection[t + "__final"] for t in LABELS},
            datasets=manifests,
            source_notes=notes,
            verification=verify,
            transfer=transfer.to_dict("records"),
        ),
        indent=2,
    )
)

# Keep the independently trained denoising policy separate from accuracy stacking.
robust = pd.read_csv(OUT / "robustness_mode/metrics.csv")
three_mode = pd.concat([final, robust[robust.study == "final"]], ignore_index=True)
three_mode.to_csv(OUT / "three_mode_clean_comparison.csv", index=False)
robust_noise = robust[robust.study.isin(["final", "noise_stress"])]
combined_noise = pd.concat([noise, robust_noise], ignore_index=True)
combined_summary = (
    combined_noise.groupby(["task", "pipeline", "noise_fraction"])[
        ["Rp2", "RMSEP", "MAE"]
    ]
    .agg(["mean", "std"])
    .reset_index()
)
combined_summary.columns = ["_".join(c).rstrip("_") for c in combined_summary.columns]
combined_summary.to_csv(OUT / "three_mode_noise_summary.csv", index=False)
color_map = {**colors, "Denoised robust pipeline": "#6655a2"}
fig, axes = plt.subplots(2, 3, figsize=(11, 7.5))
for ax, task in zip(axes.flat, LABELS):
    for model, g in combined_summary[combined_summary.task == task].groupby("pipeline"):
        g = g.sort_values("noise_fraction")
        ax.errorbar(
            g.noise_fraction * 100,
            g.RMSEP_mean,
            yerr=g.RMSEP_std.fillna(0),
            marker="o",
            capsize=3,
            label=model,
            color=color_map[model],
        )
    ax.set(
        title=LABELS[task],
        xlabel="Noise SD (% spectral range)",
        ylabel="RMSEP (source units)",
    )
    ax.legend(fontsize=10.5)
    ax.grid(alpha=0.2)
axes.flat[-1].axis("off")
fig.suptitle(
    "Accuracy and denoising policies: all simulated-noise results retained", fontsize=14
)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(FIG / "noise_sensitivity_three_modes.png", dpi=300, bbox_inches="tight")
plt.close(fig)
robust_nested = (
    robust[robust.study == "nested_cv"]
    .groupby(["task", "pipeline"])[["Rp2", "RMSEP"]]
    .agg(["mean", "std"])
    .reset_index()
)
robust_nested.columns = ["_".join(c).rstrip("_") for c in robust_nested.columns]
robust_nested.to_csv(OUT / "robustness_mode/nested_cv_summary.csv", index=False)
payload = json.loads((OUT / "dashboard.json").read_text())
payload["robust_final"] = robust[robust.study == "final"].to_dict("records")
payload["robust_selections"] = json.loads(
    (OUT / "robustness_mode/selected_pipelines.json").read_text()
)
payload["three_mode_noise"] = combined_summary.fillna(0).to_dict("records")
(OUT / "dashboard.json").write_text(json.dumps(payload, indent=2))

from src.scientific_pipeline import metrics as compute_row_metrics

row_level = []
for (task, pipeline), g in predictions[predictions.study == "final"].groupby(
    ["task", "pipeline"]
):
    row_level.append(
        dict(
            task=task,
            pipeline=pipeline,
            test_rows=len(g),
            **compute_row_metrics(g.actual, g.predicted),
        )
    )
pd.DataFrame(row_level).to_csv(OUT / "row_level_final_metrics.csv", index=False)
for task in LABELS:
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for model, g in combined_summary[combined_summary.task == task].groupby("pipeline"):
        g = g.sort_values("noise_fraction")
        ax.errorbar(
            g.noise_fraction * 100,
            g.RMSEP_mean,
            yerr=g.RMSEP_std.fillna(0),
            marker="o",
            capsize=3,
            label=model,
            color=color_map[model],
        )
    ax.set(
        title=LABELS[task] + " - simulated noise sensitivity",
        xlabel="Noise SD (% training spectral range)",
        ylabel="RMSEP (source units)",
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)
    save(fig, "noise_" + task)
print(pd.DataFrame(results).round(4).to_string(index=False))
print("Generated figures, CSV summaries, provenance notes and dashboard data.")
