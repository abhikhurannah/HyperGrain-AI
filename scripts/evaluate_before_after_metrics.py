"""Recompute six metrics from saved paired predictions and render exactly two figures."""

from pathlib import Path
import sys
import html
import json
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scientific_pipeline import metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/robustness_v2/metric_comparison"
METRICS = ["Rp2", "RMSEP", "MAE", "RPD", "RPIQ", "Bias"]
LABELS = {
    "Rp2": "Test R²",
    "RMSEP": "RMSEP (percentage points)",
    "MAE": "MAE (percentage points)",
    "RPD": "RPD (unitless)",
    "RPIQ": "RPIQ (unitless)",
    "Bias": "Bias (percentage points)",
}


def evaluate(paired):
    rows = []
    for (target, noise, seed), g in paired.groupby(
        ["target", "noise_fraction", "challenge_seed"]
    ):
        if len(g) != 30 or g.sample_id.nunique() != 30:
            raise ValueError("Each comparison needs the fixed 30 distinct test IDs")
        for name, column in [
            ("Before: original PLSR", "before_plsr"),
            ("After: robust model", "after_robust"),
        ]:
            rows.append(
                dict(
                    target=target,
                    noise_fraction=noise,
                    noise_percent=100 * noise,
                    challenge_seed=seed,
                    model=name,
                    test_samples=len(g),
                    **metrics(g.actual, g[column]),
                )
            )
    runs = pd.DataFrame(rows)
    summary = (
        runs.groupby(["target", "noise_fraction", "noise_percent", "model"])[METRICS]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["_".join(c).rstrip("_") for c in summary.columns]
    counts = (
        runs.groupby(["target", "noise_fraction", "model"])
        .size()
        .rename("corruption_evaluations")
        .reset_index()
    )
    return runs, summary.merge(
        counts, on=["target", "noise_fraction", "model"], validate="one_to_one"
    )


def run():
    OUT.mkdir(exist_ok=True)
    paired = pd.read_csv(
        ROOT / "outputs/robustness_v2/before_after_predictions_by_noise.csv"
    )
    split = json.loads((ROOT / "outputs/corrected/split.json").read_text())
    assert set(paired.sample_id) == set(split["test_ids"])
    runs, summary = evaluate(paired)
    runs.to_csv(OUT / "metrics_per_corruption_seed.csv", index=False)
    summary.to_csv(OUT / "before_after_all_metrics.csv", index=False)
    clean = summary[summary.noise_fraction == 0].copy()
    clean.to_csv(OUT / "before_after_clean_test.csv", index=False)
    display = []
    for (target, fraction), g in summary.groupby(["target", "noise_fraction"]):
        row = {
            "Target": target.capitalize(),
            "Noise SD (% spectral range)": 100 * fraction,
        }
        for metric in METRICS:
            for model, prefix in [
                ("Before: original PLSR", "Before"),
                ("After: robust model", "After"),
            ]:
                item = g[g.model == model].iloc[0]
                deviation = (
                    "single evaluation"
                    if pd.isna(item[f"{metric}_std"])
                    else f"SD {item[f'{metric}_std']:.4f}"
                )
                row[f"{prefix} {metric}"] = (
                    f"{item[f'{metric}_mean']:.4f} ({deviation})"
                )
        display.append(row)
    table = pd.DataFrame(display)
    table.to_csv(OUT / "comparison_table_formatted.csv", index=False)
    plt.rcParams.update({"font.size": 11})
    for target in ["protein", "moisture"]:
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        for ax, metric in zip(axes.flat, METRICS):
            for model, color, marker in [
                ("Before: original PLSR", "#b83b37", "o"),
                ("After: robust model", "#187b65", "s"),
            ]:
                g = summary[
                    (summary.target == target) & (summary.model == model)
                ].sort_values("noise_percent")
                ax.errorbar(
                    g.noise_percent,
                    g[f"{metric}_mean"],
                    yerr=g[f"{metric}_std"].fillna(0),
                    marker=marker,
                    capsize=3,
                    color=color,
                    label=model,
                )
            ax.set(
                xlabel="Added Gaussian noise SD (% spectral range)",
                ylabel=LABELS[metric],
                title=LABELS[metric],
            )
            ax.set_xticks([0, 0.1, 0.3, 0.5, 1])
            ax.grid(alpha=0.2)
            if metric == "Bias":
                ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
            elif metric in ["RMSEP", "MAE", "RPD", "RPIQ"]:
                ax.set_ylim(bottom=0)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=2,
            bbox_to_anchor=(0.5, 0.945),
            frameon=False,
        )
        fig.suptitle(
            f"{target.capitalize()}: six prediction metrics before and after model improvement",
            fontsize=16,
            y=0.99,
        )
        fig.text(
            0.5,
            0.015,
            "Same 120 measured training samples and 30 fixed test IDs; no training augmentation in this comparison.\nNonzero-noise test copies also include baseline offset/tilt. Means ± sample SD over 10 corruption seeds; clean data has one evaluation.\nHigher R²/RPD/RPIQ and lower RMSEP/MAE are better; bias closer to zero is better. Noise levels are exploratory, not instrument-calibrated.",
            ha="center",
            fontsize=10,
        )
        fig.tight_layout(rect=[0, 0.10, 1, 0.91])
        fig.savefig(
            OUT / f"{target}_before_after_metrics.png", dpi=300, bbox_inches="tight"
        )
        plt.close(fig)
    definitions = "R² = 1 − SSE/SST; RMSEP = sqrt(mean squared error); MAE = mean absolute error; RPD = SD(reference, ddof=1)/RMSEP; RPIQ = reference interquartile range/RMSEP; bias = mean(prediction − reference)."
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HyperGrain before/after metric evaluation</title><style>body{font:16px/1.6 system-ui;margin:32px;color:#173047}h1{color:#173e61}img{width:100%;max-width:1400px}.scroll{overflow:auto}table{border-collapse:collapse;font-size:14px}th,td{border:1px solid #cbd5e1;padding:9px;white-space:nowrap}th{background:#eaf1f8}</style><h1>Before and after model improvement</h1><p>Original PLSR versus the training-selected robust pipeline. Protein: SG first derivative (25 points) + SVR. Moisture: SG smoothing (15 points) + SNV + Ridge. Identical 30 test IDs, unchanged reference targets, 120 measured training samples.</p><p>These are saved actual model predictions on measured spectra and simulated noisy copies; models were not retrained or selected using these comparisons. Noisy copies do not add independent test lots. This is exploratory reuse of a previously reported holdout.</p>"""
    page += (
        "<p>"
        + html.escape(definitions)
        + "</p><p>Noise is Gaussian SD as percent of training within-spectrum range; nonzero settings also include baseline offset and tilt. Reported SD describes sensitivity to ten simulated corruption seeds, not external-population uncertainty. Clean-data SD is undefined because there is one test evaluation.</p>"
    )
    for target in ["protein", "moisture"]:
        page += f'<h2>{target.capitalize()}</h2><img src="{target}_before_after_metrics.png" alt="Six before and after prediction metrics for {target}">'
    page += (
        '<h2>Full comparison table</h2><p>All five noise levels. Before/after values are shown with sample SD; the clean condition is labelled single evaluation.</p><div class="scroll">'
        + table.to_html(index=False, escape=True)
        + "</div></html>"
    )
    (OUT / "comparison_report.html").write_text(page)
    (OUT / "metric_definitions.json").write_text(
        json.dumps(
            dict(
                definitions=definitions,
                measured_training_samples=120,
                fixed_test_samples=30,
                training_augmentation=False,
                corruption_seeds=10,
                clean_evaluations=1,
                reference_SD_ddof=1,
                test_IDs_unchanged=True,
                independent_external_validation=False,
            ),
            indent=2,
        )
    )
    destination = ROOT / "deliverables/HyperGrain_before_after_metrics.zip"
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        for path in OUT.iterdir():
            if path.is_file():
                archive.write(path, path.name)
    with ZipFile(destination) as archive:
        assert archive.testzip() is None
    print(
        clean[["target", "model"] + [m + "_mean" for m in METRICS]]
        .round(4)
        .to_string(index=False)
    )
    print(
        f"Generated two 300-DPI graphs, full six-metric table, HTML report and {destination.stat().st_size/1e6:.1f} MB ZIP"
    )


if __name__ == "__main__":
    run()
