"""Build transparent N/noise tables and scientific figures from executed predictions."""

from pathlib import Path
import sys, json
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nutrition import ROOT


def main():
    out = ROOT / "outputs/band_noise_v2"
    m = pd.read_csv(out / "metrics.csv")
    keys = ["task", "policy", "nominal_total_N", "noise_fraction"]
    metrics = ["Rp2", "RMSEP", "MAE", "RPD", "RPIQ", "Bias"]
    final = m[m.study == "final"]
    summary = final.groupby(keys)[metrics].agg(["mean", "std"]).reset_index()
    summary.columns = [
        "_".join(filter(None, c)) if isinstance(c, tuple) else c
        for c in summary.columns
    ]
    summary.to_csv(out / "N_noise_summary.csv", index=False)
    counts = (
        final.groupby(["task", "nominal_total_N"])[
            ["measured_train", "synthetic_train", "fitted_rows", "measured_test"]
        ]
        .first()
        .reset_index()
    )
    counts.to_csv(out / "sample_counts.csv", index=False)
    before = summary[summary.policy == "Before: denoised"].drop(columns="policy")
    after = summary[summary.policy == "After: selected bands"].drop(columns="policy")
    compare = before.merge(
        after,
        on=["task", "nominal_total_N", "noise_fraction"],
        suffixes=("_before", "_after"),
    )
    compare["RMSEP_reduction_percent"] = 100 * (
        1 - compare.RMSEP_mean_after / compare.RMSEP_mean_before
    )
    compare["R2_change"] = compare.Rp2_mean_after - compare.Rp2_mean_before
    compare.to_csv(out / "before_after.csv", index=False)
    # Average challenges within each outer fold before calculating fold variation.
    fold = (
        m[m.study == "nested_cv"]
        .groupby(
            ["task", "selection_run", "policy", "nominal_total_N", "noise_fraction"]
        )[metrics]
        .mean()
        .reset_index()
    )
    nested = fold.groupby(keys)[metrics].agg(["mean", "std"]).reset_index()
    nested.columns = [
        "_".join(filter(None, c)) if isinstance(c, tuple) else c for c in nested.columns
    ]
    nested.to_csv(out / "nested_CV_summary.csv", index=False)
    board = pd.read_csv(out / "training_cv_candidates.csv")
    board = board[board.run_id.str.endswith("__final")]
    best = board.loc[board.groupby(["run_id", "bands"]).robust_CV_MSE.idxmin()].copy()
    best["robust_CV_RMSE"] = np.sqrt(best.robust_CV_MSE)
    best.to_csv(out / "best_CV_per_band_method.csv", index=False)
    selected = json.loads((out / "selections.json").read_text())
    figdir = out / "publication_figures"
    figdir.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 180,
        }
    )
    colors = {
        "Before: denoised": "#c64d54",
        "After: selected bands": "#087f75",
        "Control: all bands": "#657caa",
    }
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.1), layout="constrained")
    for row, task in enumerate(["wheat_protein", "wheat_moisture"]):
        for col, noise in enumerate([0, 0.005, 0.01]):
            ax = axes[row, col]
            for policy, color in colors.items():
                z = summary[
                    (summary.task == task)
                    & (summary.noise_fraction == noise)
                    & (summary.policy == policy)
                ]
                ax.errorbar(
                    z.nominal_total_N,
                    z.Rp2_mean,
                    yerr=z.Rp2_std,
                    color=color,
                    marker="o",
                    capsize=3,
                    label=policy,
                )
            ax.set(
                title=f'{task.split("_")[1].title()} | {noise*100:g}% noise',
                xlabel="Nominal N (includes augmented rows)",
                ylabel="Fixed-test R²",
            )
            ax.set_xticks([150, 300, 500, 750])
            ax.grid(alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=10)
    fig.suptitle("N scaling: 150 measured samples throughout; fixed 30-sample holdout")
    fig.savefig(figdir / "N_scaling_before_after.png")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
    for row, task in enumerate(["wheat_protein", "wheat_moisture"]):
        for col, N in enumerate([150, 750]):
            ax = axes[row, col]
            for policy, color in colors.items():
                z = summary[
                    (summary.task == task)
                    & (summary.nominal_total_N == N)
                    & (summary.policy == policy)
                ]
                ax.errorbar(
                    z.noise_fraction * 100,
                    z.RMSEP_mean,
                    yerr=z.RMSEP_std,
                    color=color,
                    marker="o",
                    capsize=3,
                    label=policy,
                )
            ax.set(
                title=f'{task.split("_")[1].title()} | nominal N={N}',
                xlabel="Gaussian noise SD (% of training spectral range)",
                ylabel="RMSEP (source percentage scale)",
            )
            ax.grid(alpha=0.2)
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=10)
    fig.suptitle("Noise challenge: includes random baseline offset and tilt")
    fig.savefig(figdir / "noise_before_after.png")
    plt.close(fig)
    bands = pd.read_csv(out / "selected_bands_nm.csv")
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), layout="constrained")
    for ax, task in zip(axes, ["wheat_protein", "wheat_moisture"]):
        z = bands[
            (bands.run_id == task + "__final")
            & (bands.policy == "After: selected bands")
        ]
        ax.scatter(z.wavelength_nm, np.ones(len(z)), marker="|", s=160, color="#087f75")
        ax.set(
            xlim=(945, 1655),
            ylim=(0.8, 1.2),
            yticks=[],
            xlabel="Selected physical wavelength (nm)",
            title=f'{task.split("_")[1].title()}: {selected[task+"__final"]["after"]["bands"]}, {len(z)} bands',
        )
    fig.savefig(figdir / "selected_wavelengths.png")
    plt.close(fig)
    dashboard = {
        "summary": summary.to_dict("records"),
        "counts": counts.to_dict("records"),
        "selections": selected,
        "metadata": json.loads((out / "metadata.json").read_text()),
    }
    # Null represents undefined SD, never a fabricated zero.
    (out / "dashboard.json").write_text(
        json.dumps(dashboard, indent=2, allow_nan=False)
    )
    print(
        compare[
            (compare.nominal_total_N == 500)
            & compare.noise_fraction.isin([0, 0.005, 0.01])
        ][
            [
                "task",
                "noise_fraction",
                "Rp2_mean_before",
                "Rp2_mean_after",
                "RMSEP_reduction_percent",
            ]
        ].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
