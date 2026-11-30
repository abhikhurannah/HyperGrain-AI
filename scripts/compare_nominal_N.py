"""Match original PLSR and improved robust pipelines at nominal N=150,300,500."""

from pathlib import Path
import sys, json
import joblib, numpy as np, pandas as pd, yaml
from sklearn.base import clone
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.robustness import expanded, corrupt, spectral_scale
from src.scientific_pipeline import metrics
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/implementation_report/nominal_N_comparison"
OUT.mkdir(exist_ok=True)
cfg = yaml.safe_load((ROOT / "configs/robustness.yaml").read_text())
split = json.loads((ROOT / "outputs/corrected/split.json").read_text())
df = pd.read_csv(ROOT / cfg["data"])
ids = df.ID.to_numpy()
bands = sorted([c for c in df if c.isdigit()], key=float)
X = df[bands].to_numpy()
tr = np.flatnonzero(np.isin(ids, split["train_ids"]))
te = np.flatnonzero(np.isin(ids, split["test_ids"]))
assert len(tr) == 120 and len(te) == 30
records = []
predictions = []
for target in ["protein", "moisture"]:
    y = df[target.capitalize()].to_numpy()
    baseline = joblib.load(
        ROOT / f"outputs/robustness_v2/checkpoints/baseline_{target}.joblib"
    )["model"]
    for count in [0, 150, 350]:
        for seed in ([cfg["selection_seed"]] if count == 0 else cfg["seeds"]):
            if count == 0:
                before = baseline
                after = joblib.load(
                    ROOT / f"outputs/robustness_v2/checkpoints/final_{target}.joblib"
                )["model"]
            else:
                xx, yy, provenance = expanded(
                    X[tr], y[tr], ids[tr], count, "moderate_noise", seed
                )
                assert not set(provenance.parent_id) & set(ids[te])
                with threadpool_limits(limits=1):
                    before = clone(baseline).fit(xx, yy)
                after = joblib.load(
                    ROOT
                    / f"outputs/robustness_v2/checkpoints/aug_{target}_moderate_noise_{count}_{seed}.joblib"
                )["model"]
            for noise in [0, 0.005]:
                for challenge_seed in ([0] if noise == 0 else cfg["seeds"]):
                    z = corrupt(
                        X[te],
                        spectral_scale(X[tr]),
                        noise,
                        challenge_seed + 20000,
                        cfg["baseline_fraction"],
                    )
                    for label, model in [
                        ("Before: original PLSR", before),
                        ("After: robust pipeline", after),
                    ]:
                        p = model.predict(z).ravel()
                        records.append(
                            dict(
                                target=target,
                                nominal_N=150 + count,
                                real_training_samples=120,
                                synthetic_training_samples=count,
                                test_samples=30,
                                pipeline=label,
                                augmentation="none" if count == 0 else "moderate_noise",
                                augmentation_seed=seed,
                                noise_fraction=noise,
                                challenge_seed=challenge_seed,
                                **metrics(y[te], p),
                            )
                        )
                        predictions.extend(
                            dict(
                                target=target,
                                nominal_N=150 + count,
                                pipeline=label,
                                augmentation_seed=seed,
                                noise_fraction=noise,
                                challenge_seed=challenge_seed,
                                sample_id=i,
                                actual=a,
                                predicted=b,
                            )
                            for i, a, b in zip(ids[te], y[te], p)
                        )
runs = pd.DataFrame(records)
runs.to_csv(OUT / "metrics_per_seed.csv", index=False)
pd.DataFrame(predictions).to_csv(OUT / "predictions.csv", index=False)
summary = (
    runs.groupby(
        [
            "target",
            "nominal_N",
            "real_training_samples",
            "synthetic_training_samples",
            "test_samples",
            "pipeline",
            "noise_fraction",
        ]
    )[["Rp2", "RMSEP", "MAE", "RPD", "RPIQ", "Bias"]]
    .agg(["mean", "std"])
    .reset_index()
)
summary.columns = ["_".join(c).rstrip("_") for c in summary.columns]
summary.to_csv(OUT / "before_after_N_summary.csv", index=False)
for target in ["protein", "moisture"]:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for col, noise in enumerate([0, 0.005]):
        for row, metric in enumerate(["Rp2", "RMSEP"]):
            ax = axes[row, col]
            for label, color, marker in [
                ("Before: original PLSR", "#b83b37", "o"),
                ("After: robust pipeline", "#187b65", "s"),
            ]:
                g = summary[
                    (summary.target == target)
                    & (summary.noise_fraction == noise)
                    & (summary.pipeline == label)
                ].sort_values("nominal_N")
                ax.errorbar(
                    g.nominal_N,
                    g[metric + "_mean"],
                    yerr=g[metric + "_std"].fillna(0),
                    capsize=3,
                    marker=marker,
                    color=color,
                    label=label,
                )
            ax.set(
                xlabel="Nominal total rows (real + synthetic)",
                ylabel="Test R2" if metric == "Rp2" else "RMSEP (percentage points)",
                title=(
                    "Untouched test spectra"
                    if noise == 0
                    else "Fixed 0.5% noise + baseline challenge"
                )
                + " - "
                + metric,
            )
            ax.set_xticks([150, 300, 500])
            ax.grid(alpha=0.2)
            if row == 0:
                ax.legend(fontsize=8)
    fig.suptitle(
        target.capitalize() + ": before and after at different nominal N", fontsize=14
    )
    fig.text(
        0.5,
        0.015,
        "Always 120 measured training samples + the same 30 measured test samples. N=300/500 adds 150/350 training-only rows.\nBoth models get identical parents, moderate-noise synthetic rows and noisy test copies. R2 is not forced to increase.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    fig.savefig(
        OUT / f"{target}_growth_before_after_N.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)
print(
    summary[
        ["target", "nominal_N", "pipeline", "noise_fraction", "Rp2_mean", "RMSEP_mean"]
    ]
    .round(4)
    .to_string(index=False)
)
