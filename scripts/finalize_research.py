"""Build tables, conditional intervals and report sections from completed run files."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scientific_pipeline import metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/corrected"
DOC = ROOT / "docs"


def markdown_table(df):
    rows = [list(df.columns)] + df.astype(str).values.tolist()
    return (
        "\n".join("| " + " | ".join(r) + " |" for r in rows[:1])
        + "\n| "
        + " | ".join(["---"] * len(df.columns))
        + " |\n"
        + "\n".join("| " + " | ".join(r) + " |" for r in rows[1:])
    )


def main():
    cfg = yaml.safe_load((OUT / "config.yaml").read_text())
    split = json.loads((OUT / "split.json").read_text())
    s = pd.read_csv(OUT / "summary.csv")
    runs = pd.read_csv(OUT / "sample_size_comparison.csv")
    meta = pd.read_csv(OUT / "experiment_metadata.csv").iloc[0]
    base = s[(s.study == "augmentation") & (s.augmentation == "none")]
    columns = [
        "target",
        "model",
        "real_training_samples",
        "real_fitting_samples",
        "validation_samples",
        "synthetic_training_samples",
        "Rp2_mean",
        "Rp2_std",
        "RMSEP_mean",
        "RMSEP_std",
        "MAE_mean",
        "RPD_mean",
        "Bias_mean",
    ]
    table = markdown_table(base[columns].round(4))
    curves = s[s.study == "learning_curve"][
        [
            "target",
            "model",
            "real_training_samples",
            "Rp2_mean",
            "Rp2_std",
            "RMSEP_mean",
            "RMSEP_std",
        ]
    ].round(4)
    aug = s[(s.study == "augmentation") & (s.augmentation != "none")].copy()
    comparisons = []
    for _, r in aug.iterrows():
        b = base[(base.target == r.target) & (base.model == r.model)].iloc[0]
        comparisons.append(
            dict(
                target=r.target,
                model=r.model,
                augmentation=r.augmentation,
                ratio=r.ratio,
                synthetic_training_samples=r.synthetic_training_samples,
                delta_RMSEP=r.RMSEP_mean - b.RMSEP_mean,
                delta_Rp2=r.Rp2_mean - b.Rp2_mean,
            )
        )
    comp = pd.DataFrame(comparisons)
    comp.to_csv(OUT / "augmentation_effects.csv", index=False)
    ci = []
    for target in ["protein", "moisture"]:
        pred = pd.read_csv(OUT / f"predictions_{target}.csv")
        pred = pred[(pred.study == "augmentation") & (pred.augmentation == "none")]
        for model, g in pred.groupby("model"):
            g = g.groupby("sample_id")[["actual", "predicted"]].mean()
            rng = np.random.default_rng(2026)
            boot = []
            for _ in range(2000):
                sample = g.iloc[rng.integers(len(g), size=len(g))]
                boot.append(metrics(sample.actual, sample.predicted))
            for metric in ["Rp2", "RMSEP", "MAE", "Bias"]:
                low, high = np.percentile([b[metric] for b in boot], [2.5, 97.5])
                ci.append(
                    dict(
                        target=target,
                        model=model,
                        metric=metric,
                        lower_95=low,
                        upper_95=high,
                        definition="percentile bootstrap over fixed holdout IDs of seed-mean baseline predictions; conditional",
                    )
                )
    pd.DataFrame(ci).to_csv(OUT / "conditional_bootstrap_intervals.csv", index=False)
    ids = np.array(split["train_ids"])
    members = []
    for seed in cfg["seeds"]:
        # Initial split saved IDs in exact row-index order, matching permutation(tr).
        order = np.random.default_rng(seed).permutation(len(ids))
        for n in cfg["subset_sizes"]:
            members.extend(
                dict(seed=seed, real_training_samples=n, sample_id=i)
                for i in ids[order[:n]]
            )
    pd.DataFrame(members).to_csv(OUT / "learning_subset_ids.csv", index=False)
    results = f"""# Executed corrected results

Dataset SHA-256: `{meta.data_sha256}`. Original recorded sample count: 150; fixed measured training pool: 120; fixed measured test set: 30. {len(cfg['seeds'])} seeds, {len(runs)} fitted-model evaluations. Runtime of the resumed driver: {meta.seconds:.1f} seconds (includes checkpoint recovery; excludes interrupted initial execution and report finalization). See logs for the initial run and resume.

## No-augmentation reference (mean and sample SD across seeds)

{table}

CNN pool counts include 24 training-side validation parents; classical estimators fit all 120. The CNN is the smaller corrected architecture, not the historical architecture.

## Genuine measured learning curve

{markdown_table(curves)}

Fluctuations are retained. Identical full-pool classical predictions can occur across seeds when the same hyperparameters are selected; this is not evidence of zero population uncertainty. CNN variation reflects initialization, minibatches and its measured validation split as well as training composition at smaller sizes.

## Augmentation comparisons

All method/ratio/model/target cells are reported in augmentation_comparison_*.csv and augmentation_effects.csv. Negative delta_RMSEP means lower mean prediction error than the paired no-augmentation reference. Across {len(comp)} exploratory cells, {(comp.delta_RMSEP<0).sum()} have lower mean RMSEP and {(comp.delta_RMSEP>=0).sum()} have equal or higher mean RMSEP. This is descriptive, not a multiplicity-adjusted significance test. Do not select a deployment method from these holdout comparisons.

{markdown_table(comp.round(4))}

## Historical comparison and interpretation

Historical protein PLSR Rp² values 0.9903, 0.8311 and 0.7866 and CNN values 0.9203, 0.8235 and 0.7176 came from nominal N=150/300/500, different test populations and pre-split synthesis. They cannot identify an independent sample-size effect. The corrected learning curves use measured counts 30/60/90/120 and the same test IDs; augmentation separately changes training composition. Different split, training validation and CNN architecture prevent attributing numerical changes to leakage correction alone. Historical outputs are preserved and are not re-certified.

The corrected baseline and augmentation tables show target-dependent behavior. PLSR/CNN robustness must be judged across all prespecified conditions, with both seed variability and error magnitude visible. Synthetic observations do not add independently measured chemistry. A decrease in Rp² is a valid observation, not a reason to alter labels, drop difficult lots or choose another holdout.

Conditional bootstrap intervals are in conditional_bootstrap_intervals.csv. They are computed from seed-averaged predictions and therefore differ from mean per-seed scores; they describe uncertainty conditional on this small holdout, not external generalization.
"""
    findings = []
    for target in ["protein", "moisture"]:
        b = base[base.target == target].set_index("model")
        findings.append(
            f"{target.capitalize()} without augmentation: PLSR RMSEP {b.loc['PLSR','RMSEP_mean']:.4f} versus CNN {b.loc['CNN','RMSEP_mean']:.4f} percentage points."
        )
        for model in cfg["models"]:
            g = curves[(curves.target == target) & (curves.model == model)].sort_values(
                "real_training_samples"
            )
            findings.append(
                f"{target}/{model}: mean Rp² changes from {g.iloc[0].Rp2_mean:.4f} at 30 real pool samples to {g.iloc[-1].Rp2_mean:.4f} at 120; monotonic over all four means: {bool((np.diff(g.Rp2_mean)>=0).all())}."
            )
    results += "\n## Direct numerical findings\n\n" + "\n\n".join(findings)
    effects = comp.groupby(["target", "model"]).delta_RMSEP.median()
    results += (
        "\n\nAcross the 24 prespecified augmentation cells per target/model, median CNN RMSEP changes were "
        + f"{effects.loc[('protein','CNN')]:.4f} percentage points for protein and {effects.loc[('moisture','CNN')]:.4f} for moisture; corresponding PLSR changes were {effects.loc[('protein','PLSR')]:.4f} and {effects.loc[('moisture','PLSR')]:.4f}."
        + " Relative to its own weaker baseline, CNN was less damaged by these perturbations. PLSR still had lower absolute mean error in every protein condition and all but one moisture condition (moderate noise, 3×). That single moisture difference is small and unconfirmed. Increasing synthetic rows also increases CNN minibatches per epoch; duplication-only and matched-update controls are needed before attributing gains specifically to perturbation physics."
    )
    nested = ROOT / "outputs/nested_training_cv/nested_cv_metrics.csv"
    if nested.exists():
        n = pd.read_csv(nested)
        nested_summary = (
            n.groupby(["target", "model"])[["R2CV", "RMSECV"]]
            .agg(["mean", "std"])
            .round(4)
        )
        nested_summary.columns = ["_".join(c) for c in nested_summary.columns]
        results += (
            "\n\n## Training-only nested-CV diagnostic\n\n"
            + markdown_table(nested_summary.reset_index())
            + "\n\nOne outer repetition (seed 11), three measured outer folds, three-fold inner tuning. These are CV results on the 120-lot training pool, not final test results."
        )
    supplement = ROOT / "outputs/wavelength_shift_supplement/summary.csv"
    if supplement.exists():
        w = pd.read_csv(supplement)
        results += (
            "\n\n## Wavelength-shift supplement\n\n"
            + markdown_table(
                w[
                    [
                        "target",
                        "model",
                        "augmentation",
                        "ratio",
                        "real_training_samples",
                        "synthetic_training_samples",
                        "Rp2_mean",
                        "Rp2_std",
                        "RMSEP_mean",
                        "RMSEP_std",
                    ]
                ].round(4)
            )
            + "\n\nTen seeds; uniform shifts within ±0.05 nm, bounded by the source metadata accuracy specification. Linear interpolation with constant endpoint extension is a sensitivity assumption. This is not an observed error distribution or independent instrument validation. All raw predictions, provenance, configurations and checkpoints are in outputs/wavelength_shift_supplement."
        )
    resolved = yaml.safe_load((ROOT / "configs/sample_scaling.yaml").read_text())
    (OUT / "resolved_model_configuration.json").write_text(
        json.dumps(
            dict(
                model_grids=resolved["model_grids"],
                cnn=resolved["cnn"],
                note="Grid values and architecture used in the run; equivalent original code defaults were subsequently exposed in YAML",
            ),
            indent=2,
        )
    )
    (DOC / "sample_scaling_results.md").write_text(results)
    thesis = (
        """# Revised thesis/report sections

These replacement sections supersede the sample-scaling methodology, results and discussion in the supplied November 2026 report. The original PDF is unchanged. Historical benchmark sections should be labelled historical until independently reproduced under the new protocol.

## Methodology replacement

"""
        + (DOC / "sample_scaling_methodology.md").read_text()
        + "\n\n## Results replacement\n\n"
        + results
        + "\n\n## Discussion and limitations replacement\n\n"
        + (DOC / "sample_scaling_limitations.md").read_text()
        + "\n\n## Literature context\n\n"
        + (DOC / "literature_context.md").read_text()
    )
    (DOC / "revised_thesis_sections.md").write_text(thesis)
    report = (
        """# Final verification report

## Original problem and corrected workflow

Original: full measured data → synthetic mixing/noise → changing SPXY partition for each nominal N → training and evaluation on related measured/synthetic rows. The experiment changed size, distribution, synthetic fraction and test population together. CNN epochs differed between benchmark and scaling; protein alone was evaluated for scaling.

Corrected: source CSV + immutable ID/hash manifest → fixed target-blind 120/30 measured split → nested real-only subsets OR separate training-only perturbations → fold-local preprocessing/scaling/tuning or measured-parent CNN early stopping → restored final model → identical 30 measured test IDs → saved per-sample predictions and metrics.

## Modifications

"""
        + (DOC / "implementation_change_log.md").read_text()
        + "\n\n## Experimental design\n\n"
        + (DOC / "sample_scaling_methodology.md").read_text()
        + "\n\n## Actual execution and comparison\n\n"
        + results
        + "\n\n## Scientific interpretation and remaining work\n\n"
        + (DOC / "sample_scaling_limitations.md").read_text()
        + f"""\n\n## Environment and verification

Runtime: Python {meta.python}; PyTorch {meta.torch}; NumPy {meta.numpy}; platform {meta.platform}. Exact package versions are frozen in requirements-lock.txt. Original wheat CSV is available in this checkout; HSI cubes are absent. No scientific results were generated from synthetic test fixtures.

Tests and exit status are recorded in outputs/test_results_final.txt; outputs/verification.json records independent output checks. Final bundle excludes the virtual environment and Git internals. The implementation exists on a local branch; no remote push or PR is implied.
"""
    )
    test_path = ROOT / "outputs/test_results_final.txt"
    report += (
        "\n\n## Automated test execution\n\n```text\n"
        + (test_path.read_text() if test_path.exists() else "Final test run pending")
        + "\n```\n"
    )
    for name in ["independent_prediction_audit.json", "browser_qa.json"]:
        path = ROOT / "outputs" / name
        if path.exists():
            report += "\n\n### " + name + "\n\n```json\n" + path.read_text() + "\n```\n"
    (DOC / "final_verification_report.md").write_text(report)
    checks = {
        "evaluation_rows": len(runs),
        "expected_evaluation_rows": len(cfg["seeds"])
        * (
            len(cfg["subset_sizes"])
            + 1
            + len(cfg["augmentation"]["methods"]) * len(cfg["augmentation"]["ratios"])
        )
        * len(cfg["models"])
        * 2,
        "all_test_counts_30": bool(runs.fixed_test_samples.eq(30).all()),
        "learning_curve_no_synthetics": bool(
            runs[runs.study == "learning_curve"].synthetic_training_samples.eq(0).all()
        ),
        "checkpoint_count": len(list((OUT / "checkpoints").glob("*.joblib"))),
        "history_count": len(list((OUT / "checkpoints").glob("*_history.csv"))),
        "historical_unchanged": all(
            (ROOT / "outputs" / n).read_bytes()
            == (ROOT / "outputs/historical" / n).read_bytes()
            for n in ["sample_size_comparison.csv", "benchmark_results.csv"]
        ),
    }
    assert (
        checks["evaluation_rows"]
        == checks["expected_evaluation_rows"]
        == checks["checkpoint_count"]
    )
    assert (
        checks["all_test_counts_30"]
        and checks["learning_curve_no_synthetics"]
        and checks["historical_unchanged"]
    )
    (ROOT / "outputs/verification.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
