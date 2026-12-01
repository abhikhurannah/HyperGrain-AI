"""Execute the prespecified N/noise band-selection extension; never overwrite a run."""

from pathlib import Path
import sys, json, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import yaml
import joblib
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nutrition import ROOT, load_task, shuffled_group_folds
from src.nutrition_robust import build_robust, fit_robust
from src.band_noise import select, SelectedNoiseModel, augment
from src.robustness import corrupt, spectral_scale
from src.scientific_pipeline import metrics


def search_job(args):
    task, tr, label, cfg = args
    d = load_task(task)
    old_cfg = yaml.safe_load((ROOT / "configs/nutrition_robust.yaml").read_text())
    with threadpool_limits(limits=1):
        winner, board, folds = select(d["X"][tr], d["y"][tr], d["ids"][tr], cfg)
        # Baseline policy is selected on exactly this outer calibration subset.
        _, old_spec, _ = fit_robust(
            d["X"][tr], d["y"][tr], d["ids"][tr], old_cfg, old_cfg["seed"]
        )
    eligible = [r for r in board if r["bands"] == "all"]
    best_clean = min(r["clean_CV_RMSE"] for r in eligible)
    all_winner = min(
        [
            r
            for r in eligible
            if r["clean_CV_RMSE"] <= cfg["clean_RMSE_guard_factor"] * best_clean
        ],
        key=lambda r: r["robust_CV_MSE"],
    )
    return label, winner, all_winner, old_spec, board, folds


def main():
    cfg = yaml.safe_load((ROOT / "configs/band_noise.yaml").read_text())
    out = ROOT / cfg["output"]
    if out.exists():
        raise FileExistsError(
            "Choose a new output directory; existing results are preserved"
        )
    (out / "checkpoints").mkdir(parents=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    start = time.time()
    jobs, mapping = [], {}
    for task in cfg["tasks"]:
        d = load_task(task)
        tr = d["train"]
        label = task + "__final"
        jobs.append((task, tr, label, cfg))
        mapping[label] = (task, tr, d["test"], "final")
        for fold, (a, b) in enumerate(
            shuffled_group_folds(d["ids"][tr], cfg["seed"], cfg["folds"])
        ):
            label = task + f"__outer{fold}"
            jobs.append((task, tr[a], label, cfg))
            mapping[label] = (task, tr[a], tr[b], "nested_cv")
    records, predictions, provenance, boards, selected_bands = [], [], [], [], []
    selections, splits = {}, {}
    with ProcessPoolExecutor(max_workers=cfg["workers"]) as pool:
        for done, result in enumerate(pool.map(search_job, jobs), 1):
            label, winner, all_winner, old_spec, board, folds = result
            task, tr, te, study = mapping[label]
            d = load_task(task)
            X, y, ids = d["X"], d["y"], d["ids"]
            assert not set(ids[tr]) & set(ids[te])
            selections[label] = {
                "after": winner,
                "all_bands_control": all_winner,
                "before": old_spec,
            }
            splits[label] = {
                "fit_ids": ids[tr].tolist(),
                "test_ids": ids[te].tolist(),
                "inner_folds": folds,
            }
            boards.extend(
                dict(run_id=label, **{**r, "params": json.dumps(r["params"])})
                for r in board
            )
            Ns = cfg["nominal_total_N"] if study == "final" else [150, 500]
            seeds = (
                cfg["training_seeds"]
                if study == "final"
                else [cfg["training_seeds"][0]]
            )
            for N in Ns:
                count = (
                    N - 150 if study == "final" else round(len(tr) * (N - 150) / 120)
                )
                for seed in seeds:
                    xx, yy, parents, fractions = augment(
                        X[tr], y[tr], ids[tr], count, seed, cfg
                    )
                    assert not set(parents) & set(ids[te])
                    provenance.extend(
                        dict(
                            run_id=label,
                            nominal_total_N=N,
                            seed=seed,
                            synthetic_index=i,
                            parent_id=str(p),
                            noise_fraction=float(f),
                        )
                        for i, (p, f) in enumerate(zip(parents, fractions))
                    )
                    for policy, spec in [
                        ("Before: denoised", old_spec),
                        ("After: selected bands", winner),
                        ("Control: all bands", all_winner),
                    ]:
                        with threadpool_limits(limits=1):
                            if policy.startswith("Before"):
                                model = build_robust(spec).fit(xx, yy)
                            else:
                                model = SelectedNoiseModel(spec, cfg).fit(
                                    X[tr], y[tr], ids[tr], count, seed
                                )
                        run_id = f'{label}__{policy.split(":")[0]}__N{N}__s{seed}'
                        joblib.dump(
                            {
                                "model": model,
                                "fit_ids": ids[tr].tolist(),
                                "selection": spec,
                                "count": count,
                                "seed": seed,
                                "task": task,
                                "policy": policy,
                            },
                            out / "checkpoints" / f"{run_id}.joblib",
                            compress=3,
                        )
                        if (
                            not policy.startswith("Before")
                            and seed == seeds[0]
                            and N == Ns[0]
                        ):
                            selected_bands.extend(
                                dict(
                                    run_id=label,
                                    policy=policy,
                                    band_index=int(i),
                                    wavelength_nm=float(d["wavelengths"][i]),
                                )
                                for i in model.selector_.indices_
                            )
                        for fraction in cfg["noise_fractions"]:
                            for challenge_seed in (
                                [0] if fraction == 0 else cfg["noise_seeds"]
                            ):
                                Z = corrupt(
                                    X[te],
                                    spectral_scale(X[tr]),
                                    fraction,
                                    challenge_seed + 20000,
                                    cfg["baseline_fraction"],
                                )
                                with threadpool_limits(limits=1):
                                    p = model.predict(Z).ravel()
                                records.append(
                                    dict(
                                        run_id=run_id,
                                        selection_run=label,
                                        task=task,
                                        study=study,
                                        policy=policy,
                                        nominal_total_N=N,
                                        measured_train=len(tr),
                                        synthetic_train=count,
                                        fitted_rows=len(tr) + count,
                                        measured_test=len(te),
                                        seed=seed,
                                        noise_fraction=fraction,
                                        challenge_seed=challenge_seed,
                                        **metrics(y[te], p),
                                    )
                                )
                                predictions.extend(
                                    dict(
                                        run_id=run_id,
                                        sample_id=str(i),
                                        actual=float(a),
                                        predicted=float(b),
                                        noise_fraction=fraction,
                                        challenge_seed=challenge_seed,
                                    )
                                    for i, a, b in zip(ids[te], y[te], p)
                                )
            pd.DataFrame(records).to_csv(out / "metrics.csv", index=False)
            (out / "selections.json").write_text(json.dumps(selections, indent=2))
            print(f"{done}/{len(jobs)} {label}: {winner}", flush=True)
    pd.DataFrame(predictions).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(provenance).to_csv(out / "augmentation_provenance.csv", index=False)
    pd.DataFrame(boards).to_csv(out / "training_cv_candidates.csv", index=False)
    pd.DataFrame(selected_bands).to_csv(out / "selected_bands_nm.csv", index=False)
    (out / "splits.json").write_text(json.dumps(splits, indent=2))
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "seconds": time.time() - start,
                "searches": len(jobs),
                "candidate_count_per_search": len(board),
                "selection_uses_test_labels": False,
                "measured_dataset_N": 150,
                "nominal_N_includes_augmented_training_rows": True,
                "noise_law": "Gaussian noise SD fraction of measured training median spectral range plus independent additive offset and linear tilt SD 0.002 of that range; zero fraction means no corruption",
                "CV_selection": "Mean squared error equally weighted over two augmentation ratios, five noise fractions and measured validation rows, with clean RMSE guard 1.5x best clean candidate",
                "baseline": "Previous denoised policy retuned inside each calibration subset, then refit with the same noisy augmentation budget",
                "nested_N_labels": "150/500 are full-data-equivalent augmentation ratios; actual fit row counts are recorded",
            },
            indent=2,
        )
    )
    print("Completed band-selection extension", flush=True)


if __name__ == "__main__":
    main()
