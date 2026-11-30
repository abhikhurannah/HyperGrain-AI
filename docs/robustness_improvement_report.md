# HyperGrain-AI: accuracy and noise-robustness improvement study

## What was changed

Eight preprocessing choices: raw, SNV, training-reference MSC, SG smoothing plus SNV (15 or 25 points), SG first/second derivative (25 points), and linear detrending plus SG-SNV. SG uses cubic polynomials and 5 nm spacing. Six model families: PLSR, Ridge, RBF SVR, RBF Kernel Ridge, PCA plus Ridge (PCR), and ExtraTrees (64 trees). All transforms, PCA and hyperparameters are fitted within measured training folds. The full candidate grid contains 144 configurations; 88 searches use three measured validation folds. ExtraTrees randomness is seeded.

Two selection objectives are reported explicitly. **Accuracy mode** minimizes clean training CV RMSE. **Robust mode** minimizes mean training CV MSE over clean spectra and two fixed perturbation severities (noise SD fractions 0.001 and 0.005 of the fitting-fold spectral range, plus offset/tilt). No winner is chosen by holdout scores. Nested training-only validation uses three outer folds and repeats the inner full-pipeline search within each. The dataset and 30 holdout IDs remain unchanged; no labels were edited. Because this holdout was reported previously, this is exploratory improvement work, not a new independent confirmatory test.

## Training-selected robust pipelines

- Protein: sg_d1_25 + SVR, parameters {'C': 10, 'gamma': 'scale', 'epsilon': 0.05}.
- Moisture: sg_snv_15 + Ridge, parameters {'alpha': 1}.

## Model comparison on untouched test spectra

Each family is represented by its minimum robust-CV objective; AccuracySelected is the independently clean-CV-selected pipeline. These test scores are descriptive and do not determine the selected production mode.

| target | model | preprocessing | Rp2 | RMSEP | MAE | RPD |
| --- | --- | --- | --- | --- | --- | --- |
| protein | AccuracySelected | snv | 0.9841 | 0.3324 | 0.2425 | 8.0739 |
| protein | ExtraTrees | sg_d2_25 | 0.9475 | 0.6043 | 0.4898 | 4.4409 |
| protein | KernelRidge | snv | 0.962 | 0.5142 | 0.4027 | 5.219 |
| protein | PCR | msc | 0.9525 | 0.575 | 0.4555 | 4.6672 |
| protein | PLSR | raw | 0.9639 | 0.5014 | 0.3783 | 5.3522 |
| protein | Ridge | raw | 0.9743 | 0.4233 | 0.339 | 6.3406 |
| protein | SVR | sg_d1_25 | 0.9371 | 0.6617 | 0.5204 | 4.0555 |
| moisture | AccuracySelected | snv | 0.977 | 0.3266 | 0.2491 | 6.7022 |
| moisture | ExtraTrees | detrend_sg_snv | 0.9436 | 0.5111 | 0.415 | 4.2824 |
| moisture | KernelRidge | snv | 0.9473 | 0.4938 | 0.4372 | 4.4325 |
| moisture | PCR | sg_snv_15 | 0.9756 | 0.3363 | 0.265 | 6.508 |
| moisture | PLSR | raw | 0.9483 | 0.4891 | 0.4124 | 4.4751 |
| moisture | Ridge | sg_snv_15 | 0.9759 | 0.3343 | 0.2622 | 6.5473 |
| moisture | SVR | msc | 0.9707 | 0.3682 | 0.2686 | 5.9444 |

## Noise robustness

| target | pipeline | noise_fraction | RMSEP_mean | RMSEP_std |
| --- | --- | --- | --- | --- |
| protein | Accuracy selection | 0.0 | 0.3324 | 0.0 |
| protein | Accuracy selection | 0.005 | 7.1784 | 0.9011 |
| protein | Accuracy selection | 0.01 | 14.3642 | 1.811 |
| protein | Original PLSR | 0.0 | 0.3547 | 0.0 |
| protein | Original PLSR | 0.005 | 5.4948 | 0.6736 |
| protein | Original PLSR | 0.01 | 10.9807 | 1.3527 |
| protein | Robust selection | 0.0 | 0.6617 | 0.0 |
| protein | Robust selection | 0.005 | 1.3147 | 0.1386 |
| protein | Robust selection | 0.01 | 1.9562 | 0.2076 |
| moisture | Accuracy selection | 0.0 | 0.3266 | 0.0 |
| moisture | Accuracy selection | 0.005 | 5.9606 | 0.8752 |
| moisture | Accuracy selection | 0.01 | 11.9178 | 1.745 |
| moisture | Original PLSR | 0.0 | 0.4137 | 0.0 |
| moisture | Original PLSR | 0.005 | 1.1311 | 0.111 |
| moisture | Original PLSR | 0.01 | 2.1171 | 0.1881 |
| moisture | Robust selection | 0.0 | 0.3343 | 0.0 |
| moisture | Robust selection | 0.005 | 0.7848 | 0.1003 |
| moisture | Robust selection | 0.01 | 1.4304 | 0.1832 |

Noise is simulated on separate test-spectrum copies with unchanged reference targets; the stored measured test spectra are not changed. All compared models receive exactly the same challenge copies. Noise SD is relative to the median within-spectrum peak-to-peak range of measured fitting spectra, not percent chemical concentration. Nonzero Gaussian-noise challenges also include baseline offset and tilt at fraction 0.002. Ten corruption seeds estimate sensitivity to simulated noise, not uncertainty across ten independent test populations.

The new robust pipelines reduce simulated-noise prediction error versus the clean-CV-tuned PLSR reference. Protein robust mode sacrifices clean-spectrum accuracy; it must not replace accuracy mode without considering acquisition conditions. Moisture robust mode improves the executed clean and noisy comparison. These are dataset-specific outcomes, not guaranteed improvements on new instruments.

## N=150/300/500 comparison with honest sample accounting

N=150 means 120 original training rows + 30 fixed measured test rows. N=300 adds 150 training-only observations (270 fitting rows + 30 test). N=500 adds 350 (470 fitting rows + 30 test). There are always only 150 independently recorded sample IDs. Synthetic rows are nested prefixes within each seed/method and use unchanged parent targets. Duplicate controls use exact parent copies and separate weighting effects from perturbation effects. PLSR/Ridge/SVR/PCR/KRR fit objectives are sample weighted; even duplicate controls can change results. No extra CNN epochs or minibatches are involved in this classical-model comparison.

| target | augmentation | nominal_total_N | noise_fraction | selection_mode | Rp2_mean | Rp2_std | RMSEP_mean | RMSEP_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| moisture | no_augmentation | 150 | 0.0 | robust | 0.9759 | 0.0 | 0.3343 | 0.0 |
| moisture | no_augmentation | 150 | 0.005 | robust | 0.865 | 0.0329 | 0.7848 | 0.1003 |
| protein | no_augmentation | 150 | 0.0 | robust | 0.9371 | 0.0 | 0.6617 | 0.0 |
| protein | no_augmentation | 150 | 0.005 | robust | 0.7493 | 0.0531 | 1.3147 | 0.1386 |
| moisture | no_augmentation | 150 | 0.0 | accuracy | 0.977 | 0.0 | 0.3266 | 0.0 |
| moisture | no_augmentation | 150 | 0.005 | accuracy | -6.8213 | 2.2386 | 5.9606 | 0.8752 |
| protein | no_augmentation | 150 | 0.0 | accuracy | 0.9841 | 0.0 | 0.3324 | 0.0 |
| protein | no_augmentation | 150 | 0.005 | accuracy | -6.5066 | 1.9666 | 7.1784 | 0.9011 |
| moisture | duplicate_control | 300 | 0.0 | robust | 0.9783 | 0.001 | 0.3169 | 0.0073 |
| moisture | duplicate_control | 300 | 0.005 | robust | 0.833 | 0.0416 | 0.8724 | 0.1116 |
| moisture | duplicate_control | 500 | 0.0 | robust | 0.9795 | 0.0008 | 0.3081 | 0.006 |
| moisture | duplicate_control | 500 | 0.005 | robust | 0.8129 | 0.0485 | 0.9227 | 0.1228 |
| moisture | mild_noise | 300 | 0.0 | robust | 0.9767 | 0.0012 | 0.3287 | 0.0081 |
| moisture | mild_noise | 300 | 0.005 | robust | 0.8758 | 0.0318 | 0.7519 | 0.099 |
| moisture | mild_noise | 500 | 0.0 | robust | 0.9773 | 0.0014 | 0.3244 | 0.0097 |
| moisture | mild_noise | 500 | 0.005 | robust | 0.8906 | 0.0299 | 0.7052 | 0.0968 |
| moisture | moderate_noise | 300 | 0.0 | robust | 0.9614 | 0.0024 | 0.4229 | 0.0134 |
| moisture | moderate_noise | 300 | 0.005 | robust | 0.9274 | 0.0173 | 0.5753 | 0.0713 |
| moisture | moderate_noise | 500 | 0.0 | robust | 0.9588 | 0.0028 | 0.4368 | 0.015 |
| moisture | moderate_noise | 500 | 0.005 | robust | 0.9333 | 0.0142 | 0.5525 | 0.0607 |
| protein | duplicate_control | 300 | 0.0 | robust | 0.9437 | 0.0056 | 0.6253 | 0.031 |
| protein | duplicate_control | 300 | 0.005 | robust | 0.6859 | 0.0667 | 1.4706 | 0.1563 |
| protein | duplicate_control | 500 | 0.0 | robust | 0.9428 | 0.0067 | 0.6301 | 0.037 |
| protein | duplicate_control | 500 | 0.005 | robust | 0.6451 | 0.0785 | 1.5624 | 0.1722 |
| protein | mild_noise | 300 | 0.0 | robust | 0.9269 | 0.0074 | 0.7123 | 0.0361 |
| protein | mild_noise | 300 | 0.005 | robust | 0.7627 | 0.043 | 1.2801 | 0.1174 |
| protein | mild_noise | 500 | 0.0 | robust | 0.9105 | 0.0096 | 0.7884 | 0.0418 |
| protein | mild_noise | 500 | 0.005 | robust | 0.7658 | 0.0401 | 1.2723 | 0.1097 |
| protein | moderate_noise | 300 | 0.0 | robust | 0.9 | 0.0111 | 0.8332 | 0.0461 |
| protein | moderate_noise | 300 | 0.005 | robust | 0.8071 | 0.0348 | 1.1544 | 0.1035 |
| protein | moderate_noise | 500 | 0.0 | robust | 0.8718 | 0.0117 | 0.9437 | 0.043 |
| protein | moderate_noise | 500 | 0.005 | robust | 0.8037 | 0.0311 | 1.1656 | 0.0919 |
| moisture | duplicate_control | 300 | 0.0 | accuracy | 0.9734 | 0.0008 | 0.3509 | 0.0056 |
| moisture | duplicate_control | 300 | 0.005 | accuracy | -11.87 | 3.6691 | 7.6415 | 1.1031 |
| moisture | duplicate_control | 500 | 0.0 | accuracy | 0.9707 | 0.0008 | 0.3681 | 0.0047 |
| moisture | duplicate_control | 500 | 0.005 | accuracy | -16.618 | 4.5753 | 8.9563 | 1.1752 |
| moisture | mild_noise | 300 | 0.0 | accuracy | 0.9806 | 0.0012 | 0.2993 | 0.0093 |
| moisture | mild_noise | 300 | 0.005 | accuracy | -0.4767 | 0.4773 | 2.5833 | 0.4077 |
| moisture | mild_noise | 500 | 0.0 | accuracy | 0.9791 | 0.0013 | 0.3107 | 0.0097 |
| moisture | mild_noise | 500 | 0.005 | accuracy | 0.6637 | 0.0782 | 1.2391 | 0.1488 |
| moisture | moderate_noise | 300 | 0.0 | accuracy | 0.9742 | 0.0032 | 0.3451 | 0.0213 |
| moisture | moderate_noise | 300 | 0.005 | accuracy | 0.5461 | 0.1384 | 1.4327 | 0.2227 |
| moisture | moderate_noise | 500 | 0.0 | accuracy | 0.9602 | 0.0035 | 0.4288 | 0.0193 |
| moisture | moderate_noise | 500 | 0.005 | accuracy | 0.9104 | 0.0209 | 0.6396 | 0.0774 |
| protein | duplicate_control | 300 | 0.0 | accuracy | 0.9831 | 0.0009 | 0.3432 | 0.0095 |
| protein | duplicate_control | 300 | 0.005 | accuracy | -11.7166 | 3.4201 | 9.3326 | 1.2044 |
| protein | duplicate_control | 500 | 0.0 | accuracy | 0.982 | 0.0014 | 0.3542 | 0.0135 |
| protein | duplicate_control | 500 | 0.005 | accuracy | -17.5668 | 5.237 | 11.267 | 1.5298 |
| protein | mild_noise | 300 | 0.0 | accuracy | 0.9698 | 0.0046 | 0.4575 | 0.0341 |
| protein | mild_noise | 300 | 0.005 | accuracy | -2.9467 | 1.2576 | 5.1767 | 0.8279 |
| protein | mild_noise | 500 | 0.0 | accuracy | 0.9647 | 0.0036 | 0.4954 | 0.025 |
| protein | mild_noise | 500 | 0.005 | accuracy | -0.0595 | 0.2837 | 2.692 | 0.3611 |
| protein | moderate_noise | 300 | 0.0 | accuracy | 0.9447 | 0.0112 | 0.6177 | 0.0598 |
| protein | moderate_noise | 300 | 0.005 | accuracy | -0.7967 | 0.5398 | 3.4977 | 0.5269 |
| protein | moderate_noise | 500 | 0.0 | accuracy | 0.9208 | 0.01 | 0.7413 | 0.0462 |
| protein | moderate_noise | 500 | 0.005 | accuracy | 0.6664 | 0.0712 | 1.5155 | 0.1611 |

An upward score at every N is not a constraint. Clean protein scores can decrease with stronger augmentation even when simulated noisy-test scores improve. The full factorial grid is retained. Do not compare these values numerically with the screenshot's contaminated, changing-test-population historical protocol as if they were the same experiment.

## Nested training-side CV (not final test metrics)

| target | noise_fraction | Rp2_mean | Rp2_std | RMSEP_mean | RMSEP_std |
| --- | --- | --- | --- | --- | --- |
| moisture | 0.0 | 0.9811 | 0.0062 | 0.3443 | 0.0433 |
| moisture | 0.001 | 0.979 | 0.0057 | 0.3645 | 0.036 |
| moisture | 0.005 | 0.9343 | 0.0273 | 0.6432 | 0.1584 |
| protein | 0.0 | 0.9561 | 0.0075 | 0.5164 | 0.0237 |
| protein | 0.001 | 0.9405 | 0.008 | 0.6042 | 0.0652 |
| protein | 0.005 | 0.5414 | 0.1673 | 1.6665 | 0.3844 |

## Genuine measured learning curves

The real-only 30/60/90/120 subsets remain nested within each of ten seeds. Each subset independently selects its preprocessing/model/hyperparameters from that subset's training CV; choices never use the larger training pool or final test targets. Accuracy and robustness modes are compared in separate figures and accuracy_learning_curve.csv. Means may fluctuate; all seed outputs are retained.

## Files and reproduction

Run `.venv/bin/python scripts/run_robustness.py --config configs/robustness.yaml`, then `.venv/bin/python scripts/robustness_report.py`, `.venv/bin/python scripts/accuracy_augmentation.py`, and rerun the report generator to include both N-scaling modes. A completed directory is immutable: change the output path for a fresh run and point the reporting script at it. Tests: `.venv/bin/python -m pytest -q`. The model artifacts carry fitted transforms and original fitting-parent IDs. Runtime for primary searches and evaluations was 67.4 seconds; comparison/report generation is additional. No new dependencies were required. For actual model inference use `.venv/bin/python scripts/predict_quality.py --input spectra.csv --output predictions.csv --mode accuracy` (or `--mode robust`). Input must use the source's 141 bands, column names and spectral units; no simulated formula is used. Modes are explicit and are not switched using unknown reference labels.

Outputs: raw metrics/predictions, all training CV candidate scores, selected pipeline settings, nested CV, parent provenance, sample membership, accuracy learning curves, per-family comparison, clean/noisy N scaling, 300 DPI figures, and fitted pipelines. Existing corrected and historical outputs were preserved.

## Remaining limits

Perturbation amplitudes are controlled sensitivity scenarios rather than instrument-repeatability measurements. Scattering, temperature response and extreme spectral shift are not fully modeled. New labeled wheat lots are required to genuinely increase independent N. Repeated use of this holdout during project development limits external-generalization claims. A clean/noisy accuracy trade-off cannot honestly be eliminated by requiring R² to rise. The accuracy mode and robustness mode must be distinguished, not switched after seeing a sample's unknown laboratory value.

Implementation references: [SciPy Savitzky-Golay](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_filter.html), [scikit-learn Kernel Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.kernel_ridge.KernelRidge.html), [scikit-learn ExtraTrees](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html). The installed versions are retained in requirements-lock.txt.

## Verification

```text
.............................................                            [100%]
45 passed in 4.49s

```

```json
{
  "status": "passed",
  "audits": [
    {
      "file": "predictions.csv",
      "metric_rows_verified": 8364,
      "reference_labels_unchanged": true
    },
    {
      "file": "accuracy_augmentation_predictions.csv",
      "metric_rows_verified": 4920,
      "reference_labels_unchanged": true
    }
  ],
  "portable_checkpoints_verified": 424,
  "accuracy_learning_fits_verified": 80,
  "test_IDs_unchanged": true,
  "training_parents_exclude_test": true
}
```

The N=150 reference uses one final training fit; zero clean-score SD is not a population uncertainty estimate. N=300/500 uses ten augmentation seeds; noisy-test summaries additionally combine ten challenge seeds on the same 30 IDs.
