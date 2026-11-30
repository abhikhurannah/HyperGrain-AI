# Implementation changes and source audit

Original repository: https://github.com/Mihir-7257/HyperGrain-AI. Original main is preserved in Git. Implementation branch: fix/sample-scaling-scientific-validation. Historical CSVs are byte-preserved in outputs/historical; all original figures remain at their original paths. Original main/index/README are additionally archived under docs/legacy_*.

| File / function | Defect or limitation | Correction / reason |
|---|---|---|
| main.py / main | Augmented complete dataset before SPXY, changed test population at each nominal N, only protein scaling, inconsistent CNN epochs | Routes exclusively to fixed-holdout scientific pipeline. Original script archived as text to avoid accidental execution |
| src/scientific_pipeline.py / fixed_split, run | Missing independent measured sample accounting and reproducible IDs | Target-blind fixed measured holdout; unique lot assertions; nested training permutations; both targets; all seeds saved |
| src/scientific_pipeline.py / augment | Old mixing/noise had no parent provenance and arbitrary instrument interpretation | Local RNG, training-fold-only parents, complete perturbation/label provenance; separate exploratory methods and ratios |
| src/scientific_pipeline.py / SpectralTransform, fit_model | Tuning after global learned preprocessing or feature search can contaminate validation | Fold-local transformations/scaling and synthetic generation; full-spectrum models; training-only PLS/Ridge/SVR selection |
| src/scientific_pipeline.py / CNN, fit_model | Historical neural training had no validation early stopping/restoration, no systematic repeat protocol | Explicit smaller architecture, identical settings across corrected experiments, parent-separated measured validation before augmentation, restored best state |
| src/scientific_pipeline.py / metrics | Legacy RPD fallback/cap and missing metrics | Single sample-SD convention, uncapped RPD, MAE/bias/RPIQ, explicit shape validation |
| src/scientific_plots.py / generate | Historical graphs mixed different test populations and nominal synthetic volume | Executed-prediction-only 300 DPI curves, augmentation ratios, residuals, overlays and mean/SD comparisons |
| src/models.py / compute_metrics, MLRBaseline documentation | Perfect-fit RPD capped at 25; Ridge described as MLR | Delegates metrics to corrected definitions; identifies legacy Ridge. Legacy trainers are not used by new entry point |
| src/preprocessing.py / MSC.transform | Unfitted transform silently learned from supplied samples | Requires a training reference before transform |
| src/spatial_mapping.py / map_cube_to_chemical_heatmap | Extrapolated beyond measured spectral support | Rejects unsupported model wavelength ranges; interpolation bounds errors enabled |
| app.py / load_results, DashboardHandler | API returned hard-coded favorable summary values | Reads completed generated JSON, explicit pending state, no simulated predictions; binds loopback |
| index.html / render, table | Hard-coded benchmark tables and simulator could imply measured model results | Separate genuine learning, augmentation and experiment-detail views; runtime JSON; both targets; sample accounting; archived simulator |
| configs/sample_scaling.yaml | No central protocol | Split seed, repetition seeds, model/augmentation/CV/training settings in one source |
| tests/test_scientific_pipeline.py | No automated scientific-boundary checks | IDs, training-only parents, labels, deterministic RNG, both targets/all models, metrics, MSC, output contract, dashboard and preservation tests |
| docs/*.md, README.md | Old protocol presented as independent sample-volume evidence | Corrected methods/results/limitations/reproduction and report replacement sections derived from executed outputs |

## Modules retained but outside the corrected execution path

src/data_loader.py: loader correctly extracts numeric wavelength headers and source labels; legacy augment_spectral_data resets the global RNG, blends arbitrary pairs and returns no IDs. It is retained for historical comparison, not called by main.py. SPXY is a representative partition rather than a generic guarantee of unbiased generalization.

src/feature_selection.py: SPA constructs projection chains from the complete input before its internal validation; CARS selects variables using complete input coefficients before internal CV. Their reported internal errors are selection-biased. The corrected pipeline disables both selectors rather than reporting those errors as independent validation. PCA is also disabled. Any future selector must be fitted separately inside each inner training fold and assessed on an outer fold.

src/models.py: the historical OneDCNNModel contains three blocks with two convolutions per block (six total), BatchNorm/ReLU and dense dropout, rather than the README's simplified architecture claim. Its wrapper standardizes targets, uses fixed epochs and cosine scheduling, without measured validation or best-checkpoint restoration. TunedPLSR receives already transformed arrays; MSC or supervised selectors outside its internal CV would invalidate that CV estimate. Legacy LSTM/CLNet remain available but are not executed or revalidated.

src/evaluate.py: historical plotting utility consumes metrics rather than selecting models; it is retained. New figures use separate paths and consistent corrected metric definitions.

src/inspect_data.py and src/download_data.py concern the separate corn dataset; src/inspect_downloaded_data.py is an inspection utility. None enters corrected wheat regression. src/generate_diagram.py documents the old workflow and is not used to produce a corrected workflow claim.

No tracked model checkpoints existed in the original checkout. requirements.txt was absent and has been added. WheatDual-4V cubes are not tracked; historical spatial images are not evidence of valid chemical calibration.

Additional files: scripts/nested_validation.py executes training-only outer validation around inner tuning; scripts/finalize_research.py produces actual-results tables, conditional intervals and reports. configs/wavelength_shift.yaml defines a separately reported metadata-tolerance sensitivity run. execute_fit supports deterministic checkpoint recovery and serialized-byte worker transfer; saved partial-run configuration and data manifests are checked before recovery.

Independent verification: scripts/verify_outputs.py recomputes every saved holdout error from unchanged source labels, checks all 2,640 primary/supplement checkpoint predictions, confirms CNN best validation losses against histories, and audits parent IDs. scripts/package_delivery.py creates a SHA-256 manifest and validates the delivery ZIP. outputs/browser_qa.json records successful live dashboard checks. Source metadata inspection additionally found reference methods, a basis ambiguity and device imbalance; see outputs/dataset_audit.json.

## Accuracy and robustness extension (30 November 2026)

src/robustness.py adds training-fold SG smoothing/derivatives, detrending/SNV, MSC, full-pipeline model selection across PLSR/Ridge/SVR/KernelRidge/PCR/ExtraTrees, nested CV and fixed test-copy stress challenges. The new configs/robustness.yaml prespecifies candidates and perturbations. scripts/robustness_report.py compares clean-accuracy and robustness objectives without test-driven selection, writes all-family comparisons and publication figures. scripts/accuracy_augmentation.py evaluates the same factorial design for accuracy mode; duplicate-only controls distinguish reweighting from spectral perturbation. scripts/predict_quality.py performs actual saved-model inference with an explicit mode. scripts/verify_robustness.py independently recomputes source-label metrics and checks all portable model artifacts. tests/test_robustness.py extends boundary, smoothing, control and inference coverage. The dashboard adds target, noise and mode selectors backed by generated JSON. Prior outputs and checkpoints are preserved. Full methods/results and limitations are in docs/robustness_improvement_report.md; no first-in-field or external-validation claim is made.
