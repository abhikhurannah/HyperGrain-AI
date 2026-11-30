# Final verification report

## Original problem and corrected workflow

Original: full measured data → synthetic mixing/noise → changing SPXY partition for each nominal N → training and evaluation on related measured/synthetic rows. The experiment changed size, distribution, synthetic fraction and test population together. CNN epochs differed between benchmark and scaling; protein alone was evaluated for scaling.

Corrected: source CSV + immutable ID/hash manifest → fixed target-blind 120/30 measured split → nested real-only subsets OR separate training-only perturbations → fold-local preprocessing/scaling/tuning or measured-parent CNN early stopping → restored final model → identical 30 measured test IDs → saved per-sample predictions and metrics.

## Modifications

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


## Experimental design

# Corrected sample-scaling methodology

HyperGrain-AI, NIT Raipur. Team: Abhay Kumar, Mihir Karsale, Ayush Tiwari.

## Data and fixed split

The checked-in sensAIfood Perten CSV contains 150 unique sample IDs and 141 bands at 5 nm intervals from 950 to 1650 nm. Source labels are used unchanged. The source metadata specifies Kjeldahl protein, oven moisture, % protein (N6_25), and a dry-basis note. Its row labelled moisture reference says Dry Basis, while the adjacent comment mentions protein; that basis ambiguity requires clarification before conversion or comparison with wet-basis studies. Source metadata also states no duplicates, but individual laboratory certificates are not supplied. No target conversions are applied. No WheatDual-4V spectra enter regression.

The historical SPXY implementation uses full-dataset, per-band min-max normalization, normalized Euclidean X and Y distances, an initial farthest pair, and maximin calibration selection. It uses protein labels when partitioning both targets. SPXY is a designed partition, not a random external population sample; selecting calibration extremes can make its residual test set easier. Augmenting before this operation makes the old scaling protocol particularly unreliable.

The correction uses a prespecified target-blind grouped random holdout (seed 2026), with 120 original training-pool IDs and 30 original test IDs. The split manifest and input SHA-256 are saved before training. Duplicate IDs cause a clear error rather than an unsafe row split. The input has one row per ID; this assertion cannot detect undisclosed biological duplicates with different IDs. No test target enters tuning, preprocessing, subset ordering, or augmentation. The split differs from historical SPXY deliberately, so absolute historical and corrected scores are not directly comparable.

## Experiment A: genuine learning curve

Each configured seed permutes the 120 measured training IDs once. Nested prefixes contain 30, 60, 90 and 120 real samples. Uniform random ordering is target-blind; it preserves distributions in expectation but cannot guarantee matching ranges in each small subset. No synthetic rows enter this experiment. All models and both targets share these subsets and the same fixed holdout. Sample IDs can be reconstructed exactly from the saved manifest, seeds and configuration; the finalization script exports them explicitly.

## Experiment B: augmentation sensitivity

Every condition starts with the same 120 measured training-pool IDs. Compare none, mild Gaussian noise, moderate Gaussian noise, offset, tilt, noise plus baseline, exploratory mixup, combined perturbations, and intensity variation. Ratios are 1, 2 and 3 synthetic rows per measured fitting row. Noise and baseline amplitudes are relative to the median within-spectrum peak-to-peak range of the applicable training fold. Settings are prespecified in YAML and are not chosen from holdout results.

No replicate instrument measurements or temperature-response data are supplied. The source XLSX does report wavelength accuracy <0.05 nm and 5 nm spectral steps. A separate tolerance-bounded wavelength-shift supplement tests this specification without calling it an observed jitter distribution. Therefore these amplitudes are sensitivity scenarios, not validated instrument simulations. Gaussian noise must not be described as measured thermal drift. Temperature-dependent drift is deferred until instrument evidence is available; wavelength shifts are investigated in a separately labelled supplement. Mixup uses convex spectra and convex targets as a mathematical ablation; scattering and chemical nonlinearities mean those labels are not experimentally established mixtures. It is excluded from the combined default perturbation. The provenance file records both candidate parents, alpha, noise SD, offset, tilt, intensity, seed, method and generated target. For nonmixing methods alpha equals 1, so only the first parent contributes.

For classical models, each inner fold augments only its measured training parents, validates on untouched measured fold rows, and fits every learned transformation inside that fold. The final estimator fits on the complete measured training subset plus its newly generated synthetic rows. No synthetic sibling can leak into inner validation.

## Models and training boundaries

Full-spectrum PLSR, Ridge and SVR use 3-fold shuffled training-side CV. PLSR searches 1, 2, 4, 6, 8, 12 and 15 components subject to the smallest inner-fold sample count. Ridge searches four penalties; SVR searches C, gamma and epsilon jointly. Selection minimizes pooled measured inner-validation MSE. This CV selects hyperparameters; its optimized score is not an unbiased model-performance estimate. The fixed outer holdout is used for final evaluation only. The primary experiment is CV nested within a fixed outer holdout. A separate training-only nested-CV diagnostic uses 3 outer folds over the 120-lot training pool, seed 11, and reruns the 3-fold inner search inside each outer training fold. It reports R2CV/RMSECV separately from fixed-holdout Rp²/RMSEP, never consulting the 30 final test IDs. This diagnostic has one outer repetition; it is not ten repeated outer-CV analyses. No feature selection or PCA is enabled, avoiding the original selector's full-training-data feature search within its own internal CV. Legacy SPA/CARS implementations remain archived research utilities and are not validated by this pipeline.

Protein uses prespecified row-wise SNV. Moisture uses an 11-point, degree-2 Savitzky-Golay first derivative, with delta=5 nm. These choices originate from historical work and are not independently established as optimal by this study. Learned column scaling is fitted within each training fold. MSC is available and uses only the fitting reference; transforming before fitting now raises an error.

The corrected CNN is a smaller explicit architecture: Conv1d 1→16 (kernel 7), ReLU, max pool 2; Conv1d 16→32 (kernel 5), ReLU; adaptive pooling to 8 bins; dense 256→32, ReLU, dropout 0.2, dense 32→1. It is intentionally different from the historical six-convolution architecture and is not a direct reproduction of its benchmark. All corrected CNN fits use the same configuration: Adam, 0.001 learning rate, 1e-4 weight decay, batches of 32, maximum 80 epochs, validation patience 12 and minimum improvement 1e-7. Python, NumPy and PyTorch are seeded; PyTorch uses deterministic algorithms and one thread.

Before any CNN augmentation, 20% of the current measured training pool is reserved for early stopping. Training spectra and target mean/SD are fitted on the remaining measured fitting samples plus their synthetics. The best validation checkpoint is restored. The checkpoint is not retrained on early-stopping validation parents; reported pool size includes those held-out training-side validation samples, while synthetic count reflects only actual fitting parents. Thus, with 120 pool samples, CNN fits 96 originals, reserves 24, and generates 96, 192 or 288 synthetic observations. Classical models fit 120 originals plus 120, 240 or 360 synthetics. Counts are exported explicitly. The algorithms therefore share measured information budgets, not identical final fitting-row counts. LSTM and CLNet remain legacy utilities and are not executed in the corrected study; evidence for their stability is insufficient to justify expanding the main comparison.

## Metrics and uncertainty

Rp² = 1 - sum((prediction-reference)²)/sum((reference-mean reference)²) on the fixed test set. It is a coefficient of determination, not squared correlation or classification accuracy; negative values are retained. RMSEP is sqrt(mean squared prediction error), MAE is mean absolute prediction error, and bias is mean(prediction-reference), all in percentage points. RPD = sample SD(reference, ddof=1)/RMSEP; RPIQ = (75th-25th percentile of reference)/RMSEP, using NumPy linear percentiles. Perfect predictions produce infinite RPD without an arbitrary cap.

Results include every seed and mean ± sample SD across seeds. The finalization script also produces percentile bootstrap intervals of sample-level seed-mean baseline predictions, resampling the same 30 holdout IDs. These conditional intervals do not capture new-instrument, new-harvest, new-region, split-selection or dataset-provenance uncertainty. Repeated seeds on one test set are dependent measurements and do not constitute ten independent external validations. Comparisons across many exploratory augmentations are descriptive and cannot identify a deployable winner without independent confirmation.

## Additional metadata findings

The CSV contains 141 DA7200, 8 DA7300 and 1 DA7250 spectra. The source metadata names DA7200 and DA7300 but omits DA7250. This discrepancy and severe device imbalance require clarification; no unseen-device performance is claimed. Metadata reports 100 scans, diffuse reflectance, an InGaAs array, a Teflon-coated ceramic reference, and no duplicated provided samples. Country may identify growing or acquisition location, so it cannot support unqualified geographic-transfer claims.

The full 120-ID learning-curve prefix retains each seed's permuted order, whereas augmentation starts from the fixed pool order. CNN's seeded measured validation selection and minibatch order therefore differ between these two no-synthesis references even with the same parent set. They are separately identified in outputs; their metrics must not be silently interchanged.


## Actual execution and comparison

# Executed corrected results

Dataset SHA-256: `ab8259ef1d5c512fd3f41aa5ec3955a5bc82c3dc61438ef67681ce46354a30b0`. Original recorded sample count: 150; fixed measured training pool: 120; fixed measured test set: 30. 10 seeds, 2320 fitted-model evaluations. Runtime of the resumed driver: 540.9 seconds (includes checkpoint recovery; excludes interrupted initial execution and report finalization). See logs for the initial run and resume.

## No-augmentation reference (mean and sample SD across seeds)

| target | model | real_training_samples | real_fitting_samples | validation_samples | synthetic_training_samples | Rp2_mean | Rp2_std | RMSEP_mean | RMSEP_std | MAE_mean | RPD_mean | Bias_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| moisture | CNN | 120 | 96 | 24 | 0 | 0.9338 | 0.0156 | 0.5506 | 0.0621 | 0.4611 | 4.0171 | 0.0631 |
| moisture | PLSR | 120 | 120 | 0 | 0 | 0.9681 | 0.0035 | 0.3837 | 0.0207 | 0.3005 | 5.7177 | -0.0231 |
| moisture | Ridge | 120 | 120 | 0 | 0 | 0.97 | 0.0008 | 0.3728 | 0.0052 | 0.2935 | 5.8717 | -0.0258 |
| moisture | SVR | 120 | 120 | 0 | 0 | 0.9822 | 0.0003 | 0.2875 | 0.002 | 0.2129 | 7.6136 | 0.0127 |
| protein | CNN | 120 | 96 | 24 | 0 | 0.8223 | 0.052 | 1.1018 | 0.1614 | 0.8322 | 2.4829 | 0.2304 |
| protein | PLSR | 120 | 120 | 0 | 0 | 0.9819 | 0.0 | 0.3547 | 0.0 | 0.26 | 7.566 | 0.0349 |
| protein | Ridge | 120 | 120 | 0 | 0 | 0.9841 | 0.0 | 0.3324 | 0.0 | 0.2425 | 8.0739 | 0.0344 |
| protein | SVR | 120 | 120 | 0 | 0 | 0.9647 | 0.001 | 0.4959 | 0.0072 | 0.3814 | 5.4124 | 0.0024 |

CNN pool counts include 24 training-side validation parents; classical estimators fit all 120. The CNN is the smaller corrected architecture, not the historical architecture.

## Genuine measured learning curve

| target | model | real_training_samples | Rp2_mean | Rp2_std | RMSEP_mean | RMSEP_std |
| --- | --- | --- | --- | --- | --- | --- |
| moisture | CNN | 30 | 0.8408 | 0.0446 | 0.8509 | 0.1204 |
| moisture | CNN | 60 | 0.8993 | 0.0255 | 0.6777 | 0.0876 |
| moisture | CNN | 90 | 0.9169 | 0.0257 | 0.6145 | 0.088 |
| moisture | CNN | 120 | 0.9385 | 0.0127 | 0.5314 | 0.0534 |
| moisture | PLSR | 30 | 0.9301 | 0.0263 | 0.5581 | 0.1159 |
| moisture | PLSR | 60 | 0.961 | 0.0059 | 0.4238 | 0.0332 |
| moisture | PLSR | 90 | 0.965 | 0.0038 | 0.4021 | 0.0221 |
| moisture | PLSR | 120 | 0.9666 | 0.0037 | 0.3928 | 0.0221 |
| moisture | Ridge | 30 | 0.9418 | 0.0284 | 0.5072 | 0.1176 |
| moisture | Ridge | 60 | 0.9653 | 0.0038 | 0.4 | 0.0224 |
| moisture | Ridge | 90 | 0.9685 | 0.0015 | 0.3816 | 0.0091 |
| moisture | Ridge | 120 | 0.9697 | 0.0008 | 0.3748 | 0.0052 |
| moisture | SVR | 30 | 0.9384 | 0.0118 | 0.5317 | 0.0507 |
| moisture | SVR | 60 | 0.9641 | 0.0163 | 0.3994 | 0.0856 |
| moisture | SVR | 90 | 0.9779 | 0.0046 | 0.3181 | 0.0323 |
| moisture | SVR | 120 | 0.9821 | 0.0003 | 0.2875 | 0.002 |
| protein | CNN | 30 | 0.5027 | 0.2365 | 1.824 | 0.3877 |
| protein | CNN | 60 | 0.522 | 0.1389 | 1.8078 | 0.257 |
| protein | CNN | 90 | 0.7643 | 0.098 | 1.2616 | 0.2346 |
| protein | CNN | 120 | 0.8555 | 0.0236 | 1.0 | 0.0837 |
| protein | PLSR | 30 | 0.9107 | 0.056 | 0.7614 | 0.2166 |
| protein | PLSR | 60 | 0.96 | 0.0149 | 0.5197 | 0.0972 |
| protein | PLSR | 90 | 0.9762 | 0.0048 | 0.405 | 0.0396 |
| protein | PLSR | 120 | 0.9819 | 0.0 | 0.3547 | 0.0 |
| protein | Ridge | 30 | 0.9071 | 0.0422 | 0.7827 | 0.1947 |
| protein | Ridge | 60 | 0.9653 | 0.0142 | 0.4827 | 0.0983 |
| protein | Ridge | 90 | 0.981 | 0.0024 | 0.3633 | 0.0227 |
| protein | Ridge | 120 | 0.9841 | 0.0 | 0.3324 | 0.0 |
| protein | SVR | 30 | 0.7908 | 0.1025 | 1.1792 | 0.2702 |
| protein | SVR | 60 | 0.9292 | 0.0317 | 0.6885 | 0.1448 |
| protein | SVR | 90 | 0.9582 | 0.0064 | 0.5383 | 0.0395 |
| protein | SVR | 120 | 0.9656 | 0.0012 | 0.4891 | 0.0088 |

Fluctuations are retained. Identical full-pool classical predictions can occur across seeds when the same hyperparameters are selected; this is not evidence of zero population uncertainty. CNN variation reflects initialization, minibatches and its measured validation split as well as training composition at smaller sizes.

## Augmentation comparisons

All method/ratio/model/target cells are reported in augmentation_comparison_*.csv and augmentation_effects.csv. Negative delta_RMSEP means lower mean prediction error than the paired no-augmentation reference. Across 192 exploratory cells, 100 have lower mean RMSEP and 92 have equal or higher mean RMSEP. This is descriptive, not a multiplicity-adjusted significance test. Do not select a deployment method from these holdout comparisons.

| target | model | augmentation | ratio | synthetic_training_samples | delta_RMSEP | delta_Rp2 |
| --- | --- | --- | --- | --- | --- | --- |
| moisture | CNN | combined | 1 | 96 | -0.0291 | 0.0067 |
| moisture | CNN | intensity | 1 | 96 | -0.0429 | 0.01 |
| moisture | CNN | mild_noise | 1 | 96 | -0.0387 | 0.009 |
| moisture | CNN | mixup | 1 | 96 | -0.0699 | 0.0162 |
| moisture | CNN | moderate_noise | 1 | 96 | -0.0194 | 0.0042 |
| moisture | CNN | noise_baseline | 1 | 96 | -0.0145 | 0.003 |
| moisture | CNN | offset | 1 | 96 | -0.0368 | 0.0087 |
| moisture | CNN | tilt | 1 | 96 | -0.0457 | 0.0106 |
| moisture | CNN | combined | 2 | 192 | -0.0619 | 0.0145 |
| moisture | CNN | intensity | 2 | 192 | -0.0617 | 0.0144 |
| moisture | CNN | mild_noise | 2 | 192 | -0.0631 | 0.0146 |
| moisture | CNN | mixup | 2 | 192 | -0.0625 | 0.0146 |
| moisture | CNN | moderate_noise | 2 | 192 | -0.0458 | 0.0107 |
| moisture | CNN | noise_baseline | 2 | 192 | -0.0627 | 0.0146 |
| moisture | CNN | offset | 2 | 192 | -0.0632 | 0.0147 |
| moisture | CNN | tilt | 2 | 192 | -0.0608 | 0.0142 |
| moisture | CNN | combined | 3 | 288 | -0.0484 | 0.011 |
| moisture | CNN | intensity | 3 | 288 | -0.0673 | 0.0152 |
| moisture | CNN | mild_noise | 3 | 288 | -0.0661 | 0.015 |
| moisture | CNN | mixup | 3 | 288 | -0.0687 | 0.0159 |
| moisture | CNN | moderate_noise | 3 | 288 | -0.0506 | 0.012 |
| moisture | CNN | noise_baseline | 3 | 288 | -0.0603 | 0.0137 |
| moisture | CNN | offset | 3 | 288 | -0.0673 | 0.0152 |
| moisture | CNN | tilt | 3 | 288 | -0.0631 | 0.0143 |
| moisture | PLSR | combined | 1 | 120 | 0.0032 | -0.0005 |
| moisture | PLSR | intensity | 1 | 120 | 0.0051 | -0.0008 |
| moisture | PLSR | mild_noise | 1 | 120 | -0.0105 | 0.0018 |
| moisture | PLSR | mixup | 1 | 120 | 0.0035 | -0.0006 |
| moisture | PLSR | moderate_noise | 1 | 120 | 0.0655 | -0.0118 |
| moisture | PLSR | noise_baseline | 1 | 120 | -0.006 | 0.001 |
| moisture | PLSR | offset | 1 | 120 | 0.005 | -0.0008 |
| moisture | PLSR | tilt | 1 | 120 | 0.0088 | -0.0015 |
| moisture | PLSR | combined | 2 | 240 | 0.0026 | -0.0004 |
| moisture | PLSR | intensity | 2 | 240 | 0.001 | -0.0002 |
| moisture | PLSR | mild_noise | 2 | 240 | -0.0126 | 0.0021 |
| moisture | PLSR | mixup | 2 | 240 | 0.0 | 0.0 |
| moisture | PLSR | moderate_noise | 2 | 240 | 0.0977 | -0.0183 |
| moisture | PLSR | noise_baseline | 2 | 240 | -0.0148 | 0.0025 |
| moisture | PLSR | offset | 2 | 240 | 0.0009 | -0.0001 |
| moisture | PLSR | tilt | 2 | 240 | 0.0008 | -0.0001 |
| moisture | PLSR | combined | 3 | 360 | -0.0067 | 0.0012 |
| moisture | PLSR | intensity | 3 | 360 | -0.0032 | 0.0006 |
| moisture | PLSR | mild_noise | 3 | 360 | -0.0086 | 0.0015 |
| moisture | PLSR | mixup | 3 | 360 | -0.0064 | 0.0011 |
| moisture | PLSR | moderate_noise | 3 | 360 | 0.1199 | -0.023 |
| moisture | PLSR | noise_baseline | 3 | 360 | -0.0073 | 0.0013 |
| moisture | PLSR | offset | 3 | 360 | -0.0034 | 0.0006 |
| moisture | PLSR | tilt | 3 | 360 | -0.0034 | 0.0006 |
| moisture | Ridge | combined | 1 | 120 | 0.0001 | -0.0001 |
| moisture | Ridge | intensity | 1 | 120 | -0.0006 | 0.0001 |
| moisture | Ridge | mild_noise | 1 | 120 | -0.003 | 0.0004 |
| moisture | Ridge | mixup | 1 | 120 | 0.0013 | -0.0002 |
| moisture | Ridge | moderate_noise | 1 | 120 | 0.0075 | -0.0013 |
| moisture | Ridge | noise_baseline | 1 | 120 | -0.0032 | 0.0004 |
| moisture | Ridge | offset | 1 | 120 | -0.0007 | 0.0001 |
| moisture | Ridge | tilt | 1 | 120 | 0.0003 | -0.0001 |
| moisture | Ridge | combined | 2 | 240 | 0.0042 | -0.0007 |
| moisture | Ridge | intensity | 2 | 240 | 0.0013 | -0.0002 |
| moisture | Ridge | mild_noise | 2 | 240 | 0.0022 | -0.0004 |
| moisture | Ridge | mixup | 2 | 240 | -0.0054 | 0.0009 |
| moisture | Ridge | moderate_noise | 2 | 240 | 0.1018 | -0.0187 |
| moisture | Ridge | noise_baseline | 2 | 240 | -0.0051 | 0.0008 |
| moisture | Ridge | offset | 2 | 240 | 0.0013 | -0.0002 |
| moisture | Ridge | tilt | 2 | 240 | 0.002 | -0.0003 |
| moisture | Ridge | combined | 3 | 360 | 0.0028 | -0.0005 |
| moisture | Ridge | intensity | 3 | 360 | 0.0013 | -0.0002 |
| moisture | Ridge | mild_noise | 3 | 360 | -0.0031 | 0.0005 |
| moisture | Ridge | mixup | 3 | 360 | -0.0064 | 0.001 |
| moisture | Ridge | moderate_noise | 3 | 360 | 0.1168 | -0.0218 |
| moisture | Ridge | noise_baseline | 3 | 360 | 0.0014 | -0.0002 |
| moisture | Ridge | offset | 3 | 360 | 0.0011 | -0.0002 |
| moisture | Ridge | tilt | 3 | 360 | 0.0001 | -0.0 |
| moisture | SVR | combined | 1 | 120 | 0.0149 | -0.0019 |
| moisture | SVR | intensity | 1 | 120 | 0.0 | -0.0001 |
| moisture | SVR | mild_noise | 1 | 120 | 0.0166 | -0.0022 |
| moisture | SVR | mixup | 1 | 120 | 0.0054 | -0.0008 |
| moisture | SVR | moderate_noise | 1 | 120 | 0.0551 | -0.0075 |
| moisture | SVR | noise_baseline | 1 | 120 | 0.0215 | -0.0029 |
| moisture | SVR | offset | 1 | 120 | -0.0006 | -0.0 |
| moisture | SVR | tilt | 1 | 120 | 0.0074 | -0.001 |
| moisture | SVR | combined | 2 | 240 | 0.0178 | -0.0024 |
| moisture | SVR | intensity | 2 | 240 | -0.0149 | 0.0018 |
| moisture | SVR | mild_noise | 2 | 240 | 0.0133 | -0.0017 |
| moisture | SVR | mixup | 2 | 240 | 0.0137 | -0.0018 |
| moisture | SVR | moderate_noise | 2 | 240 | 0.0844 | -0.0121 |
| moisture | SVR | noise_baseline | 2 | 240 | 0.0123 | -0.0016 |
| moisture | SVR | offset | 2 | 240 | -0.0199 | 0.0024 |
| moisture | SVR | tilt | 2 | 240 | -0.0123 | 0.0015 |
| moisture | SVR | combined | 3 | 360 | 0.0164 | -0.0021 |
| moisture | SVR | intensity | 3 | 360 | -0.0233 | 0.0027 |
| moisture | SVR | mild_noise | 3 | 360 | 0.016 | -0.0021 |
| moisture | SVR | mixup | 3 | 360 | 0.0223 | -0.003 |
| moisture | SVR | moderate_noise | 3 | 360 | 0.1006 | -0.0147 |
| moisture | SVR | noise_baseline | 3 | 360 | 0.0212 | -0.0028 |
| moisture | SVR | offset | 3 | 360 | -0.0225 | 0.0026 |
| moisture | SVR | tilt | 3 | 360 | -0.0135 | 0.0016 |
| protein | CNN | combined | 1 | 96 | -0.0755 | 0.0222 |
| protein | CNN | intensity | 1 | 96 | -0.0545 | 0.0159 |
| protein | CNN | mild_noise | 1 | 96 | -0.0523 | 0.0155 |
| protein | CNN | mixup | 1 | 96 | -0.0906 | 0.021 |
| protein | CNN | moderate_noise | 1 | 96 | -0.0125 | 0.0045 |
| protein | CNN | noise_baseline | 1 | 96 | -0.0762 | 0.0226 |
| protein | CNN | offset | 1 | 96 | -0.0545 | 0.0159 |
| protein | CNN | tilt | 1 | 96 | -0.0909 | 0.0258 |
| protein | CNN | combined | 2 | 192 | -0.1258 | 0.0351 |
| protein | CNN | intensity | 2 | 192 | -0.112 | 0.0316 |
| protein | CNN | mild_noise | 2 | 192 | -0.1062 | 0.0295 |
| protein | CNN | mixup | 2 | 192 | -0.2823 | 0.0811 |
| protein | CNN | moderate_noise | 2 | 192 | -0.019 | 0.007 |
| protein | CNN | noise_baseline | 2 | 192 | -0.1092 | 0.0315 |
| protein | CNN | offset | 2 | 192 | -0.112 | 0.0316 |
| protein | CNN | tilt | 2 | 192 | -0.1324 | 0.0376 |
| protein | CNN | combined | 3 | 288 | -0.1085 | 0.0309 |
| protein | CNN | intensity | 3 | 288 | -0.1022 | 0.0293 |
| protein | CNN | mild_noise | 3 | 288 | -0.1349 | 0.0383 |
| protein | CNN | mixup | 3 | 288 | -0.3409 | 0.094 |
| protein | CNN | moderate_noise | 3 | 288 | -0.0066 | 0.0023 |
| protein | CNN | noise_baseline | 3 | 288 | -0.0988 | 0.0282 |
| protein | CNN | offset | 3 | 288 | -0.1022 | 0.0293 |
| protein | CNN | tilt | 3 | 288 | -0.1504 | 0.0412 |
| protein | PLSR | combined | 1 | 120 | 0.1184 | -0.0142 |
| protein | PLSR | intensity | 1 | 120 | -0.0043 | 0.0004 |
| protein | PLSR | mild_noise | 1 | 120 | 0.1287 | -0.0156 |
| protein | PLSR | mixup | 1 | 120 | -0.0005 | -0.0 |
| protein | PLSR | moderate_noise | 1 | 120 | 0.2258 | -0.0305 |
| protein | PLSR | noise_baseline | 1 | 120 | 0.1274 | -0.0154 |
| protein | PLSR | offset | 1 | 120 | -0.0043 | 0.0004 |
| protein | PLSR | tilt | 1 | 120 | -0.0041 | 0.0003 |
| protein | PLSR | combined | 2 | 240 | 0.1455 | -0.018 |
| protein | PLSR | intensity | 2 | 240 | 0.0041 | -0.0004 |
| protein | PLSR | mild_noise | 2 | 240 | 0.1466 | -0.0181 |
| protein | PLSR | mixup | 2 | 240 | -0.0148 | 0.0015 |
| protein | PLSR | moderate_noise | 2 | 240 | 0.3409 | -0.0516 |
| protein | PLSR | noise_baseline | 2 | 240 | 0.134 | -0.0163 |
| protein | PLSR | offset | 2 | 240 | 0.0041 | -0.0004 |
| protein | PLSR | tilt | 2 | 240 | 0.0051 | -0.0006 |
| protein | PLSR | combined | 3 | 360 | 0.1335 | -0.0162 |
| protein | PLSR | intensity | 3 | 360 | 0.0025 | -0.0003 |
| protein | PLSR | mild_noise | 3 | 360 | 0.1442 | -0.0177 |
| protein | PLSR | mixup | 3 | 360 | -0.0117 | 0.0011 |
| protein | PLSR | moderate_noise | 3 | 360 | 0.3944 | -0.0628 |
| protein | PLSR | noise_baseline | 3 | 360 | 0.1329 | -0.0161 |
| protein | PLSR | offset | 3 | 360 | 0.0025 | -0.0003 |
| protein | PLSR | tilt | 3 | 360 | 0.004 | -0.0004 |
| protein | Ridge | combined | 1 | 120 | 0.0775 | -0.0084 |
| protein | Ridge | intensity | 1 | 120 | 0.0094 | -0.0009 |
| protein | Ridge | mild_noise | 1 | 120 | 0.0926 | -0.0102 |
| protein | Ridge | mixup | 1 | 120 | 0.0011 | -0.0001 |
| protein | Ridge | moderate_noise | 1 | 120 | 0.1589 | -0.0192 |
| protein | Ridge | noise_baseline | 1 | 120 | 0.0864 | -0.0095 |
| protein | Ridge | offset | 1 | 120 | 0.0094 | -0.0009 |
| protein | Ridge | tilt | 1 | 120 | 0.0091 | -0.0009 |
| protein | Ridge | combined | 2 | 240 | 0.1521 | -0.0179 |
| protein | Ridge | intensity | 2 | 240 | 0.0278 | -0.0029 |
| protein | Ridge | mild_noise | 2 | 240 | 0.1641 | -0.0196 |
| protein | Ridge | mixup | 2 | 240 | 0.0177 | -0.0019 |
| protein | Ridge | moderate_noise | 2 | 240 | 0.367 | -0.0546 |
| protein | Ridge | noise_baseline | 2 | 240 | 0.148 | -0.0174 |
| protein | Ridge | offset | 2 | 240 | 0.0278 | -0.0029 |
| protein | Ridge | tilt | 2 | 240 | 0.0278 | -0.0029 |
| protein | Ridge | combined | 3 | 360 | 0.1523 | -0.018 |
| protein | Ridge | intensity | 3 | 360 | 0.0518 | -0.0055 |
| protein | Ridge | mild_noise | 3 | 360 | 0.1624 | -0.0194 |
| protein | Ridge | mixup | 3 | 360 | 0.058 | -0.0062 |
| protein | Ridge | moderate_noise | 3 | 360 | 0.4204 | -0.0658 |
| protein | Ridge | noise_baseline | 3 | 360 | 0.1477 | -0.0173 |
| protein | Ridge | offset | 3 | 360 | 0.0518 | -0.0055 |
| protein | Ridge | tilt | 3 | 360 | 0.0517 | -0.0055 |
| protein | SVR | combined | 1 | 120 | -0.0116 | 0.0016 |
| protein | SVR | intensity | 1 | 120 | -0.025 | 0.0034 |
| protein | SVR | mild_noise | 1 | 120 | -0.0049 | 0.0006 |
| protein | SVR | mixup | 1 | 120 | -0.0367 | 0.0049 |
| protein | SVR | moderate_noise | 1 | 120 | 0.0798 | -0.0125 |
| protein | SVR | noise_baseline | 1 | 120 | -0.017 | 0.0024 |
| protein | SVR | offset | 1 | 120 | -0.025 | 0.0034 |
| protein | SVR | tilt | 1 | 120 | -0.0366 | 0.0049 |
| protein | SVR | combined | 2 | 240 | -0.0097 | 0.0012 |
| protein | SVR | intensity | 2 | 240 | -0.0228 | 0.0031 |
| protein | SVR | mild_noise | 2 | 240 | -0.0014 | 0.0001 |
| protein | SVR | mixup | 2 | 240 | -0.0463 | 0.0062 |
| protein | SVR | moderate_noise | 2 | 240 | 0.1801 | -0.0309 |
| protein | SVR | noise_baseline | 2 | 240 | -0.0201 | 0.0027 |
| protein | SVR | offset | 2 | 240 | -0.0228 | 0.0031 |
| protein | SVR | tilt | 2 | 240 | -0.0428 | 0.0058 |
| protein | SVR | combined | 3 | 360 | -0.0012 | 0.0001 |
| protein | SVR | intensity | 3 | 360 | -0.0173 | 0.0024 |
| protein | SVR | mild_noise | 3 | 360 | 0.0099 | -0.0015 |
| protein | SVR | mixup | 3 | 360 | -0.067 | 0.0088 |
| protein | SVR | moderate_noise | 3 | 360 | 0.1895 | -0.0324 |
| protein | SVR | noise_baseline | 3 | 360 | -0.0015 | 0.0001 |
| protein | SVR | offset | 3 | 360 | -0.0173 | 0.0024 |
| protein | SVR | tilt | 3 | 360 | -0.048 | 0.0065 |

## Historical comparison and interpretation

Historical protein PLSR Rp² values 0.9903, 0.8311 and 0.7866 and CNN values 0.9203, 0.8235 and 0.7176 came from nominal N=150/300/500, different test populations and pre-split synthesis. They cannot identify an independent sample-size effect. The corrected learning curves use measured counts 30/60/90/120 and the same test IDs; augmentation separately changes training composition. Different split, training validation and CNN architecture prevent attributing numerical changes to leakage correction alone. Historical outputs are preserved and are not re-certified.

The corrected baseline and augmentation tables show target-dependent behavior. PLSR/CNN robustness must be judged across all prespecified conditions, with both seed variability and error magnitude visible. Synthetic observations do not add independently measured chemistry. A decrease in Rp² is a valid observation, not a reason to alter labels, drop difficult lots or choose another holdout.

Conditional bootstrap intervals are in conditional_bootstrap_intervals.csv. They are computed from seed-averaged predictions and therefore differ from mean per-seed scores; they describe uncertainty conditional on this small holdout, not external generalization.

## Direct numerical findings

Protein without augmentation: PLSR RMSEP 0.3547 versus CNN 1.1018 percentage points.

protein/PLSR: mean Rp² changes from 0.9107 at 30 real pool samples to 0.9819 at 120; monotonic over all four means: True.

protein/Ridge: mean Rp² changes from 0.9071 at 30 real pool samples to 0.9841 at 120; monotonic over all four means: True.

protein/SVR: mean Rp² changes from 0.7908 at 30 real pool samples to 0.9656 at 120; monotonic over all four means: True.

protein/CNN: mean Rp² changes from 0.5027 at 30 real pool samples to 0.8555 at 120; monotonic over all four means: True.

Moisture without augmentation: PLSR RMSEP 0.3837 versus CNN 0.5506 percentage points.

moisture/PLSR: mean Rp² changes from 0.9301 at 30 real pool samples to 0.9666 at 120; monotonic over all four means: True.

moisture/Ridge: mean Rp² changes from 0.9418 at 30 real pool samples to 0.9697 at 120; monotonic over all four means: True.

moisture/SVR: mean Rp² changes from 0.9384 at 30 real pool samples to 0.9821 at 120; monotonic over all four means: True.

moisture/CNN: mean Rp² changes from 0.8408 at 30 real pool samples to 0.9385 at 120; monotonic over all four means: True.

Across the 24 prespecified augmentation cells per target/model, median CNN RMSEP changes were -0.1022 percentage points for protein and -0.0613 for moisture; corresponding PLSR changes were 0.0617 and 0.0004. Relative to its own weaker baseline, CNN was less damaged by these perturbations. PLSR still had lower absolute mean error in every protein condition and all but one moisture condition (moderate noise, 3×). That single moisture difference is small and unconfirmed. Increasing synthetic rows also increases CNN minibatches per epoch; duplication-only and matched-update controls are needed before attributing gains specifically to perturbation physics.

## Training-only nested-CV diagnostic

| target | model | R2CV_mean | R2CV_std | RMSECV_mean | RMSECV_std |
| --- | --- | --- | --- | --- | --- |
| moisture | CNN | 0.9565 | 0.0067 | 0.5245 | 0.0674 |
| moisture | PLSR | 0.9831 | 0.0042 | 0.3251 | 0.046 |
| moisture | Ridge | 0.9847 | 0.002 | 0.3105 | 0.033 |
| moisture | SVR | 0.9849 | 0.0019 | 0.3085 | 0.0256 |
| protein | CNN | 0.6861 | 0.1386 | 1.3523 | 0.4716 |
| protein | PLSR | 0.9744 | 0.0026 | 0.3861 | 0.0663 |
| protein | Ridge | 0.9782 | 0.0045 | 0.3534 | 0.0423 |
| protein | SVR | 0.9373 | 0.0214 | 0.6048 | 0.1756 |

One outer repetition (seed 11), three measured outer folds, three-fold inner tuning. These are CV results on the 120-lot training pool, not final test results.

## Wavelength-shift supplement

| target | model | augmentation | ratio | real_training_samples | synthetic_training_samples | Rp2_mean | Rp2_std | RMSEP_mean | RMSEP_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| moisture | CNN | none | 0 | 120 | 0 | 0.9338 | 0.0156 | 0.5506 | 0.0621 |
| moisture | CNN | wavelength_shift | 1 | 120 | 96 | 0.9408 | 0.0141 | 0.5202 | 0.0604 |
| moisture | CNN | wavelength_shift | 2 | 120 | 192 | 0.9491 | 0.0063 | 0.4846 | 0.0307 |
| moisture | CNN | wavelength_shift | 3 | 120 | 288 | 0.9514 | 0.0075 | 0.473 | 0.0375 |
| moisture | PLSR | none | 0 | 120 | 0 | 0.9681 | 0.0035 | 0.3837 | 0.0207 |
| moisture | PLSR | wavelength_shift | 1 | 120 | 120 | 0.9673 | 0.003 | 0.3889 | 0.0176 |
| moisture | PLSR | wavelength_shift | 2 | 120 | 240 | 0.9683 | 0.0029 | 0.3827 | 0.0174 |
| moisture | PLSR | wavelength_shift | 3 | 120 | 360 | 0.9687 | 0.0021 | 0.3802 | 0.013 |
| moisture | Ridge | none | 0 | 120 | 0 | 0.97 | 0.0008 | 0.3728 | 0.0052 |
| moisture | Ridge | wavelength_shift | 1 | 120 | 120 | 0.97 | 0.0019 | 0.3723 | 0.0116 |
| moisture | Ridge | wavelength_shift | 2 | 120 | 240 | 0.9699 | 0.0014 | 0.373 | 0.0085 |
| moisture | Ridge | wavelength_shift | 3 | 120 | 360 | 0.9701 | 0.0013 | 0.3717 | 0.008 |
| moisture | SVR | none | 0 | 120 | 0 | 0.9822 | 0.0003 | 0.2875 | 0.002 |
| moisture | SVR | wavelength_shift | 1 | 120 | 120 | 0.9825 | 0.0031 | 0.2837 | 0.0254 |
| moisture | SVR | wavelength_shift | 2 | 120 | 240 | 0.9846 | 0.0013 | 0.2669 | 0.0114 |
| moisture | SVR | wavelength_shift | 3 | 120 | 360 | 0.9848 | 0.0018 | 0.2646 | 0.0156 |
| protein | CNN | none | 0 | 120 | 0 | 0.8223 | 0.052 | 1.1018 | 0.1614 |
| protein | CNN | wavelength_shift | 1 | 120 | 96 | 0.8442 | 0.0648 | 1.0248 | 0.1966 |
| protein | CNN | wavelength_shift | 2 | 120 | 192 | 0.8538 | 0.0638 | 0.9919 | 0.1951 |
| protein | CNN | wavelength_shift | 3 | 120 | 288 | 0.8541 | 0.068 | 0.9871 | 0.2142 |
| protein | PLSR | none | 0 | 120 | 0 | 0.9819 | 0.0 | 0.3547 | 0.0 |
| protein | PLSR | wavelength_shift | 1 | 120 | 120 | 0.9828 | 0.0019 | 0.3459 | 0.0189 |
| protein | PLSR | wavelength_shift | 2 | 120 | 240 | 0.9819 | 0.0011 | 0.3547 | 0.0113 |
| protein | PLSR | wavelength_shift | 3 | 120 | 360 | 0.9824 | 0.001 | 0.3501 | 0.0099 |
| protein | Ridge | none | 0 | 120 | 0 | 0.9841 | 0.0 | 0.3324 | 0.0 |
| protein | Ridge | wavelength_shift | 1 | 120 | 120 | 0.9835 | 0.0013 | 0.3385 | 0.0128 |
| protein | Ridge | wavelength_shift | 2 | 120 | 240 | 0.9817 | 0.0029 | 0.3562 | 0.0264 |
| protein | Ridge | wavelength_shift | 3 | 120 | 360 | 0.9792 | 0.0034 | 0.379 | 0.0316 |
| protein | SVR | none | 0 | 120 | 0 | 0.9647 | 0.001 | 0.4959 | 0.0072 |
| protein | SVR | wavelength_shift | 1 | 120 | 120 | 0.9684 | 0.0039 | 0.4683 | 0.0296 |
| protein | SVR | wavelength_shift | 2 | 120 | 240 | 0.9692 | 0.0018 | 0.463 | 0.0138 |
| protein | SVR | wavelength_shift | 3 | 120 | 360 | 0.9685 | 0.0026 | 0.4683 | 0.0191 |

Ten seeds; uniform shifts within ±0.05 nm, bounded by the source metadata accuracy specification. Linear interpolation with constant endpoint extension is a sensitivity assumption. This is not an observed error distribution or independent instrument validation. All raw predictions, provenance, configurations and checkpoints are in outputs/wavelength_shift_supplement.

## Scientific interpretation and remaining work

# Scientific limitations and remaining publication work

- There are 150 recorded sample IDs, regardless of synthetic row count. A nominal 500-row augmented dataset cannot establish generalization to 500 independently measured wheat lots.
- A fixed random 30-lot holdout is internal validation from the same source, not external validation across instruments, harvests or regions. All seeds reuse it. New independently collected lots and preregistered confirmatory experiments are required.
- The repository CSV and metadata require provenance, licensing and reference-method verification before public redistribution or laboratory-certification claims. Unique ID strings do not prove biological independence.
- Augmentation settings reflect training spectral scale, not measured sensor repeatability. A separate wavelength-shift sensitivity supplement uses the metadata accuracy bound (<0.05 nm); it does not establish a real jitter distribution. Thermal drift is unexecuted because temperature replicates are absent. Convex labels remain an exploratory mathematical assumption.
- SNV and derivative choices were inherited from earlier work; historical exposure of this dataset to model development limits claims that the corrected holdout is prospectively untouched.
- CNN early stopping reserves measured training-side validation samples; its final fitting counts differ from classical estimators. Its smaller architecture is documented and cannot be directly compared with the original architecture as an isolated leakage correction.
- The primary study uses hyperparameter CV nested inside a fixed outer holdout. A separate training-only 3-outer-fold/3-inner-fold diagnostic is executed with seed 11 for both targets and all four models; outer-CV repetitions and selection of preprocessing/feature reduction are not claimed. Legacy SPA/CARS, LSTM and CLNet are not scientifically revalidated.
- No monotonic learning curve or augmentation improvement is guaranteed. Many exploratory comparisons create multiplicity; test scores must not be used to choose augmentation strengths for a confirmatory claim.
- Dataset B cubes are absent from this checkout. Historical spatial figures cannot be verified. Extrapolating 400–1000 nm cubes into a 950–1650 nm calibration is invalid; the mapper now rejects it. Even overlapping wavelengths would require matched sample preparation, preprocessing, transfer calibration and independent pixel/chemical validation.
- Bootstrap intervals are conditional on this fixed small holdout and seed-mean predictions. They do not establish population-wide certainty.

The source metadata identifies Kjeldahl/oven methods but contains a basis-label ambiguity, and omits the DA7250 device appearing once in the CSV. The 141/8/1 instrument imbalance precludes an adequate unseen-instrument test. Clarify concentration basis, source measurement traceability, device metadata and reuse permissions before publication.

Augmented CNN fits have more minibatches per epoch under the same maximum epoch count. Therefore apparent augmentation gains may partly reflect a larger optimization budget or parent reweighting. A duplication-only control and matched-update-budget experiment remain necessary to attribute improvements specifically to spectral perturbation. No causal claim of physically improved sensing is made here.


## Environment and verification

Runtime: Python 3.9.6; PyTorch 2.8.0; NumPy 2.0.2; platform macOS-27.0.1-arm64-arm-64bit. Exact package versions are frozen in requirements-lock.txt. Original wheat CSV is available in this checkout; HSI cubes are absent. No scientific results were generated from synthetic test fixtures.

Tests and exit status are recorded in outputs/test_results_final.txt; outputs/verification.json records independent output checks. Final bundle excludes the virtual environment and Git internals. The implementation exists on a local branch; no remote push or PR is implied.


## Automated test execution

```text
..............................                                           [100%]
30 passed in 8.27s

```


### independent_prediction_audit.json

```json
{
  "checks": [
    {
      "output": "outputs/corrected",
      "evaluations_verified": 2320,
      "all_source_labels_unchanged": true,
      "all_metrics_recomputed": true,
      "all_saved_checkpoint_predictions_matched": true,
      "all_cnn_histories_best_loss_matched": true,
      "training_only_parents": true
    },
    {
      "output": "outputs/wavelength_shift_supplement",
      "evaluations_verified": 320,
      "all_source_labels_unchanged": true,
      "all_metrics_recomputed": true,
      "all_saved_checkpoint_predictions_matched": true,
      "all_cnn_histories_best_loss_matched": true,
      "training_only_parents": true
    }
  ],
  "seconds": 10.169897079467773
}
```


### browser_qa.json

```json
{
  "status": "passed",
  "url": "http://localhost:8501/",
  "verified": [
    "executed results loaded from API",
    "protein learning curve table",
    "moisture target selection",
    "augmentation table including shift supplement:112 target-specific summary rows",
    "experiment details with source hash, split, seeds and environment",
    "fitting/validation/synthetic counts",
    "visual layout at browser viewport"
  ]
}
```
