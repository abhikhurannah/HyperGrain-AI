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