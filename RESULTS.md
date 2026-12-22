# Results and their sources

Every number below is copied from a file in `results/`. Paths are relative to the repository root; `int/` stands for `results/internal/tables/`, `ext/` for `results/external/tables/` and `der/` for `results/derived/`. Values are rounded to three decimals. Means ± SD are over model seeds.

Items in `der/derived_results.csv` are descriptive counts computed by `scripts/derived_results.py` from the released tables. They were not pre-specified.

## 1. BreastMNIST audit

| Quantity | Value | Source |
|---|---|---|
| Near-duplicate pairs (Pearson r ≥ 0.98, 64 × 64 thumbnails) | 102 | `int/dup_pairs.csv` (rows) |
| Train–test pairs | 33 | `int/dup_summary.csv` |
| Label-conflicting pairs | 4 (3 train–test, 1 val–test) | `int/dup_summary.csv` |
| Official test images with a near-copy in training | 25 / 156 | `results/internal/results_summary.md`, `run_log.txt` |
| Label-conflicting groups removed for the de-duplicated split | 3 groups, 7 images | `results/internal/run_log.txt` |
| De-duplicated split, malignant / total | train 145/541, val 21/78, test 41/154 | `int/splits.json`, `run_log.txt` |
| Images with annotation marks (rater 1, all 780) | 206 (none 574, unsure 0) | `run_log.txt`; `data/BUS_mark_labels.csv` |
| Marks by class | benign/normal 164/570 (28.8%), malignant 42/210 (20.0%); OR 0.62, Fisher p = 0.0135 | `int/marks_by_class.csv` |
| Inter-rater agreement (blinded 20% subset, "unsure" excluded) | Cohen's κ = 0.983 on 153 images, raw agreement 99.3% | `data/BUS_mark_kappa.csv` |
| Clean-condition error rate, images with vs without marks | CNN 0.157 vs 0.147; ViT 0.167 vs 0.178; ProtoNet 0.294 vs 0.336 | `int/exp5_marks_clean.csv` |

## 2. Classification (5 seeds)

| Model | Split | AUROC | Balanced accuracy | Sensitivity | Specificity | ECE |
|---|---|---|---|---|---|---|
| ResNet-18 (CNN) | de-duplicated | 0.928 ± 0.012 | 0.848 | 0.844 | 0.853 | 0.079 |
| ViT-Tiny | de-duplicated | 0.923 ± 0.029 | 0.829 | 0.810 | 0.848 | 0.101 |
| ProtoNet | de-duplicated | 0.755 ± 0.069 | 0.697 | 0.668 | 0.726 | 0.194 |
| ResNet-18 (CNN) | official | 0.913 ± 0.027 | 0.863 | 0.824 | 0.902 | 0.097 |
| ViT-Tiny | official | 0.920 ± 0.017 | 0.827 | 0.781 | 0.874 | 0.084 |
| ProtoNet | official | 0.782 ± 0.047 | 0.752 | 0.614 | 0.889 | 0.138 |

Source: `int/exp1_summary.csv` (per-seed values in `int/exp1_runs.csv`). Thresholds were chosen on the validation set (Youden index) and applied unchanged.

External test sets, frozen models and internal thresholds (`ext/ext_classification_summary.csv`):

| Model | Data | AUROC | Sensitivity | Specificity | ECE | Error rate | Predicted malignant |
|---|---|---|---|---|---|---|---|
| CNN | BUS-BRA | 0.691 ± 0.039 | 0.199 | 0.961 | 0.260 | 0.286 | 0.091 |
| ViT | BUS-BRA | 0.781 ± 0.026 | 0.525 | 0.865 | 0.177 | 0.245 | 0.262 |
| ProtoNet | BUS-BRA | 0.590 ± 0.048 | 0.301 | 0.816 | 0.259 | 0.351 | 0.222 |
| CNN | BrEaST | 0.711 ± 0.033 | 0.371 | 0.870 | 0.275 | 0.321 | 0.223 |
| ViT | BrEaST | 0.755 ± 0.018 | 0.598 | 0.752 | 0.220 | 0.307 | 0.382 |
| ProtoNet | BrEaST | 0.650 ± 0.037 | 0.402 | 0.815 | 0.261 | 0.343 | 0.268 |

Malignant prevalence is 32.4% in BUS-BRA (607/1,875) and 38.3% in BrEaST (98/256) (`ext/ext_dataset_counts.csv`). Share of errors that are missed malignancies, three error-detection seeds pooled: CNN 0.904 (BUS-BRA) and 0.799 (BrEaST) versus 0.290 internally (`der/derived_results.csv`).

## 3. Prototype checks (ProtoNet, de-duplicated split)

* Model-randomisation check: mean Spearman correlation between original and randomised activation maps −0.041 to 0.215 across seeds and randomised layers (all six values below 0.22) (`int/exp2_sanity.csv`).
* Deletion test: blurring the top 10% prototype region lowers the logit by 0.829 on average, versus 0.150 for random pixels (Wilcoxon p = 1.11 × 10⁻⁵; `run_log.txt`, `int/exp2_deletion.csv`).
* Validation AUROC fell after the prototype projection step in 10 of 10 runs (`run_log.txt`; `der/derived_results.csv`).

## 4. Counterfactual methods (60 queries × 3 seeds per model)

| Model | Method | Queries with ≥ 1 valid CF | Valid share of CFs | L1 | IM1 | kNN plausibility | Diversity | Time (s) | Model evaluations |
|---|---|---|---|---|---|---|---|---|---|
| CNN | NSGA-II-K | 85.0% | 84.8% | 0.0321 | 1.039 | 0.962 | 0.0281 | 0.66 | 2,624 |
| CNN | Adam-K | 100.0% | 100.0% | 0.0153 | 1.069 | 1.116 | 0.0084 | 5.16 | 600 |
| CNN | Latent shift | 70.6% | 70.6% | 0.0382 | 1.034 | 1.083 | – | 0.01 | 61 |
| ProtoNet | NSGA-II-K | 100.0% | 93.5% | 0.0219 | 1.014 | 0.949 | 0.0231 | 0.66 | 2,624 |
| ProtoNet | Adam-K | 100.0% | 98.0% | 0.0071 | 1.025 | 1.098 | 0.0088 | 5.05 | 600 |
| ProtoNet | Latent shift | 56.1% | 56.1% | 0.0119 | 1.007 | 1.095 | – | 0.01 | 61 |

Source: `int/exp3_cf_summary.csv` (columns `any_valid_mean` and `valid_mean`); paired Wilcoxon tests in `int/exp3_paired_tests.csv`. Lower IM1 and kNN plausibility values mean more realistic counterfactuals. Note that `results_summary.md` reports the first validity column (`any_valid_mean`) as "valid".

Edit–prototype agreement (IoU of the top 10% regions): NSGA-II-K 0.071 vs 0.058 for a random image (Wilcoxon p = 0.002); Adam-K 0.111 vs 0.072; latent shift 0.104 vs 0.074 (`int/exp4_agreement_tests.csv`).

## 5. Error detection, internal (36 settings: 3 architectures × 3 seeds × 4 conditions)

Source: `int/exp5_hypothesis_tests.csv`, `int/exp5_delta_per_setting.csv`, `int/exp5_detection_per_setting.csv`, `int/exp5_detection_summary.csv`.

* **H1** supported in 31/36 settings. The five exceptions: CNN seed 0 blur, ViT seed 0 blur, and ProtoNet low contrast for all three seeds.
* **H2** not supported. Mean ΔAUROC −0.000 (median −0.002), one-sided Wilcoxon p = 0.968; ΔAUROC CI above 0 in 1 setting and below 0 in 2. Spearman ρ(margin AUROC, ΔAUROC) = +0.302 (95% CI −0.063 to 0.627, p = 0.073). Per architecture: ρ = 0.301 (CNN), 0.706 (ViT), 0.168 (ProtoNet).
* Trust score was the best of the eight single detectors in 25/36 settings and the best of the five baselines in 26/36. Flip cost exceeded margin in 20/36 settings and the best single baseline in 2/36. The combined baseline detector was below the best single baseline in 23/36 settings (`der/derived_results.csv`).
* Exploratory, written by the notebook: no valid counterfactual for 10.8% of clean images on average; on images with a valid counterfactual, flip-cost AUROC 0.674 vs margin 0.647; median width of the per-setting ΔAUROC CI 0.025 (`int/exp5_exploratory_summary.csv`).

## 6. Error detection, external (18 settings: 3 architectures × 3 seeds × 2 sets)

Source: `ext/ext_hypothesis_tests.csv`, `ext/ext_delta_per_setting.csv`, `ext/ext_detection_per_setting.csv`.

| Analysis | n | H1 | ρ (95% CI), p | Mean ΔAUROC (Wilcoxon p) | ΔAUROC CI > 0 / < 0 |
|---|---|---|---|---|---|
| External, primary | 18 | 18/18 | +0.333 (−0.124 to 0.763), 0.176 | +0.005 (0.123) | 3 / 1 |
| BUS-BRA only | 9 | 9/9 | +0.817 (0.217 to 0.983), 0.007 | +0.011 (0.006) | 3 / 0 |
| BrEaST only | 9 | 9/9 | +0.083 (−0.705 to 0.740), 0.831 | −0.001 (0.674) | 0 / 1 |
| Internal, retrained VAE | 9 | 9/9 | −0.167 (−0.930 to 0.632), 0.668 | +0.003 (0.629) | 0 / 1 |
| Pooled internal + external (secondary) | 54 | – | +0.134 (−0.133 to 0.380), 0.333 | +0.001 (0.739) | 4 / 3 |

* The three settings with ΔAUROC CI above 0 are CNN on BUS-BRA: +0.045, +0.018 and +0.021 for seeds 0, 1 and 2.
* Flip cost exceeded margin in 15/18 external settings; the trust score exceeded flip cost in 11/18 (`ext/ext_hypothesis_tests.csv`). Flip cost was the best single detector in 5/18 external settings (`der/derived_results.csv`).
* For BUS-BRA (about two images per patient), cross-fitting folds and bootstrap CIs resample patients. A one-image-per-patient sensitivity analysis is in `ext/ext_sensitivity_one_image_per_patient.csv`.

## 7. External data checks

* Counts match the dataset papers: BUS-BRA 1,875 images from 1,064 patients (342 malignant, 722 benign patients); BrEaST 256 images from 256 patients (154 benign, 98 malignant, 4 normal) (`ext/ext_dataset_counts.csv`).
* No near-copy (r ≥ 0.98) between either external set and BreastMNIST (maximum r 0.900 and 0.865), within either set, or between the sets (maximum r 0.839) (`ext/ext_overlap_summary.csv`).
* The BUS-BRA archive matches its published MD5; BrEaST has no published checksum, so only the observed MD5 is recorded (`ext/ext_provenance.csv`).
* Frozen models reproduce the internal test AUROC and thresholds exactly for all 15 models (`ext/ext_check_frozen_models.csv`).
* Retraining the VAE left classifier errors unchanged in 9/9 settings; the median Spearman correlation of flip cost between the two VAEs was 0.928, and flip-cost AUROC changed by −0.029 to +0.064 per setting (`ext/ext_check_internal_reproducibility.csv`).
