# Counterfactual fragility as a misclassification signal in breast ultrasound classifiers

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25411356.svg)](https://doi.org/10.5281/zenodo.25411356)

Code, result tables and figures for the study *Counterfactual fragility as a misclassification signal in breast ultrasound classifiers: valid but redundant under internal and external validation*.

Mehar Ali, Saira Khan, Rafia Akram, Muhammad Ahsan Iftikhar

## Summary

A counterfactual explanation is a small, realistic change to an image that flips a classifier's decision. We search for counterfactuals with NSGA-II in the latent space of a variational autoencoder and take the smallest pixel change among valid counterfactuals as the image's *flip cost*. We asked whether flip cost identifies misclassified breast ultrasound images and whether it adds information to established failure detectors when the classifier's own confidence is unreliable.

Two hypotheses were fixed before the final runs:

* **H1.** Flip cost detects misclassifications above chance (bootstrap 95% CI of the error-detection AUROC above 0.5).
* **H2.** The gain from adding counterfactual signals to a combination of baseline detectors is larger when softmax confidence is less reliable (negative Spearman correlation between margin AUROC and ΔAUROC across settings).

Main findings, all taken from the tables in `results/` (see [RESULTS.md](RESULTS.md) for the source of every number):

* H1 held in 31 of 36 internal settings and in 18 of 18 external settings.
* H2 was not supported. Internally, mean ΔAUROC was −0.000 (Wilcoxon p = 0.968) and ρ = +0.302 (95% CI −0.063 to 0.627). On the pre-specified external test, mean ΔAUROC was +0.005 (p = 0.123) and ρ = +0.333 (95% CI −0.124 to 0.763). Both correlations have the opposite sign to the one H2 predicts.
* Feature-space detectors, above all the trust score, matched or exceeded flip cost in most settings. The one consistent gain from counterfactual signals was for ResNet-18 on BUS-BRA (ΔAUROC +0.018 to +0.045 across three seeds), where most errors were missed cancers.
* An audit of BreastMNIST found 102 near-duplicate image pairs, 25 of 156 official test images with a near-copy in the training set, and 4 label-conflicting pairs. Annotation marks (calipers, text) appeared in 206 of 780 images (Cohen's κ = 0.983 between two blinded raters), with no evidence that the classifiers relied on them.

## Study design

![Fig. 1. Overview of the study](figures/Fig1.png)

*Fig. 1. Overview of the study: data audit, classifiers, counterfactual search in the VAE latent space, error detection and external test.*

![Fig. 2. The method step by step](figures/Fig2.png)

*Fig. 2. The method as a sequence of steps, from classifying the query image to the tests of H1 and H2. Full captions for all manuscript figures are in [figures/README.md](figures/README.md).*

## Repository layout

```
notebooks/
  BUS_Mark_Labelling.ipynb                     blinded manual labelling of annotation marks
  BUS_Counterfactual_Fragility_v2_rerun.ipynb  internal study (BreastMNIST): audit, models, counterfactuals, error detection
  BUS_External_Validation.ipynb                frozen models on BUS-BRA and BrEaST
data/
  BUS_mark_labels.csv, BUS_mark_labels_rater2.csv, BUS_mark_kappa.csv   manual mark labels (no images)
figures/
  Fig1 to Fig8 (.png, .pdf), README.md                manuscript figures with captions
  source/                                             scripts and image tiles that draw them
scripts/
  derived_results.py                           secondary counts computed from the released tables
results/
  internal/   tables/*.csv, figures/*.png|pdf, results_summary.md, run_log.txt   (output of the internal notebook)
  external/   tables/*.csv, figures/*.png|pdf, results_summary_external.md, run_log.txt
  derived/    derived_results.csv                                                (output of scripts/derived_results.py)
environment/  environment_internal.json, environment_external.json               (versions and full configuration of the reported runs)
RESULTS.md    main results with the file and column each number comes from
DATA.md       how to obtain the datasets (no images are redistributed here)
```

## Data

No images are included. BreastMNIST is downloaded by the `medmnist` package; BUS-BRA and BrEaST are downloaded by the external-validation notebook from their official archives, and their MD5 checksums are recorded in `results/external/tables/ext_provenance.csv`. Sources, licences and the references to cite are listed in [DATA.md](DATA.md).

## Reproducing the results

The notebooks were written for Google Colab and were run on an NVIDIA A100 GPU. They store models, caches and outputs on Google Drive and resume after a disconnect.

1. **Mark labels.** Open `BUS_Mark_Labelling.ipynb` in Colab and run all cells. Images are shown in a fixed random order (seed 2027) without their diagnosis. Labels are written to `MyDrive/BUS_mark_labels.csv`. A second rater sets `RATER = "rater2"` and `SUBSET_FRACTION = 0.2`; the last cell then computes Cohen's kappa. The labels used in the paper are released in `data/` (rater 1, all 780 images; rater 2, a blinded 20% subset). To reuse them, copy `data/BUS_mark_labels.csv` to `MyDrive/BUS_mark_labels.csv`; the analysis notebook checks each label against the image's MD5 fingerprint.
2. **Internal study.** Run `BUS_Counterfactual_Fragility_v2_rerun.ipynb` (Runtime → Run all). Output goes to `MyDrive/BUS_results_v2_rerun`. The notebook writes every table and figure in `results/internal/` and an automatic summary.
3. **External validation.** Run `BUS_External_Validation.ipynb`. It reads the frozen models and `splits.json` from `MyDrive/BUS_results_v2_rerun` without changing them and writes to `MyDrive/BUS_results_external`.
4. **Derived counts.** From the repository root: `python scripts/derived_results.py`.

Setting the environment variable `SMOKE_TEST=1` runs a short CPU check of the code path with synthetic data; it is for development only and does not reproduce any result.

Software versions of the reported runs are in `environment/` and summarised in `requirements.txt`. GPU training is not bit-for-bit deterministic, so a rerun gives close but not identical numbers. Two points about reproducibility are worth knowing in advance:

* The internal run did not save its variational autoencoder. The external notebook retrains it with the same configuration and seed and reports the effect in `results/external/tables/ext_check_internal_reproducibility.csv`: classifier decisions are unchanged, but per-setting flip-cost AUROC moves by −0.029 to +0.064.
* Model weights are not part of this release because of their size. They can be regenerated with the notebooks.

## Limitations

* BreastMNIST comes from a single hospital (BUSI) and has no patient identifiers, so the de-duplicated split removes near-identical images but cannot guarantee patient-level separation.
* Images are analysed at 128 × 128 pixels.
* The prototype network (ProtoNet) is weak (internal AUROC 0.755 ± 0.069), and its validation AUROC fell after the prototype projection step in all 10 training runs. It should be read as a weak interpretable model, not a competitive classifier.
* BUS-BRA images contain calipers and text that were not labelled; BrEaST images are mark-free as distributed. Differences between the two external sets cannot be attributed to marks.
* Across-setting statistics are descriptive, because the settings share test images and model seeds.

## Citation

If you use this code or the results, please cite the archived release and the datasets listed in [DATA.md](DATA.md):

Ali M, Khan S, Akram R, Iftikhar MA. Counterfactual fragility as a misclassification signal in breast ultrasound classifiers: code and results (v1.0.0). Zenodo; 2026. https://doi.org/10.5281/zenodo.25411356

Machine-readable citation metadata is in `CITATION.cff`.

## Licence

Code: MIT licence (see `LICENSE`). Result tables and figures in `results/`: Creative Commons Attribution 4.0 International (see `results/LICENSE`). The datasets keep their own licences.

## Contact

Mehar Ali, Riphah Institute of Systems Engineering (RISE), Riphah International University, Islamabad, Pakistan. alimehron@gmail.com
