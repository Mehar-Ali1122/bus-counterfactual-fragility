# Manuscript figures

Figures 1 to 8 of the manuscript as 600 dpi PNG and vector PDF. Figures 3 and 5 to 8 are redrawn at print width from the released result tables; they show the same values as the notebook figures in `results/`. Equation and section numbers in the captions refer to the manuscript.

To rebuild them (Python with numpy, pandas, matplotlib and pillow), from the repository root:

```
python figures/source/make_result_figures.py . figures                                   # Figs 3, 5, 6, 7, 8
python figures/source/architecture/make_architecture_blocks.py                          # Fig 1 (written next to the script)
python figures/source/methodology/make_methodology_figure.py results/internal/tables/exp5_per_image.csv   # Fig 2
```

The two diagram scripts check the text layout (font size at least 6 pt, no overlaps, nothing outside the canvas) before saving. The image tiles in `source/*/assets/` are crops of one BreastMNIST test image (derived from BUSI, CC BY 4.0) and of its counterfactual edit map.

## Fig. 1

![Fig. 1](Fig1.png)

Fig. 1. Overview of the study. Data audit: BreastMNIST (780 BUSI images, 128 × 128 pixels) was screened for near-duplicates (Pearson r ≥ 0.98 between 64 × 64 thumbnails; 102 pairs), label-conflicting duplicate groups were removed (7 images), annotation marks were labelled manually by two raters (Cohen's κ = 0.983 on a random 20% subset), and a stratified group split kept near-duplicates together (training 541, validation 78, test 154). Classifiers: ResNet-18, ViT-Tiny/16 (12 encoder blocks) and a ProtoPNet-style network (ResNet-18 layers 1 to 3, 1 × 1 add-on convolutions, 2 × 10 prototypes, log-similarity of the minimum prototype distance, last layer) were each trained with five seeds; each outputs a malignancy logit s(x) and an embedding e(x), and the decision threshold was set by the Youden index on the validation set. Counterfactual search: a query image is encoded by a convolutional VAE (64-dimensional latent code z₀). NSGA-II (population 56, 35 generations) minimises the validity hinge f₁, the pixel L1 distance f₂ and the latent kNN distance to target-class training codes f₃ (Eq. (7)). K = 3 diverse valid solutions from the first front are decoded as x_cf = clip(x + D(z) − D(z₀)) (Eq. (5)). Error detection: on the de-duplicated test set under four conditions, flip cost and dispersion are compared with five baselines and added to a cross-fitted logistic-regression combination. External test: the frozen models and thresholds are applied without retraining to BUS-BRA (1,875 images) and BrEaST (256 images). The input and output images are a BreastMNIST test image (BUSI, CC BY 4.0) and its NSGA-II edit map for the CNN.

*Source:* drawn by `source/architecture/make_architecture_blocks.py`.

## Fig. 2

![Fig. 2](Fig2.png)

Fig. 2. The method as a sequence of steps. Step 1: the classifier scores the test image x and gives the decision d and the target t = 1 − d. Step 2: the VAE encoder gives the latent mean z₀. Step 3: NSGA-II starts from N = 56 candidates z₀ + 0.5ε with ε ~ N(0, I); in each of 35 generations it applies binary tournament selection on non-domination rank and crowding distance, uniform crossover (probability 0.5 per coordinate) and Gaussian mutation (probability 2/64 per coordinate, SD 0.25), evaluates the three objectives of Eq. (7), whose validity term uses the same classifier through Eq. (6), and keeps the best N of the 2N parents and offspring. Step 4: from the valid solutions of the first front, K = 3 are selected (smallest f₂ first, then farthest-point sampling in the latent space) and decoded with Eq. (5); the objective-space plot is a schematic. Step 5: flip cost (Eq. (9)) is the smallest f₂ among valid solutions, and dispersion (Eq. (10)) compares the masks of the 10% largest absolute edits of the K counterfactuals by IoU. Step 6: the two signals are added to the five baselines, and the two logistic-regression combiners (standardised inputs, balanced class weights) are evaluated out of fold by 10 repeats of stratified 5-fold cross-fitting (Eq. (16)). The signal matrix shows the real standardised scores of the 154 de-duplicated test images for ResNet-18, seed 0, clean condition, with rows sorted by the error label e (18 errors). Final step: the AUROCs (Eq. (14)) give ΔAUROC with a paired bootstrap 95% CI (1,000 resamples drawn separately from errors and correct predictions), and H1 and H2 are tested as described in Section 2.5 (Eq. (17)); for BUS-BRA, folds and resamples keep each patient's images together. The images come from a BreastMNIST test image (BUSI, CC BY 4.0) for the CNN; the stacked copies only indicate K = 3.

*Source:* drawn by `source/methodology/make_methodology_figure.py` (signal matrix read from `results/internal/tables/exp5_per_image.csv`).

## Fig. 3

![Fig. 3](Fig3.png)

Fig. 3. Classification and counterfactual quality. (a) Test AUROC (mean ± SD over five seeds) on the official and the de-duplicated split. (b) Share of queries for which at least one valid counterfactual was found (60 queries per seed, 3 seeds). (c) Latent plausibility of valid counterfactuals (relative kNN distance in the VAE latent space; lower is more realistic); points are means and error bars 95% confidence intervals of the mean.

*Source:* drawn by `source/make_result_figures.py` from `exp1_summary.csv`, `exp3_cf_summary.csv` and `exp3_cf_per_query.csv`.

## Fig. 4

![Fig. 4](Fig4.png)

Fig. 4. Counterfactuals for the CNN on four de-duplicated test images (BreastMNIST, BUSI, CC BY 4.0). For each query, the counterfactual of each method and the absolute edit map are shown; edit maps share one colour scale per row. "Flipped" indicates a valid counterfactual. Images are shown without contrast or gamma adjustment.

*Source:* copy of `results/internal/figures/cf_examples.png` and `.pdf`, written by the internal notebook.

## Fig. 5

![Fig. 5](Fig5.png)

Fig. 5. Internal error-detection AUROC (mean ± SD over three seeds) for selected detectors under the four test conditions: (a) ResNet-18, (b) ViT-Tiny, (c) ProtoNet. Open and filled squares are the combined detectors without and with the counterfactual signals. The speckle, blur and low-contrast images are synthetic corruptions that are part of the experimental design. The dotted line marks chance (0.5).

*Source:* drawn by `source/make_result_figures.py` from `exp5_detection_summary.csv`.

## Fig. 6

![Fig. 6](Fig6.png)

Fig. 6. Test of H2 in the 36 internal settings. Each point is one setting (colour: model; shape: condition); the horizontal axis is the error-detection AUROC of the margin and the vertical axis the cross-fitted ΔAUROC from adding flip cost and dispersion to the combined base, with its paired bootstrap 95% CI. H2 predicts a negative correlation; the observed Spearman ρ was +0.302.

*Source:* drawn by `source/make_result_figures.py` from `exp5_delta_per_setting.csv`.

## Fig. 7

![Fig. 7](Fig7.png)

Fig. 7. Error-detection AUROC (mean ± SD over three seeds) on the internal clean test set (scored with the retrained VAE) and on the two external sets with frozen models: (a) ResNet-18, (b) ViT-Tiny, (c) ProtoNet. Open and filled squares are the combined detectors without and with the counterfactual signals. The dotted line marks chance (0.5).

*Source:* drawn by `source/make_result_figures.py` from `ext_detection_summary.csv`.

## Fig. 8

![Fig. 8](Fig8.png)

Fig. 8. Test of H2 in the 18 external settings (colour: model; shape: test set), with paired bootstrap 95% CIs of ΔAUROC. Grey points are the 36 internal settings of Fig. 6. The observed Spearman ρ was +0.333.

*Source:* drawn by `source/make_result_figures.py` from `ext_delta_per_setting.csv` and `exp5_delta_per_setting.csv`.
