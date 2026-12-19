# Data access

This repository contains no ultrasound images. All three datasets are public and are downloaded from their official sources by the notebooks. Some figures in `results/` show a small number of example images from these datasets, with the sources given below.

## Internal data: BreastMNIST (derived from BUSI)

* **What is used:** BreastMNIST from MedMNIST v2, 128 × 128 version (MedMNIST+), 780 images, official split 546 / 78 / 156. Task: malignant (positive class) versus normal plus benign.
* **How to obtain:** installed and downloaded automatically by the `medmnist` Python package (`BreastMNIST(split=..., size=128, download=True)`). Project page: https://medmnist.com/
* **Licence:** CC BY 4.0, as stated by MedMNIST. Check the MedMNIST page for the current terms.
* **Cite:**
  * Yang J, Shi R, Wei D, Liu Z, Zhao L, Ke B, Pfister H, Ni B. MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data* 10, 41 (2023). https://doi.org/10.1038/s41597-022-01721-8
  * Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images. *Data in Brief* 28, 104863 (2020). https://doi.org/10.1016/j.dib.2019.104863
  * Pawłowska A, et al. Letter to the Editor. Re: "Dataset of breast ultrasound images by W. Al-Dhabyani, M. Gomaa, H. Khaled & A. Fahmy, Data in Brief, 2020, 28, 104863". *Data in Brief* 48, 109247 (2023). https://doi.org/10.1016/j.dib.2023.109247 (reports duplicates and other issues in BUSI)

## External test set 1: BUS-BRA

* **What is used:** all 1,875 images from 1,064 patients (benign or malignant, biopsy-confirmed tumour cases per the dataset paper); four scanner models.
* **How to obtain:** Zenodo record https://doi.org/10.5281/zenodo.8231412 (file `BUSBRA.zip`). The external-validation notebook downloads it and checks the MD5 against the published value (`1f8b2be6476d58fc97bfb5e5a1ea9bab`).
* **Licence:** CC BY 4.0 (Zenodo record).
* **Cite:** Gómez-Flores W, Gregorio-Calas MJ, Coelho de Albuquerque Pereira W. BUS-BRA: a breast ultrasound dataset for assessing computer-aided diagnosis systems. *Medical Physics* 51(4), 3110–3123 (2024). https://doi.org/10.1002/mp.16812

## External test set 2: BrEaST (Breast-Lesions-USG)

* **What is used:** all 256 images from 256 patients (154 benign, 98 malignant, 4 normal; normal and benign are merged as the negative class).
* **How to obtain:** The Cancer Imaging Archive, collection Breast-Lesions-USG, https://doi.org/10.7937/9wkk-q141. The notebook downloads the image archive and the clinical spreadsheet released on 15 Dec 2023; observed MD5 checksums are in `results/external/tables/ext_provenance.csv` (no checksum is published by the source).
* **Licence:** CC BY 4.0 (TCIA collection page).
* **Cite:**
  * Pawłowska A, Ćwierz-Pieńkowska A, Domalik A, Jaguś D, Kasprzak P, Matkowski R, Fura Ł, Nowicki A, Żołek N. Curated benchmark dataset for ultrasound based breast lesion analysis. *Scientific Data* 11, 148 (2024). https://doi.org/10.1038/s41597-024-02984-z
  * The TCIA data citation given on the collection page (DOI above), and TCIA itself as requested by TCIA's data usage policy.

## Annotation-mark labels (released here)

`data/BUS_mark_labels.csv` holds one image-level label per BreastMNIST image (`marks`, `none` or `unsure`) from rater 1; `data/BUS_mark_labels_rater2.csv` holds the blinded 20% subset from rater 2; `data/BUS_mark_kappa.csv` holds the agreement. Columns: `idx` (position in the concatenated train, val and test arrays of BreastMNIST at 128 px), `md5` (fingerprint of the 8-bit image, used to check that the labels match the image), `label`, `rater`, `time`. Labels were given in a fixed random order (seed 2027) without the diagnosis being shown. "Marks" means calipers, measurement lines, text, arrows, body markers or region boxes burnt into the image. These files contain no image data and are released under CC BY 4.0 with the other results.
