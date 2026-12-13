# Chapter 8. Public datasets

Everything in this repository runs on synthetic phantoms first, so you can learn without downloading anything. When you move to real data, start with a small, clean, well-documented dataset, then scale up.

> Access terms change. Always read the current licence and data-use agreement on the dataset's own page before downloading, and respect any restriction on commercial use or redistribution.

## 8.1 Good first datasets

| Dataset | Modality | Task | Size | Why start here |
|---------|----------|------|------|----------------|
| **Medical Segmentation Decathlon (MSD)** Task09 Spleen | CT | spleen segmentation | 41 training volumes | small, NIfTI, used in MONAI tutorials |
| MSD Task04 Hippocampus | MRI (T1) | hippocampus segmentation | 260 small crops | trains in minutes |
| MSD Task01 BrainTumour | MRI (4 sequences) | glioma sub-regions | 484 cases | BraTS-like, multi-channel |
| MSD other tasks (liver, lung, pancreas, prostate, heart, colon, hepatic vessels) | CT / MRI | segmentation | 30 to 400 cases | one consistent format for ten problems |

MONAI can download MSD tasks directly (see `scripts/download_msd.py`):

```python
from monai.apps import DecathlonDataset
DecathlonDataset(root_dir="data", task="Task09_Spleen", section="training", download=True)
```

## 8.2 Brain MRI

| Dataset | Content | Notes |
|---------|---------|-------|
| **BraTS** (adult glioma and related challenges) | T1, T1Gd, T2, FLAIR + tumour labels | co-registered, skull-stripped, 1 mm isotropic; via Synapse |
| **BraTS-Africa / BraTS-SSA** | glioma MRI from sub-Saharan Africa | lower-field and lower-quality scans; important for studying domain shift |
| ISLES | stroke lesions (DWI, ADC, FLAIR) | acute and subacute ischaemic stroke |
| ATLAS v2 | T1 with chronic stroke lesions | lesion segmentation |
| MSSEG, MS lesion challenges | FLAIR and others with MS lesions | small-lesion segmentation |
| IXI | ~600 healthy subjects, T1/T2/PD/MRA/DTI | multiple scanners (1.5 T and 3 T) |
| OASIS | brain MRI across ageing and dementia | application required |
| ADNI | Alzheimer's disease cohort | application required |
| OpenNeuro | hundreds of BIDS datasets | check each dataset's licence |
| fastMRI | raw k-space (knee, brain, prostate) | reconstruction research |

## 8.3 CT

| Dataset | Content | Notes |
|---------|---------|-------|
| **TotalSegmentator** dataset | CT with 100+ anatomical structures | large, diverse; the model is also a strong pretrained tool |
| AMOS | abdominal CT and MRI, 15 organs | multi-modality organ segmentation |
| BTCV (Multi-Atlas Labeling Beyond the Cranial Vault) | abdominal CT, 13 organs | classic benchmark |
| LiTS | liver and liver tumour CT | |
| KiTS (2019, 2021, 2023) | kidney, tumour, cyst CT | |
| LIDC-IDRI | chest CT with lung nodule annotations by four radiologists | on The Cancer Imaging Archive (TCIA) |
| RSNA Intracranial Hemorrhage Detection | head CT slices with haemorrhage subtypes | classification; hosted on Kaggle |
| CQ500 | head CT with radiologist reads | external test set for haemorrhage and fractures |
| RSNA Pulmonary Embolism, RSNA abdominal trauma | CT classification | Kaggle competitions |

## 8.4 Archives and portals

- **The Cancer Imaging Archive (TCIA)**: hundreds of DICOM collections, many with segmentations and clinical data. Uses the NBIA Data Retriever for downloads.
- **grand-challenge.org**: hosts many challenges with data, leaderboards and evaluation code.
- **Synapse**: hosts BraTS and other MICCAI challenges.
- **Zenodo** and **Hugging Face Datasets**: increasingly used for smaller datasets and preprocessed versions.
- **OpenNeuro**: neuroimaging datasets in BIDS format.
- **UK Biobank**: very large population imaging study; application and fees required.

## 8.5 Reading a dataset paper before you train

Questions to answer for every dataset:

1. **Who are the patients?** Country, hospital type, age range, disease prevalence. Is it a screening, emergency or specialist population?
2. **How were images acquired?** Scanners, field strengths, contrast phases, slice thickness, number of sites.
3. **How were labels made?** By whom (students, residents, specialists), how many raters per case, which tool, what protocol, any consensus step? Inter-rater agreement sets a ceiling on achievable performance.
4. **How were the splits made?** Is the official test set from a different site? Are there multiple scans per patient?
5. **What preprocessing was already applied?** Skull stripping, registration, resampling and defacing all change what your model sees.

Write the answers down in your project README. They are also the core of the "data" section of any paper you publish (see the reporting guidelines in Chapter 12).

## 8.6 Making your own dataset

If you collaborate with a hospital:

- get ethics approval and a data-sharing agreement first;
- de-identify at source (Chapter 5.6);
- convert to NIfTI with a documented script, keeping a table mapping anonymous IDs to series descriptions and acquisition parameters;
- annotate with ITK-SNAP, 3D Slicer or MONAI Label, using a written labelling protocol;
- have a subset labelled twice to measure inter-rater agreement.

## 8.7 This repository's real sample scans

`medimg.sample_data` gives you a handful of real scans in seconds, without registration: head CT, chest CT, abdominal CT with organ labels, a healthy volunteer's T1, T2 and PD, a chronic stroke patient's T1, T2 and FLAIR, a post-gadolinium T1, a raw T1 and two BraTS gliomas with tumour labels.

```bash
python scripts/download_sample_data.py --list
```

They are ideal for practising loading, display, windowing and preprocessing on real data. Check each scan's licence before reuse.

## 8.8 This repository's synthetic data

```bash
python scripts/make_synthetic_dataset.py --task brain_tumour --n 40 --out data/synthetic_brain
python scripts/make_synthetic_dataset.py --task ct_organs --n 30 --out data/synthetic_ct
```

These write MSD-style folders (`imagesTr`, `labelsTr`, `dataset.json`). Every notebook and training script accepts them, and the same code then works unchanged on MSD or BraTS data.

Next: [Chapter 9. Deep learning tasks and architectures](09_tasks_and_architectures.md)
