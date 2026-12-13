# CT and MRI for Deep Learning: a handbook for non-clinicians

A complete, hands-on course for engineers, computer scientists, physicists and data scientists who want to work on **medical image analysis with deep learning** but have no medical training. It covers **CT and MRI only**, from how the scanners work to training, fine-tuning and evaluating 3D networks.

When you finish, you should be able to:

- explain how CT and MRI images are formed, what Hounsfield units and T1/T2/FLAIR/DWI mean, and how clinicians read them;
- load DICOM and NIfTI correctly, with the right orientation, spacing and intensity units;
- preprocess CT and MRI for deep learning, and avoid the classic silent bugs;
- train, fine-tune and evaluate classification and segmentation models, and report them honestly.

The figures are made from **real CT and MRI scans** (openly licensed samples: head, chest and abdominal CT, healthy-volunteer MRI, chronic stroke, glioma). The notebooks run **on a laptop CPU** with built-in synthetic phantoms where exact ground truth is needed, plus the real samples, and the same code then works unchanged on full public datasets (MSD, BraTS and others).

![Roadmap](figures/00_roadmap.png)

## Contents

| # | Chapter | Notebook |
|---|---------|----------|
| 1 | [Anatomy and orientation for non-clinicians](docs/01_anatomy_and_orientation.md) | [01 First look at CT and MRI](notebooks/01_first_look_at_ct_and_mri.ipynb) |
| 2 | [How CT works: X-rays, reconstruction, Hounsfield units, windowing](docs/02_ct_physics.md) | [02 CT physics and HU](notebooks/02_ct_physics_and_hounsfield.ipynb) |
| 3 | [How MRI works: relaxation, sequences, k-space, diffusion](docs/03_mri_physics.md) | [03 MRI physics and sequences](notebooks/03_mri_physics_and_sequences.ipynb) |
| 4 | [Reading CT and MRI like a clinician](docs/04_reading_ct_and_mri.md) | [04 Reading CT and MRI](notebooks/04_reading_ct_and_mri.ipynb) |
| 5 | [Medical image file formats: DICOM, NIfTI and others](docs/05_file_formats.md) | [05 Loading DICOM and NIfTI](notebooks/05_loading_dicom_and_nifti.ipynb) |
| 6 | [Geometry: voxels, spacing, affines and orientation](docs/06_geometry_and_orientation.md) | [06 Geometry and resampling](notebooks/06_geometry_orientation_resampling.ipynb) |
| 7 | [Preprocessing CT and MRI](docs/07_preprocessing.md) | [07 Preprocessing pipeline](notebooks/07_preprocessing_pipeline.ipynb) |
| 8 | [Public datasets](docs/08_datasets.md) | [12 Real data with MONAI](notebooks/12_real_data_with_monai.ipynb) |
| 9 | [Deep learning tasks and architectures](docs/09_tasks_and_architectures.md) | [08 2D classifier](notebooks/08_train_2d_classifier.ipynb) |
| 10 | [Training and evaluating models](docs/10_training_and_evaluation.md) | [09 3D segmentation](notebooks/09_train_3d_segmentation.ipynb), [11 Evaluation](notebooks/11_evaluation_and_error_analysis.ipynb) |
| 11 | [Transfer learning, fine-tuning and foundation models](docs/11_finetuning_and_foundation_models.md) | [10 Fine-tuning and domain shift](notebooks/10_finetuning_and_domain_shift.ipynb) |
| 12 | [Pitfalls, ethics and reporting](docs/12_pitfalls_ethics_reporting.md) | |
| | [Glossary](docs/glossary.md) and [exercises](exercises/README.md) | |

Suggested path: read each chapter, then run its notebook. Chapters 1 to 4 need no programming; chapters 5 to 7 are about data handling; chapters 8 to 12 are about models.

## A taste of what is inside

| | |
|---|---|
| ![CT vs MRI](figures/25_ct_vs_mri_card.png) | ![MRI signal](figures/27_mri_signal_card.png) |
| ![Windowing](figures/05_ct_windowing.png) | ![MRI contrasts](figures/08_mri_contrasts.png) |
| ![Blood on CT](figures/26_blood_on_ct_over_time.png) | ![DWI and ADC](figures/30_dwi_adc_stroke.png) |

All figures are generated from code in this repository (`scripts/make_figures.py`, `scripts/make_infographics.py`), so you can change and regenerate any of them. Sources and licences of the scans in each figure are listed in [figures/ATTRIBUTION.md](figures/ATTRIBUTION.md).

## Quick start

```bash
git clone https://github.com/AondonaMoses/ct-mri-deep-learning-handbook.git
cd ct-mri-deep-learning-handbook
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
jupyter lab notebooks/
```

or with conda: `conda env create -f environment.yml && conda activate medimg`.

A GPU is optional. The notebooks are sized to run on a CPU in minutes; for real datasets a GPU with 8 GB or more is recommended.

### Command-line workflow

```bash
# 1. make a synthetic dataset (MSD / nnU-Net folder layout)
python scripts/make_synthetic_dataset.py --task brain_tumour --n 30 --out data/synthetic_brain

# 2. train a 3D U-Net
python scripts/train_segmentation.py --config configs/brain_tumour_synthetic.yaml

# 3. predict and evaluate
python scripts/predict.py --run runs/brain_synthetic --data data/synthetic_brain --out runs/brain_synthetic/predictions
python scripts/evaluate.py --pred runs/brain_synthetic/predictions --ref data/synthetic_brain/labelsTr --labels data/synthetic_brain/dataset.json

# 4. move to real data
python scripts/download_msd.py --task Task09_Spleen --root data
python scripts/train_segmentation.py --config configs/msd_spleen.yaml
```

Other tools: `scripts/dicom_to_nifti.py` (convert and summarise DICOM series), `slurm/` (cluster job template), `tests/` (`pytest`).

## Repository layout

```
docs/          twelve chapters, glossary
notebooks/     twelve executed notebooks (outputs included, so they render on GitHub)
figures/       all figures used in the chapters
src/medimg/    a small, readable library used everywhere
  io.py             DICOM and NIfTI reading and writing, DICOM series sorting
  geometry.py       affines, spacing, RAS/LPS, reorientation
  preprocessing.py  windowing, normalisation, N4, masks, resampling, cropping
  visualization.py  radiological-convention display, overlays, montages
  sample_data.py    download and load the real CT and MRI sample scans
  synthetic.py      CT and MRI phantoms, MRI signal equations, lesions, low-field simulation
  physics.py        Beer-Lambert, sinograms, FBP, Larmor, relaxation, k-space
  data.py           datasets, patch sampling, patient-level splits, augmentation
  models.py         2D/3D U-Net, small CNN, ImageNet ResNet adapted to grey-scale
  training.py       Dice + CE loss, training loops, whole-volume and TTA inference
  metrics.py        Dice, IoU, HD95, surface distance, volumes, AUROC, calibration
scripts/       sample-data download, data generation, training, prediction, evaluation, DICOM conversion, figures
configs/       YAML training configurations
slurm/         cluster job template
exercises/     exercises with hints
tests/         unit tests for the library
```

## Real scans and synthetic phantoms

**Real scans.** `medimg.sample_data` downloads a small set of openly redistributed scans from public GitHub repositories and caches them in `data/samples`:

| Key | What it is |
|-----|------------|
| `head_ct`, `head_ct_electrodes` | head CT; head CT with metal electrodes |
| `chest_ct`, `abdomen_ct` (+ `abdomen_ct_labels`) | contrast-enhanced chest CT; abdominal CT with 11 organ labels |
| `volunteer_t1`, `volunteer_t2`, `volunteer_pd` | one healthy volunteer, three MRI weightings |
| `stroke_t1`, `stroke_t2`, `stroke_flair` | one patient with a chronic stroke |
| `t1_gd`, `t1_raw`, `dwi_b0` | post-gadolinium T1, raw T1 for preprocessing, diffusion b = 0 |
| `brats_pat0001_*`, `brats_pat0003_*` | two BraTS gliomas: FLAIR, T1c, tumour labels, brain mask |

```bash
python scripts/download_sample_data.py --list     # descriptions and licences
python scripts/download_sample_data.py            # download everything (about 70 MB)
```

```python
from medimg import sample_data
ct, affine, spacing = sample_data.load("head_ct")   # HU array in RAS orientation
```

Licences differ between scans and some are **non-commercial** (see `figures/ATTRIBUTION.md`).

**Synthetic phantoms.** `medimg.synthetic` builds simple CT and MRI phantoms with realistic tissue properties (Hounsfield units; proton density, T1, T2 and diffusion fed through the MRI signal equations). They are not anatomically accurate, but you know the ground truth exactly, you can change one physical parameter and watch its effect (TR, TE, dose, field strength), and any number of labelled training cases can be generated in seconds. The training notebooks use them so that every pipeline runs end to end in minutes on a CPU. Once a pipeline works, point it at MSD or BraTS data (Chapter 8, Notebook 12).

Two figures contain simulated lesions on real anatomy, because no openly redistributable example was available: the haemorrhage ages in Figure 4.2 and the DWI/ADC lesions in Figure 4.5. Both are labelled as such.

## A note on clinical content

Chapter 4 explains how clinicians choose and read CT and MRI so that you can design meaningful tasks and talk with clinical collaborators. It is educational material, not medical training, and nothing in this repository is intended for diagnosis or patient care.

## Contributing

Issues and pull requests are welcome: corrections, clearer explanations, new notebooks (for example registration, detection or reconstruction) and translations. Please run `pytest` before submitting.

## Citation

If this handbook helps your work or teaching, please cite the repository (see `CITATION.cff`).

## Licence

Code is released under the MIT licence (`LICENSE`). Text and schematic figures are released under CC BY 4.0. Figures containing real scans keep the licence of those scans, listed in `figures/ATTRIBUTION.md`; several are non-commercial. Public datasets mentioned here have their own licences.
