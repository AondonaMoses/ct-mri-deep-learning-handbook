# Chapter 7. Preprocessing CT and MRI

Preprocessing turns heterogeneous scans into consistent network inputs. Good preprocessing is often worth more than a better architecture. The rule is simple: **every step you apply in training must be applied identically at inference**, so write it as one function and reuse it.

## 7.1 A standard pipeline

| Step | CT | MRI |
|------|----|-----|
| 1. Load and select the right series | yes | yes (and the right sequences) |
| 2. Convert to HU / keep raw intensities | HU via rescale | raw |
| 3. Reorient to a canonical order (RAS) | yes | yes |
| 4. Co-register sequences (multi-channel input) | rarely | usually |
| 5. Bias-field correction | no | N4 |
| 6. Skull stripping / body masking | optional | common for brain |
| 7. Resample to a target spacing | yes | yes |
| 8. Crop to the foreground | yes | yes |
| 9. Intensity normalisation | fixed HU clip + scale | per-scan z-score or percentile scale |
| 10. Patch extraction and augmentation (on the fly) | yes | yes |

## 7.2 Intensity: the key difference between CT and MRI

![Histograms](../figures/17_intensity_histograms.png)

*Figure 7.1. (a) In a real chest CT, tissue peaks sit at fixed HU. (b) Two real T1 scans from different scanners store very different raw numbers. (c) Per-scan z-scoring inside a head mask brings them onto a common scale.*

**CT**

```python
from medimg.preprocessing import scale_ct
x = scale_ct(hu, lo=-1000, hi=1000)       # clip, then map to [0, 1]
```

Choose the clip range for the task: [-1000, 1000] is a reasonable default; organ segmentation can use the 0.5th to 99.5th percentiles of foreground HU over the training set (nnU-Net's approach), followed by z-scoring with the dataset mean and standard deviation. Lung tasks need to keep -1000 to -500; bone tasks need values above 1000.

**MRI**

```python
from medimg.preprocessing import foreground_mask, zscore, percentile_scale
mask = foreground_mask(t1)
x = zscore(t1, mask) * mask               # statistics from inside the head only
x2 = percentile_scale(t1, 0.5, 99.5, mask)
```

Normalise each sequence of each scan independently. Computing statistics over the whole image, background included, makes the result depend on the field of view.

## 7.3 Bias-field correction

Coil sensitivity makes MRI intensity drift smoothly across the image. **N4** (Tustison et al., 2010) estimates and removes this field. It is standard for brain MRI and is available in SimpleITK and ANTs.

![MRI preprocessing](../figures/16_mri_preprocessing.png)

*Figure 7.2. A real raw T1 scan (OpenNeuro ds000031), the N4 estimate, the corrected image, z-scoring in the foreground and cropping. Bottom: histograms inside the head become narrower and more consistent.*

```python
from medimg.preprocessing import n4_bias_correction
corrected, field = n4_bias_correction(t1, mask)
```

## 7.4 Skull stripping and masking

For brain tasks, removing the skull and scalp reduces irrelevant variation. Modern learning-based tools are robust across sequences and scanners: **HD-BET** and **SynthStrip** (FreeSurfer). Classic options include FSL BET. For body CT, a body mask from thresholding (`hu > -500`, largest connected component) removes the table and air.

Keep masks: they are also useful for normalisation statistics and for restricting metrics.

## 7.5 Resampling and cropping

See Chapter 6.7 for resampling rules. After resampling, crop to the bounding box of the foreground (plus a margin) to save memory:

```python
from medimg.preprocessing import crop_to_foreground, crop_or_pad
cropped, box = crop_to_foreground(volume, mask, margin=8)
fixed = crop_or_pad(cropped, (128, 128, 128))
```

Store `box` so predictions can be placed back into the original volume.

## 7.6 Multi-sequence and multi-phase inputs

When a network takes several MRI sequences (T1, T1Gd, T2, FLAIR) or CT phases as channels, they must be **co-registered** and resampled onto the same grid. Check alignment visually by overlaying one channel on another. Decide in advance how to handle cases with a missing sequence (exclude, synthesise or train with channel dropout).

## 7.7 Augmentation

Augmentation creates plausible variations of the training data so the model generalises.

![Augmentation](../figures/23_augmentation.png)

*Figure 7.3. Common augmentations on one real FLAIR slice with a glioma.*

| Spatial (apply to image **and** label) | Intensity (image only) |
|-----------------------------------------|------------------------|
| flips (left-right is usually safe for brain and body) | brightness, contrast, gamma |
| small rotations and scaling | Gaussian noise, blur |
| elastic deformation | simulated bias field (MRI) |
| random crops / patches | simulated low resolution |

Think about whether an augmentation is anatomically plausible for your task. A left-right flip is fine for most segmentation tasks, but wrong if the label is side-specific (for example "left kidney" vs "right kidney") unless you also swap those labels.

Mature augmentation libraries: **MONAI transforms**, **TorchIO** (includes MRI-specific artifacts such as motion, ghosting and bias field) and **batchgenerators** (used by nnU-Net). `medimg.data` includes small, readable versions.

## 7.8 Caching

Preprocessing 3D volumes is slow. Run deterministic steps once (reorient, resample, crop, normalise) and cache the results as `.npy` or NIfTI, keeping the affine and crop boxes. Apply random augmentation on the fly in the data loader.

## 7.9 Quality control

Before training, look at your data:

- Montages of random cases with labels overlaid (`medimg.visualization.show_orthogonal`, `montage`).
- Histograms of intensities per scanner or site.
- Tables of spacing, shape and orientation codes for every case; outliers often reveal conversion bugs.
- Label value counts per case (a missing label or an unexpected value is a red flag).

## 7.10 Key points

1. CT: fixed HU clipping. MRI: per-scan normalisation inside a mask, after N4.
2. Resample to a common spacing; labels with nearest-neighbour interpolation.
3. Spatial augmentations must transform labels identically.
4. Write preprocessing once and use it for training and inference.

Hands-on: [notebooks/07_preprocessing_pipeline.ipynb](../notebooks/07_preprocessing_pipeline.ipynb)

Next: [Chapter 8. Public datasets](08_datasets.md)
