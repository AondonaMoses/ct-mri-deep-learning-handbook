# Chapter 9. Deep learning tasks and architectures

## 9.1 Tasks

![Tasks](../figures/18_dl_tasks.png)

*Figure 9.1. The main deep learning tasks in medical imaging, shown on a real BraTS glioma and a healthy volunteer (degradations simulated).*

| Task | Output | Examples | Typical models |
|------|--------|----------|----------------|
| **Classification** | one label (or probability) per scan or slice | haemorrhage present, tumour grade, Alzheimer's vs control | ResNet, DenseNet, EfficientNet, ViT (2D or 3D) |
| **Detection** | boxes or points with scores | lung nodules, metastases, fractures | RetinaNet, Faster R-CNN, nnDetection |
| **Segmentation** | a class for every voxel | organs, tumours, lesions | U-Net, nnU-Net, Swin UNETR, MedNeXt |
| **Registration** | a spatial transform | aligning follow-up scans, atlas mapping | VoxelMorph, TransMorph |
| **Reconstruction** | an image from raw data | undersampled MRI, low-dose CT | unrolled networks, end-to-end VarNet |
| **Image-to-image** | a new image | denoising, super-resolution, MRI to synthetic CT, low-field to high-field | U-Net, GANs, diffusion models |
| **Regression / prognosis** | a number or a risk | brain age, survival | CNNs with clinical covariates |

Segmentation is the most common entry task because labels are rich (every voxel teaches the model something), metrics are standard and public datasets are plentiful.

## 9.2 2D, 2.5D or 3D?

![2D vs 3D](../figures/19_2d_25d_3d.png)

*Figure 9.2. How much of the volume the network sees at once.*

| Approach | Pros | Cons | Use when |
|----------|------|------|----------|
| **2D** (one slice) | low memory, large batches, ImageNet pretraining | no context across slices; inconsistent predictions between slices | very anisotropic data, classification of slices, limited GPU |
| **2.5D** (a few neighbouring slices as channels) | some 3D context, still 2D cost | limited context | thick-slice CT, quick baselines |
| **3D** (sub-volume patches) | full spatial context, consistent masks | memory hungry; small batches; less pretraining | isotropic data, segmentation of 3D structures |

nnU-Net trains 2D, 3D low-resolution and 3D full-resolution configurations and picks the best by cross-validation, which tells you the answer depends on the dataset.

Because whole volumes rarely fit in GPU memory, 3D models train on **random patches** (for example 128 x 128 x 128 voxels) and predict on full volumes with **sliding-window inference**: overlapping patches whose predictions are averaged, often with Gaussian weighting towards the patch centre.

**Foreground oversampling.** Tumours occupy well under 1 % of most volumes. Sampling patches uniformly means most patches contain no tumour. Force a fraction (nnU-Net uses one third) of patches to be centred on foreground voxels (`foreground_prob` in `medimg.data.VolumeDataset`).

## 9.3 The U-Net

![U-Net](../figures/20_unet.png)

*Figure 9.3. U-Net: an encoder that downsamples, a decoder that upsamples, and skip connections that carry fine detail across.*

The U-Net (Ronneberger et al., 2015; 3D version by Cicek et al., 2016) remains the default for segmentation:

- the **encoder** repeatedly applies convolutions and downsampling, learning increasingly abstract features with a growing receptive field;
- the **decoder** upsamples back to full resolution;
- **skip connections** concatenate encoder features into the decoder so boundaries stay sharp;
- a final 1 x 1 convolution gives one score per class per voxel, turned into probabilities with softmax.

Practical defaults that work well (from nnU-Net): instance normalisation (batches are tiny in 3D), leaky ReLU, 32 base filters doubling per level up to 320, deep supervision, and a loss combining Dice and cross-entropy.

`medimg.models.UNet` is a compact, readable implementation (2D or 3D) used in the notebooks.

## 9.4 Beyond the plain U-Net

| Family | Examples | Notes |
|--------|----------|-------|
| Self-configuring U-Net | **nnU-Net** | the strongest general baseline: plans preprocessing, architecture and training automatically. Always compare against it. |
| Residual / modern CNNs | ResEnc U-Net, MedNeXt, SegResNet | strong and efficient |
| Transformer hybrids | UNETR, Swin UNETR, TransUNet | global context; benefit from pretraining |
| State-space models | U-Mamba and variants | long-range context at lower cost |
| Promptable / foundation | SAM, MedSAM, SAM-Med3D, SegVol, TotalSegmentator | see Chapter 11 |

Recent large benchmarks have repeatedly found that a well-configured CNN U-Net (nnU-Net with residual encoders) matches or beats newer architectures. Invest in data, preprocessing and evaluation before chasing architectures.

## 9.5 Losses

| Loss | Formula idea | Use |
|------|--------------|-----|
| Cross-entropy | per-voxel log loss | stable gradients; dominated by background if classes are imbalanced |
| Soft Dice | 1 - Dice computed on probabilities | directly optimises overlap; robust to imbalance |
| **Dice + cross-entropy** | sum of both | the standard default (`medimg.training.DiceCELoss`) |
| Focal loss | down-weights easy voxels | detection, extreme imbalance |
| Tversky / focal Tversky | weighs false negatives vs false positives | small lesions where missing is worse than over-segmenting |
| Boundary / Hausdorff losses | penalise boundary distance | refinement |

For classification, cross-entropy (with class weights or balanced sampling for rare diseases) is the default.

## 9.6 Frameworks

- **PyTorch**: the base of almost all research code.
- **MONAI**: PyTorch-based medical imaging framework with transforms, networks, losses, metrics, sliding-window inference, a model zoo and MONAI Label for interactive annotation.
- **TorchIO**: medical data loading and augmentation, including MRI artifacts.
- **nnU-Net**: install with pip and train with three commands once your data is in its folder format.
- **SimpleITK / ITK**, **nibabel**, **pydicom**: I/O and classical image processing.

This repository uses plain PyTorch in its core code so you can read every line, and shows the MONAI equivalents in the notebooks.

Next: [Chapter 10. Training and evaluating models](10_training_and_evaluation.md)
