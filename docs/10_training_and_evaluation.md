# Chapter 10. Training and evaluating models

## 10.1 Split by patient, not by image

![Data leakage](../figures/22_data_leakage.png)

*Figure 10.1. Splitting slices at random puts neighbouring slices of the same patient in both training and test sets.*

The most damaging mistake in medical imaging studies is **data leakage**: information about test patients reaching the training set. Common forms:

- slices from one scan split across train and test;
- several scans of the same patient (follow-ups, different sequences or reconstructions) split across train and test;
- preprocessing statistics (normalisation constants, feature selection) computed on the whole dataset;
- choosing hyperparameters or the "best epoch" on the test set.

Rules:

1. Split by **patient ID** (`medimg.data.patient_level_split`). If patients come from several hospitals, also report results on a **held-out site**.
2. Use train / validation / test, or k-fold cross-validation on train+validation with an untouched test set.
3. Look at the test set **once**, at the end.

## 10.2 A training recipe that works

| Setting | Segmentation (3D) | Classification (2D) |
|---------|-------------------|---------------------|
| Optimiser | SGD with Nesterov momentum 0.99 (nnU-Net) or AdamW | AdamW |
| Learning rate | 1e-2 (SGD) or 1e-3 to 3e-4 (AdamW), polynomial or cosine decay | 1e-3 from scratch, 1e-4 or lower when fine-tuning |
| Batch | 2 patches of 128^3 or similar | 32 to 128 slices |
| Normalisation | instance norm | batch norm |
| Loss | Dice + cross-entropy | cross-entropy |
| Augmentation | spatial + intensity, on the fly | flips, small rotations, intensity |
| Epochs | often 1000 x 250 iterations for nnU-Net; far fewer for small experiments | until validation plateaus |
| Precision | mixed precision (`torch.autocast`) | mixed precision |

Practical tips:

- **Overfit one batch first.** If the model cannot reach near-perfect Dice on two training cases, there is a bug (often orientation or label values).
- **Fix all seeds** and log the exact data split, configuration and code version.
- **Monitor validation Dice, not only loss.**
- **Save the best and the last checkpoint.**
- On a cluster, run independent folds or configurations as separate jobs (see `slurm/`).

## 10.3 Segmentation metrics

![Metrics](../figures/21_segmentation_metrics.png)

*Figure 10.2. (a) Dice and HD95 for a shifted prediction of a real tumour label. (b) A fixed boundary error costs more Dice on small objects. (c) A small false-positive blob barely changes Dice but dominates HD95.*

| Metric | Measures | Range | Notes |
|--------|----------|-------|-------|
| **Dice similarity coefficient** | volume overlap, `2|A and B| / (|A| + |B|)` | 0 to 1 | the default; unstable for small structures |
| IoU (Jaccard) | overlap, `|A and B| / |A or B|` | 0 to 1 | monotonically related to Dice |
| **HD95** | 95th percentile of boundary distances, in mm | 0 to infinity | sensitive to outliers and stray blobs; needs spacing |
| Average surface distance | mean boundary distance | mm | |
| Normalised surface Dice | boundary agreement within a tolerance | 0 to 1 | good for organs with known inter-rater tolerance |
| Volume difference | absolute or relative | ml | clinically intuitive |
| Lesion-wise detection | lesion-level sensitivity / false positives | | essential for multiple small lesions (metastases, MS) |

Rules:

- Compute surface metrics with the **voxel spacing** (`medimg.metrics.hausdorff95(pred, gt, spacing)`).
- Decide in advance how to score empty cases (no lesion in truth or prediction): Dice is undefined there. BraTS and other challenges publish their conventions.
- Report **per-structure** results, the **distribution** (median, IQR, box plots), not only the mean.
- Combine an overlap metric with a boundary metric. *Metrics Reloaded* (Maier-Hein et al., 2024) gives a structured way to choose.

**BraTS regions.** Brain-tumour results are reported on nested regions: whole tumour (all labels), tumour core (necrosis + enhancing) and enhancing tumour (`medimg.metrics.brats_regions`).

## 10.4 Classification metrics

- **AUROC**: threshold-free ranking quality.
- **Sensitivity (recall) and specificity** at a clinically chosen operating point; for screening, high sensitivity usually matters most.
- **AUPRC** for rare conditions, where AUROC can look good even with many false positives.
- **Calibration**: does a predicted probability of 0.8 mean 80 % are positive? Measure with reliability diagrams and expected calibration error (`medimg.metrics.expected_calibration_error`).
- Always give **confidence intervals**, for example by bootstrapping over patients.

## 10.5 Error analysis

Numbers alone hide problems. After every evaluation:

1. Sort cases by score and look at the worst ten.
2. Stratify results by site, scanner, field strength, sex, age group and lesion size.
3. Overlay predictions on images in a viewer (ITK-SNAP, 3D Slicer) to check orientation and boundary quality.
4. Ask a clinician whether the errors would matter clinically.

## 10.6 Inference and post-processing

- Use the **same preprocessing** as training.
- **Sliding-window inference** for volumes larger than the training patch (`monai.inferers.sliding_window_inference`).
- **Test-time augmentation**: average predictions over flipped copies (`medimg.training.predict_tta_flip`).
- **Post-processing**: keep the largest connected component for single organs, remove tiny components below a volume threshold for lesions. Validate that each step helps on the validation set.
- **Undo** cropping and resampling, then save with the original affine.

## 10.7 Key points

1. Split by patient; keep the test set untouched.
2. Dice + cross-entropy, instance norm, patch-based training and foreground oversampling are reliable defaults.
3. Report overlap and boundary metrics, per structure, with distributions and confidence intervals.
4. Look at failures, stratified by site and scanner.

Hands-on: [notebooks/08_train_2d_classifier.ipynb](../notebooks/08_train_2d_classifier.ipynb), [notebooks/09_train_3d_segmentation.ipynb](../notebooks/09_train_3d_segmentation.ipynb), [notebooks/11_evaluation_and_error_analysis.ipynb](../notebooks/11_evaluation_and_error_analysis.ipynb)

Next: [Chapter 11. Transfer learning, fine-tuning and foundation models](11_finetuning_and_foundation_models.md)
