# Exercises

Each notebook ends with short exercises. This page collects larger exercises that combine several chapters. Hints are given; full solutions are left to you, because working through the bugs is where most of the learning happens.

## Level 1: understanding the images

1. **HU detective.** Generate a CT phantom with `make_ct_phantom` and, without using the tissue map, write a function that labels air, lung, fat, soft tissue and bone from HU alone. Measure its accuracy against the tissue map.
   *Hint: Chapter 2.3; thresholds plus a connected-component step for lung.*

2. **Design a sequence.** Using `mri_signal`, find TR and TE values that make oedema and CSF have the same intensity. Then design an inversion-recovery sequence that nulls white matter instead of CSF.
   *Hint: `flair_null_ti(t1, tr)` works for any tissue.*

3. **Spot the sequence.** Simulate all seven sequences for five different phantoms, shuffle them, and classify them with a rule set and then with a small CNN. Which sequences get confused?
   *Hint: Chapter 4.3, Notebook 04.*

## Level 2: handling the data

4. **Broken DICOM.** Write a DICOM series, then break it: delete one slice, duplicate another, and change `RescaleIntercept` in a third. Write a validator that detects all three problems.
   *Hint: check the spacing between consecutive `ImagePositionPatient` values.*

5. **Round trip.** Load a volume, reorient it to `LPS`, resample to 2 mm, crop it, run a dummy "prediction" (a threshold), and write the prediction back in the **original** grid. Verify voxel-perfect alignment with the original label in a viewer (ITK-SNAP or 3D Slicer).
   *Hint: store the crop box and the affines; Chapters 6.4 and 7.5.*

6. **Two scanners.** Create the same phantom under two scanners (different intensity scaling and bias). Show that a fixed threshold that works on scanner A fails on scanner B, and that your preprocessing pipeline fixes it.

## Level 3: models

7. **Leakage experiment.** In Notebook 08, compare a random slice-level split with a patient-level split, repeating each five times with different seeds. Report the mean and spread of test AUROC. Explain the difference in one paragraph.

8. **CT organ segmentation.** Train `scripts/train_segmentation.py` with `configs/ct_organs_synthetic.yaml`. Which organ is hardest, and why? Look at the HU values of spleen and liver in Chapter 2.

9. **Low-field robustness.** Train a source model with and without low-field-style augmentation (blur and added Rician noise). Evaluate both on `data/synthetic_brain_lowfield`. Then fine-tune each with 1, 2 and 4 target cases and plot Dice against the number of labelled cases.

10. **Report it.** Write a one-page report of exercise 9 following the CLAIM checklist (Chapter 12.4): data, splits, preprocessing, model, metrics with confidence intervals, failure analysis and limitations.

## Level 4: real data

11. Download MSD Task04 Hippocampus (small) and train both this repository's 3D U-Net and nnU-Net. Compare Dice and HD95 per structure.

12. Apply your brain-tumour model to a few BraTS cases (after registering for access). Inspect the worst cases with a clinician or with the reading rules in Chapter 4.
