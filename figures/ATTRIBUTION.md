# Figure sources and licences

Figures that contain real scans inherit the licence of the scan they were made from. All other figures (diagrams, plots and schematics) are released under CC BY 4.0 with the rest of the text.

The scans are downloaded by `medimg.sample_data` (see `python scripts/download_sample_data.py --list`).

| Figure | Real scan(s) used | Licence of the scan |
|--------|-------------------|---------------------|
| 01_anatomical_planes | volunteer T1 (Chris Rorden, McCausland Center for Brain Imaging) | CC BY-NC 4.0 |
| 03_ct_sinogram_reconstruction | chest CT (3D Slicer CTA-cardio sample, Steve Pieper) | 3D Slicer sample data |
| 05_ct_windowing | chest CT (as above) | 3D Slicer sample data |
| 06_ct_organ_labels | abdominal CT and organ labels (NiiVue demo images) | BSD-2-Clause |
| 08_mri_contrasts | volunteer T1, T2, PD (CC BY-NC 4.0); chronic stroke T1, T2, FLAIR (C-STAR, MIT); contrast-enhanced T1 (figshare 7472168); BraTS 2015 T1c (CC BY-NC-SA 3.0) | mixed, most restrictive CC BY-NC-SA 3.0 |
| 09_mri_kspace | volunteer T2 | CC BY-NC 4.0 |
| 10_mri_artifacts | volunteer T1 (artifacts simulated) | CC BY-NC 4.0 |
| 11_ct_artifacts | chest CT (3D Slicer sample); head CT with electrodes (Seg3DData, University of Utah, MIT) | 3D Slicer sample data; MIT |
| 12_voxel_spacing | volunteer T1 and PD | CC BY-NC 4.0 |
| 14_orientation_pitfall | BraTS 2015 FLAIR, via DeepMedic | CC BY-NC-SA 3.0 |
| 16_mri_preprocessing | raw T1, OpenNeuro ds000031 (MyConnectome), via the pydeface repository | MIT |
| 17_intensity_histograms | chest CT; volunteer T1; raw T1 ds000031 | mixed, most restrictive CC BY-NC 4.0 |
| 18_dl_tasks | BraTS 2015 FLAIR and labels; volunteer T1 and T2 | mixed, most restrictive CC BY-NC-SA 3.0 |
| 21_segmentation_metrics | BraTS 2015 FLAIR and labels (panel a) | CC BY-NC-SA 3.0 |
| 23_augmentation | BraTS 2015 FLAIR | CC BY-NC-SA 3.0 |
| 25_ct_vs_mri_card | head CT (Philips, via NiiVue demo images); volunteer T1 | BSD-2-Clause; CC BY-NC 4.0 |
| 26_blood_on_ct_over_time | head CT (Philips, via NiiVue demo images), haemorrhage simulated | BSD-2-Clause |
| 28_sequence_cheatsheet | volunteer T1, T2, PD; stroke FLAIR; BraTS 2015 T1c | mixed, most restrictive CC BY-NC-SA 3.0 |
| 29_t2_vs_flair | chronic stroke T2 and FLAIR (C-STAR) | MIT |
| 30_dwi_adc_stroke | diffusion b = 0 scan (NiiVue demo images), lesions and diffusion weighting simulated | BSD-2-Clause |

## Required citations

- BraTS: Menze B. H. et al. (2015) The multimodal brain tumor image segmentation benchmark (BRATS). IEEE Transactions on Medical Imaging, 34(10), 1993-2024. Example cases as modified and redistributed by K. Kamnitsas with DeepMedic (https://github.com/deepmedic/deepmedic).
- Volunteer scans: Chris Rorden, McCausland Center for Brain Imaging, University of South Carolina, distributed with NiiVue demo images (https://github.com/niivue/niivue-demo-images).
- Chronic stroke scans: Center for the Study of Aphasia Recovery (C-STAR), NIH P50 DC014664, distributed in https://github.com/neurolabusc/VolumeRenderingData.
- Head CT with electrodes: Seg3DData, Scientific Computing and Imaging Institute, University of Utah (https://github.com/CIBC-Internal/Seg3DData).
- OpenNeuro ds000031 (MyConnectome): Poldrack R. A. et al. (2015) Long-term neural and physiological phenotyping of a single human. Nature Communications, 6, 8885.

## Non-commercial use

Several figures contain scans licensed for non-commercial use only (CC BY-NC 4.0 and CC BY-NC-SA 3.0). The handbook is an educational, non-commercial resource. If you reuse these figures commercially, regenerate them from scans with permissive licences: `scripts/make_figures.py` and `scripts/make_infographics.py` read every scan through `medimg.sample_data`, so swapping a source is a one-line change.
