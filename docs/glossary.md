# Glossary

| Term | Meaning |
|------|---------|
| ADC | Apparent diffusion coefficient: computed MRI map of water diffusion, in mm2/s. Restricted diffusion is dark. |
| Affine | 4 x 4 matrix mapping voxel indices to world coordinates in mm. |
| Anisotropic | Voxel spacing differs between axes, e.g. 0.8 x 0.8 x 5 mm. |
| Axial / coronal / sagittal | The three standard planes: horizontal, frontal, side. |
| b-value | Strength of diffusion weighting in DWI, in s/mm2. |
| B0 | The main static magnetic field of an MRI scanner, in tesla. |
| Beam hardening | CT artifact from preferential absorption of low-energy photons. |
| Bias field | Smooth MRI intensity inhomogeneity from coil sensitivity. Corrected with N4. |
| BIDS | Brain Imaging Data Structure: folder and naming standard for neuroimaging. |
| BraTS | Brain Tumor Segmentation challenge and datasets. |
| Contrast agent | Injected substance that changes image intensity: iodine (CT), gadolinium (MRI). |
| CSF | Cerebrospinal fluid: the water-like fluid around and inside the brain. |
| DICOM | Hospital standard file format and network protocol for medical images. |
| Dice coefficient | Overlap metric `2|A and B| / (|A| + |B|)`, from 0 to 1. |
| Domain shift | Difference between training and deployment data distributions. |
| DWI | Diffusion-weighted imaging. |
| Echo time (TE) | Time between excitation and signal readout in MRI. |
| Enhancement | Increase in brightness after contrast injection. |
| FBP | Filtered back-projection, the classic CT reconstruction algorithm. |
| FLAIR | Fluid-attenuated inversion recovery: T2-weighted MRI with CSF nulled. |
| Foreground oversampling | Sampling training patches centred on labelled voxels more often. |
| Gadolinium (Gd) | MRI contrast agent that shortens T1. |
| HD95 | 95th percentile Hausdorff distance between two surfaces, in mm. |
| Hounsfield unit (HU) | CT intensity scale: water 0, air -1000. |
| Hyper- / hypo- / iso-dense | Brighter / darker / the same as surrounding tissue on CT. |
| Hyper- / hypo- / iso-intense | Brighter / darker / the same on MRI. |
| Inversion time (TI) | Delay after an inversion pulse, used to null a tissue (e.g. CSF in FLAIR). |
| Isotropic | Equal voxel spacing on all axes. |
| k-space | The spatial-frequency domain where MRI data are acquired. |
| Larmor frequency | Precession frequency of protons, 42.58 MHz per tesla. |
| LPS / RAS | World coordinate conventions (DICOM/ITK vs NIfTI). |
| MSD | Medical Segmentation Decathlon. |
| N4 | Standard bias-field correction algorithm. |
| NIfTI | Research file format for volumes, with header and affine. |
| nnU-Net | Self-configuring U-Net framework; the standard segmentation baseline. |
| Partial volume | Voxel containing more than one tissue, giving an averaged value. |
| PACS | Picture archiving and communication system: the hospital image archive. |
| Phase (contrast) | Timing of a CT scan after contrast injection: arterial, portal venous, delayed. |
| Proton density (PD) | Amount of MR-visible hydrogen in a tissue. |
| Radiological convention | Display with the patient's right on the viewer's left. |
| Repetition time (TR) | Time between successive MRI excitations. |
| Resampling | Interpolating a volume onto a new voxel grid. |
| Sinogram | Stack of CT projections over angles. |
| Skull stripping | Removing non-brain tissue from head images. |
| Sliding-window inference | Predicting a large volume in overlapping patches. |
| Spacing | Physical size of a voxel along each axis, in mm. |
| SWI | Susceptibility-weighted imaging, sensitive to blood products, iron and calcium. |
| T1, T2, T2* | MRI relaxation times: longitudinal recovery, transverse decay, decay including field inhomogeneity. |
| T2 shine-through | Bright DWI signal caused by long T2 rather than restricted diffusion. |
| TCIA | The Cancer Imaging Archive. |
| Voxel | A 3D pixel: a small box with a physical size. |
| Window level / width | Centre and range of HU values mapped to the display grey scale. |
