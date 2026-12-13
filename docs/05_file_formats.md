# Chapter 5. Medical image file formats

A natural image is a 2D array of 8-bit RGB values with almost no metadata. A medical image is a 3D (sometimes 4D) array of 12 to 16-bit numbers, **plus** the information needed to place every voxel in the patient's body in millimetres. Lose that information and your model may still train, but your predictions can no longer be mapped back to the patient.

![DICOM vs NIfTI](../figures/15_dicom_vs_nifti.png)

*Figure 5.1. Hospitals store DICOM series (one file per slice, each with a full header). Research code usually works with one NIfTI file per volume.*

## 5.1 DICOM

**DICOM** (Digital Imaging and Communications in Medicine) is the standard used by every scanner and hospital archive (PACS). It is both a file format and a network protocol.

### Hierarchy

```
Patient (PatientID)
  Study (StudyInstanceUID): one visit, e.g. "CT abdomen 2024-03-01"
    Series (SeriesInstanceUID): one acquisition or reconstruction, e.g. "portal venous 1 mm"
      Instance (SOPInstanceUID): one file, usually one slice
```

A single study often contains several series: different contrast phases, slice thicknesses, reconstruction kernels, scout images and screenshots. **Choosing the right series is the first preprocessing step.**

### Tags that matter for analysis

| Tag | Meaning | Why you care |
|-----|---------|--------------|
| `Modality` | CT, MR, PT, ... | sanity check |
| `SeriesDescription` | free text from the scanner | selecting series (unreliable, but useful) |
| `ImagePositionPatient` | (x, y, z) in mm of the first voxel of the slice, LPS | **sorting slices** and building the affine |
| `ImageOrientationPatient` | direction cosines of rows and columns | slice orientation, oblique acquisitions |
| `PixelSpacing` | [row spacing, column spacing] in mm | in-plane resolution |
| `SliceThickness` | nominal thickness in mm | not always equal to the spacing between slices |
| `RescaleSlope`, `RescaleIntercept` | stored value to real value | **HU conversion in CT** |
| `WindowCenter`, `WindowWidth` | the default display window | convenience only |
| `BitsStored`, `PixelRepresentation` | integer format, signed or unsigned | reading pixel data correctly |
| `PhotometricInterpretation` | MONOCHROME2 (high = bright) or MONOCHROME1 (inverted) | some X-rays are stored inverted |
| `RepetitionTime`, `EchoTime`, `InversionTime` | MRI sequence parameters | identifying T1/T2/FLAIR |
| `MagneticFieldStrength`, `Manufacturer` | 1.5 T / 3 T, vendor | domain-shift analysis |
| `PatientName`, `PatientBirthDate`, `InstitutionName`, ... | identifying information | **must be removed before sharing** |

### Common traps

1. **Never sort slices by file name or `InstanceNumber`.** Sort by the projection of `ImagePositionPatient` onto the slice normal (the cross product of the two `ImageOrientationPatient` vectors). `medimg.io.read_dicom_series` does this.
2. **Always apply the rescale.** `HU = stored * RescaleSlope + RescaleIntercept`.
3. **Slice spacing is not slice thickness.** Compute spacing from the positions of consecutive slices. Overlapping reconstructions (thickness 2 mm, spacing 1 mm) are common, and gantry tilt in older head CT makes slices non-orthogonal.
4. **Mixed series in one folder.** Group files by `SeriesInstanceUID` before stacking.
5. **Enhanced (multi-frame) DICOM** stores a whole volume in one file. SimpleITK and recent pydicom versions handle it; older scripts that assume one slice per file break.
6. **Compressed transfer syntaxes** (JPEG 2000, JPEG-LS) need extra packages, for example `pylibjpeg` or `gdcm`.

### Reading DICOM in Python

```python
import pydicom
ds = pydicom.dcmread("IM0001.dcm")
print(ds.Modality, ds.PixelSpacing, ds.RescaleIntercept)
hu = ds.pixel_array * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
```

A whole series:

```python
from medimg.io import read_dicom_series
volume, affine, first_ds = read_dicom_series("path/to/series")
```

With SimpleITK (handles many edge cases, returns arrays in (z, y, x) order and geometry in LPS):

```python
import SimpleITK as sitk
reader = sitk.ImageSeriesReader()
reader.SetFileNames(reader.GetGDCMSeriesFileNames("path/to/series"))
image = reader.Execute()
array = sitk.GetArrayFromImage(image)     # shape (slices, rows, columns)
print(image.GetSpacing(), image.GetOrigin(), image.GetDirection())
```

For bulk conversion, the command-line tool **dcm2niix** is the community standard:

```bash
dcm2niix -z y -o output_folder input_dicom_folder
```

It also writes a JSON "sidecar" with the acquisition parameters (BIDS format).

## 5.2 NIfTI

**NIfTI-1** (`.nii`, or gzipped `.nii.gz`) is the default research format, used by nnU-Net, MONAI, BraTS, the Medical Segmentation Decathlon, FSL, FreeSurfer and most public datasets. One file holds:

- a 348-byte header: dimensions, voxel sizes, data type, units, intent;
- two ways to store orientation: the **qform** (rotation + translation) and the **sform** (a general 4 x 4 affine). Most readers prefer the sform when it is set;
- the voxel data, usually in (x, y, z) order.

```python
import nibabel as nib
img = nib.load("case_000_0000.nii.gz")
data = img.get_fdata()                # float64 array, shape (X, Y, Z)
print(img.affine)                     # voxel index to world (RAS+, mm)
print(img.header.get_zooms())         # voxel spacing in mm
print(nib.aff2axcodes(img.affine))    # e.g. ('R', 'A', 'S') or ('L', 'P', 'S')
```

`get_fdata()` returns float64 and applies the header's `scl_slope` and `scl_inter`. Label maps are better read with `np.asarray(img.dataobj).astype(np.int64)` to avoid floating-point surprises.

NIfTI-2 extends the header to 64-bit sizes; nibabel reads both.

## 5.3 Other formats you will meet

| Format | Extension | Where it appears |
|--------|-----------|------------------|
| NRRD | `.nrrd`, `.nhdr` | 3D Slicer, some segmentation datasets |
| MetaImage | `.mha`, `.mhd` + `.raw` | ITK tools, many grand-challenge.org datasets |
| Analyze | `.hdr` + `.img` | old neuroimaging data; orientation is ambiguous, convert with care |
| MINC | `.mnc` | Montreal Neurological Institute tools |
| HDF5 / h5 | `.h5` | fastMRI raw k-space and many custom datasets |
| NumPy | `.npy`, `.npz` | preprocessed caches (no geometry unless you store it) |
| DICOM-SEG, RTSTRUCT | `.dcm` | segmentations inside DICOM (radiotherapy contours are RTSTRUCT polygons) |
| PNG / JPEG | `.png`, `.jpg` | **avoid** for CT/MRI: see below |

SimpleITK reads NIfTI, NRRD, MetaImage, DICOM and more with the same call:

```python
image = sitk.ReadImage("scan.mha")
sitk.WriteImage(image, "scan.nii.gz")
```

## 5.4 Why not PNG or JPEG?

Many tutorials export slices to PNG to reuse 2D computer vision code. It is tempting and usually harmful:

- 8-bit PNG keeps 256 grey levels; CT needs over 4000. You lose HU unless you store 16-bit PNG and the rescale.
- JPEG compression adds block artifacts and changes intensities.
- Voxel spacing, orientation and the link to the patient's coordinates are lost.
- Slices exported separately lose their order and 3D context.

If you must use 2D images (for example ImageNet-pretrained models), keep the original volumes and generate slices **on the fly** in your data loader.

## 5.5 Dataset folder conventions

Two layouts dominate public datasets and are worth adopting for your own data.

**Medical Segmentation Decathlon / nnU-Net style**

```
Dataset001_Brain/
  dataset.json            channel names, label names, number of cases
  imagesTr/
    case_000_0000.nii.gz  channel 0 (e.g. T1)
    case_000_0001.nii.gz  channel 1 (e.g. T1Gd)
  labelsTr/
    case_000.nii.gz       one integer label map per case
  imagesTs/
```

`scripts/make_synthetic_dataset.py` writes exactly this layout, and `medimg.data.read_dataset_json` reads it.

**BIDS** (Brain Imaging Data Structure), common in neuroimaging:

```
sub-01/ses-01/anat/sub-01_ses-01_T1w.nii.gz
sub-01/ses-01/anat/sub-01_ses-01_T1w.json
```

## 5.6 De-identification

Medical images are personal health data. Before sharing or uploading:

- strip identifying DICOM tags (name, birth date, IDs, dates, institution, physician names), for example with `pydicom`'s anonymisation helpers or the RSNA/TCIA anonymiser profiles;
- check for burned-in text in the pixels (common in ultrasound and screenshots, occasionally in CT scouts);
- for head MRI and CT, consider **defacing**, since the face can be reconstructed from 3D data;
- follow your institution's ethics approval and data-sharing agreement.

## 5.7 Key points

1. DICOM is a series of files with rich headers; NIfTI is one file per volume with an affine.
2. Sort DICOM slices by position, apply the rescale, group by series.
3. Convert once (dcm2niix or SimpleITK), check the result visually, and work in NIfTI.
4. Avoid PNG/JPEG for CT and MRI.

Hands-on: [notebooks/05_loading_dicom_and_nifti.ipynb](../notebooks/05_loading_dicom_and_nifti.ipynb)

Next: [Chapter 6. Geometry: voxels, spacing, affines and orientation](06_geometry_and_orientation.md)
