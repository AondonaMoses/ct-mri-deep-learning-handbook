# Chapter 6. Geometry: voxels, spacing, affines and orientation

In computer vision a pixel is just a position in an array. In medical imaging every voxel also has a **physical position in the patient**, in millimetres. This chapter explains how that link is stored and how to avoid the classic bugs: squashed images, flipped hemispheres and masks that no longer match their images.

## 6.1 Voxels and spacing

A voxel is a small box, not a point. Its size is the **voxel spacing**, for example 0.7 x 0.7 x 5.0 mm.

![Voxel spacing](../figures/12_voxel_spacing.png)

*Figure 6.1. Real scans of one volunteer. (a) A 3D T1 with 0.9 mm isotropic voxels. (b) A 2D proton-density scan with 2.4 mm slices, shown with the correct aspect ratio. (c) The same scan shown as if voxels were cubes: the head looks squashed.*

- **Isotropic**: equal spacing in all directions (common for 3D MRI such as MPRAGE, and thin-slice CT).
- **Anisotropic**: one direction is much coarser, typically the slice direction (2D MRI acquisitions, thick-slice CT).

Spacing affects everything downstream: display aspect ratios, volume measurements (`voxel count x voxel volume`), distance metrics such as Hausdorff distance, the receptive field of a 3D network and data augmentation.

## 6.2 World coordinates and the affine

Every NIfTI file stores a 4 x 4 **affine matrix** `A` that maps a voxel index `(i, j, k)` to a world position `(x, y, z)` in millimetres:

```
[x]       [i]
[y] = A @ [j]
[z]       [k]
[1]       [1]
```

The upper-left 3 x 3 block holds the axis directions scaled by the spacing; the last column holds the world position of voxel (0, 0, 0).

```python
from medimg.geometry import voxel_to_world, world_to_voxel, spacing_from_affine, orientation_codes
spacing_from_affine(affine)         # (0.8, 0.8, 2.5)
orientation_codes(affine)           # 'RAS'
voxel_to_world(affine, [100, 120, 40])
```

Because two scans of the same patient share the world coordinate system (the scanner's frame of reference), the affine lets you overlay a CT and an MRI, or a mask and an image, even if their voxel grids differ.

## 6.3 RAS and LPS

![Coordinate systems](../figures/13_coordinate_systems.png)

*Figure 6.2. The two world conventions differ only in the sign of x and y.*

| Convention | +x | +y | +z | Used by |
|------------|----|----|----|---------|
| **RAS+** | patient's Right | Anterior | Superior | NIfTI world space, nibabel, FreeSurfer, MNI templates |
| **LPS+** | patient's Left | Posterior | Superior | DICOM, ITK, SimpleITK, (internally) 3D Slicer |

Converting a point: `(x, y, z)_RAS = (-x, -y, z)_LPS`. Converting an affine: multiply on the left by `diag(-1, -1, 1, 1)` (`medimg.geometry.lps_to_ras_affine`).

## 6.4 Orientation codes

The **array** axes are a different question from the world axes. Orientation codes such as `RAS`, `LPS` or `LAS` describe the direction each **array axis** points:

- `RAS`: index i increases toward the patient's right, j toward anterior, k toward superior.
- `LPS`: i toward left, j toward posterior, k toward superior (what you get from DICOM with standard orientation).
- `LAS`: common in older FSL-processed data; it differs from `RAS` by a left-right flip.

Two files can hold the same anatomy with different array orders. Their affines take care of it, as long as you **never manipulate the array without updating the affine**.

### Reorient once, at load time

The simplest defence is to reorient every volume to a single canonical order when loading:

```python
import nibabel as nib
img = nib.as_closest_canonical(nib.load("scan.nii.gz"))   # array now in RAS order
```

or, for arrays you already hold:

```python
from medimg.geometry import reorient
data_ras, affine_ras = reorient(data, affine, target="RAS")
```

This only permutes and flips axes, so voxel values are never interpolated.

## 6.5 The orientation pitfall in practice

![Orientation pitfall](../figures/14_orientation_pitfall.png)

*Figure 6.3. Three displays of the same real FLAIR scan of a glioma. Only the header can tell you which side is which.*

Typical bugs:

1. **Rotated display.** `plt.imshow(vol[:, :, k])` shows array rows as image rows, but in an RAS array the first axis is x (left-right). Use `medimg.visualization.get_slice`, which transposes and flips for radiological display.
2. **Silent left-right flips.** Converting between SimpleITK (z, y, x order, LPS) and nibabel (x, y, z order, RAS) by hand, or writing a NumPy array back with an identity affine.
3. **Label and image disagree.** A mask written with `np.eye(4)` as its affine no longer overlaps its image in viewers.
4. **Augmentations that flip left-right without flipping the label.** Always apply spatial augmentations to image and label together.

Always save predictions with the **affine of the input image**:

```python
nib.save(nib.Nifti1Image(prediction.astype("uint8"), image.affine), "prediction.nii.gz")
```

## 6.6 Array order: nibabel vs SimpleITK

| Library | Array order from file | World convention |
|---------|----------------------|------------------|
| nibabel | (x, y, z) = (i, j, k) | RAS+ |
| SimpleITK `GetArrayFromImage` | (z, y, x) = (k, j, i) | LPS+ (origin, direction) |
| pydicom `pixel_array` | (rows, columns) of one slice | LPS+ (via IPP, IOP) |
| PyTorch / MONAI tensors | (C, H, W, D) by convention | whatever you loaded |

Mixing these is the most common source of transposed or flipped data. Pick one library per pipeline, or convert through a function you have tested.

## 6.7 Resampling

Different scans have different spacings. Networks generally work best when all training cases share one spacing, so we **resample** to a target spacing (nnU-Net uses the median spacing of the dataset, with special handling when one axis is much coarser).

- Images: linear (order 1) or cubic (order 3) interpolation.
- **Labels: nearest-neighbour (order 0)**, otherwise you invent fractional or non-existent label values.
- Downsampling an image should be preceded by smoothing to avoid aliasing.
- Keep track of the new affine (`medimg.preprocessing.update_affine_for_spacing`) so predictions can be mapped back.
- After inference, **resample predictions back** to the original grid before computing metrics or sending them to a viewer.

```python
from medimg.preprocessing import resample_to_spacing
img_iso, new_spacing = resample_to_spacing(img, spacing, (1.0, 1.0, 1.0))
lab_iso, _ = resample_to_spacing(lab, spacing, (1.0, 1.0, 1.0), is_label=True)
```

For resampling one image onto another image's grid (for example a label drawn on T2 onto a T1 scan), use SimpleITK's `Resample` with the reference image, or `nibabel.processing.resample_from_to`.

## 6.8 Registration in one paragraph

**Registration** finds the spatial transform that aligns two images: rigid (rotation + translation, same patient), affine (adds scaling and shear) or deformable (local warps, for example to an atlas). Tools: ANTs / ANTsPy, SimpleITK's registration framework, FSL FLIRT/FNIRT, Elastix, and learning-based methods such as VoxelMorph. BraTS images are already co-registered to a common template at 1 mm isotropic resolution, which is one reason it is a friendly first dataset.

## 6.9 Key points

1. Voxels have physical size; display and metrics must use the spacing.
2. The affine links voxel indices to millimetres; keep it with every array.
3. RAS (NIfTI) and LPS (DICOM/ITK) differ by flipping x and y.
4. Reorient to RAS at load time; save outputs with the input's affine.
5. Resample labels with nearest-neighbour interpolation.

Hands-on: [notebooks/06_geometry_orientation_resampling.ipynb](../notebooks/06_geometry_orientation_resampling.ipynb)

Next: [Chapter 7. Preprocessing CT and MRI](07_preprocessing.md)
