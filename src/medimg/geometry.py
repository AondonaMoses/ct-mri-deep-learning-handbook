"""Voxel-to-world geometry: affines, spacing and orientation."""

from __future__ import annotations

import nibabel as nib
import numpy as np

LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


def spacing_from_affine(affine):
    return tuple(float(v) for v in np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(axis=0)))


def orientation_codes(affine):
    return "".join(nib.aff2axcodes(affine))


def voxel_to_world(affine, ijk):
    ijk = np.atleast_2d(np.asarray(ijk, dtype=float))
    return (np.c_[ijk, np.ones(len(ijk))] @ np.asarray(affine).T)[:, :3]


def world_to_voxel(affine, xyz):
    xyz = np.atleast_2d(np.asarray(xyz, dtype=float))
    return (np.c_[xyz, np.ones(len(xyz))] @ np.linalg.inv(affine).T)[:, :3]


def reorient(data, affine, target="RAS"):
    """Reorder and flip array axes so that they follow the target axis codes.

    Only axis permutations and flips are applied, so voxel values are never
    interpolated.
    """
    current = nib.orientations.io_orientation(affine)
    wanted = nib.orientations.axcodes2ornt(tuple(target))
    transform = nib.orientations.ornt_transform(current, wanted)
    new_data = nib.orientations.apply_orientation(data, transform)
    new_affine = affine @ nib.orientations.inv_ornt_aff(transform, data.shape[:3])
    return new_data, new_affine


def ras_to_lps_affine(affine):
    return LPS_TO_RAS @ affine


def lps_to_ras_affine(affine):
    return LPS_TO_RAS @ affine


def physical_size(shape, spacing):
    return tuple(float(n * s) for n, s in zip(shape, spacing))
