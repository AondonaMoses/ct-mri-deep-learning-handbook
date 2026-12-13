"""Reading and writing DICOM, NIfTI and other volumetric formats."""

from __future__ import annotations

import datetime
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from .geometry import LPS_TO_RAS, reorient

CT_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.2"
MR_IMAGE_STORAGE = "1.2.840.10008.5.1.4.1.1.4"

USEFUL_TAGS = [
    "PatientID", "Modality", "StudyDescription", "SeriesDescription", "Manufacturer",
    "Rows", "Columns", "PixelSpacing", "SliceThickness", "SpacingBetweenSlices",
    "ImagePositionPatient", "ImageOrientationPatient", "RescaleSlope", "RescaleIntercept",
    "WindowCenter", "WindowWidth", "KVP", "MagneticFieldStrength", "RepetitionTime",
    "EchoTime", "InversionTime", "BitsStored", "PixelRepresentation", "PhotometricInterpretation",
]


def dicom_summary(ds):
    """Return the tags that matter most for image analysis as a plain dict."""
    out = {}
    for tag in USEFUL_TAGS:
        if tag in ds:
            value = ds.data_element(tag).value
            if isinstance(value, pydicom.multival.MultiValue):
                value = [float(v) for v in value]
            out[tag] = value
    return out


def load_nifti(path, canonical=False, dtype=np.float32):
    """Load a NIfTI file and return (array, affine, header).

    With canonical=True the array is reoriented to RAS+ without resampling.
    """
    img = nib.load(str(path))
    if canonical:
        img = nib.as_closest_canonical(img)
    return np.asarray(img.dataobj).astype(dtype), img.affine.copy(), img.header


def save_nifti(array, affine, path, dtype=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(array)
    if dtype is not None:
        array = array.astype(dtype)
    img = nib.Nifti1Image(array, affine)
    img.header.set_xyzt_units("mm")
    nib.save(img, str(path))
    return path


def _list_dicom_files(folder):
    files = []
    for p in sorted(Path(folder).rglob("*")):
        if p.is_file():
            try:
                ds = pydicom.dcmread(str(p), stop_before_pixels=True)
            except Exception:
                continue
            if "ImagePositionPatient" in ds:
                files.append((p, ds))
    return files


def list_dicom_series(folder):
    """Group the DICOM files in a folder (recursively) by SeriesInstanceUID."""
    series = defaultdict(list)
    for p, ds in _list_dicom_files(folder):
        series[str(ds.SeriesInstanceUID)].append(p)
    return dict(series)


def read_dicom_series(folder, series_uid=None):
    """Read one DICOM series into an RAS-affine volume.

    Slices are sorted by their position along the slice normal, never by
    file name or InstanceNumber. Stored values are converted with
    RescaleSlope and RescaleIntercept (Hounsfield units for CT).
    Returns (volume, affine_ras, first_dataset) with volume axes (column, row, slice).
    """
    series = defaultdict(list)
    for p, ds in _list_dicom_files(folder):
        series[str(ds.SeriesInstanceUID)].append(p)
    if not series:
        raise FileNotFoundError(f"no DICOM images found in {folder}")
    if series_uid is None:
        series_uid = max(series, key=lambda k: len(series[k]))
    datasets = [pydicom.dcmread(str(p)) for p in series[series_uid]]

    iop = np.array(datasets[0].ImageOrientationPatient, dtype=float)
    row_cos, col_cos = iop[:3], iop[3:]
    normal = np.cross(row_cos, col_cos)
    datasets.sort(key=lambda d: float(np.dot(normal, np.array(d.ImagePositionPatient, dtype=float))))

    slices = []
    for d in datasets:
        arr = d.pixel_array.astype(np.float32)
        slope = float(getattr(d, "RescaleSlope", 1.0))
        intercept = float(getattr(d, "RescaleIntercept", 0.0))
        slices.append(arr * slope + intercept)
    volume = np.stack(slices, axis=-1).transpose(1, 0, 2)

    dr, dc = (float(v) for v in datasets[0].PixelSpacing)
    first = np.array(datasets[0].ImagePositionPatient, dtype=float)
    if len(datasets) > 1:
        last = np.array(datasets[-1].ImagePositionPatient, dtype=float)
        step = (last - first) / (len(datasets) - 1)
    else:
        step = normal * float(getattr(datasets[0], "SliceThickness", 1.0))
    affine_lps = np.eye(4)
    affine_lps[:3, 0] = row_cos * dc
    affine_lps[:3, 1] = col_cos * dr
    affine_lps[:3, 2] = step
    affine_lps[:3, 3] = first
    return volume, LPS_TO_RAS @ affine_lps, datasets[0]


def read_with_sitk(path):
    """Read a DICOM folder or any ITK-supported file with SimpleITK.

    The returned array is ordered (slice, row, column), the reverse of nibabel,
    and the direction/origin are in LPS world coordinates.
    """
    import SimpleITK as sitk

    path = Path(path)
    if path.is_dir():
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(path)))
        image = reader.Execute()
    else:
        image = sitk.ReadImage(str(path))
    return image, sitk.GetArrayFromImage(image)


def write_dicom_series(volume, affine, folder, modality="CT", patient_id="PHANTOM001",
                       series_description="Synthetic phantom", rescale_intercept=-1024.0,
                       window=(40.0, 400.0)):
    """Write a volume with an RAS affine as a single-frame DICOM series (one file per slice)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    vol_lps, aff_lps_idx = reorient(np.asarray(volume), affine, target="LPS")
    aff_world_lps = LPS_TO_RAS @ aff_lps_idx
    spacing = np.sqrt((aff_world_lps[:3, :3] ** 2).sum(axis=0))
    study_uid, series_uid, frame_uid = generate_uid(), generate_uid(), generate_uid()
    now = datetime.datetime.now()
    sop_class = CT_IMAGE_STORAGE if modality == "CT" else MR_IMAGE_STORAGE
    intercept = rescale_intercept if modality == "CT" else 0.0
    paths = []
    for k in range(vol_lps.shape[2]):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = sop_class
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        fname = folder / f"IM{k + 1:04d}.dcm"
        ds = FileDataset(str(fname), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = sop_class
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.PatientName = "Anonymous^Phantom"
        ds.PatientID = patient_id
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = frame_uid
        ds.StudyDate = now.strftime("%Y%m%d")
        ds.Modality = modality
        ds.SeriesDescription = series_description
        ds.SeriesNumber = 1
        ds.InstanceNumber = k + 1
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        pos = aff_world_lps @ np.array([0, 0, k, 1.0])
        ds.ImagePositionPatient = [round(float(v), 4) for v in pos[:3]]
        ds.SliceLocation = round(float(pos[2]), 4)
        ds.PixelSpacing = [round(float(spacing[1]), 4), round(float(spacing[0]), 4)]
        ds.SliceThickness = round(float(spacing[2]), 4)
        ds.Rows, ds.Columns = int(vol_lps.shape[1]), int(vol_lps.shape[0])
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.RescaleIntercept = intercept
        ds.RescaleSlope = 1
        ds.WindowCenter, ds.WindowWidth = window
        if modality == "CT":
            ds.KVP = 120
        stored = np.clip(np.round(vol_lps[:, :, k].T - intercept), 0, 65535).astype(np.uint16)
        ds.PixelData = stored.tobytes()
        ds.save_as(str(fname), enforce_file_format=True)
        paths.append(fname)
    return paths


def dicom_to_nifti(dicom_folder, out_path, series_uid=None):
    volume, affine, _ = read_dicom_series(dicom_folder, series_uid)
    return save_nifti(volume, affine, out_path)
