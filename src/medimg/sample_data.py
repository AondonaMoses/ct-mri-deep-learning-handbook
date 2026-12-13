"""Small, openly redistributed real CT and MRI scans used in the figures and notebooks.

Every scan is downloaded on first use from its public GitHub repository and
cached under data/samples. Licences differ between scans: some are
non-commercial. Check SAMPLES[key]["licence"] before reusing a scan.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np

NIIVUE_DEMO = "https://raw.githubusercontent.com/niivue/niivue-demo-images/main/"
NIIVUE = "https://raw.githubusercontent.com/niivue/niivue/main/packages/niivue/demos/images/"
VRD = "https://raw.githubusercontent.com/neurolabusc/VolumeRenderingData/master/"
DEEPMEDIC = "https://raw.githubusercontent.com/deepmedic/deepmedic/master/examples/dataForExamples/brats2015TrainingData/"

SAMPLES = {
    "head_ct": dict(url=NIIVUE_DEMO + "CT_Philips.nii.gz", modality="CT",
                    description="Non-contrast head CT", licence="Courtesy of Philips Medical, distributed with NiiVue demo images (BSD-2-Clause)",
                    source="https://github.com/niivue/niivue-demo-images"),
    "head_ct_electrodes": dict(url=VRD + "seg3D/CT.nii.gz", modality="CT",
                               description="Head CT with subdural grid electrodes (metal)", licence="MIT, Scientific Computing and Imaging Institute, University of Utah",
                               source="https://github.com/CIBC-Internal/Seg3DData"),
    "chest_ct": dict(url=NIIVUE_DEMO + "CT_Abdo.nii.gz", modality="CT",
                     description="Contrast-enhanced chest and upper abdomen CT (cardiac CTA)", licence="3D Slicer sample data (CTA-cardio), provided by Steve Pieper",
                     source="https://github.com/niivue/niivue-demo-images"),
    "abdomen_ct": dict(url=NIIVUE + "torso.nii.gz", modality="CT",
                       description="Contrast-enhanced abdominal CT", licence="NiiVue demo images (BSD-2-Clause)",
                       source="https://github.com/niivue/niivue"),
    "abdomen_ct_labels": dict(url=NIIVUE + "torsoLabel.nii.gz", modality="label",
                              description="Organ labels for abdomen_ct (see ABDOMEN_LABELS)", licence="NiiVue demo images (BSD-2-Clause)",
                              source="https://github.com/niivue/niivue"),
    "volunteer_t1": dict(url=NIIVUE_DEMO + "chris_t1.nii.gz", modality="MR",
                         description="Healthy volunteer, 3D T1-weighted", licence="CC BY-NC 4.0, Chris Rorden, McCausland Center for Brain Imaging",
                         source="https://github.com/niivue/niivue-demo-images"),
    "volunteer_t2": dict(url=NIIVUE_DEMO + "chris_t2.nii.gz", modality="MR",
                         description="Healthy volunteer, 3D T2-weighted (same person as volunteer_t1)", licence="CC BY-NC 4.0, Chris Rorden, McCausland Center for Brain Imaging",
                         source="https://github.com/niivue/niivue-demo-images"),
    "volunteer_pd": dict(url=NIIVUE_DEMO + "chris_PD.nii.gz", modality="MR",
                         description="Healthy volunteer, 2D proton density, 2.4 mm slices", licence="CC BY-NC 4.0, Chris Rorden, McCausland Center for Brain Imaging",
                         source="https://github.com/niivue/niivue-demo-images"),
    "stroke_t1": dict(url=VRD + "stroke/T1.nii.gz", modality="MR",
                      description="Chronic left-hemisphere stroke, T1-weighted, brain extracted", licence="MIT, Center for the Study of Aphasia Recovery (C-STAR)",
                      source="https://github.com/neurolabusc/VolumeRenderingData"),
    "stroke_t2": dict(url=VRD + "stroke/T2.nii.gz", modality="MR",
                      description="Chronic stroke, T2-weighted (same person as stroke_t1)", licence="MIT, Center for the Study of Aphasia Recovery (C-STAR)",
                      source="https://github.com/neurolabusc/VolumeRenderingData"),
    "stroke_flair": dict(url=VRD + "stroke/FLAIR.nii.gz", modality="MR",
                         description="Chronic stroke, FLAIR (same person as stroke_t1)", licence="MIT, Center for the Study of Aphasia Recovery (C-STAR)",
                         source="https://github.com/neurolabusc/VolumeRenderingData"),
    "t1_gd": dict(url=NIIVUE_DEMO + "MR_Gd.nii.gz", modality="MR",
                  description="Skull-stripped contrast-enhanced (gadolinium) T1", licence="Skull-stripped Contrast-Enhanced MRI Datasets, figshare 7472168",
                  source="https://github.com/niivue/niivue-demo-images"),
    "t1_raw": dict(url=NIIVUE_DEMO + "register/T1_ds000031.nii.gz", modality="MR",
                   description="Raw 3D T1-weighted head scan (OpenNeuro ds000031, MyConnectome)", licence="MIT (pydeface repository); data from OpenNeuro ds000031",
                   source="https://github.com/poldracklab/pydeface"),
    "dwi_b0": dict(url=NIIVUE + "sub-01_ses-01_dwi_desc-b0_dwi.nii.gz", modality="MR",
                   description="Diffusion MRI b = 0 image (echo-planar)", licence="NiiVue demo images (BSD-2-Clause)",
                   source="https://github.com/niivue/niivue"),
}

for _case in ("brats_2013_pat0001_1", "brats_2013_pat0003_1"):
    _split = "test" if _case.endswith("0001_1") else "validation"
    _short = _case.replace("brats_2013_", "").replace("_1", "")
    _lic = "CC BY-NC-SA 3.0. BraTS 2015 data (Menze et al., IEEE TMI 2015), as redistributed with DeepMedic"
    for _key, _file, _mod, _desc in (("flair", "Flair_subtrMeanDivStd", "MR", "FLAIR, z-scored in the brain"),
                                     ("t1c", "T1c_subtrMeanDivStd", "MR", "T1 post-gadolinium, z-scored in the brain"),
                                     ("label", "OTMultiClass", "label", "tumour labels 1 necrosis, 2 oedema, 3 non-enhancing, 4 enhancing"),
                                     ("mask", "brainmask", "label", "brain mask")):
        SAMPLES[f"brats_{_short}_{_key}"] = dict(url=f"{DEEPMEDIC}{_split}/{_case}/{_file}.nii.gz", modality=_mod,
                                                 description=f"Glioma, {_desc}", licence=_lic,
                                                 source="https://github.com/deepmedic/deepmedic")

ABDOMEN_LABELS = {"spleen": 1, "right kidney": 2, "left kidney": 3, "gallbladder": 4, "oesophagus": 5, "liver": 6,
                  "stomach": 7, "aorta": 8, "inferior vena cava": 9, "pancreas": 10, "bladder": 11}

DEFAULT_CACHE = Path(__file__).resolve().parents[2] / "data" / "samples"


def fetch(key, cache=None):
    """Download a sample scan (once) and return its local path."""
    entry = SAMPLES[key]
    cache = Path(cache) if cache else DEFAULT_CACHE
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{key}.nii.gz"
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(entry["url"], tmp)
        tmp.rename(path)
    return path


def load(key, cache=None, canonical=True, dtype=np.float32):
    """Return (array, affine, spacing) for a sample, reoriented to RAS by default."""
    img = nib.load(str(fetch(key, cache)))
    if canonical:
        img = nib.as_closest_canonical(img)
    data = np.asarray(img.dataobj).astype(dtype)
    return data, img.affine.copy(), tuple(float(z) for z in img.header.get_zooms()[:3])


def describe():
    """Print every available sample with its licence."""
    for key, e in SAMPLES.items():
        print(f"{key:22s} {e['modality']:5s} {e['description']}\n{'':28s}licence: {e['licence']}")
