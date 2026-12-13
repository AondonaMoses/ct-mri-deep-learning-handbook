# Chapter 1. Anatomy and orientation for non-clinicians

You do not need a medical degree to build good models, but you do need to know how clinicians describe positions in the body. Most silent bugs in medical imaging code are orientation bugs: a left kidney labelled as the right one, a volume that is flipped, a mask that no longer lines up with its image. This chapter gives you the vocabulary.

## 1.1 The anatomical position

All directions are defined relative to a person standing upright, facing you, arms at the sides, palms forward. This is true even when the patient is lying on a scanner table. "Left" and "right" always mean the **patient's** left and right, never yours.

| Term | Meaning | Axis letter |
|------|---------|-------------|
| Superior (cranial) | towards the head | S |
| Inferior (caudal) | towards the feet | I |
| Anterior (ventral) | towards the front (face, belly) | A |
| Posterior (dorsal) | towards the back | P |
| Right / Left | the patient's right / left | R / L |
| Medial / Lateral | towards / away from the midline | |
| Proximal / Distal | closer to / further from the trunk (limbs) | |
| Superficial / Deep | closer to / further from the skin | |

## 1.2 The three standard planes

![Anatomical planes](../figures/01_anatomical_planes.png)

*Figure 1.1. The three standard planes in a real T1-weighted head MRI of a healthy volunteer. Yellow letters give the patient's directions at each edge of the image.*

- **Axial** (also called transverse or transaxial) slices cut the body like a loaf of bread, perpendicular to the head-to-foot axis. CT is almost always acquired and read axially.
- **Coronal** slices divide front from back, as if you were looking at the patient's face.
- **Sagittal** slices divide left from right, as if you were looking at the patient from the side. The midsagittal slice passes exactly through the midline.

An **oblique** slice is any plane not aligned with these three. Many MRI acquisitions are oblique because the technologist aligns them with an organ (for example the long axis of the heart or the hippocampus).

## 1.3 The radiological viewing convention

Radiologists look at axial and coronal images as if they are **standing at the patient's feet looking up** (axial) or **facing the patient** (coronal). The consequence surprises almost everyone:

> On a standard radiological display, the patient's **right** side appears on the **left** of the screen.

Neuroimaging research tools sometimes use the opposite, "neurological", convention (patient's right on screen right). Neither is wrong, but you must know which one you are looking at. Chapter 5 shows how to check this from the file itself instead of guessing from the picture. Brains in particular are nearly symmetric, so a flip cannot be spotted by eye.

## 1.4 Body regions you will meet in public datasets

You do not need to memorise anatomy, but it helps to recognise the main structures by their appearance.

**Head (brain MRI and head CT)**

- **Skull and scalp**: the outer rings. On CT the skull is bright white; on MRI cortical bone gives almost no signal and appears dark, while scalp fat is bright on T1.
- **Grey matter**: the cortex, a folded layer a few millimetres thick on the brain surface, plus deep nuclei.
- **White matter**: the nerve fibre tracts beneath the cortex.
- **Cerebrospinal fluid (CSF)**: the water-like fluid in the **ventricles** (two butterfly-shaped cavities in the middle) and around the brain.
- **Tumour sub-regions** (as labelled in the BraTS challenge): enhancing tumour, non-enhancing or necrotic core, and surrounding oedema (swelling).

**Thorax (chest CT)**

- **Lungs**: mostly air, so they look black on soft-tissue windows; the fine vessels and airways show on lung windows.
- **Mediastinum**: the central compartment containing the heart, great vessels (aorta, pulmonary arteries) and oesophagus.
- **Ribs, spine and sternum**: bright on CT.

**Abdomen (abdominal CT and MRI)**

![Abdominal CT with organ labels](../figures/06_ct_organ_labels.png)

*Figure 1.2. A real contrast-enhanced abdominal CT with manually drawn organ labels. In the axial view the liver (purple) is on the left of the screen because it sits in the patient's right upper abdomen.*

- **Liver**: the largest solid organ, in the right upper abdomen (so on the screen's left in an axial image).
- **Spleen**: left upper abdomen, behind the stomach.
- **Kidneys**: two bean-shaped organs at the back on either side of the spine.
- **Aorta**: the main artery, just in front of and slightly left of the spine.
- **Pancreas, stomach, bowel, bladder**: harder to segment because their shape and filling vary.

**Pelvis and prostate (MRI)** and **knee (MRI, fastMRI)** are other common research targets.

## 1.5 Clinical vocabulary that appears in labels and reports

| Word | Plain meaning |
|------|---------------|
| Lesion | any abnormal region (tumour, cyst, infarct, scar) |
| Mass / nodule | a lump; "nodule" usually means small (under 3 cm in the lung) |
| Hypodense / hyperdense | darker / brighter than surrounding tissue on **CT** |
| Hypointense / hyperintense | darker / brighter than surrounding tissue on **MRI** |
| Enhancing | becomes brighter after contrast agent injection |
| Oedema (edema) | swelling: extra water in tissue |
| Necrosis | dead tissue, often at the centre of aggressive tumours |
| Infarct | tissue killed by loss of blood supply (for example a stroke) |
| Haemorrhage | bleeding |
| Contralateral / ipsilateral | on the opposite / same side |
| Ground truth | the reference label, usually drawn by one or more experts |
| Inter-rater variability | how much two experts disagree; it limits the best score any model can achieve |

## 1.6 Key points

1. Left and right always refer to the patient.
2. Axial, coronal and sagittal are the three standard planes.
3. Radiological display puts the patient's right on the screen's left.
4. Never trust the picture to tell you the orientation: trust the header (Chapter 5).

Hands-on: [notebooks/01_first_look_at_ct_and_mri.ipynb](../notebooks/01_first_look_at_ct_and_mri.ipynb)

Next: [Chapter 2. How CT works](02_ct_physics.md)
