# Chapter 4. Reading CT and MRI like a clinician

Chapters 2 and 3 explained how the images are made. This chapter explains how clinicians **use** them: which scan is chosen for which question, what they look for, and how to recognise a sequence at a glance. Knowing this lets you design tasks that matter clinically, sanity-check your labels, and talk to the radiologists you work with. The examples are neurological because brain imaging is where CT and MRI are compared most often, but the reasoning carries over to the rest of the body.

> This chapter is for building intuition. It is not medical training and must not be used for diagnosis.

## 4.1 CT or MRI?

![CT vs MRI](../figures/25_ct_vs_mri_card.png)

*Figure 4.1. CT and MRI are complementary. The clinical question decides. (Real head CT and real T1-weighted MRI.)*

**CT is chosen when** speed and availability matter, or the question is about blood or bone:

- trauma, especially head injury and suspected skull fracture;
- suspected bleeding inside the head;
- unstable patients who cannot lie still for long;
- emergencies caused by pressure inside the skull: herniation (brain pushed out of its compartment) and hydrocephalus (enlarged ventricles);
- the first scan in suspected stroke, mainly to **exclude bleeding** before clot-dissolving treatment.

A single CT acquisition is a 3D volume, so axial, coronal and sagittal views are **reformatted from the same data**. They are not separate scans.

**MRI is chosen when** soft-tissue detail matters:

- brainstem and cerebellum (poorly seen on CT because of streaks from dense bone);
- tumours, infection, encephalitis, multiple sclerosis and other inflammation;
- epilepsy work-up;
- confirming and dating an ischaemic stroke (diffusion imaging).

**Practical limits.** CT uses ionising radiation, so dose is weighed carefully in children and in pregnancy (where CT is not forbidden but is used only when the benefit is clear). MRI is slower (often 20 to 45 minutes), more expensive, less available in emergencies, sensitive to motion, difficult for claustrophobic patients, and some implants and metal fragments make it unsafe.

### What this means for your dataset

- Emergency CT datasets contain sicker patients, more motion and more artifacts than elective MRI datasets.
- A "normal" CT in early stroke is not necessarily a normal brain. Labels derived from CT alone can miss early ischaemia.
- Patients with pacemakers, some implants or severe claustrophobia are under-represented in MRI datasets.

## 4.2 Reading a head CT

### Densities to remember

| Tissue | Approx. HU | Appearance (brain window) |
|--------|-----------|----------------------------|
| Air | -1000 | black |
| Fat | -100 | black |
| Water, CSF | 0 to 15 | dark grey |
| White matter | 20 to 30 | grey |
| Grey matter | 35 to 45 | slightly lighter grey |
| Fresh (acute) blood | 50 to 80 | bright |
| Calcification, bone | 100 to over 1000 | white |

Radiologists switch between a **brain window** (narrow, to separate grey from white matter), a **subdural window** (wider, to see thin blood collections against the skull) and a **bone window** (very wide, for fractures). See Chapter 2.4.

### Blood changes over time

![Blood over time](../figures/26_blood_on_ct_over_time.png)

*Figure 4.2. A real head CT with a deep haemorrhage simulated at three ages, and the "Blood Can Be Very Bad" search pattern. Replace the simulated bleed with real cases from a haemorrhage dataset (Chapter 8) when you have access.*

- **Acute** (hours to about 3 days): clotted blood is denser than brain, so it is **hyperdense** (bright).
- **Subacute** (roughly 1 to 3 weeks): as the clot breaks down its density falls and passes through the density of brain. It becomes **isodense** and easy to miss.
- **Chronic** (over about 3 weeks): the remnant approaches fluid density and becomes **hypodense** (dark).

Exact timings vary with the size of the bleed, the patient's haemoglobin level and whether bleeding recurred.

**Machine-learning implication.** A haemorrhage detector trained mostly on acute bleeds will under-detect subacute ones. Check the age distribution of the bleeds in your dataset, and report performance separately by bleed type and age if you can.

### A systematic search pattern

Clinicians avoid "satisfaction of search" (stopping after the first finding) with a fixed checklist. A popular one for head CT is **"Blood Can Be Very Bad"**:

1. **Blood**: any bright collection, inside the brain, between brain and skull (subdural, epidural) or in the CSF spaces (subarachnoid).
2. **Cisterns**: the CSF spaces around the brainstem. Are they open, squashed (a sign of raised pressure) or filled with blood?
3. **Brain**: is the grey-white boundary preserved? Is there swelling, a mass, or a shift of the midline?
4. **Ventricles**: size and symmetry. Are they enlarged (hydrocephalus) or do they contain blood?
5. **Bone**: fractures, viewed on the bone window.

You can use the same idea when you review model outputs: walk the same checklist over the false positives and false negatives.

## 4.3 Recognising an MRI sequence

DICOM headers name the sequence (`SeriesDescription`, `SequenceName`), but the names are inconsistent between vendors and hospitals. You will often need to recognise sequences by eye, for example when sorting a messy dataset.

![Sequence cheat sheet](../figures/28_sequence_cheatsheet.png)

*Figure 4.3. Spot the sequence on real scans. Start with the CSF, then compare grey and white matter.*

| Sequence | CSF | Fat | Grey vs white matter | Typical bright pathology |
|----------|-----|-----|----------------------|--------------------------|
| T1 | dark | bright | white brighter | gadolinium, subacute blood (methaemoglobin), melanin, fat, protein-rich fluid |
| T2 | bright | moderately bright | grey brighter | oedema, inflammation, demyelination, most tumours, infarcts |
| FLAIR | dark | variable | grey brighter | same as T2, but lesions next to CSF are much easier to see |
| T1 + gadolinium | dark | bright | white brighter | leaky blood-brain barrier: enhancing tumour, abscess wall, active inflammation |
| DWI (b = 1000) | dark | suppressed | similar | restricted diffusion: acute infarct, abscess, cellular tumour |
| ADC map | very bright | dark | similar | restriction appears **dark** |
| GRE / SWI | variable | | | dark "blooming" spots: microbleeds, haemorrhage, calcium, metal |

Memory aids people use: **T1 is the anatomy scan** (CSF dark, fat bright, white over grey) and **on T2, water is white**.

### T2 and pathology: why FLAIR exists

![T2 vs FLAIR](../figures/29_t2_vs_flair.png)

*Figure 4.4. Real T2 and FLAIR scans of a patient with a chronic stroke. The damaged tissue beside the ventricles blends into bright CSF on T2 but stands out on FLAIR.*

Most disease increases tissue water, which lengthens T2 and makes the region bright on T2. The problem is that CSF is even brighter, so lesions next to the ventricles or the brain surface can hide. FLAIR nulls the CSF signal and leaves the lesions bright. This is why FLAIR is the key sequence for multiple sclerosis lesions and for the oedema around tumours, and why BraTS defines the whole-tumour region mainly from FLAIR.

### Diffusion: DWI and ADC together

![DWI and ADC](../figures/30_dwi_adc_stroke.png)

*Figure 4.5. Built on a real b = 0 diffusion scan, with lesions and diffusion weighting simulated. Top: restricted diffusion, bright on DWI and dark on ADC (the acute infarct pattern). Bottom: a lesion with long T2 is bright on DWI but not dark on ADC (T2 shine-through). Real acute-stroke examples are in the ISLES datasets (Chapter 8).*

Rules of thumb:

- **DWI bright and ADC dark**: restricted diffusion. In the right clinical setting, an acute ischaemic stroke.
- **DWI bright and ADC normal or bright**: T2 shine-through, not restriction.
- ADC darkness after a stroke fades over about one to two weeks ("pseudonormalisation"), so ADC also helps date an infarct.
- A lesion bright on DWI but not yet visible on FLAIR suggests a stroke that started within roughly 4.5 hours, which can matter for treatment decisions.

## 4.4 Putting it together: imaging in acute stroke

A typical pathway (it varies between hospitals and countries):

1. **Non-contrast head CT** as soon as the patient arrives, mainly to **exclude haemorrhage**, because clot-dissolving drugs (thrombolysis) are dangerous if the stroke is a bleed. Early ischaemic changes on CT are subtle or absent in the first hours.
2. Often **CT angiography** (to find a blocked large artery that could be removed with a catheter) and sometimes **CT perfusion**.
3. **MRI with DWI and ADC** to confirm the infarct, measure its size and, with FLAIR, estimate its age.

Datasets built around this pathway include RSNA intracranial haemorrhage (CT), CQ500 (CT) and ISLES (stroke lesion segmentation on MRI). See Chapter 8.

## 4.5 Abdominal and body imaging in brief

The same logic applies outside the head:

- **Abdominal CT** (usually portal venous phase) is the default for trauma, acute abdominal pain, cancer staging and organ segmentation datasets (liver, kidney, pancreas, spleen).
- **Abdominal MRI** characterises liver lesions, pancreas, prostate and rectum. It uses many sequences, including Dixon (water/fat separation), DWI and dynamic contrast phases.
- **Chest CT** is the reference for lung nodules, emphysema and pneumonia. MRI is rarely used for lungs because air gives almost no signal.

## 4.6 Key points

1. CT for blood, bone, emergencies and speed; MRI for soft-tissue detail.
2. On CT, acute blood is bright, then fades to isodense and then dark. Use a fixed search pattern.
3. Identify an MRI sequence by the CSF first, then grey versus white matter.
4. Read DWI with ADC: bright plus dark means restriction; bright plus not dark means shine-through.
5. These clinical facts shape dataset composition, label quality and the failure modes of your model.

Hands-on: [notebooks/04_reading_ct_and_mri.ipynb](../notebooks/04_reading_ct_and_mri.ipynb)

Next: [Chapter 5. Medical image file formats](05_file_formats.md)
