# Chapter 3. How MRI works

Magnetic resonance imaging (MRI) uses a strong magnet, radio waves and the hydrogen nuclei (protons) in water and fat. It uses no ionising radiation and gives far better soft-tissue contrast than CT. In exchange, **MRI intensities have no physical units**: the same tissue can have very different values on two scanners, or even on the same scanner on two days. Most of the extra preprocessing MRI needs comes from this one fact.

## 3.1 Protons in a magnetic field

![MRI signal card](../figures/27_mri_signal_card.png)

*Figure 3.1. How MRI makes a signal. Protons line up with the main field B0. A radio-frequency (RF) pulse tips them over. As they relax back, they emit a signal. T1 describes how fast they regrow along B0, and T2 how fast they lose sync with each other.*

1. **Alignment.** A hydrogen nucleus behaves like a tiny spinning magnet. In the scanner's main field **B0** (typically 1.5 T or 3 T, tens of thousands of times the Earth's field), slightly more protons align with the field than against it. This gives a net magnetisation **M0** along B0, proportional to the **proton density (PD)**.
2. **Precession.** The protons wobble (precess) around B0 at the **Larmor frequency**, `f = 42.58 MHz/T x B0`: about 64 MHz at 1.5 T and 128 MHz at 3 T.
3. **Excitation.** An RF pulse at exactly that frequency tips the magnetisation away from B0, for example by 90 degrees into the transverse plane.
4. **Signal.** The rotating transverse magnetisation induces a voltage in the receiver coil. That voltage is the MR signal.
5. **Relaxation.** After the pulse, two independent processes return the system to equilibrium.

## 3.2 T1 and T2 relaxation

- **T1 (longitudinal, spin-lattice) relaxation**: the magnetisation regrows along B0, `Mz(t) = M0 (1 - exp(-t / T1))`. Fat recovers quickly (short T1); water and CSF recover slowly (long T1).
- **T2 (transverse, spin-spin) relaxation**: the protons get out of phase and the transverse signal decays, `Mxy(t) = M0 exp(-t / T2)`. Free water keeps its phase for a long time (long T2); tissues lose it quickly (short T2).
- **T2\*** is the faster decay seen when local field inhomogeneities also dephase the protons. Gradient-echo sequences are T2\*-sensitive; spin-echo sequences use a refocusing pulse to undo the inhomogeneity part.

T1 is always longer than T2 for the same tissue.

![Relaxation curves](../figures/07_mri_relaxation.png)

*Figure 3.2. (a) Larmor frequency grows linearly with field strength. (b) T1 recovery and (c) T2 decay for four tissues at approximately 1.5 T.*

| Tissue (approx. 1.5 T) | T1 (ms) | T2 (ms) |
|------------------------|---------|---------|
| Fat | 260 | 80 |
| White matter | 600 to 800 | 70 to 90 |
| Grey matter | 900 to 1100 | 90 to 110 |
| CSF | 3000 to 4500 | 1500 to 2200 |
| Liver | about 500 | about 40 |

T1 values lengthen at higher field strength; T2 changes little. Published values vary widely with measurement method.

## 3.3 Contrast weighting: TR and TE

The scanner repeats excitations every **TR** (repetition time) and listens for the echo at **TE** (echo time). For a spin-echo sequence the signal is approximately:

```
S = PD * (1 - exp(-TR / T1)) * exp(-TE / T2)
```

Choosing TR and TE decides which tissue property dominates:

| Weighting | TR | TE | Bright | Dark |
|-----------|----|----|--------|------|
| **T1-weighted** | short (400 to 700 ms) | short (10 to 20 ms) | fat, white matter, gadolinium, subacute blood | CSF, oedema |
| **T2-weighted** | long (> 2500 ms) | long (80 to 120 ms) | CSF, oedema, most lesions | fat (moderately), bone, air |
| **Proton density** | long | short | tissues with more protons | |

Short TR leaves no time for slow-T1 tissues to recover, so they stay dark on T1. Long TE gives fast-T2 tissues time to decay, so only long-T2 (watery) tissues stay bright on T2.

![MRI contrasts](../figures/08_mri_contrasts.png)

*Figure 3.3. Real MRI. Top: a healthy volunteer scanned with T1, T2 and PD weighting, and another person after gadolinium. Bottom: a patient with a chronic stroke (T1, T2, FLAIR) and a glioma after gadolinium. Within a person the anatomy is fixed; only TR, TE and the sequence type change. Notebook 03 reproduces the same effect with the signal equation on a phantom.*

## 3.4 The sequences you will meet

| Sequence | What it shows | Typical use |
|----------|---------------|-------------|
| T1 (often 3D MPRAGE, SPGR) | anatomy, grey/white boundary | brain morphometry, registration target |
| T2 (fast/turbo spin echo) | fluid and most pathology | general screening |
| **FLAIR** | T2 with CSF signal nulled by an inversion pulse | white matter lesions, oedema, tumours near the ventricles |
| **T1 post-gadolinium (T1Gd, T1c, T1CE)** | regions where the blood-brain barrier is leaky | enhancing tumour, infection, active inflammation |
| **DWI and ADC** | how freely water molecules move | acute stroke, abscess, highly cellular tumours |
| **GRE T2\* and SWI** | magnetic susceptibility (iron, blood products, calcium) | microbleeds, haemorrhage, venous structures |
| STIR, fat-saturated T2 | T2 with fat suppressed | musculoskeletal, oedema near fat |
| DCE, DSC perfusion | contrast passage over time | tumour grading, stroke penumbra |
| MR angiography | vessels | aneurysms, stenoses |
| Diffusion tensor imaging (DTI) | direction of water diffusion | white matter tracts |
| Dixon | separate water and fat images | body MRI |

The BraTS brain-tumour datasets supply four sequences per patient: **T1, T1Gd, T2 and FLAIR**, and networks take them as four input channels.

### FLAIR in one line

An inversion pulse flips the magnetisation upside down. The scanner waits an inversion time **TI** chosen so that CSF is passing through zero, then acquires a T2-weighted image. For a tissue with relaxation time T1 and a long TR, the null point is `TI = T1 ln 2`; for CSF (T1 about 4000 ms) that is about 2800 ms, and somewhat shorter (about 2400 ms) at the TR of 9000 ms used here. `medimg.synthetic.flair_null_ti` computes it for any TR.

### Diffusion: DWI and ADC

Diffusion-weighted imaging adds strong gradient pulses that make the signal drop wherever water molecules move freely. The strength of the weighting is the **b-value** (typically b = 1000 s/mm2):

```
S_DWI = S_T2 * exp(-b * ADC)
```

- The **apparent diffusion coefficient (ADC)** is computed from two or more b-values and is reported in mm2/s (normal white matter about 0.7 x 10^-3 mm2/s, CSF about 3 x 10^-3 mm2/s). ADC is one of the few MRI quantities with physical units.
- **Restricted diffusion** (for example swollen cells in an acute stroke) means low ADC: **bright on DWI and dark on ADC**.
- Because the DWI image still carries T2 weighting, a lesion with a very long T2 can look bright on DWI even though diffusion is normal. This is **T2 shine-through**, and you tell it apart by checking that ADC is not dark. Chapter 4 shows both cases.

### Susceptibility: GRE and SWI

Iron in blood breakdown products, calcium and metal distort the local magnetic field. T2\*-weighted gradient echo (GRE) and susceptibility-weighted imaging (SWI) turn this into dark spots that look larger than the real lesion ("blooming"). They detect tiny microbleeds invisible on other sequences; SWI phase information can help separate calcium from blood.

### Gadolinium contrast

Gadolinium-based contrast agents shorten T1, so tissue that takes them up becomes bright on post-contrast T1. In the brain, the agent normally stays inside the vessels; it leaks only where the blood-brain barrier is broken (tumour, infection, inflammation, subacute infarct). Enhancement patterns (ring, nodular, leptomeningeal) carry diagnostic meaning. Clinicians use contrast cautiously in severe kidney disease and in pregnancy.

## 3.5 Spatial encoding and k-space

The receiver coil sees one signal from the whole body. To form an image, the scanner applies **magnetic field gradients** so that the precession frequency and phase depend on position. What is actually measured is the Fourier transform of the image, called **k-space**. The image is recovered with an inverse Fourier transform.

![k-space](../figures/09_mri_kspace.png)

*Figure 3.4. k-space of a real T2-weighted slice. The centre of k-space holds contrast (low spatial frequencies); the periphery holds edges and detail. Skipping lines speeds up the scan but causes aliasing if reconstructed naively.*

Each phase-encoding line costs one TR, so scan time grows with resolution. Ways to go faster include parallel imaging (several receiver coils, for example SENSE and GRAPPA), compressed sensing and, increasingly, deep-learning reconstruction from undersampled k-space (the fastMRI dataset was created for this). `medimg.physics.cartesian_mask` reproduces the fastMRI style of undersampling.

## 3.6 Field strength

| Field | Typical use | Notes |
|-------|-------------|-------|
| 0.05 to 0.5 T (low field, portable) | point-of-care, low-resource settings | cheaper, safer, lower SNR and resolution |
| 1.5 T | the clinical workhorse | robust, fewer artifacts |
| 3 T | neuro and research | higher SNR, more susceptibility and B1 artifacts |
| 7 T | research, some clinical use | very high resolution, strong inhomogeneity |

SNR grows roughly linearly with field strength. Models trained only on 3 T data often degrade on 1.5 T or low-field data; this **domain shift** is a central topic in Chapter 11. `medimg.synthetic.simulate_low_field` gives a crude version of the effect.

## 3.7 Why MRI intensities need normalisation

The number stored in an MRI voxel depends on the coil, receiver gain, sequence parameters, software version and post-processing. Consequences:

- Never use fixed thresholds across scans.
- Normalise **each scan** (for example z-score inside a foreground mask, or percentile scaling).
- Expect **bias fields**: smooth intensity shading from coil sensitivity, corrected with N4 (Chapter 7).
- Quantitative maps (ADC, T1 maps, T2 maps) are the exception: they have units and can be compared, with care.

## 3.8 Artifacts

![MRI artifacts](../figures/10_mri_artifacts.png)

*Figure 3.5. MRI artifacts simulated on a real T1-weighted slice.*

- **Bias field (intensity inhomogeneity)**: smooth shading across the image.
- **Noise**: MRI magnitude images have Rician noise, which is not zero-mean in the background.
- **Motion**: ghost copies along the phase-encoding direction.
- **Gibbs ringing**: ripples next to sharp edges caused by truncating k-space.
- **Wrap-around (aliasing)**: anatomy outside the field of view folds back into the image.
- **Susceptibility**: signal loss and distortion near air-bone interfaces and metal; strongest in GRE and echo-planar (DWI) images.
- **Chemical shift**: fat and water signals misregistered by a few pixels.

## 3.9 Safety, briefly

MRI uses no ionising radiation, but the magnet is always on. Ferromagnetic objects become projectiles, and some implants and devices are unsafe or need specific conditions ("MR conditional"). RF energy heats tissue, and gradient switching is loud. None of this affects your code, but it explains why some patient groups are under-represented in MRI datasets.

## 3.10 Key points

1. MRI signal comes from protons and depends on PD, T1, T2 and the sequence settings TR, TE and TI.
2. T1: fat bright, CSF dark. T2: CSF bright. FLAIR: T2 with CSF dark. DWI and ADC: read together.
3. MRI intensities are arbitrary: normalise per scan and correct bias fields.
4. Field strength, vendor and protocol create domain shift between datasets.

Hands-on: [notebooks/03_mri_physics_and_sequences.ipynb](../notebooks/03_mri_physics_and_sequences.ipynb)

Next: [Chapter 4. Reading CT and MRI like a clinician](04_reading_ct_and_mri.md)
