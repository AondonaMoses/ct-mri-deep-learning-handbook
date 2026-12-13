# Chapter 2. How CT works

Computed tomography (CT) measures how strongly each small volume of the body absorbs X-rays. Its great advantage for machine learning is that **CT intensities have physical units** (Hounsfield units), so a value of 0 means "like water" on every calibrated scanner in the world. MRI has no such property (Chapter 3).

## 2.1 X-ray attenuation

When an X-ray beam passes through matter, some photons are absorbed or scattered. For a narrow monochromatic beam crossing a uniform material of thickness *L*, the transmitted intensity follows the **Beer-Lambert law**:

```
I = I0 * exp(-mu * L)
```

where `I0` is the incoming intensity and `mu` is the **linear attenuation coefficient** (units 1/cm). Through a body made of many tissues, the exponent becomes the sum (integral) of `mu` along the ray. Dense materials with high atomic number, such as bone and iodine contrast, have high `mu`; air has almost none.

![CT principle](../figures/02_ct_principle.png)

*Figure 2.1. (a) A CT gantry: the X-ray tube and the detector array rotate around the patient. (b) The intensity of one ray falls as it crosses fat, soft tissue, bone and lung.*

A single X-ray (a radiograph) squashes the whole body onto one plane, so structures overlap. CT solves this by measuring from many angles.

## 2.2 From projections to an image

1. The tube and detector rotate around the patient (typically in under half a second per rotation).
2. At each angle the detector records a **projection**: one line integral of `mu` per detector element, obtained as `-log(I / I0)`.
3. Stacking projections from all angles gives a **sinogram** (each point in the body traces a sine wave across it).
4. A reconstruction algorithm turns the sinogram back into a map of `mu`. The classical method is **filtered back-projection (FBP)**: each projection is sharpened with a ramp filter and smeared back across the image. Modern scanners also use **iterative** and **deep-learning reconstruction**, which reduce noise at low dose.

![CT reconstruction](../figures/03_ct_sinogram_reconstruction.png)

*Figure 2.2. Projections simulated from a real chest CT slice with `medimg.physics`. Without the filter, back-projection gives a blurred image (c). With it, the slice is recovered (d). With too few angles, streaks appear (e).*

Modern **helical** (spiral) scanners move the table continuously while the gantry rotates, and multi-row detectors (64 to 320 rows) cover a whole organ in seconds. The result is a stack of axial slices, often reconstructed at 0.5 to 5 mm thickness.

## 2.3 Hounsfield units

The reconstructed `mu` values are rescaled so that water and air have fixed values:

```
HU = 1000 * (mu - mu_water) / (mu_water - mu_air)
```

So water = 0 HU and air = -1000 HU by definition. Everything else falls where its attenuation puts it.

![Hounsfield scale](../figures/04_hounsfield_scale.png)

*Figure 2.3. Typical Hounsfield ranges. Values shift with tube voltage (kV), scanner and contrast timing, so treat them as guides.*

Practical consequences for machine learning:

- You can **threshold** CT meaningfully: `hu < -500` is roughly air and lung, `hu > 300` is roughly bone or contrast.
- Intensity normalisation can be **fixed** across the dataset (clip to a HU range, then scale) instead of per-image.
- The scanner stores integers, not HU. Every DICOM CT slice carries `RescaleSlope` and `RescaleIntercept`, and `HU = stored_value * slope + intercept`. A typical intercept is -1024. Forgetting this step shifts every value by about a thousand.
- Pixels outside the reconstruction circle are often set to a padding value such as -2000 or -3024. Clip these before training.

## 2.4 Windowing

A monitor shows about 256 grey levels and the eye distinguishes far fewer, but CT spans over 4000 HU. Radiologists therefore view a **window**: a HU interval mapped from black to white. A window is described by its **level** (centre, L) and **width** (W).

![CT windowing](../figures/05_ct_windowing.png)

*Figure 2.4. One real contrast-enhanced chest CT slice under four windows. Bottom: the mapping from HU to display grey level.*

| Window | Level | Width | Use |
|--------|-------|-------|-----|
| Brain | 40 | 80 | grey/white matter, acute stroke |
| Subdural | 75 | 215 | thin blood collections near the skull |
| Soft tissue / abdomen | 40 to 50 | 350 to 400 | organs, muscles |
| Liver | 60 | 160 | subtle liver lesions |
| Mediastinum | 50 | 350 | heart and vessels |
| Lung | -600 | 1500 | lung parenchyma, nodules |
| Bone | 400 | 1800 | fractures, bone lesions |

Exact values differ between hospitals. In code (`medimg.preprocessing`):

```python
from medimg.preprocessing import apply_window, multi_window
display = apply_window(hu, level=40, width=400)
channels = multi_window(hu, ("brain", "subdural", "bone"))
```

Two common strategies for network input:

1. **One wide clip**, for example [-1000, 1000] HU scaled to [0, 1], or the dataset's 0.5th to 99.5th percentile of foreground HU (nnU-Net's approach). Keeps all information.
2. **Several windows as channels** (for example brain, subdural and bone for head CT haemorrhage detection). Gives the network the same views a radiologist uses; works well with ImageNet-pretrained 3-channel models.

## 2.5 Contrast agents and phases

Iodine-based contrast injected into a vein makes blood and well-perfused tissue brighter on CT. The timing after injection determines what is bright:

- **Non-contrast**: no injection. Needed for bleeding and calcification.
- **Arterial phase** (about 20 to 35 s): arteries very bright; useful for some liver tumours.
- **Portal venous phase** (about 60 to 75 s): liver and veins enhanced; the standard abdominal scan.
- **Delayed phase** (minutes): contrast in the kidneys and urinary tract.

A model trained on portal venous scans may fail on non-contrast scans because organ intensities differ by 50 HU or more. Record the phase as metadata and check it when you combine datasets. The synthetic phantom in this repository imitates a portal venous scan.

## 2.6 Acquisition parameters that matter

| Parameter | Effect on images |
|-----------|------------------|
| Tube voltage (kVp, typically 80 to 140) | changes contrast and slightly shifts HU of dense materials |
| Tube current x time (mAs) | dose; lower dose means more noise |
| Slice thickness | thin slices are sharper but noisier; thick slices suffer partial volume |
| Reconstruction kernel | "soft" kernels smooth; "sharp" (bone, lung) kernels enhance edges and noise |
| Pitch, rotation time | affect motion artifacts and coverage |
| Field of view and matrix (usually 512 x 512) | in-plane pixel size, typically 0.5 to 0.9 mm |

Dual-energy and photon-counting CT acquire at two or more energies and can produce material maps (iodine, calcium) and virtual monoenergetic images. Treat them as different input distributions.

## 2.7 Artifacts

![CT artifacts](../figures/11_ct_artifacts.png)

*Figure 2.5. (a, b) Quantum noise at very low dose, simulated from a real chest slice. (c) Real streak artifacts from metal subdural electrodes in a head CT. (d, e) A real chest CT before and after averaging slices to 12 mm: partial volume blur.*

- **Noise** rises as dose falls. Low-dose screening CT looks grainier than diagnostic CT.
- **Metal** (implants, dental fillings, surgical clips) blocks almost all photons and creates dark and bright streaks.
- **Beam hardening**: low-energy photons are absorbed first, so dense regions cause cupping and dark bands between bones (common in the posterior fossa of the head).
- **Partial volume**: a voxel containing two tissues takes an average value, blurring small structures, especially with thick slices.
- **Motion**: breathing, heartbeat or patient movement cause blurring, doubling or streaks.
- **Truncation**: a body larger than the field of view gives bright edges.

Models can learn to ignore artifacts if they appear in training data; they fail when artifacts are new. Inspect a sample of each dataset before training.

## 2.8 Radiation dose

CT uses ionising radiation. Typical effective doses are a few millisieverts (a head CT about 2 mSv, an abdominal CT about 8 to 10 mSv). This is why low-dose CT and denoising are active research areas, and why paediatric CT protocols differ from adult ones.

## 2.9 Key points

1. CT measures X-ray attenuation and reports it in Hounsfield units, which are comparable across scanners.
2. Always apply `RescaleSlope` and `RescaleIntercept` when reading DICOM.
3. Windowing is a display choice; for networks, clip to a fixed HU range or stack several windows.
4. Contrast phase, slice thickness and kernel change the image distribution. Record them.

Hands-on: [notebooks/02_ct_physics_and_hounsfield.ipynb](../notebooks/02_ct_physics_and_hounsfield.ipynb)

Next: [Chapter 3. How MRI works](03_mri_physics.md)
