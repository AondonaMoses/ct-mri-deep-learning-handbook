# Chapter 12. Pitfalls, ethics and reporting

## 12.1 The twenty most common mistakes

**Data handling**

1. Sorting DICOM slices by file name or `InstanceNumber`.
2. Forgetting `RescaleSlope` / `RescaleIntercept` (CT off by about 1000 HU).
3. Ignoring voxel spacing in display, resampling or metrics.
4. Left-right flips from mixing SimpleITK and nibabel array orders.
5. Saving predictions with an identity affine.
6. Interpolating label maps linearly.
7. Exporting CT to 8-bit PNG and losing HU.
8. Mixing contrast phases or sequences without knowing it.

**Experimental design**

9. Splitting by slice or scan instead of by patient.
10. Tuning on the test set.
11. No external (other-site) test set.
12. Comparing against weak baselines instead of nnU-Net or a well-tuned ResNet.
13. Reporting only the mean Dice, without distributions or confidence intervals.
14. Ignoring empty-label cases or handling them inconsistently.

**Interpretation**

15. Shortcut learning: the model uses scanner text, rulers, positioning, or hospital-specific artifacts that correlate with the label instead of anatomy. Check saliency maps and stratified results.
16. Treating labels as perfect truth; ignoring inter-rater variability.
17. Assuming high AUROC means clinical usefulness; ignoring prevalence and the operating point.
18. Ignoring calibration.
19. Evaluating on a population unlike the deployment population.
20. Claiming clinical readiness from a retrospective single-site study.

## 12.2 Ethics and data protection

- **Consent and approval**: retrospective use of clinical images normally needs ethics committee approval; prospective collection needs informed consent.
- **De-identification**: headers, burned-in text and faces (Chapter 5.6).
- **Data protection law**: for example GDPR (EU/UK), HIPAA (US) and the Nigeria Data Protection Act. Data-sharing agreements specify what you may do.
- **Fairness**: report performance across sex, age, ethnicity (where recorded and appropriate), sites and scanner types. Under-represented groups and low-resource settings (for example lower-field MRI, older CT scanners) are where models most often fail.
- **Transparency**: share code, and model weights and data where allowed.

## 12.3 Regulation in brief

Software that informs diagnosis or treatment is regulated as a medical device in most jurisdictions (for example FDA in the US, the MDR in the EU, and national agencies elsewhere). Research code is not a medical device, but if you plan clinical deployment, involve clinicians and regulatory experts early.

## 12.4 Reporting guidelines

When you write up your work, follow the relevant checklist:

- **CLAIM**: Checklist for Artificial Intelligence in Medical Imaging.
- **TRIPOD+AI**: prediction model studies.
- **STARD-AI** / STARD: diagnostic accuracy studies.
- **Metrics Reloaded**: choosing and reporting validation metrics.
- **MI-CLAIM**, **CONSORT-AI** and **SPIRIT-AI** for clinical trials of AI interventions.

At minimum report: data sources and patient characteristics, inclusion and exclusion criteria, acquisition parameters, labelling protocol and annotators, preprocessing, split strategy, model and training details, metrics with confidence intervals, external validation and failure analysis.

## 12.5 Working with clinicians

- Ask what decision the model would support, and what error is acceptable.
- Ask them to review failure cases, not only to label data.
- Learn their vocabulary (Chapters 1 and 4); it builds trust quickly.
- Credit annotators and clinical collaborators properly.

## 12.6 Where to go next

- Reproduce an nnU-Net baseline on an MSD task, then try to beat it honestly.
- Read a recent MICCAI paper in your area and check it against the CLAIM checklist.
- Join a challenge on grand-challenge.org or Synapse.
- Contribute to open tools: MONAI, TorchIO, nnU-Net, 3D Slicer.

Back to the [README](../README.md).
