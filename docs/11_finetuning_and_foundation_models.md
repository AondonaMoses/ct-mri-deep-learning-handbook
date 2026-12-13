# Chapter 11. Transfer learning, fine-tuning and foundation models

Labelled medical data is expensive. Transfer learning reuses what a model learned elsewhere so you need fewer labels for your task.

## 11.1 Strategies

![Fine-tuning strategies](../figures/24_finetuning_strategies.png)

*Figure 11.1. From training everything from scratch to updating only a new task head.*

| Strategy | What is trained | When |
|----------|-----------------|------|
| From scratch | everything | large in-domain dataset; or 3D models with no suitable pretrained weights |
| Linear probe | only the new head | very few labels; to test how good pretrained features are |
| Partial fine-tuning | later layers + head | few labels; source and target fairly similar |
| Full fine-tuning | everything, with a small learning rate | moderate labels; the usual best choice |
| Discriminative learning rates | everything, smaller rates for early layers | a good compromise |
| Parameter-efficient (adapters, LoRA) | small inserted modules | very large foundation models |

In PyTorch:

```python
from medimg.models import resnet18_for_medical, set_trainable
model = resnet18_for_medical(in_channels=1, n_classes=2, pretrained=True)

set_trainable(model, False)            # freeze everything
set_trainable(model.fc, True)          # linear probe

param_groups = [                       # discriminative learning rates
    {"params": model.layer4.parameters(), "lr": 1e-4},
    {"params": model.fc.parameters(), "lr": 1e-3},
]
```

Practical tips:

- Use a **learning rate 10 to 100 times smaller** than for training from scratch, and short warm-up.
- Freeze batch-norm statistics (`model.eval()` for BN layers) if your batches are tiny.
- Keep preprocessing consistent with the pretraining (input channels, intensity range, spacing).
- Always compare against training from scratch on the same split: pretraining does not always help.

## 11.2 Which pretrained weights?

**ImageNet (2D natural images).** Works surprisingly well for 2D slice classification. Adapt the first convolution for grey-scale input (sum the RGB filters, as `resnet18_for_medical` does) or repeat the slice / stack three CT windows as three channels.

**Medical 3D pretraining.** Self-supervised models pretrained on thousands of unlabelled CT or MRI scans: Models Genesis, Swin UNETR's self-supervised weights, and the MONAI Model Zoo bundles. Usually better than ImageNet for 3D segmentation.

**Task-specific models.** Fine-tuning a model already trained for a related task (for example a brain-tumour segmenter trained on BraTS adult glioma, adapted to paediatric or sub-Saharan African data) is often the most effective option.

**Your own pretraining.** If you have many unlabelled scans, self-supervised pretraining (masked autoencoders, contrastive learning) on them, then fine-tuning on the labelled subset, is a strong strategy.

## 11.3 Foundation models

Foundation models are trained on very large, diverse datasets and can be used directly or adapted.

| Model | Type | Use |
|-------|------|-----|
| **TotalSegmentator** | nnU-Net trained on 100+ CT (and MRI) structures | ready-made organ masks: pseudo-labels, cropping, features |
| **SAM / SAM 2** | promptable segmentation (natural images) | interactive annotation; weak on medical images without adaptation |
| **MedSAM, SAM-Med2D/3D** | SAM fine-tuned on medical images | box- or point-prompted segmentation |
| SegVol, VISTA3D | 3D promptable / universal CT segmentation | volumetric interactive or automatic segmentation |
| Vision-language models | report generation, retrieval, zero-shot classification | research stage; check validation carefully |

These change fast. Check the current versions, licences (some forbid commercial use) and the populations they were trained on.

Useful ways to use them even if you train your own model:

- generate **pseudo-labels** to bootstrap annotation, then correct them by hand;
- crop to an organ of interest before a specialised model;
- extract features for classification with a small labelled set.

## 11.4 Domain shift

A model trained at one hospital often degrades at another. Sources of shift:

| Source | Example |
|--------|---------|
| Scanner vendor and model | Siemens vs GE vs Philips reconstruction differences |
| Field strength | 3 T training, 1.5 T or low-field deployment |
| Protocol | slice thickness, contrast phase, sequence parameters |
| Population | age, disease prevalence and severity, body habitus |
| Labelling | different annotators or guidelines |
| Image quality | motion, noise, artifacts more common in some settings |

Ways to cope:

1. **Measure it**: evaluate per site; keep at least one external test set.
2. **Augment** for the expected shift (noise, blur, bias field, resolution, contrast).
3. **Normalise** robustly (per-scan normalisation for MRI, consistent resampling).
4. **Fine-tune** on a small labelled set from the target site (often 10 to 30 cases help substantially).
5. **Harmonise** (intensity harmonisation, image translation), or use domain adaptation methods.
6. **Monitor** after deployment.

Notebook 10 demonstrates a simple version: a 3D U-Net trained on "high-field" synthetic data is tested on simulated low-field data, then fine-tuned with a few target cases and compared with training from scratch on those cases alone.

## 11.5 Key points

1. Fine-tune with small learning rates; compare against from-scratch training.
2. Use medical pretrained weights for 3D tasks when available.
3. Foundation models are excellent tools for pseudo-labelling and cropping; validate them on your data.
4. Expect domain shift and evaluate on external data.

Hands-on: [notebooks/10_finetuning_and_domain_shift.ipynb](../notebooks/10_finetuning_and_domain_shift.ipynb)

Next: [Chapter 12. Pitfalls, ethics and reporting](12_pitfalls_ethics_reporting.md)
