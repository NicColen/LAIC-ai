# LAIC-ai · Bird species recognition in field photographs

**How much does a species prediction depend on where the detector draws the box?**

A distant bird may occupy only a few pixels. A tight crop can clip a wing, while a wider crop can include a second bird. This project studies the interaction between **object localization** and **fine-grained classification** in regional bird surveys.

[See the annotation workflow](https://niccolen.github.io/LADA-Showcase/ml/workflow/) · [Explore the split audit](https://niccolen.github.io/LADA-Showcase/LADA-Demo.html) · [Read the dataset design](https://github.com/NicColen/LADA-Showcase/blob/main/docs/engineering.md#dataset-releases)

## From a field image to a species score

In my regional identification work, I used an **RT-DETR** detector fine-tuned on regional imagery to locate birds and trained a supervised classification head on locally annotated examples using a pretrained **BioCLIP 2** image encoder.

| Stage | Input and computation | Output |
| --- | --- | --- |
| Localization | RT-DETR processes a scene, with optional overlapping tiles for distant birds. | Candidate bird boxes and detection scores |
| Crop preparation | Map each box to the orientation-corrected original. Apply a fixed padding and resizing recipe. | One image per eligible bird, linked to its source and box revision |
| Representation | A frozen BioCLIP 2 **ViT-L/14** encodes each crop in the classifier baseline. | A reusable feature vector for each view |
| Classification | Compare a normalized nearest-centroid classifier with a regularized linear probe. | Species scores over a fixed class vocabulary |

A bird can be visible enough to localize while its plumage is too indistinct for a species label. Retaining the detection box and excluding the crop from classifier training preserves that distinction.

## Frozen-feature experiment

The baseline holds the encoder, crop recipe and split fixed. It fits centering statistics on training features only. The **CL2N nearest-centroid** classifier represents each species by a prototype in centered, normalized feature space. The **linear probe** learns a discriminative boundary with fixed regularization.

For both classifiers, the experiment varies how much each observation contributes. Equal weight per crop lets a burst of twenty photographs dominate a single view. Balancing by species and encounter tests how sensitive the classifier is to that sampling pattern.

## What has been measured

A separate engineering pilot timed pretrained **RT-DETR R18 and R50** checkpoints on eight photographs using an RTX 4050 Laptop GPU. Each model processed the full frame alone, and the full frame plus 1,024-pixel tiles with 25% overlap. The regional fine-tuned checkpoint was outside this timing study.

| Detector | Full frame, median | Full frame plus tiles, median |
| --- | ---: | ---: |
| RT-DETR R18 | 38.8 ms | 274.4 ms |
| RT-DETR R50 | 57.2 ms | 410.7 ms |

The timings include preprocessing, inference and proposal merging. They exclude model loading, image decoding and report generation. Tiling also produced partial detections at tile boundaries. Whether the extra computation improves small-bird recall requires a separate comparison on fully reviewed scenes.

The frozen BioCLIP 2 pipeline ran on synthetic paired crops to check feature extraction and classifier integration. The public repository contains this methods summary. Training code, survey images and checkpoints remain outside it.

## Planned paired evaluation

1. **Measure localization.** On complete scenes, count missed birds and false proposals, including proposals on reviewed empty frames. Break out recall by bird size.
2. **Isolate classification.** Classify reviewer-defined crops first. Repeat with detector crops matched to the same birds, holding the classifier fixed. Report top-1 and top-3 accuracy, per-species recall and encounter counts.
3. **Evaluate the whole pipeline.** Return to all reference birds, including detector misses. Count a success only when a matched prediction also identifies the species correctly. Report unmatched detections separately.

[The LADA split policy](https://github.com/NicColen/LADA-Showcase/blob/main/docs/routes/ml-data-integrity.md) groups linked photographs before partitioning. A separate site holdout would test transfer to new backgrounds and survey conditions. No regional accuracy estimate is reported here.
