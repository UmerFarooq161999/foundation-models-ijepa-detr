# Foundation Models for Computer Vision: I-JEPA + DETR Integration

**CARISSMA, Technische Hochschule Ingolstadt (THI)** · 03/2025 – 03/2026

> This repository documents the project. The source code is not included.

## Overview

This project explores whether a self-supervised foundation model can serve as the visual backbone for object detection in driving scenes. An I-JEPA (Image-based Joint-Embedding Predictive Architecture) encoder is pre-trained on BDD100K without labels and then integrated into DETR (DEtection TRansformer) in place of its ResNet backbone.

## What I did

**Pre-training:** trained an I-JEPA context encoder on BDD100K driving scenes using self-supervised masked prediction (60% of image patches masked, MSE loss in embedding space), with no labels required.

**Backbone integration:** developed a custom wrapper that reshapes I-JEPA's 768-dimensional ViT embeddings into DETR-compatible feature maps, replacing DETR's ResNet backbone with the self-supervised encoder.

**Detection:** demonstrated end-to-end object detection on I-JEPA features, showing that self-supervised representations can be used for detection where labelled traffic data is limited.

**Embedding analysis:** validated the learned embeddings with 3D t-SNE projections, which showed clusters for semantic classes (car, pedestrian, traffic light).

**Team contribution:** contributed to the team's DETR (ResNet-101) fine-tuning on BDD100K: AP rose to 0.21 and AR to 0.28 over 35 epochs, with clear gains for cars, trucks and buses; analysed limitations such as small-object detection.

## Tech stack

PyTorch · I-JEPA · DETR · Vision Transformer (ViT) · BDD100K · COCO metrics · t-SNE
