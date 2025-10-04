# LABRAM Fine-tuning for Cross-Subject Auditory Attention Decoding

---

## Overview

This project implements fine-tuning of the **Large Brain Model (LABRAM)** for cross-subject auditory attention decoding on the MM-AAD dataset. The task is to classify which speaker (left or right) a subject is attending to based on 1-second EEG windows, evaluated in a challenging cross-subject scenario where training and validation subjects are completely separate.

### Motivation

- **Challenge**: Cross-subject EEG generalization is extremely difficult due to individual brain variability
- **Approach**: Leverage LABRAM's pre-trained representations (2,500+ hours of EEG data) via transfer learning
- **Goal**: Achieve better-than-random performance on unseen subjects without hand-crafted features

---

## Finetuning (specific files) 
- mmaad_dataset.py
- modeling_finetune.py
- modeling_pretrain.py
- finetune.py

## Dataset

### MM-AAD (Multi-Modal Auditory Attention Detection)

**Source**: [EEG-AAD 2026 Challenge](https://fchest.github.io/icassp-aad/)

**Specifications**:
- **Total subjects**: 40
  - Training/Validation: 30 subjects (s1-s30)
  - Test: 10 subjects (s31-s40, held out)
- **Task**: Binary classification (Left speaker = 0, Right speaker = 1)
- **Sampling rate**: 128 Hz (original), resampled to 200 Hz for LABRAM
- **Decision window**: 1 second (128 samples)
- **Samples per subject**: 6,580 windows
- **Total training samples**: 184,240 (28 subjects)
- **Total validation samples**: 13,160 (2 subjects)

### Preprocessing Pipeline

Data was already preprocessed by the challenge organizers:
1. Bandpass filter: 0.1-50 Hz
2. Notch filter: 50 Hz (powerline noise removal)
3. ICA-based ocular artifact removal
4. Downsampled to 128 Hz
5. Segmented into 1-second windows

**No additional preprocessing was applied** - data was used as-is to respect the clean, preprocessed nature.

### Channel Configuration

32 EEG channels following the 10-20 international system:
```python

**Rationale**: 93% training / 7% validation split maximizes training data while maintaining held-out subjects for unbiased evaluation.

---

## Model Architecture

### LABRAM-Base

**Large Brain Model** - A foundation model for EEG signal analysis.

**Pre-training**:
- **Data**: 2,500+ hours of diverse EEG data from ~20 datasets
- **Method**: Masked EEG modeling (similar to BERT for NLP)
- **Approach**: Vector-quantized neural spectrum prediction

**Architecture**:
- **Total parameters**: 5,820,338 (~5.8M)
- **Transformer blocks**: 12 layers
- **Hidden dimension**: 200
- **Attention heads**: 10 per layer
- **Patch size**: 200 samples (1 second at 200 Hz)
- **Input**: (batch, 32 channels, 1 patch, 200 timepoints)
- **Output**: (batch, 2 classes) for binary classification

### Transfer Learning Strategy

LABRAM processes EEG via:
1. **Patch embedding**: Temporal convolution over 200-sample windows
2. **Positional encoding**: Spatial (channel) + temporal embeddings
3. **Transformer encoding**: 12-layer self-attention across channels
4. **Classification head**: Linear layer (200 dim → 2 classes)
