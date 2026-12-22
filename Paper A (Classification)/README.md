# Age Group Estimation from Facial Images — Space & Time Efficient CNN

A clean, modular, Kaggle-ready TensorFlow/Keras reproduction of:

> **Alsaleh A, Perkgoz C. (2023).** *"A space and time efficient convolutional neural network for age group estimation from facial images."* **PeerJ Computer Science**, 9:e1395. DOI: [10.7717/peerj-cs.1395](https://doi.org/10.7717/peerj-cs.1395)

---

## Overview

This project implements the lightweight 7-convolutional / 2-fully-connected (`7C2FC`) CNN proposed by Alsaleh & Perkgoz (2023) for 8-class facial age-group estimation across all four image-resolution experiments (**Case-I** through **Case-IV**). Every layer, parameter count, activation, initializer, `BatchNormalization` axis, and training hyperparameter was cross-checked directly against both the published paper (Tables 1–6) and the authors' official pretrained `.h5` models and notebooks (`AE/Case-I` to `AE/Case-IV`).

### Dataset & Preprocessing
- **Source**: Combined **UTKFace** + **Facial-Age** datasets — **33,486** unconstrained face images (`200 × 200` pixels).
- **Age Groups (8 Classes)**: `0-2`, `3-7`, `8-14`, `15-20`, `21-27`, `28-45`, `46-65`, `66+`.
- **Stratified Splits**:
  - Training (70% = 23,440 images), augmented 10× (flips + rotations) → **234,400** training images (`filenames_age_target_train_augmented.csv`)
  - Validation (22.5%) → **7,534** images (`filenames_age_target_valid.csv`)
  - Test (7.5%) → **2,512** images (`filenames_age_target_test.csv`)
- **Preprocessing Pipeline**:
  1. Decode JPEG as 1-channel grayscale (`channels=1`).
  2. Resize to target case resolution (`200×200`, `100×100`, `50×50`, or `25×25`).
  3. Min-max normalize pixel values to `[0, 1]` (`/ 255.0`).
  4. One-hot encode labels across 8 classes.
  5. Mini-batch size `50`, `Adam(lr=0.001)`, `categorical_crossentropy`, `100` epochs, `GlorotUniform` kernel initialization.

---

## Verified Architecture Details (Cases I–IV)

Direct inspection of the official `.h5` checkpoints revealed three essential details needed to reproduce the exact parameter counts in Table 4 of the paper:

1. **`BatchNormalization(axis=1)`**: Every `BatchNormalization` layer in the authors' models sets `axis=1` (`momentum=0.99`, `epsilon=0.001`) on `channels_last` tensors `(None, H, W, C)`, yielding `4 × H` parameters on convolutional feature maps and `4 × 128 = 512` parameters after the first `Dense(128)` layer.
2. **Case-III (`50 × 50`)**: Removes **only `MaxPooling2D_4`** (keeping `Conv2D_4(256)` + `BatchNormalization_4` at `6 × 6` right before `GlobalMaxPooling2D`).
3. **Case-IV (`25 × 25`)**: Removes the **entire 128-filter Block 3** (`Conv2D_3`, `BatchNormalization_3`, `Conv2D_32`, `BatchNormalization_32`, `MaxPooling2D_3`) **and `MaxPooling2D_4`**, connecting `MaxPooling2D_2` (`6 × 6 × 64`) directly to `Conv2D_4(256)` → `BatchNormalization_4` → `GlobalMaxPooling2D`.

| Case | Input Shape | Layers | Total Params | Trainable Params | Non-Trainable Params | Structural Change vs. Case-I |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Case-I** | `200 × 200 × 1` | 23 | `618,940` | `617,234` | `1,706` | Full 7C2FC architecture (Table 4) |
| **Case-II** | `100 × 100 × 1` | 23 | `617,488` | `616,508` | `980` | Same layers, `100 × 100` input |
| **Case-III** | `50 × 50 × 1` | 22 | `616,760` | `616,144` | `616` | Removes `MaxPooling2D_4` |
| **Case-IV** | `25 × 25 × 1` | 17 | `247,464` | `247,048` | `416` | Removes Block 3 (`128`-filter stage) & `MaxPooling2D_4` |

---

## Project Structure

```text
.
├── src/
│   ├── __init__.py       # Package exports
│   ├── config.py         # Case configs, hyperparameters, benchmarks, Kaggle auto-path resolver
│   ├── data.py           # CSV split loading, Colab->Kaggle path rewriting, tf.data pipelines
│   ├── model.py          # Exact Functional API CNN builder + all-case verification utility
│   ├── train.py          # Compilation, training loop, checkpoints, CSV logs, history plots
│   └── evaluate.py       # Test evaluation, classification report, confusion matrices, Table 6 diff
├── notebooks/
│   └── AgeGroup_CNN_Kaggle.ipynb  # Clean end-to-end Kaggle GPU runner notebook
└── README.md
```

---

## How to Run on Kaggle (GPU Training)

1. **Create a new Kaggle Notebook** and upload or import `notebooks/AgeGroup_CNN_Kaggle.ipynb`.
2. **Enable GPU** in Kaggle Notebook Settings (**Accelerator → GPU T4 x2 or P100**) and enable **Internet** if cloning from GitHub in Cell 1.
3. **Attach Datasets** in the right sidebar (`Add Input`):
   - Your uploaded `combined_augmented_dataset` dataset
   - Your uploaded `combined_dataset` dataset
   - Your dataset containing the three official CSV splits (`filenames_age_target_train_augmented.csv`, `filenames_age_target_valid.csv`, `filenames_age_target_test.csv`)
4. **Select the Experiment Case** in Cell 2:
   ```python
   CASE = "Case-II"  # Options: "Case-I", "Case-II", "Case-III", "Case-IV"
   RUN_EPOCHS = 100
   ```
5. **Run All Cells**. The notebook automatically:
   - Configures multi-GPU distribution (`tf.distribute.MirroredStrategy`) across both GPUs on Kaggle **GPU T4 x2** (splitting global batch size `50` into `25` per GPU) and auto-enables Tensor Core `mixed_float16` on T4 GPUs (keeping `float32` master weights, `BatchNormalization`, and softmax loss), while falling back cleanly to single-GPU / `float32` on `P100` or CPU via `configure_accelerator()`.
   - Resolves nested Kaggle dataset folders (`.../combined_dataset/combined_dataset/` etc.) via `resolve_kaggle_paths()`.
   - Rewrites the CSVs' `/content/...` paths and verifies image files on disk.
   - Builds the verified CNN, trains with `ModelCheckpoint` (`best_model_{CASE}.keras`) and `CSVLogger` (`training_log_{CASE}.csv`).
   - Saves training accuracy/loss curves (`training_history_{CASE}.png`), raw & normalized confusion matrices (`confusion_matrix_{CASE}_raw.png`, `confusion_matrix_{CASE}_normalized.png`), and an evaluation summary JSON (`evaluation_summary_{CASE}.json`) to `/kaggle/working/`.

---

## Local Verification (WSL / Miniconda)

> **Note**: Training is intended for Kaggle GPUs. Use a dedicated Miniconda environment (never `base`) for local architecture verification only.

```bash
# 1. Create a dedicated Miniconda environment
conda create -n cv_age_env python=3.10 -y

# 2. Install lightweight verification dependencies inside cv_age_env
conda run -n cv_age_env pip install numpy pandas h5py scikit-learn matplotlib tensorflow-cpu

# 3. Verify all 4 CNN architectures & parameter counts against the paper / .h5 checkpoints
conda run -n cv_age_env python -m src.model
```

---

## Results Comparison (Paper Table 6 vs. Our Reproduction)

Fill in the **Ours** columns after completing Kaggle GPU runs for each case:

| Case | Input Size | Paper Acc (%) | Paper Weighted Prec (%) | Paper Weighted Rec (%) | Paper Weighted F1 (%) | Our Acc (%) | Our Weighted F1 (%) | Our Test Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Case-I** | `200 × 200` | 86.58 | 86.61 | 86.58 | 86.58* | *TBD* | *TBD* | *TBD* |
| **Case-II** | `100 × 100` | **87.82** | **88.04** | **87.82** | **87.84** | *TBD* | *TBD* | *TBD* |
| **Case-III** | `50 × 50` | 86.38 | 86.70 | 86.39 | 86.41 | *TBD* | *TBD* | *TBD* |
| **Case-IV** | `25 × 25` | 81.73 | 82.05 | 81.73 | 81.66 | *TBD* | *TBD* | *TBD* |

*\*Table 6 of Alsaleh & Perkgoz (2023) reports `86.58%` F1-score for Case-I, while Section "Results" (p. 13) and the authors' `Case-I/Code/NewCNN.ipynb` report `86.55%`.*

---

## Attribution & License

- **Original Research Paper**: Ahmad Alsaleh and Cahit Perkgoz (2023), *"A space and time efficient convolutional neural network for age group estimation from facial images"*, *PeerJ Computer Science* 9:e1395, DOI: [10.7717/peerj-cs.1395](https://doi.org/10.7717/peerj-cs.1395). Published Open Access under the **Creative Commons Attribution 4.0 International License (CC-BY 4.0)**.
- **Official Authors' Code & Pretrained Models**: [github.com/eaalsaleh/AE](https://github.com/eaalsaleh/AE) — Zenodo archive DOI: [10.5281/zenodo.7792519](https://doi.org/10.5281/zenodo.7792519).
- **Underlying Datasets**:
  - [UTKFace Dataset](https://susanqq.github.io/UTKFace/) (Zhang, Song & Qi, 2017)
  - [Facial-Age Dataset](https://www.kaggle.com/datasets/frabbisw/facial-age)
