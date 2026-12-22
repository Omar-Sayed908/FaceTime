# FaceTime: joint age and gender estimation from a single face

One 144x144 grayscale face goes into a single multi-task CNN and two numbers come out: an age in
years and a probability of female. The architecture is Model 3 from Kocoń & Pawlukiewicz (2025). We
reproduce it (V1), fix their evaluation so the test set is never used for model selection, and then
improve the training procedure without touching the architecture (V2).

On a held-out test set of 2,964 images the reproduction reaches **6.74 years** mean absolute age error
and **86.98%** gender accuracy. The improved training recipe reaches **5.40 years** and **90.11%** with
the same 2,683,138 parameters and the same data.

This repository is the age and gender estimation module of our CSE 429 final project (Egypt-Japan University of Science and Technology, Department of Computer Science and
Engineering). It lives on the `Regression`
branch of <https://github.com/Omar-Sayed908/FaceTime>.

---

## 1. What the module does

**Input.** A cropped facial image, decoded as single-channel grayscale, resized to 144x144, scaled by
1/255 into [0, 1]. Shape `(144, 144, 1)`.

**Output.** Two heads:
- `age`: an estimate `a_hat` in years, ReLU output, so non-negative.
- `gender`: a probability `p_hat` in [0, 1] with `p_hat = P(female)`. Predicted gender is
  `g_hat = 1 if p_hat >= 0.5 else 0`, where 0 = male and 1 = female.

**Goal, as stated in the proposal.** Reproduce Model 3 of the paper in TensorFlow/Keras (V1), correct
its evaluation protocol with an independent test set, and extend the training procedure (V2) with
augmentation and a learning-rate schedule while keeping the architecture, the loss and the data
unchanged.

**Definition of success, and where we stand.** V1 has to match the paper's architecture, parameter
count (2,683,138) and protocol; V2 has to beat V1 on an independent test set and the improvement has to
survive a paired significance test. Both hold: V2 lowers MAE by 1.34 years (Wilcoxon p = 7.8e-36) and
raises gender accuracy by 3.13 points (McNemar p = 2.6e-7).

---

## 2. Repository layout

```
.
├── Notebooks/
│   ├── 01_preprocessing.ipynb
│   ├── 02_Model_Training_V1.ipynb
│   ├── 03_Model_Training_V2.ipynb
│   └── 04_Model_Evaluation.ipynb
├── Model_Weights & History/
│   ├── model3.keras              V1 weights
│   ├── model3_history.json       V1 history
│   ├── model3_v2.keras           V2 weights
│   └── model3_v2_history.json    V2 history
├── split_indices_train_val_test.npz
├── test_predictions.npz
├── test_metrics.json
├── test_metrics.csv
├── Evaluation Summary.pdf
├── preprocessing.png
├── V1_1_training_history.png  ... V1_4_sample_predictions.png
├── V2_1_training_history.png  ... V2_4_sample_predictions.png
└── compare_1_test_metrics.png ... compare_5_head_to_head.png
```

The notebooks are the pipeline. There is no separate package in this branch: the model is built inside
`02_Model_Training_V1.ipynb` and rebuilt identically in `03_Model_Training_V2.ipynb`, so that the only
difference between V1 and V2 is the training procedure.

| Notebook | What it does | Writes |
| --- | --- | --- |
| `01_preprocessing.ipynb` | Extracts the UTKFace images, parses age and gender from filenames, reads every image as grayscale, resizes to 144x144, stores uint8 in one archive, and draws the seeded 75/25 split | `utkface_preprocessed.npz` (about 0.5 GB) |
| `02_Model_Training_V1.ipynb` | Builds Model 3, trains V1 with the paper's recipe, splits the 25% hold-out 50/50 into validation and test, saves weights and history | `model3.keras`, `model3_history.json`, `split_indices_train_val_test.npz` |
| `03_Model_Training_V2.ipynb` | Rebuilds the same network with augmentation layers and trains V2 with a learning-rate schedule | `model3_v2.keras`, `model3_v2_history.json` |
| `04_Model_Evaluation.ipynb` | Loads both models, runs each once on the test split, computes every metric, runs the paired tests, draws all figures | `test_metrics.json`, `test_metrics.csv`, `test_predictions.npz`, the PNGs above |

The large intermediates (`utkface_preprocessed.npz`, the two `.keras` files) are not tracked at full
size in git history. Run `01` to rebuild the archive; the weights in `Model_Weights & History/` are the
ones every number in this README comes from.

---

## 3. Requirements

The notebooks were developed and run on Google Colab with a T4 GPU, TensorFlow 2.x and Keras 3. A local
machine works if it has enough RAM: the archive is about 0.5 GB and the training arrays are float32.

```
python >= 3.10
tensorflow >= 2.15        (Keras 3)
numpy
pandas
scikit-learn
scipy
matplotlib
opencv-python
jupyter
```

```bash
python -m venv .venv && source .venv/bin/activate
pip install "tensorflow>=2.15" numpy pandas scikit-learn scipy matplotlib opencv-python jupyter
```

A GPU is not required to run the notebooks, but training V2 on CPU is slow (80 epochs at 144x144). The
saved weights let you skip training and go straight to `04`.

---

## 4. Dataset

**UTKFace**, the aligned and cropped release. Zhang, Yang and Qi, ICCV 2017. Public, no registration.

- Official page: <https://susanqq.github.io/UTKFace/>
- Kaggle mirror we used: <https://www.kaggle.com/datasets/jangedoo/utkface-new>

**What the code expects.** One flat folder of `.jpg` files, no subfolders:

```
UTKFace/
├── 1_0_0_20170109150557335.jpg
├── 2_1_0_20170109142408075.jpg
├── 25_0_0_20170116174525125.jpg
└── ...                      23,708 files
```

Each filename is `[age]_[gender]_[race]_[date].jpg`, where `age` is 1 to 116 and `gender` is `0` for
male and `1` for female. The preprocessing notebook parses the first two fields and skips any file it
cannot parse; in our copy none were skipped.

Counts in the copy used here: 23,708 images, 12,391 male and 11,317 female, ages 1 to 116.

The paper reports 23,556 images after manually removing about 150 duplicates, and that removal list is
not published. Our count is therefore slightly higher, which is one of the reasons our numbers are not
directly comparable to theirs (see Section 8).

---

## 5. Running the pipeline

The notebooks assume Colab and Google Drive. The first cell of every notebook mounts Drive and sets:

```python
PROJECT_DIR = '/content/drive/MyDrive/age_gender_project'
```

`01_preprocessing.ipynb` additionally expects the images to arrive as `UTKFace_part*.zip` inside
`PROJECT_DIR`, and extracts them to `/content/data/UTKFace`. Every notebook after that reads and writes
only inside `PROJECT_DIR`.

### On Colab (the tested path)

1. Put the UTKFace zips in `MyDrive/age_gender_project/`.
2. Open `Notebooks/01_preprocessing.ipynb` in Colab, run all cells. It prints the extracted image count
   (expect about 23,700) and writes `utkface_preprocessed.npz` to `PROJECT_DIR`.
3. Open `Notebooks/02_Model_Training_V1.ipynb`, run all cells. This trains V1 (at most 40 epochs, early
   stopping on validation loss) and also writes `split_indices_train_val_test.npz`. That file defines
   the test set, so do not regenerate it later: every result here depends on those exact indices.
4. Open `Notebooks/03_Model_Training_V2.ipynb`, run all cells. This trains V2 (up to 80 epochs) and
   writes `model3_v2.keras` and `model3_v2_history.json`.
5. Open `Notebooks/04_Model_Evaluation.ipynb`, run all cells. This scores both models once on the test
   split and writes `test_metrics.json`, `test_metrics.csv`, `test_predictions.npz` and the figures.

### Locally

Replace the `drive.mount(...)` cell with plain paths, for example:

```python
import os
PROJECT_DIR = os.path.abspath('./project')      # where the .npz files live
DATA_DIR    = os.path.abspath('./UTKFace')      # the flat folder of .jpg files
```

then execute the notebooks in order, either in Jupyter or headless:

```bash
jupyter nbconvert --to notebook --execute --inplace Notebooks/01_preprocessing.ipynb
jupyter nbconvert --to notebook --execute --inplace Notebooks/02_Model_Training_V1.ipynb
jupyter nbconvert --to notebook --execute --inplace Notebooks/03_Model_Training_V2.ipynb
jupyter nbconvert --to notebook --execute --inplace Notebooks/04_Model_Evaluation.ipynb
```

To score the saved weights without retraining, run only `04` and point `PROJECT_DIR` at a folder that
holds `utkface_preprocessed.npz`, `split_indices_train_val_test.npz`, `model3.keras` and
`model3_v2.keras`.

---

## 6. Evaluation protocol

This is the part we changed relative to the paper, so it is worth stating precisely.

1. **One split, one seed.** `SEED = 36`. The full dataset is split 75/25 into train (17,781) and
   hold-out (5,927).
2. **The hold-out is split again, 50/50.** Validation is 2,963 images, test is 2,964. Both halves come
   from the same seeded `train_test_split` call, so the split is reproducible and identical for V1 and
   V2.
3. **Validation and test do different jobs.** Validation loss drives early stopping and the
   learning-rate schedule. The test set is run once, at the end, by `04_Model_Evaluation.ipynb`. No
   model, epoch or threshold is chosen on it.
4. **The indices are saved.** `split_indices_train_val_test.npz` holds `train_idx`, `val_idx` and
   `test_idx`, and the notebooks assert that the three sets do not overlap. Reusing this file is what
   makes the V1 and V2 numbers comparable image by image.
5. **Why.** The paper selects its epoch on the same 25% hold-out that it then reports, so its reported
   number is a validation number. Keeping a separate test set that is never used for selection is the
   correction this module makes.
6. **Fixed decision rule.** Gender is thresholded at 0.5 everywhere. Because the test set is 49.26%
   female, we also report per-class recall and ROC-AUC rather than accuracy alone.

Scaling (`/255`) happens at load time, after indexing, so the archive stays uint8 and fits in memory.

---

## 7. Results

Held-out test set, 2,964 images, run once. Age in years.

| Model | Epochs run (best) | Age MAE | RMSE | Median AE | R2 | Within +-5 y | Within +-10 y | Gender acc. | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1 | 20 (12) | 6.74 | 9.46 | 4.67 | 0.773 | 52.02% | 77.02% | 86.98% | 0.862 | 0.949 |
| V2 | 80 (79) | **5.40** | **7.69** | **3.69** | **0.850** | **60.36%** | **84.41%** | **90.11%** | **0.897** | **0.966** |
| Paper, as reported | 38 (30) | 3.82 | | | | | | 93.5% | | |

**V1 is the paper's recipe:** no augmentation, fixed learning rate 1e-3, early stopping on validation
loss (patience 8, starting from epoch 10), at most 40 epochs. It stopped at epoch 20 and restored epoch
12.

**V2 changes only the training procedure:** augmentation layers inside the model (horizontal flip, 8%
shift, rotation of about 14 degrees, zoom of 15%, 20% brightness and 20% contrast, all inactive at
inference), a learning rate halved when validation loss stalls (factor 0.5, patience 5, minimum 1e-5),
up to 80 epochs, early stopping with patience 12 from epoch 15. It ran all 80 epochs.

Per-class gender recall, test set: V1 82.47% female and 91.36% male; V2 87.67% female and 92.49% male.
V1 leans towards "male" when unsure, and V2 reduces that. Age bias (mean signed error, positive means
the model over-estimates): V1 -0.62 years, V2 +0.27 years.

**Naive baselines, same test set.** Predicting the training mean age for every image gives 15.33 years
MAE. The best constant (predict 29) gives 14.88 years. Always answering "male" gives 50.74% gender
accuracy with zero female recall. Both models are well clear of all three.

**Paired tests on the same images.**
- Age: V2 is closer on 59.6% of the 2,964 images, Wilcoxon signed-rank p = 7.8e-36.
- Gender: V2 fixes 208 predictions that V1 gets wrong and breaks 115 that V1 gets right, McNemar
  exact p = 2.6e-7.

The gain appears late. At the 20-epoch budget V1 actually used, the two models are level (V2 is even
slightly worse on validation MAE, 6.67 against 6.65 years); V2 only pulls ahead after epoch 30, once
the learning rate has been halved twice. The improvement is therefore the training schedule, not extra
capacity: both models have 2,683,138 parameters and see the same images.

---

## 8. Reproducing each number

| Number | Where it comes from |
| --- | --- |
| 23,708 images, 12,391 male / 11,317 female | `01_preprocessing.ipynb`, printed counts after parsing filenames |
| 17,781 / 2,963 / 2,964 split | `02_Model_Training_V1.ipynb`, split cell; saved in `split_indices_train_val_test.npz` |
| 2,683,138 parameters | `02` and `03`, `model.summary()` |
| V1 and V2 test metrics | `04_Model_Evaluation.ipynb`, `compute_metrics`, written to `test_metrics.json` and `test_metrics.csv` |
| Per-image predictions | `test_predictions.npz` (`test_idx`, `age_true`, `gender_true`, `V1_age`, `V1_gender`, `V2_age`, `V2_gender`) |
| Paired tests | `04`, Wilcoxon on absolute age errors and exact McNemar on gender correctness, also stored in `test_metrics.json` |
| Naive baselines | computed from the training split: mean age 33.44, median 29, male share 50.74% |
| Training curves and best epoch | `model3_history.json` and `model3_v2_history.json` |

Everything except the naive baselines is computed from `test_predictions.npz`, so any number in the
tables above can be recomputed without a GPU and without the weights.

Two caveats about exact reproduction. Training is one run per model with seed 36; a rerun on different
hardware will not reproduce the weights bit for bit, and MAE may move in the second decimal. And V2's
validation loss was still falling at epoch 80, so its result is a lower bound on what the schedule could
reach, not a converged optimum.

---

## 9. Known limitations

- **The paper's 3.82 years is not reproduced.** We report 6.74 for the faithful replication and do not
  claim otherwise. Three differences plausibly explain the gap: the paper removes about 150 images by
  hand using a list that is not published (23,556 against our 23,708), the paper is inconsistent about
  its split (a validation/test split versus a plain 75/25 hold-out), and it is inconsistent about the
  input size (144 versus 166 pixels). We follow 75/25 and 144x144.
- **One run per model.** No seed sweep, so the size of the run-to-run variation is unknown.
- **Split by image, not by identity.** UTKFace has no subject identifiers, so near-duplicate faces of
  the same person can land on both sides of the split. This inflates test numbers slightly and cannot
  be fixed without identity labels.
- **Gender imbalance.** The test set is 49.26% female, so accuracy alone hides per-class behaviour;
  per-class recall and AUC are reported for that reason.
- **Age range.** Performance is worst at the extremes: error grows from about 2.1 years for ages 0 to 9
  to about 10.4 years above 70, and the bias flips sign with age, which is regression towards the mean
  of the training distribution.

---

## 10. Status against the proposal

- Reproduce Model 3 with the paper's architecture and parameter count: done (2,683,138 parameters, V1).
- Correct the evaluation with an independent test set: done, validation and test are disjoint and only
  test numbers are reported.
- Extend the training procedure without changing the architecture: done (V2, 6.74 to 5.40 years,
  86.98% to 90.11%).
- Confirm the improvement with paired significance tests: done (Wilcoxon and McNemar, Section 7).
- Open items, all listed as uncertainties in the proposal: a second seed to size the run-to-run
  variation, training V2 to convergence rather than 80 epochs, and an age-balanced sampler or an
  ordinal loss for the 70+ tail.

---

## 11. References

1. Kocoń, M. and Pawlukiewicz, S. *Age estimation and gender classification from facial images.*
   Applied Sciences 15(18):10212, 2025. Model 3 is the architecture reproduced here.
2. Zhang, Z., Song, Y. and Qi, H. *Age Progression/Regression by Conditional Adversarial Autoencoder.*
   CVPR 2017. The paper that introduced UTKFace, the dataset used here.
3. Abadi, M. et al. *TensorFlow: Large-scale machine learning on heterogeneous systems.* 2015.
   <https://www.tensorflow.org/>
