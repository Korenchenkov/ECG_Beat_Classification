**English** · [Русский](README.ru.md) 
# ECG Beat Classification — MIT-BIH (AAMI 5 classes)

End-to-end pipeline for heartbeat classification on ECG signals from the **MIT-BIH Arrhythmia Database**
using the standard **AAMI** classes (N, S, V, F, Q).

The project consists of three sequential Jupyter notebooks plus one final notebook:

1. **Signal preprocessing** — filtering, normalization, segmentation around R-peaks and computation of RR features.
2. **Class imbalance handling** — SMOTE, signal augmentation, weighted loss / sampler.
3. **Training a 1D-CNN with residual blocks** — dual-branch model (signal + RR features), training, test metrics and model saving.
4. **Final notebook** — refactored training pipeline and **model inference for the user** (validation on your own data via `main_test()`).

> **Note on classes:** the actual class set is taken from the data file (`class_names`). The current
> `mitbih_balanced.npz` uses **4 classes** (`N, S, V, F`) — class `Q` is absent from the balanced set.

---

## AAMI classes

| Code | Name | Description |
|------|------|-------------|
| **N** | Normal | Normal beats |
| **S** | Supraventricular ectopic | Supraventricular ectopic beats |
| **V** | Ventricular ectopic | Ventricular ectopic beats |
| **F** | Fusion | Fusion beats |

---

## Project structure

```
ECG/
├── mitbih_database/                  # MIT-BIH CSV + annotations (must be downloaded)
│   ├── 100.csv
│   ├── 100annotations.txt
│   └── ...
├── models/                           # Intermediate .npz files (created by the notebooks)
│   ├── mitbih_preprocessed.npz       # Step 1: beat segments + RR features
│   └── mitbih_balanced.npz           # Step 2: splits + balancing variants
├── main.ipynb                        # Step 1: preprocessing and segmentation
├── EliminatingClassImbalances.ipynb  # Step 2: class imbalance handling
├── BuildingModel.ipynb               # Step 3: 1D ResNet training
├── Model.ipynb                       # Step 4: final pipeline + inference
├── make_my_ecg.py                    # Generates my_ecg.npz to test the model
├── my_ecg.npz                        # Sample file for main_test() (X, rr, y_true)
├── best_ecg_model.pth                # Best checkpoint of the last run (val macro-F1)
├── best_ecg_model_aug.pth            # Best checkpoints for each of the 3 strategies
├── best_ecg_model_smote.pth
├── best_ecg_model_weighted.pth
├── ecg_model_final.pth               # Final model + metadata and history
├── requirements.txt                  # Python dependencies (pinned versions)
└── README.md
```

Heavy artifacts (`mitbih_database/`, `models/`, `notebooks/`, `src/`, data and images) are excluded
from git via `.gitignore`.

---

## Requirements and installation

### Dependencies
- Python 3.9+
- numpy, pandas, scipy, matplotlib, seaborn, tqdm
- scikit-learn, imbalanced-learn, wfdb
- PyTorch (CPU or CUDA)

### Installation
```bash
# Windows
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins exact versions (numpy 1.26.4, torch 2.3.1, etc.). If the file is missing,
you can install manually:
```bash
pip install numpy pandas scipy matplotlib seaborn tqdm scikit-learn imbalanced-learn wfdb torch
```

---

## Data preparation

1. Download the MIT-BIH Arrhythmia Database (CSV version) from
   [Kaggle](https://www.kaggle.com/datasets/taejoongyoon/mitbit-arrhythmia-database) or convert the original
   `.dat/.hea/.atr` files with `wfdb`.
2. Put the files into the `mitbih_database/` directory.
3. For every record (e.g. `100`) there must be:
   - `100.csv` — the signal (columns: `sample #`, `MLII`, `V5`);
   - `100annotations.txt` — R-peaks and labels (format: `Time  Sample#  Type ...`).

Sampling rate — **360 Hz**, base ADC scale — `gain=200 ADU/mV`, `base=1024`.

---

## Running the pipeline

Run the notebooks **strictly in order** — each one reads the output of the previous one.

### Step 1 — Preprocessing: `main.ipynb`

- Loads every MIT-BIH record and converts ADC to mV.
- Applies a **band-pass 0.5–40 Hz** (Butterworth, order=4) and a **50 Hz notch** to suppress baseline
  wander and powerline interference.
- Performs **Z-score normalization**.
- Segments beats in the window `[R-100, R+150]` — 250 samples (~694 ms).
- Computes **6 RR features** per segment: the previous and next RR intervals, the local RR (a ±10 beats
  window), the global patient RR and two ratios to the local RR.
- Maps the original MIT-BIH symbols to the 5 AAMI classes.
- Saves the result to `models/mitbih_preprocessed.npz`:

| Key    | Shape | Description |
|--------|-------|-------------|
| `X`    | `(N_beats, 250)` | Normalized segments (float32) |
| `y`    | `(N_beats,)`     | Class labels (int64) |
| `X_rr` | `(N_beats, 6)`   | Raw RR features (float32) |
| `pids` | `(N_beats,)`     | Patient IDs (int32), used for the inter-patient split |

### Step 2 — Balancing: `EliminatingClassImbalances.ipynb`
Class **N accounts for ~90%** of all beats — without balancing the model degenerates into predicting N.
What is done:
- The data is split into train / val / test **by patient** (standard AAMI DS1/DS2 lists, via `pids`).
- **Three** balancing variants of the training set are built:
  1. **`weighted`** — no data modification, using class weights in `CrossEntropyLoss` and `WeightedRandomSampler`;
  2. **`smote`** — oversampling of minority classes via `imblearn.SMOTE` (RR features are interpolated
     in sync with the signal);
  3. **`aug`** — signal augmentation (time shift, amplitude scaling, noise, baseline wander, etc.).
     **Recommended strategy.**
- Saves to `models/mitbih_balanced.npz`:

| Key | Description |
|------|-------------|
| `X_train`, `y_train`, `X_train_rr` | Raw (unbalanced) train |
| `X_train_smote`, `y_train_smote`, `X_train_smote_rr` | Variant after SMOTE |
| `X_train_aug`, `y_train_aug`, `X_train_aug_rr` | Variant after augmentation |
| `X_val`, `y_val`, `X_val_rr` | Validation (honest inter-patient split, **not balanced**) |
| `X_test`, `y_test`, `X_test_rr` | Test (**not balanced**) |
| `class_weights` | Class weights for the loss |
| `sample_weights` | Per-sample weights for `WeightedRandomSampler` |
| `rr_mean`, `rr_scale` | RR normalization statistics (computed on train) |
| `class_names`, `fs` | Meta information |

---

### Step 3 — Model training: `BuildingModel.ipynb`
The architecture is a **dual-branch 1D ResNet** (`ECGResNet`):
- Signal branch: stem convolution (`Conv1D`) + MaxPool, 3 residual blocks with a growing number of
  channels **32 → 64 → 128**, Global Average Pooling.
- RR-feature branch: Linear → BatchNorm → Dropout.
- Branch fusion and an MLP classifier.

RR features are normalized with the stored `rr_mean`/`rr_scale` and clipped to ±6.

Training:
- Strategy selection: `STRATEGY = 'aug' | 'smote' | 'weighted'`.
- Validation uses the fixed inter-patient `X_val` from the data file (it is not re-split).
- **Loss:** `CrossEntropyLoss` (with weights for `weighted`).
- **Optimizer:** Adam.
- **Scheduler:** `ReduceLROnPlateau` on val-loss.
- **Early Stopping** on validation **macro-F1** (patience=7, up to 30 epochs).

Evaluation:
- Accuracy + **macro-F1** on the test set.
- Confusion matrix (absolute and normalized).
- Per-class precision / recall / F1.
- Visualization of correct and incorrect predictions.

Artifacts:
- `best_ecg_model_<strategy>.pth` — best checkpoints by val-F1 for each of the three strategies;
  `best_ecg_model.pth` — the checkpoint of the last run.
- `ecg_model_final.pth` — the final model with metadata: `model_state_dict`, `model_class`,
  `model_config`, `class_names`, `rr_mean`, `rr_std`, `rr_clip`, `strategy`, `test_metrics`, `history`.

The current final model was trained with the `weighted` strategy; its test metrics: accuracy 0.820,
macro-F1 0.601 (full values are in the `test_metrics` key of the checkpoint).

---

### Step 4 — Final notebook: `Model.ipynb`
A refactor of `BuildingModel.ipynb`:

- all code is split into clean functions (`load_data` → `clean_data` → `preprocess_data` →
  `create_loaders` → `get_model` → `train_model` → `plot_history` → `test_model` → `save_final_model`);
- the main training function is `run_training_pipeline()`;
- the main user-facing function is `main_test()` — in the last cell;
- the final model stores `rr_mean`/`rr_std`/`rr_clip` for consistent inference.

#### Checking the model on your own data (for users)
Place `mitbih_balanced.npz` (for training) and `ecg_model_final.pth` (for inference) next to
`Model.ipynb`. Then:

1. Run all cells (Runtime → Run all, or Ctrl+F9).
2. The last cell launches `main_test()`:
   - enter the path to your file (in Google Colab you can simply press Enter and pick a file in the
     upload dialog);
   - supported formats: `.npz` (keys `X` of shape `(N, 250)` and optionally `rr` of shape `(N, 6)`),
     `.npy` (array of signals), `.csv` (columns 0–249 — signal, 250–255 — RR features);
   - the notebook runs preprocessing and prediction, then prints a readable text result with the model
     confidence and a signal plot.
3. If the file contains ground-truth labels (`y_true`), quantitative validation is available via
   `evaluate_labeled_file('my_ecg.npz')` — a truth/prediction table, accuracy and a grid of signals
   (green — correct, red — errors).

A ready-made test file `my_ecg.npz` can be generated with the script:
```bash
python make_my_ecg.py --per_class 3
```
It samples a few segments of each class from `models/mitbih_preprocessed.npz` and writes the keys
`X`, `rr`, `y_true` (RR features are built in the same format as during training).

---

## Using the trained model

```python
import numpy as np
import torch

# 1. Load the checkpoint
ckpt = torch.load('ecg_model_final.pth', map_location='cpu', weights_only=False)
print(ckpt['test_metrics'])   # accuracy, macro_f1, loss
print(ckpt['class_names'])    # e.g. ['N', 'S', 'V', 'F']

# 2. Build the model from the config (ECGResNet class — from Model.ipynb)
# model = ECGResNet(**ckpt['model_config'])
# model.load_state_dict(ckpt['model_state_dict'])
# model.eval()

# 3. Prediction for a single segment: signal (1, 1, 250), RR (1, 6), float32.
#    RR features are normalized with the statistics from the checkpoint:
# rr_vec = (rr_raw - ckpt['rr_mean']) / ckpt['rr_std']
# rr_vec = np.clip(rr_vec, -ckpt['rr_clip'], ckpt['rr_clip'])
# beat = torch.from_numpy(X[0:1]).float().unsqueeze(1)
# rr   = torch.from_numpy(rr_vec[0:1]).float()
# with torch.no_grad():
#     logits = model(beat, rr)
#     pred = logits.argmax(dim=1).item()
# print(ckpt['class_names'][pred])
```

Accessing the segmented data:
```python
import numpy as np
data = np.load('models/mitbih_preprocessed.npz')
X, y, rr, pids = data['X'], data['y'], data['X_rr'], data['pids']
```

---

## Notes

- The filter parameters (0.5–40 Hz, 50 Hz notch) were tuned for MIT-BIH's `fs=360 Hz`. Switching to
  another database requires recomputing them.
- The **patient-wise** split (via `pids`, standard AAMI DS1/DS2 lists) is essential: otherwise beats
  from the same patient end up in both train and test, and the metrics become inflated.
- **Never** apply balancing to the validation and test sets — they must reflect the real distribution.
- RR features are normalized with `rr_mean`/`rr_scale` computed on the train set only and clipped to ±6;
  these statistics are stored both in the data file and in the final model.
- The AAMI mapping follows the standard recommendation for evaluating arrhythmia classification algorithms.

---

## References

- **MIT-BIH Arrhythmia Database** — https://www.kaggle.com/datasets/taejoongyoon/mitbit-arrhythmia-database
- **AAMI EC57** — the standard for evaluating arrhythmia detection algorithms.
- **SMOTE** — Enhancing model accuracy with SMOTE oversampling techniques, 2022.
- **ResNet** — He et al. (2016).