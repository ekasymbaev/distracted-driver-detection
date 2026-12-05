# Driver-Independent Distracted Driver Detection

A comparative study of classical machine learning, convolutional neural networks, and vision transformers for recognizing distracted-driving activities, with particular attention to generalization across previously unseen drivers.

**Institution:** University of Cincinnati, Department of Computer Science  
**Project team:** Erzhigit Kasymbaev, Soumya Mitra, Obadah Ghizawi, and Austin Paulraj  
**Primary evaluation:** Driver-disjoint train/validation/test split

---

## 1. Project overview

The project investigates a central question:

> Does a model learn to recognize distracted-driving activities, or does it partly rely on recognizing the driver and the recording environment?

The task is image-level classification into the ten activity classes in the State Farm Distracted Driver Detection dataset. The experiments compare:

- **Classical machine learning:** Histogram of Oriented Gradients (HOG) features with Logistic Regression, Linear SVM, Random Forest, and K-Nearest Neighbors.
- **CNNs:** A CNN trained from scratch and ResNet18 transfer-learning experiments.
- **CNN improvements:** Image-resolution experiments, a Directional Enhancement (DE) block, Exponential Weight Smoothing (EWS), and multi-resolution ResNet18 ensembling.
- **Vision transformers:** Frozen, partially fine-tuned, and fully fine-tuned DINOv2.
- **Feature fusion:** A joint ResNet18 + DINOv2 model.
- **Additional analysis:** Training-data-size generalization, random-split comparisons, image-corruption robustness, and qualitative error analysis.

The notebooks are the main experiment and documentation interface. The small `src/` package currently provides reusable HOG feature-extraction functions in `src/features.py`.

## 2. Dataset and class labels

### Dataset acquisition

The project uses the [State Farm Distracted Driver Detection competition dataset on Kaggle](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/data).

The dataset is **not included in this repository**. Each user must obtain it directly from Kaggle, sign in, accept the competition rules, and download the data separately.

**Do not commit or redistribute the Kaggle images or other competition data.** The repository's `.gitignore` excludes `data/raw/` and `data/processed/` for this reason and to avoid committing large generated files.

### Expected directory layout

Extract the competition archive so that the following paths exist:

```text
data/
├── raw/
│   └── state-farm-distracted-driver-detection/
│       ├── driver_imgs_list.csv
│       └── imgs/
│           └── train/
│               ├── c0/
│               ├── c1/
│               ├── c2/
│               ├── c3/
│               ├── c4/
│               ├── c5/
│               ├── c6/
│               ├── c7/
│               ├── c8/
│               └── c9/
├── processed/                 # Generated locally; not committed
└── splits/                    # Split manifests are committed
```

The notebooks do not all use the same image path:

- `01_data_exploration.ipynb` and `06_cnn_from_scratch.ipynb` use `data/raw/state-farm-distracted-driver-detection/...`.
- `10_extract_hog_features.ipynb`, `13_resnet18_transfer_learning.ipynb`, and several later notebooks use `data/raw/imgs/train`.

To support both path conventions, create the following symbolic link from the repository root **if `data/raw/imgs` does not already exist**:

```bash
ln -s state-farm-distracted-driver-detection/imgs data/raw/imgs
```

The link should make `data/raw/imgs/train/c0` through `data/raw/imgs/train/c9` accessible while preserving the original extracted dataset directory.

The metadata CSV contains the `subject`, `classname`, and `img` fields used by the split manifests and data loaders.

### Activity classes

| Label | Activity |
|---|---|
| `c0` | Safe driving |
| `c1` | Texting with right hand |
| `c2` | Talking on phone with right hand |
| `c3` | Texting with left hand |
| `c4` | Talking on phone with left hand |
| `c5` | Operating the radio |
| `c6` | Drinking |
| `c7` | Reaching behind |
| `c8` | Hair and makeup |
| `c9` | Talking to passenger |

## 3. Evaluation protocols

Two split strategies are provided. The **driver-disjoint split is the primary protocol** because it tests generalization to drivers not used during training or validation.

### Driver-disjoint split — primary

The split-generation notebook sorts the 26 driver identifiers, shuffles them using NumPy's random generator with seed `42`, and assigns 18 drivers to training, four to validation, and four to testing.

| Partition | Images | Drivers |
|---|---:|---:|
| Training | 15,732 | 18 |
| Validation | 3,603 | 4 |
| Test | 3,089 | 4 |
| **Total** | **22,424** | **26** |

The committed driver assignments are:

- **Training:** `p002`, `p015`, `p021`, `p022`, `p024`, `p035`, `p039`, `p041`, `p042`, `p049`, `p050`, `p051`, `p052`, `p056`, `p061`, `p064`, `p066`, `p081`
- **Validation:** `p014`, `p016`, `p047`, `p075`
- **Test:** `p012`, `p026`, `p045`, `p072`

The manifests are stored in:

```text
data/splits/driver_based/train.csv
data/splits/driver_based/val.csv
data/splits/driver_based/test.csv
```

The combined manifest is also available at `data/splits/driver_disjoint_split.csv`. The CSV files contain the `subject`, `classname`, `img`, and `split` columns.

### Random-image split — comparison only

The random split is created in two stratified `train_test_split` operations with `random_state=42`, preserving class proportions:

| Partition | Images | Drivers represented |
|---|---:|---:|
| Training | 15,696 | 26 |
| Validation | 3,364 | 26 |
| Test | 3,364 | 26 |
| **Total** | **22,424** | **26** |

The manifests are stored in:

```text
data/splits/random/train.csv
data/splits/random/val.csv
data/splits/random/test.csv
```

Unlike the driver-disjoint protocol, the same drivers occur in all three random partitions. This makes the random split useful for studying the effect of driver overlap, but it should not be interpreted as an evaluation on unseen drivers.

### Preserve the committed splits

The split manifests are already included in the repository. For reproducing the reported experiments, use these existing CSV files rather than creating a new split.

`02_create_splits.ipynb` can regenerate both strategies from the Kaggle metadata using seed `42`. Run it only when intentionally rebuilding the manifests, and verify the resulting driver assignments and row counts before continuing.

## 4. Repository structure

The following is the main tracked project structure:

```text
.
├── data/
│   └── splits/
│       ├── driver_based/
│       │   ├── train.csv
│       │   ├── val.csv
│       │   └── test.csv
│       ├── random/
│       │   ├── train.csv
│       │   ├── val.csv
│       │   └── test.csv
│       └── driver_disjoint_split.csv
├── models/
│   └── classical/
│       └── driver_based/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_create_splits.ipynb
│   ├── 03_classical_baseline.ipynb
│   ├── 04_random_split_baseline.ipynb
│   ├── 05_generalization_study.ipynb
│   ├── 06_cnn_from_scratch.ipynb
│   ├── 07_classical_driver_based.ipynb
│   ├── 08_classical_random.ipynb
│   ├── 09_classical_comparison.ipynb
│   ├── 10_extract_hog_features.ipynb
│   ├── 11_classical_validation.ipynb
│   ├── 12_cnn_from_scratch_cv.ipynb
│   ├── 13_resnet18_transfer_learning.ipynb
│   ├── 15_external_pretrained_evaluation.ipynb
│   ├── 16_resnet18_resolution_experiment.ipynb
│   ├── 17_resnet18_resolution_512x384.ipynb
│   ├── 18_resnet18_ensemble.ipynb
│   ├── 19_resnet18_directional_enhancement.ipynb
│   ├── 20_resnet18_de_ews.ipynb
│   ├── 21_dinov2_vision_transformer.ipynb
│   ├── 22_dinov2_independent_finetuning.ipynb
│   ├── 23_resnet18_dinov2_joint_fusion.ipynb
│   ├── 24_fusion_error_analysis.ipynb
│   ├── final_test_evaluation.ipynb
│   ├── robustness_analysis.ipynb
│   └── ...
├── results/
│   ├── classical/
│   ├── deep_learning/
│   ├── final_evaluation/
│   ├── final_test/
│   ├── figures/
│   ├── generalization/
│   ├── hog_svm/
│   ├── presentation/
│   ├── robustness/
│   └── tables/
├── src/
│   └── features.py
├── .gitattributes
├── .gitignore
└── requirements.txt
```

`data/raw/`, `data/processed/`, and local Python environments are intentionally not part of the tracked dataset. The notebooks generate processed features and experiment artifacts locally.

## 5. Environment setup

### Requirements

The committed `requirements.txt` is a pinned environment snapshot. It includes, among other packages:

- Python environment recorded in experiment metadata: Python `3.14.4`
- PyTorch `2.14.1+cu132`
- TorchVision `0.29.1+cu132`
- CUDA toolkit package `13.2.2`
- NumPy, pandas, scikit-learn, scikit-image, OpenCV, Pillow, Matplotlib, seaborn, Jupyter/IPython, and supporting packages

The recorded configuration targets Linux with an NVIDIA GPU and CUDA 13.2. The pinned CUDA build is not a platform-neutral installation.

### Clone the repository and retrieve Git LFS files

Some `.pt` checkpoint files are stored using Git Large File Storage (LFS). Install Git LFS before cloning so that Git can retrieve the large objects.

On Ubuntu:

```bash
sudo apt-get update
sudo apt-get install git-lfs
git lfs install
```

Clone the repository:

```bash
git clone https://github.com/ekasymbaev/distracted-driver-detection.git
cd distracted-driver-detection
git lfs pull
```

If you already have the repository, run `git lfs install` and `git lfs pull` from its root.

### Create and activate the Conda environment

```bash
conda create -n driver-detection-env python=3.14 -y
conda activate driver-detection-env
python -m pip install --upgrade pip
```

Install the pinned packages using the official PyTorch CUDA 13.2 wheel index and PyPI for the remaining dependencies:

```bash
python -m pip install \
  --index-url https://download.pytorch.org/whl/cu132 \
  --extra-index-url https://pypi.org/simple \
  -r requirements.txt
```

If the environment already exists, activate it instead of creating it again:

```bash
conda activate driver-detection-env
```

Register the environment as a Jupyter kernel:

```bash
python -m ipykernel install --user \
  --name driver-detection-env \
  --display-name "Python (driver-detection-env)"
```

In VS Code, open the repository folder, open a notebook, and select **Python (driver-detection-env)** as its kernel.

### Verify the installation

```bash
python -c "import torch, torchvision, numpy, sklearn; print('PyTorch:', torch.__version__); print('TorchVision:', torchvision.__version__); print('NumPy:', numpy.__version__); print('scikit-learn:', sklearn.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

For the recorded GPU configuration, confirm that CUDA is available and that the expected NVIDIA device is detected. The notebooks generally select CUDA automatically when it is available, with CPU fallbacks in several experiments.

## 6. Notebook guide and recommended execution order

The repository is notebook-centric. There is no single command-line training entry point or central experiment runner. Open the notebooks in VS Code and execute the relevant cells from top to bottom.

### A. Data inspection and split preparation

| Notebook | Purpose |
|---|---|
| `01_data_exploration.ipynb` | Inspect the metadata, class distribution, driver distribution, and sample images. |
| `02_create_splits.ipynb` | Generate the driver-disjoint and random split manifests. Existing manifests are already committed; do not regenerate them unnecessarily. |

### B. Classical machine-learning experiments

There are two HOG workflows in the repository.

**Current cached-feature workflow:**

1. `10_extract_hog_features.ipynb` extracts HOG features for the driver-based training and validation sets at `64x48`, `128x96`, and `256x192`.
2. `07_classical_driver_based.ipynb` evaluates Logistic Regression, Linear SVM, Random Forest, and KNN using driver-grouped cross-validation.
3. `11_classical_validation.ipynb` trains and evaluates selected classical models on the held-out validation drivers and performs error analysis.
4. `09_classical_comparison.ipynb` consolidates the classical model and resolution comparisons.

The cached features are written to:

```text
data/processed/driver_based/
├── hog_64x48_train.npy
├── hog_64x48_val.npy
├── hog_128x96_train.npy
├── hog_128x96_val.npy
├── hog_256x192_train.npy
└── hog_256x192_val.npy
```

**Earlier HOG workflow and generalization experiments:**

- `03_classical_baseline.ipynb` is an earlier HOG + SVM baseline. It creates a separate cache under `data/processed/hog/driver_based/`.
- `05_generalization_study.ipynb` uses that earlier cache to compare training subsets of 25%, 50%, 75%, and 100%.
- `logistic_regression_generalization.ipynb` studies training-set size for Logistic Regression using the 128x96 driver-based HOG features.
- `04_random_split_baseline.ipynb` runs the HOG + SVM random-image comparison using the random split.

The earlier and current HOG workflows use different cache names and locations. Do not assume that running `10_extract_hog_features.ipynb` creates every cache expected by `03_classical_baseline.ipynb` or `05_generalization_study.ipynb`.

### C. CNN and transfer-learning experiments

| Notebook | Purpose |
|---|---|
| `06_cnn_from_scratch.ipynb` | Initial CNN-from-scratch experiment using the driver-based split. |
| `12_cnn_from_scratch_cv.ipynb` | CNN training and driver-grouped cross-validation experiments. |
| `13_resnet18_transfer_learning.ipynb` | ResNet18 transfer learning and validation analysis. |
| `15_external_pretrained_evaluation.ipynb` | Evaluate an external pretrained model on the driver-based validation data. |
| `16_resnet18_resolution_experiment.ipynb` | ResNet18 experiment at 384x288 resolution. |
| `17_resnet18_resolution_512x384.ipynb` | ResNet18 experiment at 512x384 resolution. |
| `18_resnet18_ensemble.ipynb` | Multi-resolution ResNet18 ensemble on validation data. |
| `19_resnet18_directional_enhancement.ipynb` | Directional Enhancement architecture and ablation experiments. |
| `20_resnet18_de_ews.ipynb` | ResNet18 with Directional Enhancement and Exponential Weight Smoothing. |

### D. DINOv2 and fusion experiments

| Notebook | Purpose |
|---|---|
| `21_dinov2_vision_transformer.ipynb` | Frozen and fine-tuned DINOv2 experiments. |
| `22_dinov2_independent_finetuning.ipynb` | Independent DINOv2 fine-tuning comparisons. |
| `23_resnet18_dinov2_joint_fusion.ipynb` | Joint ResNet18 + DINOv2 feature-fusion experiment. |
| `24_fusion_error_analysis.ipynb` | Qualitative analysis of fusion-model predictions. |

The DINOv2 notebooks use `torch.hub` to load the Meta Research DINOv2 implementation. The first run may require an internet connection to retrieve the repository and pretrained weights.

### E. Generalization and robustness

| Notebook | Purpose |
|---|---|
| `resnet18_generalization.ipynb` | Study ResNet18 performance with different amounts of driver-based training data. |
| `resnet18_random_split.ipynb` | Train and evaluate ResNet18 using the random-image split. |
| `robustness_analysis.ipynb` | Inference-only robustness analysis under image corruptions, using the driver-based validation set. |
| `transfer_check.ipynb` | Optional transfer-result visualization that retrieves saved outputs from a separate GitHub repository. It is not fully self-contained. |

`08_classical_random.ipynb` is empty in the current public repository and is not an executable experiment.

## 7. Reproducing the reported final test evaluation

**Important: the test set is intended for final evaluation, not model development.** Use the training split to fit models and the validation split to compare architectures, tune hyperparameters, select checkpoints, and decide on the final configuration. Freeze those decisions before evaluating the test set.

The final test split contains 3,089 images from four drivers: `p012`, `p026`, `p045`, and `p072`.

### Recommended procedure

1. Obtain the Kaggle dataset and verify that all expected image directories exist.
2. Use the committed `data/splits/driver_based/` manifests. Do not create a new split for comparison with the reported result.
3. Train the required models or obtain the corresponding saved checkpoints. Use validation metrics—not test metrics—to select the final model configurations.
4. Before running the final notebook, verify that every checkpoint path referenced by it exists locally.
5. Open `notebooks/final_test_evaluation.ipynb` and select the project environment kernel.
6. Check the notebook's project-root setting. One CNN evaluation cell uses `Path.home() / "Coursework/distracted-driver-detection"`; change this if the repository is located elsewhere.
7. Inspect the checkpoint table and model registry before evaluation. One model-selection cell uses numeric positions in a sorted checkpoint list, so the mapping must still point to the intended files.
8. Once the models and settings are frozen, run the final inference/evaluation cells. Do not use the resulting test metrics to change the models or tune hyperparameters.

The final notebook checks split integrity, evaluates saved checkpoints, and writes the final metric and prediction files. It does not need to retrain the models when the checkpoints are available.

### Final evaluation outputs

The final evaluation artifacts are stored in:

```text
results/
├── final_test/
│   ├── classical_ml_test_results.csv
│   └── classical_ml_test_predictions.csv
└── final_evaluation/
    └── driver_based/
        ├── deep_learning_metrics.csv
        ├── deep_learning_test_predictions.csv
        ├── combined_test_metrics.csv
        ├── combined_test_predictions.csv
        └── error_analysis/
```

The combined CSV files contain the saved comparison across 14 models. They can be inspected without re-running the test evaluation:

```bash
python -c "import pandas as pd; print(pd.read_csv('results/final_evaluation/driver_based/combined_test_metrics.csv').to_string(index=False))"
```

### Saved final test results

The committed `combined_test_metrics.csv` reports the following results on 3,089 test images:

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| ResNet18 + DINOv2 Stage 1 fusion | **94.56%** | **94.57%** |
| DINOv2 independent full fine-tuning | 94.17% | 94.13% |
| ResNet18 + DE + EWS | 91.29% | 91.34% |
| DINOv2 partial then full fine-tuning | 90.55% | 90.67% |
| HOG + Logistic Regression | 56.43% | 54.95% |
| HOG + Linear SVM | 51.93% | 53.01% |

These are reported test-set measurements, not a model-selection criterion. The full table is in `results/final_evaluation/driver_based/combined_test_metrics.csv`.

### Checkpoint availability and reproduction caveat

A fresh clone of the current public GitHub branch does **not** contain every checkpoint referenced by `final_test_evaluation.ipynb`.

- The current public `models/classical/driver_based/` directory contains the Linear SVM and Logistic Regression `.joblib` files.
- `.gitattributes` configures `*.pt` files for Git LFS, and some DINOv2/fusion checkpoints under `results/deep_learning/` are LFS-tracked. Run `git lfs pull` to retrieve available objects.
- The repository's `.gitignore` also ignores `*.pt`, `*.pth`, and `*.ckpt` files by default. New local checkpoints are therefore not automatically included in Git.
- Several deep-learning checkpoints listed in the saved final-evaluation notebook outputs are under `models/deep_learning/driver_based/`, but that directory is absent from the current public branch. Examples include the optimized scratch-CNN checkpoint and the ResNet18 resolution and DE-ablation checkpoints.

Consequently, the committed metrics and predictions can be inspected, but **the complete 14-model final evaluation cannot be reproduced from a fresh public clone alone**. The missing checkpoints must be made available separately from the original training environment before the corresponding notebook cells can run. Do not replace a missing checkpoint with a different model and describe the result as an exact reproduction.

To inspect the checkpoint files available in a local clone:

```bash
find models results -type f \
  \( -name "*.pt" -o -name "*.pth" -o -name "*.ckpt" -o -name "*.joblib" \) \
  -print | sort
```

To list Git LFS-managed files:

```bash
git lfs ls-files
```

## 8. Results and generated artifacts

| Location | Contents |
|---|---|
| `results/classical/driver_based/` | Classical-model cross-validation metrics, metadata, and comparison reports. |
| `results/deep_learning/driver_based/` | Deep-learning experiment histories, configurations, validation outputs, and some LFS-managed checkpoints. |
| `results/final_test/` | Classical-model final test metrics and per-image predictions. |
| `results/final_evaluation/driver_based/` | Consolidated deep-learning and combined final metrics, predictions, and error-analysis figures. |
| `results/robustness/` | Robustness summaries, CSV files, and plots for image corruptions. |
| `results/figures/` | HOG/SVM comparison figures. |
| `results/presentation/` | Dataset and class-distribution figures used in the presentation. |
| `results/tables/` | Split-comparison tables. |
| `data/processed/` | Locally generated HOG features and other caches; ignored by Git. |

The HOG cache can require substantial disk space. The saved experiment outputs report approximately 75.6 MB and 17.3 MB for the 64x48 train/validation arrays, 356.5 MB and 81.6 MB for 128x96, and 1.54 GB and 352.8 MB for 256x192. Actual storage can vary with the generated files.

## 9. Hardware and compute notes

The committed experiment metadata records a Linux environment with:

- Python `3.14.4`
- PyTorch `2.14.1+cu132`
- CUDA `13.2`
- NVIDIA GeForce RTX 4090
- 32 available CPU threads in the recorded classical-model run

These are the recorded experiment settings, not minimum hardware requirements. Several notebooks include CPU fallbacks, but deep-learning training can be substantially slower without a CUDA-capable GPU. Higher-resolution HOG caches and image inputs also require more memory and disk space.

## 10. Limitations and reproducibility notes

- The experiments use one competition dataset and one fixed driver-disjoint split. The held-out test set contains four drivers, so results should not be interpreted as proof of generalization to every driver, vehicle, camera, or real-world environment.
- The random-image split includes the same drivers in training, validation, and testing. It is a comparison protocol and is not equivalent to driver-independent evaluation.
- The main workflow is implemented in Jupyter notebooks rather than a single packaged training pipeline. Some notebooks use different relative paths and feature-cache conventions.
- The `src/` directory is not yet a complete reusable package. `src/features.py` contains the HOG extraction helpers; the other model/data/evaluation module files in the current public branch are empty placeholders.
- The final evaluation notebook references local deep-learning checkpoints that are not all present in the public repository. See the checkpoint availability note above.
- Some experiments use pretrained torchvision or DINOv2 weights, which may require a network connection on first use.
- The project is an image-classification research prototype. It is not a safety-certified driver-monitoring product and does not establish performance for continuous video, deployment hardware, or real driving conditions.
- The repository currently has no `LICENSE` file. Do not assume that the code is released under a particular open-source license.

## 11. Troubleshooting

### Images cannot be found

Check the Kaggle extraction path and verify that the `c0`–`c9` directories exist. Confirm that the `data/raw/imgs` compatibility link points to the extracted `imgs` directory:

```bash
ls data/raw/state-farm-distracted-driver-detection/imgs/train
ls data/raw/imgs/train
```

### HOG feature files are missing

Run `10_extract_hog_features.ipynb` for the current driver-based HOG cache. The older `03_classical_baseline.ipynb` and `05_generalization_study.ipynb` use a different cache layout.

### A model checkpoint is missing

Run:

```bash
git lfs pull
git lfs ls-files
find models results -type f \( -name "*.pt" -o -name "*.pth" -o -name "*.joblib" \) -print
```

If the expected path is still absent, the checkpoint is not available in the current clone. It must be recovered from the original training environment or supplied separately.

### CUDA is unavailable

Confirm that the NVIDIA driver is installed and visible with `nvidia-smi`. Then check `torch.cuda.is_available()` in the selected notebook kernel. Make sure the active Conda environment is the one in which the CUDA-enabled PyTorch packages were installed.

### Notebook paths fail

Several notebooks assume they are executed with `notebooks/` as the working directory and use paths such as `../data/...`. Others detect the repository root. Check `Path.cwd()` and the notebook's `ROOT` or `image_root` variables before changing paths.

### DINOv2 cannot load

The DINOv2 notebooks use `torch.hub`. On the first run, ensure that the machine can access GitHub and download the required DINOv2 implementation or pretrained weights.

## 12. References and attribution

- **Dataset:** [State Farm Distracted Driver Detection — Kaggle competition](https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/data). Dataset users must follow Kaggle's competition rules and obtain the files from Kaggle.
- **DINOv2:** [Official Meta Research implementation](https://github.com/facebookresearch/dinov2) and [DINOv2 paper](https://arxiv.org/abs/2304.07193).
- **ResNet18 and pretrained vision models:** [TorchVision models documentation](https://pytorch.org/vision/stable/models.html).
- **PyTorch CUDA installation:** [PyTorch previous-version installation instructions](https://pytorch.org/get-started/previous-versions/).
- **HOG features:** Dalal and Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR 2005.

Please cite the original dataset and model sources when reusing the corresponding data or pretrained components.

---

**Repository:** [github.com/ekasymbaev/distracted-driver-detection](https://github.com/ekasymbaev/distracted-driver-detection)
