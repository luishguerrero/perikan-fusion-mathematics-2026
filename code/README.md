# PeriKAN-Fusion: source code

This folder holds the research code behind the results of the article in *Mathematics* 2026, 14(23), 4407 (https://doi.org/10.3390/math14234407). It is released with the agreement of the corresponding author, Dr. Manuel G. Forero.

It is the code that was actually run, published as it was used. The only changes from that version are:

- comments and docstrings were removed;
- local absolute paths were replaced with environment variables.

The program logic was not modified.

## Layout

| Folder | Content |
|---|---|
| `lidc_preprocessing/` | Reading LIDC-IDRI with PyLIDC, 50 % consensus masks, labels and patient-level splits, and extraction of the $96^3$ patches. |
| `Swin_Unetr/` | Stage 1, the Swin UNETR segmentation (`train_stage1.py`, `model.py`, `dataset.py`, `config_train.py`). Also feature caching, KNN-verified augmentation (`generate_aug_knn_validated.py`), Optuna searches, statistics (`stats_paired.py`, `split_utils.py`) and the reimplemented methods (`sota_*.py`, `baseline_*.py`). |
| `Swin_Unetr/runs/revision_R2_20260916/code/` | Shared helpers (`comun_r5.py`, `datos_pliegue_r3.py`). Also the PeriKAN branch fine-tuning (`ft_rc_r5.py`, `ft_r5.py`, `ft_abl_r5.py`), the external-cohort preparation (`prep_luna25_r5.py`, `externa_luna25_v2_r5.py`) and the metrics. |
| `Swin_Unetr/runs/revision_R2_20260916/S20_R5/reenvio/` | Definitive fusion and single evaluation: `fusion_definitiva_r5.py`, `tabla_definitiva_r5.py` (LIDC-IDRI test set), `luna25_definitivo_r5.py` (LUNA25 and conformal prediction), `lndb_definitivo_r5.py` (LNDb), `ablaciones_definitivas_r5.py` (controls) and `novedad_definitiva_r5.py` (size-conditional coverage, certificate and pathology). Also the CT-FM sources (`ctfm_aug*_r5.py`) and the launchers `lanza_*.sh` and `cierre_B.sh`. |
| `Swin_Unetr/runs/sota_clip/` | The CLIP_nodule reimplementation and its preparation. |

The directory tree keeps the layout of the original workstation, because the scripts locate one another through relative paths.

## Environment variables

| Variable | Meaning |
|---|---|
| `PERIKAN_ROOT` | The folder that contains `lidc_preprocessing/` and `Swin_Unetr/`, that is, this `code/` folder, with the processed data `LIDC_processed/` placed next to them. |
| `PERIKAN_DATA` | The folder with the raw data: the LIDC-IDRI DICOM manifest and the TCIA diagnosis spreadsheet. |
| `PYTHON` | The interpreter used by the `.sh` launchers. The default is `python`. |

## Environment

The experiments ran on Ubuntu 24.04 with two NVIDIA RTX 5000 Ada GPUs and the following versions: Python 3.8.18, PyTorch 2.4.1, MONAI 1.3.2, TorchIO 0.20.1, Optuna 4.5.0, scikit-learn 1.3.2, PyRadiomics 3.1.0, NumPy 1.23.5, SciPy 1.10.1, SimpleITK 2.1.0 and PyLIDC 0.2.3.

## Data

The repository contains no images, labels or trained weights. The datasets are public: LIDC-IDRI (The Cancer Imaging Archive, doi:10.7937/K9/TCIA.2015.LO9QL9SX), and LUNA25 and LNDb (Zenodo). Every intermediate artifact, such as patches, caches, model predictions and folds, is produced by the scripts.
