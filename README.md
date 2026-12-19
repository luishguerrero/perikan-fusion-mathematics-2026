# PeriKAN-Fusion: interpretable pulmonary nodule malignancy classification

Official page of the article:

> **Guerrero-Osorio, L.; Forero, M.G.** PeriKAN-Fusion: An Interpretable Kolmogorov–Arnold Fusion with Size-Conditional Conformal Prediction for Pulmonary Nodule Malignancy. *Mathematics* **2026**, *14*(23), 4407. https://doi.org/10.3390/math14234407

- Published on 1 December 2026, open access (CC BY 4.0), in the Special Issue *Applications of Deep Neural Networks in Image Processing, 2nd Edition*.
- Article page: https://www.mdpi.com/2227-7390/14/23/4407
- PDF: [`mathematics-14-04407.pdf`](mathematics-14-04407.pdf), the version published by MDPI and redistributed under its CC BY 4.0 license.
- Affiliation: Semillero LÚN, Facultad de Ingeniería, Universidad de Ibagué, Colombia.

## Summary

On LIDC-IDRI, the annotated diameter alone reaches an AUC of 0.944, so a high AUC does not show that a classifier adds anything beyond nodule size. PeriKAN-Fusion combines three sources:

1. a perinodular descriptor pooled from a Swin UNETR encoder inside the predicted mask and in a ring around it;
2. a frozen CT foundation model (CT-FM);
3. radiomics.

An additive Kolmogorov–Arnold (KAN) head fuses them with one readable curve per source. Inference needs no radiologist annotation.

| Evaluation | Result |
|---|---|
| LIDC-IDRI test set (225 nodules) | AUC 0.974, MCC 0.829, comparable with 14 methods under the same protocol |
| 478 diameter-matched malignant–benign pairs | AUC 0.820 (diameter: 0.611) |
| LUNA25, external, without retraining | AUC 0.901 |
| LNDb (Portugal), external, without retraining | AUC 0.864 |

The model also provides size-conditional conformal prediction, which guarantees coverage within each diameter band.

## Related work

- Conference poster: *Kolmogorov–Arnold classification heads for pulmonary nodule malignancy in a multitask Swin UNETR*, 1st International Online Conference on Imaging (IOCIM 2026, MDPI), Flash Poster Session, 6 November 2026. Abstract: https://sciforum.net/paper/36466
- Multitask Swin UNETR with KAN heads (MAPI 4): https://github.com/luishguerrero/Kolmogorov-Arnold-Networks-as-classification-heads-in-a-multitask-Swin-UNETR-

## Code and data

The research code is in [`code/`](code/), released with the agreement of the corresponding author. Its layout, environment variables and software versions are described in [`code/README.md`](code/README.md). The datasets are public: LIDC-IDRI (The Cancer Imaging Archive), and LUNA25 and LNDb (Zenodo).

## How to cite

```bibtex
@article{guerrero2026perikan,
  author  = {Guerrero-Osorio, Luis and Forero, Manuel G.},
  title   = {{PeriKAN-Fusion}: An Interpretable {Kolmogorov--Arnold} Fusion with Size-Conditional Conformal Prediction for Pulmonary Nodule Malignancy},
  journal = {Mathematics},
  year    = {2026},
  volume  = {14},
  number  = {23},
  pages   = {4407},
  doi     = {10.3390/math14234407}
}
```
