# Evaluating XAI Methods for Pneumonia Detection from Chest Radiographs

Code for the MSc Data Science dissertation (LDS7007M, York St John University, London) by **Diyorbek Ziyodullaev**:
*Evaluating the Effectiveness of Explainable Artificial Intelligence (XAI) Methods in Deep Learning Models: Pneumonia Detection from Chest Radiographs.*

The study compares four post-hoc explanation methods (Grad-CAM, LIME, GradientSHAP, Integrated Gradients) on three ImageNet-pretrained CNNs (ResNet50, DenseNet-121, EfficientNet-B0) trained on the [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) data. Explanations are scored for localisation against radiologist bounding boxes (IoU, Pointing Game), for faithfulness (insertion and deletion AUC) and with a model randomisation sanity check.

## Notebooks

All experiments were run as Kaggle notebooks (one NVIDIA T4 GPU). Each notebook reads the saved outputs of the earlier ones, so they should be run in order. The files in this repository contain the code only; the executed versions with all outputs are public on Kaggle.

| No. | Notebook | Content |
|---|---|---|
| 01 | [01-eda](https://www.kaggle.com/code/diyorbekziyodullaev/01-eda) | Exploratory data analysis of the RSNA training set |
| 02 | [02-preprocess-split](https://www.kaggle.com/code/diyorbekziyodullaev/02-preprocess-split) | DICOM to 224×224 PNG, boxes, 70/15/15 split stratified by class × view |
| 03 | [03-train-classifiers](https://www.kaggle.com/code/diyorbekziyodullaev/03-train-classifiers) | Training ResNet50, DenseNet-121 and EfficientNet-B0 |
| 04 | [04-xai-evaluation](https://www.kaggle.com/code/diyorbekziyodullaev/04-xai-evaluation) | Grad-CAM, LIME, GradientSHAP, Integrated Gradients on 200 test images; IoU, Pointing Game, insertion/deletion, sanity check |
| 05 | [05-statistical-analysis](https://www.kaggle.com/code/diyorbekziyodullaev/05-statistical-analysis) | Friedman / Cochran's Q, Wilcoxon / McNemar with Bonferroni, Spearman (RQ1–RQ3) |
| 06 | [06-robustness](https://www.kaggle.com/code/diyorbekziyodullaev/06-robustness) | Single-precision re-evaluation, sensitivity analyses, patient overlap |
| 06b | [06b-deletion-fp32](https://www.kaggle.com/code/diyorbekziyodullaev/06b-deletion-fp32) | Grey-fill deletion for EfficientNet-B0 in single precision |
| 07 | [07-seeds](https://www.kaggle.com/code/diyorbekziyodullaev/07-seeds) | Classification with seeds 43 and 44 |
| 08 | [08-final-analyses](https://www.kaggle.com/code/diyorbekziyodullaev/08-final-analyses) | Shortcut analysis on all test images, overlap by view, partial correlation, final figures |

## Reproducing the results

1. Join the RSNA Pneumonia Detection Challenge on Kaggle and accept its rules (the data are not included here).
2. Open the notebooks on Kaggle (links above) and use *Copy & Edit*, or import the `.ipynb` files from this repository.
3. Add the outputs of the previous notebooks as inputs (*Add Input → Your Work → Notebooks*) and run them in order with *Save & Run All*. Random seed 42 is used throughout (seeds 43 and 44 in notebook 07).

Main libraries: PyTorch and torchvision, pytorch-grad-cam, Captum, LIME, scikit-learn, SciPy, pandas, NumPy, pydicom, Pillow and matplotlib. The exact versions are those of the Kaggle Python image at the time of each run.

## Main results (test set, seed 42)

| Model | AUC-ROC |
|---|---|
| ResNet50 | 0.874 |
| DenseNet-121 | 0.881 |
| EfficientNet-B0 | 0.883 |

Grad-CAM gave the highest IoU for every model and passed the sanity check; SHAP and Integrated Gradients failed it. Faithfulness rankings depended on the architecture and on the fill used for deletion. Full results and discussion are in the dissertation.

## Data and licence

The RSNA Pneumonia Detection Challenge data are subject to the competition rules and are not redistributed here. The code is shared for academic purposes.
