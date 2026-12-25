# From Diagnosis to Patient Experience: Statistical ML vs. Deep Learning across Three Clinical Data Modalities

[![Report](https://img.shields.io/badge/Report-PDF-b31b1b)](report/report.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%20notebooks%20%7C%203.12%2B%20src-3776ab)](requirements.txt)

Choosing between conventional statistical models and deep learning in healthcare involves more than comparing accuracy. Structured clinical records, retinal photographs, and patient drug reviews pose distinct challenges for data preparation, representation learning, interpretability, and computational efficiency. Comparing models across these modalities provides a setting for examining when additional complexity is justified. A subsequent audit of the original experiments turns the comparison into a case study in **trustworthy model evaluation**, identifying how preprocessing leakage, inappropriate test-set reuse, and dependence between samples can undermine apparently convincing results. Sophisticated architectures and plausible explanations cannot compensate for an invalid evaluation protocol. Corrected reference pipelines demonstrate how to address the identified issues and provide a foundation for more rigorous comparisons of explainable healthcare AI systems.

The project compares a transparent statistical model with a deep model on public heart-disease records, retinal fundus photographs and patient drug reviews, judging each pair on accuracy, interpretability and computational cost. The original report observed small performance differences and large compute differences. A later audit found issues affecting all three comparisons, including leakage that invalidates imaging and text test metrics. Corrected reference pipelines are included; real-data reruns are pending.

<p align="center"><img src="assets/overview.png" width="92%" alt="Study design: one statistical and one deep model per modality, compared on accuracy, interpretability and efficiency"></p>

Yogarajan Sivakumar, Connor Phillips, Kaitlin Ciuba · Course project, AAI 595, Stevens Institute of Technology, Spring 2025

## Repository map

```text
├── notebooks/                 # Original course runs, outputs kept, audit notes inline
│   ├── 01_heart_disease_tabular.ipynb         # LR vs MLP, SHAP, permutation importance
│   ├── 02_diabetic_retinopathy_imaging.ipynb  # CNN, SVM, handcrafted features, CNN+SVM, Grad-CAM
│   └── 03_drug_reviews_text.ipynb             # TF-IDF+LR vs BERT, attributions, weight edits
├── src/healthai/              # Leak-free reference pipelines (written after the audit)
│   ├── tabular.py             # split first; impute/scale/SMOTE inside CV; MLP chosen by CV
│   ├── imaging.py             # excludes annotation masks; exam-level grouped splits
│   ├── text.py                # train-only augmentation; scores the official held-out file
│   └── metrics.py             # probability-based AUC, bootstrap 95% CIs, validation thresholds
├── scripts/                   # 01_…, 02_…, 03_… command-line entry points for src/
├── tests/                     # pytest suite, run on synthetic data in CI
├── data_toy/                  # Synthetic files matching every input schema + generator
├── data/README.md             # Where to get the real datasets and the expected layout
├── assets/                    # README figures (white background)
└── report/report.pdf          # Full course report
```

## Key results and what they do not show

Headline numbers from the course report. The flags refer to the audit below. Bold flags mean the test metric is not trustworthy.

| Modality | Model | Accuracy | AUC | Flags |
|---|---|---|---|---|
| Tabular | Logistic Regression (stratified 80/20 split, 13 features) | 0.90 | 0.90† | A1, A2, A3 |
| Tabular | MLP (75/25 split, 11 features, SMOTE) | 0.91 | 0.92 | A1, A3 |
| Imaging | CNN from scratch | 0.74 | 0.86 | **B1**, B2 |
| Imaging | SVM, raw pixels + PCA | 0.81 | 0.89 | **B1** |
| Imaging | SVM, HOG + LBP + GLCM | 0.79 | 0.85 | **B1** |
| Imaging | CNN features + SVM (tuned, threshold 0.36) | 0.84 | 0.94 | **B1**, B3 |
| Text | TF-IDF + SMOTE + LR (777 reviews) | 0.91 | 0.97 | **C1** |
| Text | BERT architecture, random init (156 reviews) | 0.97 | 0.99 | **C1**, C2 |

† Computed from hard predictions, not probabilities (A2).

The historical efficiency measurements are informative for these implementations, but do not establish comparative predictive performance under a clean evaluation protocol. Linear models predict in about 0.001–0.01 ms per sample and take less than 1 MB. The CNN takes about 1 ms per image and 196 MB, and the BERT model about 20 ms per review and 418 MB.

The tabular comparison uses a small 303-patient dataset with inconsistent splits and preprocessing leakage; its apparent performance difference should not be interpreted as a valid comparison. On a test set of 61–76 patients, a 1-point accuracy gap is well inside sampling noise. The results do not show that either model would transfer to another hospital, and the feature attributions describe what the models learned, not causal risk factors.

<p align="center">
  <img src="assets/heart_lr_shap_test.png" width="48%" alt="SHAP summary for Logistic Regression on the heart disease test set">
  <img src="assets/heart_mlp_permutation_importance.png" width="48%" alt="Permutation importance for the MLP on the heart disease test set">
</p>
<p align="center"><em>Heart disease: both models rely mainly on <code>ca</code> (number of vessels coloured by fluoroscopy) and <code>thal</code> (thallium perfusion scan result). This agrees with the correlation and mutual-information screens.</em></p>

## Post-hoc audit

The notebooks were re-read in November 2026. Each issue below has an audit note at the affected cell. The original code and outputs were otherwise left unchanged, so the notebooks still match the report. The `src/` pipelines fix every issue marked ✔.

**Tabular.** **A1** ✔ The MLP architecture was chosen by test-set F1 and then scored on the same test set. The KNN imputer also saw the target column, and imputation and scaling were fitted before the split. **A2** ✔ AUC was computed from class labels. **A3** ✔ The two headline numbers come from different splits and feature sets. The report also calls `thal` "thalassemia". In this dataset it is the thallium stress-test result, and the notebook text now says so.

**Imaging.** **B1** ✔ The renaming step labelled every file outside a `healthy` folder as disease. That included 195 lesion masks from `Annotation_MA/` and `Annotation_EX/`, which make up roughly half of the disease class (195 masks + 195 lesion photos + 268 healthy = 658, the reported total). Masks are trivially separable from photographs, and three pieces of evidence point the same way. The CNN's precision of 1.00 with recall of 0.57 roughly matches the share of masks in the test split. The UMAP legend is swapped, and the isolated cluster the report reads as "healthy" is actually lesion. The Grad-CAM example also highlights the image border. **B2** ✔ CNN early stopping monitored the test set. Images from the same exam could also land in both training and test, because splits were not grouped by exam. **B3** ✔ The hybrid's decision threshold was tuned on the test set.

**Text.** **C1** ✔ Augmentation rebuilt the training set from all 3,107 training-file reviews, so all 777 "test" reviews were trained on. The grid-searched LR scores 1.00 on them. The official `drugLibTest_raw.tsv` (1,036 reviews) was loaded but never scored. **C2** The model is a BERT-base architecture trained from random initialisation; only the tokenizer is pretrained. Its 156-review test subset also shares a source with the validation set used for early stopping. The "ROME" experiment is a rank-one change to one weight in the classification head. It shows how sensitive the output layer is, not knowledge editing in the sense of Meng et al. (2022).

The EDA, interpretability tooling, efficiency measurements and qualitative error analysis remain useful historical artifacts, but explanations of models trained on contaminated splits are not evidence of clean generalization. Those include negations, contrastive conjunctions and intensifiers in long reviews.

## Corrected pipelines

```bash
pip install -r requirements.txt && pip install -e .
pytest -q                                                    # 14 tests on synthetic data

python scripts/01_heart_disease_lr_vs_mlp.py                 # downloads UCI Cleveland
python scripts/02_eophtha_index_and_split.py --root extracted_data
python scripts/03_drug_reviews_lr.py --train drugLibTrain_raw.tsv --test drugLibTest_raw.tsv
```

Each script reports accuracy, precision, recall, F1, ROC AUC and PR AUC with 95% bootstrap intervals, and writes JSON to `results/`. Each script's docstring shows how to point it at the synthetic files in `data_toy/`. CI runs the tests and all three scripts on every push. The corrected numbers on the real data are not reported yet. They will replace the table above once the reruns are done. The CNN and BERT reruns still go through the notebooks, using the leak-free splits from script 02 and a validation set carved from training data.

## Paper-to-code map

| Report section | Figures / tables | Notebook → section |
|---|---|---|
| Heart disease: preprocessing and EDA | SMOTE class balance, missing-data matrix, box plots, z-score outliers, distributions, correlation heatmap, correlation and MI importance | 01 → *Data Preparation*, *Feature Selection*, *Logistic Regression with SMOTE* |
| Heart disease: Logistic Regression | Classification reports (incl. GridSearch), confusion matrix, coefficients, radar chart, SHAP (train/test), efficiency | 01 → *Logistic Regression with SMOTE*, *Evaluating Interpretability*, *Evaluate Efficiency*, *Stratified Split* |
| Heart disease: MLP | Classification report, confusion matrix, permutation and SHAP importance, efficiency, loss curve, ROC | 01 → *MLP*, *Permutation Importance and SHAP*, *Evaluating Efficiency* |
| Diabetic retinopathy: EDA | Class distribution, brightness, variance and contrast distributions, mean images | 02 → *Visualisation*, *Summary plots*, *Class Distributions* |
| Diabetic retinopathy: CNN | Confusion matrix, PR curve, UMAP 2D/3D, Grad-CAM | 02 → *Fine-tuning pipeline*, *UMAP Visualisation*, *Interpretability of CNN Outputs* |
| Diabetic retinopathy: SVMs | Raw-pixel and handcrafted confusion matrices, PR curves, PCA permutation importance, feature visualisations | 02 → *SVM*, *Handcrafted Features* |
| Diabetic retinopathy: CNN + SVM | Confusion matrix, PR curve, model comparison table | 02 → *CNN hybrid*, *Grid Search* |
| Drug reviews: EDA | Word counts, sentence complexity, POS, word clouds, bigrams, TF-IDF terms, sentiment lexicon, imbalance | 03 → *Data Preparation* sections |
| Drug reviews: LR | 5-fold CV, test report, confusion matrix, misclassification histogram, coefficients | 03 → *Logistic Regression*, *Interpretability and efficiency for LR* |
| Drug reviews: BERT | 5-fold CV, test report, misclassifications, word attributions, attention heads, efficiency | 03 → *BERT*, *Interpretability and Efficiency of BERT* |
| Drug reviews: weight editing | Before/after reports and confusion matrices (LR and BERT) | 03 → *Parameter Updating and Knowledge Editing* |
| Gradio deployment | Demo screenshots | Last section of each notebook |

## Data

No data is stored here. The heart disease notebook and script download the Cleveland file from UCI. e-ophtha is available on request from ADCIS, and the Drug Review dataset from UCI. See [`data/README.md`](data/README.md) for links and the expected folder layout. `data_toy/` holds synthetic stand-ins for all three, generated by `data_toy/make_toy_data.py`.

- UCI Heart Disease: https://archive.ics.uci.edu/dataset/45/heart+disease
- e-ophtha: Decencière et al., *IRBM* 34(2), 2013. https://www.adcis.net/en/third-party/e-ophtha/
- UCI Drug Review (DrugLib.com): Kallumadi & Grer, 2018. https://doi.org/10.24432/C55G6J

## Running the notebooks

The notebooks were developed on Deepnote with Python 3.10 and a CUDA GPU, which the CNN and BERT sections need in practice.

```bash
conda env create -f environment.yml && conda activate healthcare-ml-vs-dl
python -m spacy download en_core_web_sm
jupyter lab notebooks/
```

## Acknowledgements

Thanks to Professor Hao Wang for guidance throughout AAI 595.

## Citation

```bibtex
@misc{sivakumar2025diagnosis,
  title  = {From Diagnosis to Patient Experience: Evaluating Statistical Machine Learning
            and Deep Learning Models in Healthcare AI},
  author = {Sivakumar, Yogarajan and Phillips, Connor and Ciuba, Kaitlin},
  year   = {2025},
  note   = {Course project, AAI 595, Stevens Institute of Technology},
  url    = {https://github.com/Yogarajan12/healthcare-ml-vs-dl}
}
```

## Licence

Code: [MIT](LICENSE). Datasets remain under their original terms.
