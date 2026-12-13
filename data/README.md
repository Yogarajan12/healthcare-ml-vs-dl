# Data

No data is stored in this repository. Each notebook expects its files at the locations below, relative to the notebook's working directory.

## 1. UCI Heart Disease (Cleveland)

Nothing to do. `01_heart_disease_tabular.ipynb` reads `processed.cleveland.data` directly from the UCI repository:
https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data

## 2. e-ophtha (diabetic retinopathy)

Request access from ADCIS (https://www.adcis.net/en/third-party/e-ophtha/) and download `e_optha_MA` and `e_optha_EX`. Extract both archives so the layout is:

```
extracted_data/
├── e_optha_MA/
│   ├── MA/<patient>/<image>
│   ├── healthy/<patient>/<image>
│   └── Annotation_MA/...   # lesion masks: must NOT be used as training images
└── e_optha_EX/
    ├── EX/<patient>/<image>
    ├── healthy/<patient>/<image>
    └── Annotation_EX/...   # lesion masks: must NOT be used as training images
```

The notebook resizes the images in place, converts them to JPEG, and copies them into a flat `images/` folder named `{MA|EX}_{disease|healthy}_NNNN.jpg`. Work on a copy of the extracted data, because the resizing overwrites files. See audit note B1 in the main README about the annotation folders.

## 3. UCI Drug Review Dataset (DrugLib.com)

Download from https://doi.org/10.24432/C55G6J and place both files next to `03_drug_reviews_text.ipynb`:

```
drugLibTrain_raw.tsv
drugLibTest_raw.tsv
```
