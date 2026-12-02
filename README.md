# Human Activity Recognition using Mobile Sensor Data

Classifies whether a person is **standing** or **walking** from smartphone accelerometer and gyroscope readings. Raw sensor streams are cut into overlapping time windows, summarised into time- and frequency-domain features, and used to train and compare nine classical ML and gradient-boosting models.

## Overview

| Item | Detail |
|---|---|
| Task | Binary classification (0 = standing, 1 = walking) |
| Input | 3-axis accelerometer + 3-axis gyroscope, sampled at ~10 Hz |
| Raw data | 31,991 rows, 8 columns (`accX/Y/Z`, `gyroX/Y/Z`, `timestamp`, `Activity`) |
| Approach | Sliding-window feature engineering, then model comparison |
| Notebook | `DS.ipynb` |

## Pipeline

1. **Load and inspect**: shape, dtypes, null check (none found), summary statistics.
2. **Duplicates**: 144 duplicate rows were found but deliberately kept, since the data is a time series and repeated readings are legitimate.
3. **EDA**: class distribution, per-sensor KDE plots by activity, correlation heatmap, raw signal plots.
4. **Derived signals**: acceleration magnitude and gyroscope magnitude (`sqrt(x² + y² + z²)`), which are orientation-independent.
5. **Windowing**: 50 samples per window (5 s at 10 Hz) with a step of 25 (50% overlap).
6. **Feature extraction** for each of the 8 signals (6 raw + 2 magnitudes):
   - Time domain: mean, std, min, max, range, median
   - Frequency domain: dominant frequency (via FFT)
   - That gives 8 × 7 = **56 features** per window.
7. **Window purity filter**: windows where less than 90% of samples share one label are dropped (transition windows).
8. **Split**: 80/20 stratified train/test split.
9. **Models**: nine classifiers trained and compared.

## Key observations from EDA

- The data is heavily imbalanced: **31,420 walking vs 571 standing** rows.
- Walking shows a much wider accelerometer distribution than standing, so the sensors separate the two activities well.
- A single row cannot capture motion, because activity shows up as a pattern over time. This is why windowed features are used.
- The correlation heatmap adds little beyond the distribution plots, so no features were dropped on that basis.

## Models compared

Logistic Regression, KNN, Naive Bayes, Decision Tree, Random Forest, SVM (RBF), XGBoost, LightGBM, CatBoost.

Distance- and margin-based models (Logistic Regression, KNN, SVM) use a `StandardScaler` pipeline.

## Results

Evaluated on the 250-window test set (249 walking, 1 standing):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| KNN | 1.000 | 1.000 | 1.000 | 1.000 |
| SVM | 1.000 | 1.000 | 1.000 | 1.000 |
| Random Forest | 1.000 | 1.000 | 1.000 | 1.000 |
| XGBoost | 1.000 | 1.000 | 1.000 | 1.000 |
| CatBoost | 1.000 | 1.000 | 1.000 | 1.000 |
| Logistic Regression | 0.996 | 1.000 | 0.996 | 0.998 |
| LightGBM | 0.996 | 1.000 | 0.996 | 0.998 |
| Decision Tree | 0.988 | 1.000 | 0.988 | 0.994 |
| Naive Bayes | 0.984 | 1.000 | 0.984 | 0.992 |

The notebook also produces a confusion matrix and ROC-AUC curve for the top-ranked model.

### Limitations

- **Severe class imbalance.** After windowing and purity filtering there are only 6 standing windows out of 1,249 (5 in train, 1 in test). The test set contains a single standing example, so metrics (especially for the minority class) are not statistically meaningful.
- **Overlapping windows.** With 50% overlap and a random split, neighbouring windows can land in train and test, which can inflate scores.
- **Several models tie at 100%**, so the "best model" ranking is effectively arbitrary on this test set.
- Precision, recall and F1 are reported for the positive class (walking) only.

### Suggested improvements

- Collect more standing data, or use class weights / resampling (e.g. SMOTE).
- Split by recording session or time (grouped or chronological) to avoid window leakage.
- Report macro-averaged and minority-class metrics, and use cross-validation.
- Finish the real-time inference section (see below).

## Planned: real-time inference

The last section of the notebook outlines a streaming flow that is not yet implemented:

```
capture sensor values -> buffer a time window -> compute features -> model.predict -> standing / walking
```

## Getting started

### Requirements

- Python 3.10+
- numpy, pandas, matplotlib, seaborn
- scikit-learn, xgboost, lightgbm, catboost
- jupyter

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm catboost jupyter
```

### Run

1. Place `DS DATA.csv` in the same folder as the notebook.
2. Launch Jupyter and open the notebook:

```bash
jupyter notebook DS.ipynb
```

3. Run all cells top to bottom.

## Repository structure

```
.
├── DS.ipynb        # full analysis and modelling notebook
├── DS DATA.csv     # sensor dataset (not included if the licence prohibits)
└── README.md
```

## License

Add a license of your choice (e.g. MIT) and confirm the dataset's source and terms before publishing the CSV.
