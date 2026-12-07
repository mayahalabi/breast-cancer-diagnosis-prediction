# Breast Cancer Diagnosis Prediction

A comparative machine learning project for classifying breast masses as benign or malignant using the Wisconsin Diagnostic Breast Cancer (WDBC) dataset. The project explores data analysis, supervised classification, regularization, hyperparameter optimization and principal component analysis (PCA).

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white)

## Project overview

The objective is to compare classification algorithms on the same dataset and investigate how regularization, hyperparameter tuning and dimensionality reduction affect their predictive performance.

The notebook includes:

- Data quality checks, descriptive statistics and exploratory data analysis (EDA).
- Feature standardization and reproducible train/test splitting.
- Logistic Regression with L1 and L2 regularization.
- Support Vector Machine (SVM), Random Forest and SGD classification.
- Five-fold cross-validation, grid search and randomized search.
- PCA-based classification experiments with a 95% explained-variance target.
- Evaluation using accuracy, precision, recall, F1-score, confusion matrices and ROC-AUC.

**[View the project notebook](Breast_Cancer_Classification.ipynb)**

## Dataset

The notebook uses the [Breast Cancer Wisconsin (Diagnostic) dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) from the UCI Machine Learning Repository.

| Property | Value |
|---|---:|
| Observations | 569 |
| Numerical predictors | 30 |
| Benign (B / 0) | 357 |
| Malignant (M / 1) | 212 |
| Training observations | 455 |
| Test observations | 114 |

The predictors describe ten cell-nuclei characteristics, including radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension. Each characteristic is represented by mean, standard error and worst-value measurements.

The ID column is excluded from model training. Diagnosis is encoded as 0 (benign) or 1 (malignant). The saved dataset inspection reports no missing values; the notebook also checks and removes duplicate rows.

## Technology stack

| Tool | Purpose |
|---|---|
| Python | Programming |
| Jupyter Notebook / Google Colab | Interactive experimentation |
| NumPy | Numerical operations |
| Pandas | Data preparation and analysis |
| scikit-learn | Preprocessing, classification, tuning and evaluation |
| SciPy | Randomized hyperparameter distributions |
| Matplotlib and Seaborn | Statistical visualization |

## Methodology

```mermaid
flowchart TD
    A[Load WDBC dataset] --> B[Data quality checks and EDA]
    B --> C[Encode diagnosis and exclude ID]
    C --> D[80/20 train-test split]
    D --> E[Baseline classifiers and regularization]
    E --> F[Five-fold cross-validation and tuning]
    D --> G[PCA-based model pipelines]
    E --> H[Held-out test evaluation]
    F --> H
    G --> H
    H --> I[Compare metrics and visualize results]
```

### 1. Exploratory data analysis

The notebook examines feature distributions, diagnosis class balance, descriptive statistics and correlations through histograms, box plots, kernel density estimates, pair plots and a correlation heatmap. Selected features are used for visualization; all 30 predictors are retained for the full-feature models.

### 2. Preprocessing

An 80/20 train/test split is created with `random_state=42`. Standardization is fitted on training data, and scaling is included inside the relevant scikit-learn pipelines to prevent validation-fold leakage during cross-validation. Random Forest does not require feature standardization in the full-feature experiments.

### 3. Classification and regularization

| Model | Implementation |
|---|---|
| Logistic Regression | L1 and L2 penalties; standardized predictors |
| SVM | Radial basis function (RBF) kernel; standardized predictors |
| Random Forest | Ensemble of decision trees; baseline uses 200 estimators |
| SGD Classifier | Logistic loss (`log_loss`); standardized predictors |

L1 and L2 regularization are compared using five-fold cross-validation and coefficient visualizations. Recorded mean cross-validation accuracies are 97.80% for L1 and 97.58% for L2.

### 4. Hyperparameter tuning

GridSearchCV is used for Logistic Regression and SVM, while RandomizedSearchCV evaluates 40 candidate configurations for Random Forest. All three searches use five-fold cross-validation on training data and ROC-AUC as the selection metric.

| Model | Selected parameters in the saved run |
|---|---|
| Logistic Regression | `C=0.1`, `penalty='l2'`, `solver='lbfgs'` |
| SVM | `C=10`, `gamma=0.01`, RBF kernel |
| Random Forest | `n_estimators=261`, `max_depth=20`, `max_features='log2'`, `min_samples_leaf=2`, `min_samples_split=2`, `bootstrap=True` |

### 5. Dimensionality reduction

PCA-based versions of Logistic Regression, SVM and Random Forest use `n_components=0.95`. Logistic Regression and SVM apply standardization before PCA; the Random Forest PCA pipeline does not. The notebook also plots explained variance for unscaled training data. Its one-component result applies only to the unscaled analysis, not to the standardized pipelines.

## Results

The following values are taken from the notebook's saved test outputs. Precision, recall and F1-score in these tables refer to the malignant class (label 1).

### Baseline classification

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 97.37% | 0.9762 | 0.9535 | 0.9647 |
| SVM | 98.25% | 1.0000 | 0.9535 | 0.9762 |
| Random Forest | 96.49% | 0.9756 | 0.9302 | 0.9524 |
| SGD Classifier | 96.49% | 0.9333 | 0.9767 | 0.9545 |

### Tuned classification

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 98.25% | 1.0000 | 0.9535 | 0.9762 | 0.9984 |
| SVM | 98.25% | 1.0000 | 0.9535 | 0.9762 | 0.9971 |
| Random Forest | 96.49% | 0.9756 | 0.9302 | 0.9524 | 0.9961 |

### PCA comparison

| Model | Tuned accuracy | PCA accuracy | PCA recall | PCA ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 98.25% | 98.25% | 0.9767 | 0.9977 |
| SVM | 98.25% | 96.49% | 0.9535 | 0.9974 |
| Random Forest | 96.49% | 85.96% | 0.8605 | 0.9410 |

### Key findings

- Tuned Logistic Regression and SVM achieve 98.25% test accuracy (112 of 114 correct predictions).
- Tuning improves Logistic Regression accuracy from 97.37% to 98.25%; SVM and Random Forest retain their baseline accuracy.
- Logistic Regression achieves the highest recorded ROC-AUC among the tuned classifiers (0.9984).
- Logistic Regression with PCA retains 98.25% accuracy and improves malignant-class recall relative to tuned Logistic Regression, while precision decreases.
- Random Forest with unscaled PCA performs substantially worse than its full-feature counterpart.

The notebook includes classification reports, confusion matrices, individual and combined ROC curves, explained-variance plots and comparative performance charts.

## Project structure

```text
.
├── Breast_Cancer_Classification.ipynb  # Analysis, models and saved outputs
├── wdbc.data                          # Required dataset (obtain if not included)
└── README.md                          # Project documentation
```

## Getting started

### Run locally

1. Download or clone this repository.
2. Install Python and the required libraries:

   ```bash
   pip install numpy pandas scikit-learn scipy matplotlib seaborn jupyter
   ```

3. Obtain `wdbc.data` from the linked UCI dataset page and place it in the same directory as the notebook. Keep the original headerless file format.
4. Launch Jupyter:

   ```bash
   jupyter notebook
   ```

5. Open `Breast_Cancer_Classification.ipynb` and run the cells in order.

### Run in Google Colab

Upload the notebook to Google Colab, run the first cell and upload `wdbc.data` when prompted. Then execute the remaining cells in order.

The notebook contains saved outputs for convenient viewing on GitHub. Exact results may vary with library versions and execution environment; dependencies are not version-pinned here.

## Limitations and future improvements

- The evaluation uses one relatively small dataset and a single held-out split, which is not stratified.
- Multiple model comparisons use the same test set; an independent validation dataset or nested cross-validation would strengthen the evaluation.
- PCA variants use different preprocessing and do not reuse all tuned hyperparameters, so the observed differences cannot be attributed solely to PCA.
- Further work could include consistent PCA experiments, repeated stratified evaluation, confidence intervals, threshold analysis and external validation.

This project is a machine learning experiment for educational and portfolio purposes. It is not a clinically validated diagnostic tool and must not be used for medical decisions.

## Author

**Maya Halabi**

[GitHub profile](https://github.com/mayahalabi)
