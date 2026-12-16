## Repository Structure

```text
26201321/
├── easy.ipynb          # Q1 (20 Marks): Gaussian Naive Bayes – Glass Classification
├── moderate.ipynb      # Q2 (35 Marks): Linear and Polynomial OLS – Advertising
├── hard.ipynb          # Q3 (45 Marks): Logistic Gradient Descent – Heart Disease
├── README.md           # Repository documentation
└── requirements.txt    # Required Python dependencies
```

---

## Assigned Questions Overview

| Question | Difficulty | Marks | Dataset | Problem Statement and Deliverables |
|---|---|---:|---|---|
| **Q1** (`easy.ipynb`) | Easy | 20 | **DS10: Glass Classification** | Apply Gaussian Naive Bayes to predict glass `Type` using chemical and refractive-index measurements. Report confusion matrix, macro-F1 and per-class recall. |
| **Q2** (`moderate.ipynb`) | Moderate | 35 | **DS03: Advertising Click Prediction (Modified Dataset)** | Apply Linear OLS and Polynomial OLS using `Age`, `Daily Time Spent on Site`, `Age²` and `Time²` to predict `Clicked on Ad`. Compare RMSE and examine residuals. |
| **Q3** (`hard.ipynb`) | Hard | 45 | **DS06: Heart Disease** | Implement binary logistic regression using NumPy gradient descent on standardized `age`, `thalach`, `oldpeak` and `chol`. Compare three learning rates and benchmark against Scikit-learn. |

**Note:** Q2 uses a modified Advertising dataset instead of the originally specified TV, Radio and Sales dataset. This change should be confirmed with the examiner.

---

## Dataset Sources and Retrieval Instructions

The datasets are retrieved directly from their respective public sources. Raw dataset files are not included in this repository.

| Dataset ID | Dataset Name | Source | Expected CSV File |
|---|---|---|---|
| DS10 | Glass Classification | [Kaggle – Glass](https://www.kaggle.com/datasets/uciml/glass) | `glass.csv` |
| DS03 | Advertising Click Prediction | [GitHub – Advertising CSV](https://raw.githubusercontent.com/Vyshnave/Advertisement-dataset/master/advertising.csv) | `advertising.csv` |
| DS06 | Heart Disease | [Kaggle – Heart Disease](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) | `heart.csv` |

### Dataset Retrieval

**Q1 – Glass Classification**

```bash
kaggle datasets download -d uciml/glass -p data --unzip
```

**Q2 – Advertising Click Prediction**

The dataset is loaded directly from its public CSV URL:

```python
url = "https://raw.githubusercontent.com/Vyshnave/Advertisement-dataset/master/advertising.csv"
df = pd.read_csv(url)
```

**Q3 – Heart Disease**

```bash
kaggle datasets download -d johnsmith88/heart-disease-dataset -p data --unzip
```

Kaggle API credentials must be configured before using the Kaggle CLI.

---

## Environment Setup and Execution

### 1. Clone the Repository

```bash
git clone <repository-url>
cd 26201321
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Notebooks

```bash
jupyter notebook
```

Open the notebooks and execute all cells sequentially using **Kernel → Restart & Run All**.

---

## Experimental Methodology and Reproducibility

### Train-Test Partitioning

- All experiments use an 80:20 train-test split.
- `random_state=42` is used for reproducibility.
- Stratified splitting is used for classification tasks where class frequencies permit.
- Standard random splitting is used for the regression experiment.

### Data Preprocessing

- Check dataset dimensions, data types, missing values and duplicate rows.
- Remove non-predictive identifier columns where applicable.
- Handle missing numerical values using median imputation where needed.
- Fit data-dependent preprocessing steps using training data only.
- Apply StandardScaler to the heart disease features using training data only.
- Construct polynomial features consistently for training and testing data.

### Exploratory Data Analysis

Each notebook includes relevant EDA:

- Dataset dimensions and feature information.
- Descriptive statistics.
- Duplicate and missing-value checks.
- Missingness visualization.
- Target distribution.
- Feature distributions and histograms.
- Relevant bivariate plots.
- Numeric correlation heatmap.
- Brief interpretation of important observations.

---

## Summary of Implementations and Results

### Q1 (`easy.ipynb`): Glass Classification – Gaussian Naive Bayes (DS10)

**Dataset:** Glass Classification dataset from Kaggle.

**Predictors:**

- `RI`
- `Na`
- `Mg`
- `Al`
- `Si`
- `K`
- `Ca`
- `Ba`
- `Fe`

**Target:** `Type`, representing the glass category.

**Algorithm:** Gaussian Naive Bayes.

**Methodology:**

1. Load the Glass dataset.
2. Perform exploratory data analysis.
3. Remove identifier columns and duplicate rows where appropriate.
4. Handle missing values using median imputation.
5. Split the dataset into training and testing sets.
6. Train Gaussian Naive Bayes.
7. Evaluate predictions using classification metrics.

**Evaluation Metrics:**

- Confusion Matrix
- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Per-class Recall

**Results and Interpretation:**

- **Test Accuracy:** `[Insert Accuracy]`
- **Macro F1-score:** `[Insert Macro F1]`
- **Macro Precision:** `[Insert Macro Precision]`
- **Macro Recall:** `[Insert Macro Recall]`

**Key Findings:** `[Discuss class-wise recall, misclassification patterns and the conditional independence assumption of Gaussian Naive Bayes.]`

---

### Q2 (`moderate.ipynb`): Advertising Click Prediction – Linear and Polynomial OLS (DS03)

**Dataset:** Advertising Click Prediction dataset retrieved from a public GitHub CSV URL.

**Dataset URL:**

https://raw.githubusercontent.com/Vyshnave/Advertisement-dataset/master/advertising.csv

**Dataset Dimensions:** 1,000 rows × 10 columns.

**Predictors:**

- `Age`
- `Daily Time Spent on Site`

**Target:** `Clicked on Ad`.

- `0` = Not Clicked
- `1` = Clicked

**Feature Engineering:**

- `Age_squared = Age²`
- `Time_squared = Daily Time Spent on Site²`

**Models Implemented:**

1. Linear OLS using Age and Daily Time Spent on Site.
2. Polynomial OLS using Age, Daily Time Spent on Site and their squared terms.

**Mathematical Formulation:**

Linear OLS:

\[
 Y=\beta_0+\beta_1 Age+\beta_2 Time 
\]

Polynomial OLS:

\[
Y=\beta_0+\beta_1 Age+\beta_2 Time+
\beta_3 Age^2+\beta_4 Time^2
\]

**Methodology:**

1. Load the dataset directly using its CSV URL.
2. Select input and target columns.
3. Check missing values.
4. Split data into 80% training and 20% testing.
5. Generate squared features.
6. Fit Linear OLS and Polynomial OLS.
7. Compare their test RMSE values.
8. Examine residual scatter and residual distribution plots.

**Evaluation Metric:**

\[
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}
\]

A lower RMSE indicates lower prediction error.

**Results and Interpretation:**

- **Linear OLS Test RMSE:** `[Insert Linear RMSE]`
- **Polynomial OLS Test RMSE:** `[Insert Polynomial RMSE]`
- **Better Model:** `[Insert model with lower RMSE]`

**Key Findings:** `[Discuss whether squared features improve RMSE and describe the residual distribution.]`

**Note:** OLS is used to meet the implemented regression comparison. Since `Clicked on Ad` is a binary target, Logistic Regression is generally more appropriate for this classification problem.

---

### Q3 (`hard.ipynb`): Heart Disease – Logistic Gradient Descent from Scratch (DS06)

**Dataset:** Heart Disease dataset from Kaggle.

**Dataset Source:**

https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset

**Predictors:**

- `age`
- `thalach`
- `oldpeak`
- `chol`

**Target:** `target`.

- `0` = No Heart Disease
- `1` = Heart Disease

**Preprocessing:**

- Handle missing numerical values using median imputation where needed.
- Split data into training and testing sets using an 80:20 stratified split.
- Standardize features using StandardScaler.
- Fit the scaler using training data only.

**Algorithm:** Binary Logistic Regression implemented from scratch using NumPy and Batch Gradient Descent.

**Loss Function:** Binary Cross-Entropy (Log-Loss).

\[
\hat y=\frac{1}{1+e^{-(Xw+b)}}
\]

\[
J(w,b)=-\frac{1}{m}\sum_{i=1}^{m}
[y_i\log(\hat y_i)+(1-y_i)\log(1-\hat y_i)]
\]

**Gradient Descent Updates:**

\[
w=w-\alpha\nabla_w J
\]

\[
b=b-\alpha\nabla_b J
\]

**Learning Rate Comparison:**

- Train the model using three different learning rates.
- Plot and compare their training loss curves.
- Select the learning rate using the implemented selection criterion.

**Scikit-learn Benchmark:**

Compare the NumPy implementation with:

`sklearn.linear_model.LogisticRegression`

The regularization settings should be considered when interpreting the comparison.

**Evaluation Metrics:**

- Confusion Matrix
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

**Results and Interpretation:**

- **Best Learning Rate:** `[Insert Learning Rate]`
- **Test Accuracy:** `[Insert Accuracy]`
- **Test Precision:** `[Insert Precision]`
- **Test Recall:** `[Insert Recall]`
- **Test F1-score:** `[Insert F1-score]`
- **Test ROC-AUC:** `[Insert ROC-AUC]`

**Key Findings:** `[Discuss loss convergence for all three learning rates and compare the from-scratch model with Scikit-learn.]`

---

## Requirements

The main dependencies are:

- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- statsmodels
- jupyter
- kagglehub (if used for Kaggle dataset retrieval)

---

## Conclusion

This repository contains three machine learning experiments covering classification, regression and optimization.

- **Q1:** Gaussian Naive Bayes for glass classification.
- **Q2:** Linear and Polynomial OLS for advertisement click prediction.
- **Q3:** Logistic Regression using NumPy Gradient Descent for heart disease prediction.

Each experiment includes data preprocessing, exploratory data analysis, model training, evaluation, visualization and result interpretation.

All reported results should be obtained by executing the corresponding notebooks.
