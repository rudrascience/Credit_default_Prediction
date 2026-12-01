# Credit Default Prediction

## 📌 Project Overview

This project focuses on analyzing consumer credit risk and building machine learning models to predict the probability of loan default. The objective is to transform borrower-level data into actionable risk insights while evaluating model performance from both statistical and financial perspectives.

Beyond traditional exploratory data analysis and classification, the project investigates feature leakage, evaluates classification thresholds using financial costs, calibrates predicted probabilities, and estimates expected credit losses.

The project follows an end-to-end credit risk modeling workflow, covering data quality assessment, exploratory analysis, feature engineering, model development, evaluation, calibration, and financial validation.

---

## 🎯 Objectives

- Understand borrower characteristics and credit risk patterns.
- Identify factors associated with loan default.
- Perform exploratory data analysis and statistical testing.
- Engineer meaningful features for credit risk modeling.
- Develop machine learning models for default prediction.
- Investigate potential feature leakage.
- Evaluate models using appropriate classification metrics.
- Optimize classification thresholds using financial cost assumptions.
- Calibrate predicted probabilities of default (PD).
- Estimate Expected Loss (EL) at the portfolio level.
- Explore risk-based pricing concepts.
- Interpret model predictions and identify important risk drivers.

---
---

## 🛠️ Technologies Used

- **Python** [![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=fff)](#)
- **Pandas** [![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=fff)](#)
- **NumPy** [![NumPy](https://img.shields.io/badge/NumPy-4DABCF?logo=numpy&logoColor=fff)](#)
- **Matplotlib** [![Matplotlib](https://custom-icon-badges.demolab.com/badge/Matplotlib-71D291?logo=matplotlib&logoColor=fff)](#)
- **Seaborn** [![Seaborn](https://img.shields.io/badge/Seaborn-4EAEAA?logo=python&logoColor=fff)](#)
- **Scikit-learn** [![Scikit-learn](https://img.shields.io/badge/-scikit--learn-%23F7931E?logo=scikit-learn&logoColor=white)](#)
- **LightGBM** <img src="https://img.shields.io/badge/LightGBM-02B2AC?style=flat-square" />
- **SciPy** ![SciPy](	https://img.shields.io/badge/SciPy-654FF0?style=for-the-badge&logo=SciPy&logoColor=white)
- **Statsmodels** ![statsmodels](https://img.shields.io/badge/statsmodels-blue?logo=statsmodels)
- **SHAP** <img src="https://img.shields.io/badge/SHAP-E91E63?style=flat-square&logoColor=white" />
- **Jupyter Notebook** ![Jupyter Notebook](https://img.shields.io/badge/jupyter-FE7A16.svg?logo=jupyter&logoColor=white)

---

## 📁 Repository Structure

```text
Credit-Risk-Analysis/
│
├── notebooks/
│   └── Credit_Risk_Analysis_&_Predictive_Modeling.ipynb
│
├── data/
│   └── credit_risk_dataset.csv
│
├── images/
│   └── visualizations/
│
├── README.md
│
└── requirements.txt
```

## 🗂️ Project Workflow

The project follows a structured analytical workflow:

1. Business Scenario
2. Project Setup and Loading Dataset
3. Data Preparation
4. Exploratory Data Analysis ( EDA )
5. Hypothesis Testing
6. Feature engineering
7. Building a Preprocessing Pipeline
8. Model development
9. Model Evaluation and Explainability
10. Threshold optimization
11. Probability calibration
12. Feature Importance and SHAP
13. Expected Loss Calculation (Basel III )
14. Risk-based pricing 
15. Applicant Scoring Function
16. Stratified Cross Validation
---

## 📊 Dataset

The project uses a consumer credit risk dataset from kaggle : [![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?logo=kaggle&logoColor=fff)](/kaggle/input/datasets/laotse/credit-risk-dataset)

### Key Features

| Feature | Description |
|---|---|
| `person_age` | Borrower's age |
| `person_income` | Annual income of the borrower |
| `person_emp_length` | Length of employment |
| `loan_amnt` | Requested loan amount |
| `loan_intent` | Purpose of the loan |
| `loan_grade` | Assigned loan risk grade |
| `loan_int_rate` | Interest rate assigned to the loan |
| `loan_percent_income` | Loan amount relative to income |
| `cb_person_default_on_file` | Historical default indicator |
| `cb_person_cred_hist_length` | Length of credit history |
| `loan_status` | Target variable indicating loan default |


### Target Variable

The target variable is:

`loan_status`

| Value | Meaning |
|---|---|
| `0` | Non-default |
| `1` | Default |

The task is formulated as a binary classification problem.

---

## 🧹 Data Cleaning & Preprocessing

Data quality is assessed before modeling to improve reliability and reduce the risk of misleading results.

### Data Quality Checks

- Dataset dimensions and data types
- Duplicate records
- Missing values
- Invalid values
- Numerical distributions
- Categorical inconsistencies
- Potential outliers

### Data Cleaning

The cleaning process includes:

- Standardizing column names
- Removing duplicate records where appropriate
- Identifying invalid observations
- Reviewing extreme values
- Handling missing values
- Ensuring target consistency


---

## 🔍 Exploratory Data Analysis (EDA)

EDA is used to understand the structure of the dataset, borrower behavior, and relationships between features and default outcomes.

### Univariate Analysis

Analyzes the distribution of individual variables, including:

- Age
- Income
- Employment length
- Loan amount
- Interest rate
- Credit history length

### Categorical Analysis

Examines borrower distributions across:

- Loan purpose
- Loan grade
- Home ownership
- Historical default status
- Age groups
- Interest rate bands

### Bivariate Analysis

Investigates relationships between borrower characteristics and default risk.

Examples include:

- Default rate by loan purpose
- Default rate by loan grade
- Default rate by home ownership
- Default rate by age group
- Default rate by historical default status
- Loan amount vs. income
- Interest rate vs. default probability

### Correlation Analysis

Correlation analysis is used to investigate relationships among numerical features and identify potential multicollinearity.

Correlation is treated as an exploratory tool rather than evidence of causality.

---

## 📈 Statistical Analysis

Statistical testing is used to assess whether observed differences between defaulting and non-defaulting borrowers are statistically meaningful.

The analysis includes:

- Distribution comparisons
- Group-level summary statistics
- Hypothesis testing
- Effect size estimation
- Multiple testing correction where appropriate

Statistical significance and practical significance are considered separately.

A statistically significant difference does not necessarily imply meaningful predictive value or financial impact.

---

## 🛠️ Feature Engineering

Feature engineering is used to create variables that better represent borrower affordability, credit experience, and loan exposure.

Examples include:

### Loan-to-Income Ratio

\[
\text{Loan-to-Income}
=
\frac{\text{Loan Amount}}{\text{Annual Income}}
\]

This measures loan size relative to the borrower's income.

### Credit History-to-Age Ratio

\[
\text{Credit History-to-Age}
=
\frac{\text{Credit History Length}}{\text{Age}}
\]

This provides a relative measure of credit experience.

### Categorical Transformations

Categorical variables are transformed using encoding methods suitable for machine learning models.

Numerical features are imputed and scaled within preprocessing pipelines.

---

## 🤖 Machine Learning Models

The project explores supervised learning approaches to predict loan default.

### Models

- Logistic Regression
- Random Forest
- LightGBM

### Model Development Principles

- Stratified train-validation-test splitting
- Preprocessing pipelines
- Numerical imputation
- Categorical encoding
- Class imbalance evaluation
- Consistent evaluation methodology
- Out-of-sample testing

The goal is to evaluate predictive performance while maintaining a robust modeling process.

---


## 📏 Model Evaluation

Model evaluation uses multiple metrics because no single metric fully captures credit risk performance.

### Classification Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Share of predicted defaults that are actual defaults |
| Recall | Share of actual defaults identified |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Discrimination between default and non-default borrowers |
| PR-AUC | Performance focusing on the default class |
| Brier Score | Overall probability prediction error |

### Evaluation Visualizations

- Confusion matrix
- ROC curve
- Precision-recall curve
- Feature importance
- SHAP analysis
- Calibration curve

Because default prediction is an imbalanced classification problem, precision, recall, PR-AUC, and probability calibration are especially important.

---

## 🎚️ Classification Threshold Optimization

A classification model generates probabilities. The classification threshold determines how those probabilities are translated into decisions.

A default probability of 0.50 is not inherently the correct decision threshold for lending.

### Decision Errors

**False Negative (FN)**

A borrower defaults but is classified as non-default.

This may lead to credit losses.

**False Positive (FP)**

A borrower does not default but is classified as default.

This may result in rejecting a potentially profitable customer.

### Cost-Sensitive Threshold Selection

The project evaluates multiple thresholds using an illustrative financial cost function.

The estimated cost of a false negative is based on:

\[
\text{FN Cost}
=
\text{Loan Exposure}
\times
\text{LGD}
\]

The false-positive cost represents the estimated opportunity cost of rejecting a good borrower.

The selected threshold minimizes total estimated cost on the validation set.

Threshold selection is performed on validation data and evaluated on the untouched test set to reduce evaluation bias.

---

## 🎯 Probability of Default (PD) Calibration

A model can have strong ranking performance but produce inaccurate probability estimates.

For example, if a model assigns a 10% probability of default to a group of borrowers, approximately 10% of those borrowers should default over the corresponding observation period for the predictions to be well calibrated.

### Calibration Method

The project investigates sigmoid calibration using cross-validation on the training data.

### Calibration Evaluation

- Calibration curve
- Brier Score
- Predicted PD vs. observed default rate
- PD decile analysis
- Risk-segment calibration

### Before vs. After Calibration

Calibration performance is compared before and after applying the calibration method.

Calibration is considered useful only if it improves probability reliability without unacceptable deterioration in model discrimination or decision performance.

---

## 💰 Expected Credit Loss (ECL / EL)

The project introduces Expected Loss estimation using the fundamental credit risk relationship:

\[
\boxed{EL = PD \times LGD \times EAD}
\]

Where:

| Component | Definition |
|---|---|
| PD | Probability of Default |
| LGD | Loss Given Default |
| EAD | Exposure at Default |
| EL | Expected Loss |

### Illustrative Assumptions

- LGD: 45%
- EAD: Loan amount proxy
- PD: Model-predicted calibrated probability

### Expected Loss Estimation

Expected loss is estimated at the individual borrower level and aggregated across the test portfolio.

### Financial Validation

The project compares:

- Total exposure
- Average predicted PD
- Observed default rate
- Total expected loss
- Realized loss proxy
- Expected loss rate
- Realized loss proxy rate

### Segment Analysis

Expected loss is analyzed across segments such as:

- Loan grade
- Loan purpose
- PD decile

The analysis helps identify risk concentration and possible underestimation or overestimation of credit risk.

> The LGD and EAD assumptions are illustrative and are not based on a validated recovery or exposure model. These estimates should not be interpreted as regulatory ECL or production-grade credit loss forecasts.

---

## 💵 Risk-Based Pricing

The project explores the relationship between borrower risk and loan pricing.

A simplified required-rate framework is used:

\[
\text{Required Rate}
=
\text{Funding Cost}
+
\text{Operating Cost}
+
\text{Capital Cost}
+
\text{Target Margin}
+
\text{Expected Loss Rate}
\]

Where:

\[
\text{Expected Loss Rate}
\approx
PD \times LGD
\]

This illustrates how credit risk can influence pricing decisions.

The framework is educational and does not represent a fully developed loan pricing model.

A production pricing framework would require additional considerations, including:

- Funding costs
- Expected loss over the loan term
- Loan amortization
- Recoveries
- Capital requirements
- Operating costs
- Customer profitability
- Competitive pricing
- Risk appetite
- Regulatory constraints

---

## 🔬 Model Interpretability

Model interpretability is used to understand the drivers of predicted credit risk.

### Feature Importance

Identifies features that contribute to model performance.

### SHAP Analysis

SHAP is used to investigate:

- Global feature importance
- Feature impact direction
- Individual borrower predictions
- Risk driver patterns

Interpretability techniques help explain model behavior but do not establish causal relationships.

---

## 🧪 Model Validation Strategy

A structured train-validation-test approach is used.

| Dataset | Purpose |
|---|---|
| Training | Fit the model and preprocessing |
| Validation | Threshold selection and model decisions |
| Test | Final out-of-sample evaluation |

Stratification is used to maintain approximate default proportions across partitions.

Preprocessing is incorporated into pipelines to reduce data leakage during model training.

---

## ⚠️ Limitations

This project is based on a historical dataset and has several limitations.

- Historical default behavior may not represent future borrower behavior.
- The dataset may not reflect a specific bank's lending portfolio.
- Temporal validation may not be possible if application dates are unavailable.
- Historical default labels may have an unclear observation horizon.
- PD calibration may not remain stable over time.
- LGD is assumed rather than estimated from recovery data.
- EAD is approximated using loan amount.
- Pricing assumptions are illustrative.
- Classification thresholds depend on assumed financial costs.
- Feature availability and timing must be independently verified.
- Model results do not establish causal relationships.
- Fair lending and regulatory compliance are not fully assessed.

The project is intended for analytical and educational purposes and should not be used to make real lending decisions.

---

## 📌 Key Takeaways

This project demonstrates that credit risk modeling involves more than building a classifier.

A meaningful credit risk workflow must address:

- Data quality
- Borrower risk analysis
- Feature engineering
- Model discrimination
- Leakage prevention
- PD calibration
- Threshold selection
- Financial cost evaluation
- Expected loss estimation
- Risk segmentation
- Model interpretability
- Validation and governance

The emphasis is on building a model that is not only predictive but also interpretable, financially meaningful, and evaluated responsibly.




## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Credit-Risk-Analysis.git
```

### 2. Navigate to the Project Directory

```bash
cd Credit-Risk-Analysis
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**macOS / Linux**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the project notebook and run the cells sequentially.

---

## 📦 Requirements

A `requirements.txt` file can contain:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
lightgbm
scipy
statsmodels
shap
jupyter
```

---

## 👨‍💻 Author

**Rudrajit Das**

Aspiring Data Scientist | Credit Risk Analytics | Machine Learning | Financial Analytics

Interested in applying data science, machine learning, and quantitative analysis to real-world financial risk problems.

---

## 📜 Disclaimer

This project is for educational, analytical, and portfolio demonstration purposes only.

It is not a credit approval system, investment recommendation, regulatory capital model, or production credit risk model.

All PD, LGD, EAD, Expected Loss, threshold, and pricing outputs are subject to assumptions and limitations described in the project.

No real lending decisions should be made using this model.
