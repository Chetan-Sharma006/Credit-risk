# Credit Risk Prediction & Classification

An end-to-end Machine Learning pipeline built to assess borrower creditworthiness and predict loan default risk (`loan_status`). The project compares multiple classification algorithms across demographic, financial, and credit history attributes.

---

## 📊 Dataset Overview

The model is trained on the **Credit Risk Dataset** (`32,581` records and `12` features, deduplicated to `32,416` unique rows).

| Feature | Type | Description |
| :--- | :--- | :--- |
| `person_age` | Numerical | Age of the borrower (in years) |
| `person_income` | Numerical | Annual income of the borrower |
| `person_home_ownership` | Categorical | Home ownership status (`RENT`, `OWN`, `MORTGAGE`, `OTHER`) |
| `person_emp_length` | Numerical | Employment length (in years) |
| `loan_intent` | Categorical | Purpose of the loan (`PERSONAL`, `EDUCATION`, `MEDICAL`, `VENTURE`, `HOMEIMPROVEMENT`, `DEBTCONSOLIDATION`) |
| `loan_grade` | Categorical | Assigned loan grade (`A` through `G`) |
| `loan_amnt` | Numerical | Requested loan amount |
| `loan_int_rate` | Numerical | Interest rate on the loan (%) |
| `loan_percent_income` | Numerical | Loan amount as a percentage of annual income |
| `cb_person_default_on_file` | Categorical | Historical default flag (`Y` / `N`) |
| `cb_person_cred_hist_length` | Numerical | Length of borrower's credit history (in years) |
| **`loan_status`** | **Target** | **Binary target (`0` = Non-Default / Paid, `1` = Default)** |

---

## ⚙️ Machine Learning Workflow

1. **Exploratory Data Analysis (EDA):**
   - Analyzed class distribution (`~78.2%` non-default vs. `~21.8%` default)[cite: 1].
   - Visualized default trends across `loan_grade`, `loan_intent`, `person_home_ownership`, `person_income`, and `loan_amnt`, alongside a full feature correlation heatmap[cite: 1].
2. **Data Cleaning & Preprocessing:**
   - **Missing Value Imputation:** Imputed missing values in `person_emp_length` (`895` nulls) and `loan_int_rate` (`3,116` nulls) using column medians[cite: 1].
   - **Deduplication:** Removed `165` exact duplicate records[cite: 1].
   - **Encoding & Scaling:** Applied `LabelEncoder` to categorical features and `StandardScaler` for distance- and gradient-based models (`LogisticRegression`, `KNeighborsClassifier`)[cite: 1].
3. **Model Training & Evaluation:**
   - Split data into training and testing sets using `train_test_split`[cite: 1].
   - Evaluated classifiers using **Accuracy**, **Precision**, **Recall**, **F1-Score**, **ROC-AUC**, and **Confusion Matrices**[cite: 1].

---

## 🤖 Models Evaluated

- **XGBoost Classifier** (`XGBClassifier`)
- **Random Forest Classifier** (`RandomForestClassifier`)
- **Decision Tree Classifier** (`DecisionTreeClassifier`)
- **K-Nearest Neighbors** (`KNeighborsClassifier`)
- **Logistic Regression** (`LogisticRegression`)[cite: 1]

---

## 📁 Repository Structure

```text
├── Credit_risk_detection.ipynb   # Main EDA, preprocessing, and model training notebook
├── credit_risk_dataset.csv       # Raw dataset
└── README.md                     # Project documentation
    
## 🚀 Live Demo

[Launch Credit Risk Prediction](https://credit-risk-g9smrvjdnq8eewaqckkg9c.streamlit.app/)
