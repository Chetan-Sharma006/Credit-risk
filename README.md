Credit Risk Prediction Machine Learning ProjectAn end-to-end machine learning pipeline built to predict loan default risk (loan_status). This project covers exploratory data analysis (EDA), data preprocessing, multi-model training and evaluation, hyperparameter tuning with GridSearchCV, and exporting model artifacts for downstream deployment (such as a Streamlit web application).📋 Table of ContentsOverviewDataset DescriptionWorkflow & MethodologyModel Performance ComparisonGenerated ArtifactsInstallation & Usage🔍 OverviewFinancial institutions rely heavily on accurate credit risk assessment to minimize loan defaults. In this project, we evaluate five different classification algorithms on a dataset of 32,581 loan records to identify high-risk borrowers. XGBoost achieved the highest overall performance, reaching 93.86% accuracy, 0.978 precision, and a 0.951 ROC-AUC score after hyperparameter tuning.📊 Dataset DescriptionThe dataset (credit_risk_dataset.csv) contains 32,581 rows and 12 columns (32,416 rows after removing duplicates):FeatureTypeDescriptionperson_ageNumericalAge of the borrowerperson_incomeNumericalAnnual income of the borrowerperson_home_ownershipCategoricalHome ownership status (RENT, OWN, MORTGAGE, OTHER)person_emp_lengthNumericalEmployment length in yearsloan_intentCategoricalPurpose of the loan (PERSONAL, EDUCATION, MEDICAL, VENTURE, HOMEIMPROVEMENT, DEBTCONSOLIDATION)loan_gradeCategoricalLoan grade assigned (A through G)loan_amntNumericalTotal loan amount requestedloan_int_rateNumericalInterest rate of the loanloan_percent_incomeNumericalLoan amount as a percentage of annual incomecb_person_default_on_fileCategoricalHistorical default record (Y or N)cb_person_cred_hist_lengthNumericalCredit history length in yearsloan_status (Target)Binary0 = Non-default, 1 = Default⚙️ Workflow & MethodologyData Cleaning & Preprocessing:Imputed missing values in person_emp_length (895 nulls) and loan_int_rate (3,116 nulls) using median imputation.Removed 165 duplicate records.Encoded categorical features using individual LabelEncoder instances for each categorical column.Performed a stratified 80/20 train-test split (random_state=42) and applied StandardScaler for distance- and gradient-based models (Logistic Regression, KNN).Exploratory Data Analysis (EDA):Visualized target class distribution (loan_status).Analyzed default rates across loan_grade, loan_intent, and person_home_ownership.Examined income and loan amount distributions via boxplots and generated a full feature correlation heatmap.Model Training & Hyperparameter Tuning:Trained 5 baseline classifiers: Logistic Regression, Decision Tree, Random Forest, K-Nearest Neighbors (KNN), and XGBoost.Tuned the top-performing XGBoost classifier using 5-fold cross-validation (GridSearchCV optimizing for F1-score):Best Parameters: {'learning_rate': 0.1, 'max_depth': 7, 'n_estimators': 200, 'subsample': 1.0}📈 Model Performance ComparisonModelAccuracyPrecisionRecallF1 ScoreLogistic Regression84.58%0.7280.4710.572KNN87.25%0.7720.5920.670Decision Tree88.85%0.7340.7690.751Random Forest93.04%0.9670.7060.816XGBoost (Baseline)93.77%0.9650.7420.839XGBoost (Tuned)93.86%0.9780.7360.840📦 Generated ArtifactsRunning the notebook exports the following serialized files for deployment:credit_risk_model.pkl — The tuned XGBClassifier model.label_encoders.pkl — Dictionary of fitted LabelEncoder objects mapped per categorical feature.feature_columns.json — Ordered list of input feature names expected by the model.credit_risk_scaler.pkl — Fitted StandardScaler object.🚀 Installation & Usage1. Clone the repositorygit clone https://github.com/your-username/credit-risk-prediction.git
cd credit-risk-prediction
2. Install dependenciespip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib
3. Run the NotebookOpen the Jupyter/Colab notebook, ensure the dataset path points to your local credit_risk_dataset.csv, and run all cells to reproduce the analysis and generate the .pkl and .json artifacts.4. Inference Exampleimport joblib
import json
import pandas as pd

# Load artifacts
model = joblib.load("credit_risk_model.pkl")
encoders = joblib.load("label_encoders.pkl")
with open("feature_columns.json", "r") as f:
    feature_columns = json.load(f)

# Example applicant data
sample = pd.DataFrame([{
    "person_age": 25,
    "person_income": 55000,
    "person_home_ownership": "RENT",
    "person_emp_length": 3.0,
    "loan_intent": "EDUCATION",
    "loan_grade": "B",
    "loan_amnt": 10000,
    "loan_int_rate": 10.99,
    "loan_percent_income": 0.18,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 4
}])

# Encode categorical columns
for col, encoder in encoders.items():
    sample[col] = encoder.transform(sample[col])

# Ensure column order matches training data
sample = sample[feature_columns]

# Predict
prediction = model.predict(sample)[0]
probability = model.predict_proba(sample)[0][1]
print(f"Predicted Default: {prediction} (Risk Probability: {probability:.2%})")
## 🚀 Live Demo

[Launch Credit Risk Prediction](https://credit-risk-g9smrvjdnq8eewaqckkg9c.streamlit.app/)
