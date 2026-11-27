"""
Train and export Credit Risk Detection artifacts matching Credit_risk_detection.ipynb.
Usage:
    python train_and_save.py --csv credit_risk_dataset.csv
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier


def main(csv_path: str, out_dir: str = ".") -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    df["person_emp_length"] = df["person_emp_length"].fillna(
        df["person_emp_length"].median()
    )
    df["loan_int_rate"] = df["loan_int_rate"].fillna(
        df["loan_int_rate"].median()
    )
    df = df.drop_duplicates()

    categorical_cols = [
        "person_home_ownership",
        "loan_intent",
        "loan_grade",
        "cb_person_default_on_file",
    ]

    encoders = {}
    for col in categorical_cols:
        enc = LabelEncoder()
        df[col] = enc.fit_transform(df[col])
        encoders[col] = enc

    feature_columns = [c for c in df.columns if c != "loan_status"]
    X = df[feature_columns]
    y = df["loan_status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    scaler.fit(X_train)

    best_model = XGBClassifier(
        learning_rate=0.1,
        max_depth=7,
        n_estimators=200,
        subsample=1.0,
        random_state=42,
        eval_metric="logloss",
    )
    best_model.fit(X_train, y_train)

    joblib.dump(best_model, out_path / "credit_risk_model.pkl")
    joblib.dump(scaler, out_path / "credit_risk_scaler.pkl")
    joblib.dump(encoders, out_path / "label_encoders.pkl")
    with open(out_path / "feature_columns.json", "w", encoding="utf-8") as f:
        json.dump(feature_columns, f, indent=2)

    print("Saved credit_risk_model.pkl, credit_risk_scaler.pkl, label_encoders.pkl, feature_columns.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="credit_risk_dataset.csv", help="Path to credit_risk_dataset.csv")
    parser.add_argument("--out", default=".", help="Output directory")
    args = parser.parse_args()
    main(args.csv, args.out)
