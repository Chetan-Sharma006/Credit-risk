# Credit Risk Detection — Deployment Package

## Included Files
- `app.py`: Streamlit web app for predicting loan default risk.
- `requirements.txt`: Python dependencies for local or cloud deployment.
- `feature_columns.json`: Exact 11-feature input order expected by the model.
- `train_and_save.py`: Standalone script to generate `credit_risk_model.pkl`, `credit_risk_scaler.pkl`, and `label_encoders.pkl` using the exact hyperparameters and preprocessing from `Credit_risk_detection.ipynb`.

## 1. Add Model & Scaler Files
Place `credit_risk_model.pkl` and `credit_risk_scaler.pkl` (downloaded from your Colab notebook) into this folder, **or** generate them locally with `credit_risk_dataset.csv`:

```bash
pip install -r requirements.txt
python train_and_save.py --csv /path/to/credit_risk_dataset.csv
```

## 2. Run Locally
```bash
streamlit run app.py
```

## 3. Deploy to Streamlit Community Cloud
1. Push this folder (including `app.py`, `requirements.txt`, `feature_columns.json`, `credit_risk_model.pkl`, and `credit_risk_scaler.pkl`) to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/), click **New app**, select your repository/branch, and set the main file path to `app.py`.
3. Click **Deploy**.


## 🚀 Live Demo

[Launch Credit Risk Prediction](https://credit-risk-g9smrvjdnq8eewaqckkg9c.streamlit.app/)
