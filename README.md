# Insurance-charges-prediction

HEALTH INSURANCE CHARGES - STREAMLIT DEPLOYMENT

1. In your existing notebook, run the save_artifacts_cell.py code AFTER model.fit(...).
2. Copy these generated files into this folder:
   - linear_regression_model.pkl
   - scaler.pkl
   - feature_columns.pkl
3. Install dependencies:
   pip install -r requirements.txt
4. Start Streamlit:
   streamlit run app.py

The app expects the three .pkl artifacts in the same folder as app.py.
It uses the notebook's encoding: Female=0, Male=1; No smoker=0, Yes=1.
It uses the exact feature order saved from X.columns and calls scaler.transform()
(not fit_transform()) for new customer inputs.
