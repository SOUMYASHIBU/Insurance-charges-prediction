# Run this cell AFTER model.fit(X_train_scaled, y_train) in your existing notebook.
# It saves the already-trained model and the scaler already fitted on X_train.

import joblib

joblib.dump(model, "linear_regression_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(list(X.columns), "feature_columns.pkl")

print("Saved model, scaler, and feature-column order successfully.")
print("Feature order:", list(X.columns))
