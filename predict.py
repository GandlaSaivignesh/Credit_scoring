# Load saved model and predict on a sample input
import joblib
import numpy as np

def predict_from_dict(model_path, input_dict):
    data = joblib.load(model_path)
    model = data['model']
    fit_objects = data['fit_objects']

    # Build a single-row DataFrame
    import pandas as pd
    df = pd.DataFrame([input_dict])
    # Preprocess using existing fit_objects
    X, _ = __preprocess_with_fit(df, fit_objects)
    proba = model.predict_proba(X)[:,1][0] if hasattr(model, 'predict_proba') else None
    pred = model.predict(X)[0]
    return {'pred': int(pred), 'proba': float(proba) if proba is not None else None}

def __preprocess_with_fit(df, fit_objects):
    # replicate preprocessing but using provided transformers
    df = df.copy()
    df['debt_to_income'] = (df['current_debts'] + df['loan_amount']) / (df['income'] + 1)
    numeric_cols = fit_objects['numeric_cols']
    cat_cols = fit_objects['cat_cols']
    X_num = df[numeric_cols].astype(float)
    X_cat = df[cat_cols].astype(object)
    X_num_imp = fit_objects['num_imputer'].transform(X_num)
    X_num_scaled = fit_objects['scaler'].transform(X_num_imp)
    X_cat_enc = fit_objects['encoder'].transform(X_cat)
    import numpy as np
    X = np.hstack([X_num_scaled, X_cat_enc])
    return X, fit_objects

if __name__ == '__main__':
    # Example usage
    example = {
        'income': 45000,
        'age': 30,
        'loan_amount': 12000,
        'current_debts': 3000,
        'num_late_payments': 0,
        'months_with_bank': 48,
        'employment_status': 'employed',
        'credit_utilization': 0.2,
        'savings_balance': 4000,
        'defaulted_before': 0
    }
    print(predict_from_dict('outputs/best_model.joblib', example))
