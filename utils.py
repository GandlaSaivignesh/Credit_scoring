import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess(df, fit_objects=None):
    # Basic preprocessing: impute, encode, scale, and feature engineering
    df = df.copy()

    # Feature engineering
    df['debt_to_income'] = (df['current_debts'] + df['loan_amount']) / (df['income'] + 1)

    # Separate features
    numeric_cols = ['income','age','loan_amount','current_debts','num_late_payments','months_with_bank','credit_utilization','savings_balance','debt_to_income']
    cat_cols = ['employment_status','defaulted_before']

    X_num = df[numeric_cols].astype(float)
    X_cat = df[cat_cols].astype(object)

    # Impute numerical
    num_imputer = SimpleImputer(strategy='median')
    X_num_imp = num_imputer.fit_transform(X_num) if fit_objects is None else fit_objects['num_imputer'].transform(X_num)

    # Scale numerical
    scaler = StandardScaler()
    X_num_scaled = scaler.fit_transform(X_num_imp) if fit_objects is None else fit_objects['scaler'].transform(X_num_imp)

    # Encode categorical
    encoder = OneHotEncoder(sparse=False, handle_unknown='ignore')
    X_cat_enc = encoder.fit_transform(X_cat) if fit_objects is None else fit_objects['encoder'].transform(X_cat)

    # Build fit_objects if needed
    if fit_objects is None:
        fit_objects = {
            'num_imputer': num_imputer,
            'scaler': scaler,
            'encoder': encoder,
            'numeric_cols': numeric_cols,
            'cat_cols': cat_cols
        }

    import numpy as np
    X = np.hstack([X_num_scaled, X_cat_enc])
    return X, fit_objects
