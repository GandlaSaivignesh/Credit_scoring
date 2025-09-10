# Train script: trains models and saves the best performing one
import argparse
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from src.utils import load_data, preprocess
from src.models import build_models, evaluate_model

def main(args):
    df = load_data(args.data_path)
    if 'target_good' not in df.columns:
        raise ValueError('Expected column target_good in CSV')
    y = df['target_good'].values
    X_all, fit_objects = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(X_all, y, test_size=0.2, random_state=42, stratify=y)

    models = build_models()
    results = {}
    os.makedirs(args.output_dir, exist_ok=True)

    best_score = -1
    best_model_name = None
    best_model = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        results[name] = metrics
        print(f"Model: {name} -> Precision: {metrics['precision']:.3f}, Recall: {metrics['recall']:.3f}, F1: {metrics['f1']:.3f}, ROC_AUC: {metrics['roc_auc']:.3f}")
        # Use F1 as selection metric
        if metrics['f1'] > best_score:
            best_score = metrics['f1']
            best_model_name = name
            best_model = model

    # Save best model and preprocessing objects
    joblib.dump({'model': best_model, 'fit_objects': fit_objects}, os.path.join(args.output_dir, 'best_model.joblib'))
    print('Saved best model:', best_model_name, 'with F1:', best_score)

    # Save results
    import json
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default='data/sample_credit_data.csv')
    parser.add_argument('--output_dir', type=str, default='outputs')
    args = parser.parse_args()
    main(args)
