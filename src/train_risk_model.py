#!/usr/bin/env python3
"""src/train_risk_model.py - trains a RandomForest on the generated dataset and saves the model.
"""
import os
import pandas as pd
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, roc_auc_score
except Exception:
    RandomForestClassifier = None

import pickle

def train(dataset_csv='data/synthetic_dataset.csv', out_model='models/risk_model_rf.pkl'):
    if RandomForestClassifier is None:
        raise RuntimeError('scikit-learn is required to train the model.')
    df = pd.read_csv(dataset_csv)
    X = df[['mean_now','slope','std','lr']].values
    y = df['label'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:,1] if hasattr(clf, 'predict_proba') else None
    print(classification_report(y_test, y_pred, zero_division=0))
    if y_proba is not None and len(set(y_test))>1:
        print('AUC:', roc_auc_score(y_test, y_proba))
    with open(out_model, 'wb') as f:
        pickle.dump(clf, f)
    print('Saved model to', out_model)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='data/synthetic_dataset.csv')
    parser.add_argument('--out', default='models/risk_model_rf.pkl')
    args = parser.parse_args()
    train(args.dataset, args.out)
