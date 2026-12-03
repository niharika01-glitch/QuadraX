import joblib
import pandas as pd
import numpy as np
import shap
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

def evaluate_and_save(df, model_path, explainer_path, name="Model"):
    X = df.drop(columns=["label"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Handle class imbalance automatically via scale_pos_weight
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_weight = neg_count / max(pos_count, 1)

    model = XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.1,
        scale_pos_weight=scale_weight,
        eval_metric="logloss",
        random_state=42
    )
    model.fit(X_train, y_train)

    # Predictions & Metrics
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    fpr = fp / (fp + tn)  # False Positive Rate (Crucial Jury Metric)
    auc = roc_auc_score(y_test, y_prob)

    print(f"\n==================== {name} Evaluation ====================")
    print(classification_report(y_test, y_pred, target_names=["Safe", "Fraud/Phishing"]))
    print(f"ROC-AUC Score       : {auc:.4f}")
    print(f"False Positive Rate : {fpr:.4%} ({fp} false alarms out of {fp + tn} safe items)")

    # Build SHAP TreeExplainer for real-time explanations
    explainer = shap.TreeExplainer(model)

    joblib.dump({"model": model, "features": list(X.columns)}, model_path)
    joblib.dump(explainer, explainer_path)
    print(f"[SAVED] {model_path} & {explainer_path}")

if __name__ == "__main__":
    url_df = pd.read_csv("url_dataset.csv")
    evaluate_and_save(
        url_df,
        "saved_models/url_detector.joblib",
        "saved_models/url_explainer.joblib",
        name="Phishing URL Classifier"
    )

    txn_df = pd.read_csv("transaction_dataset.csv")
    evaluate_and_save(
        txn_df,
        "saved_models/txn_detector.joblib",
        "saved_models/txn_explainer.joblib",
        name="Imbalanced Transaction Fraud Classifier"
    )