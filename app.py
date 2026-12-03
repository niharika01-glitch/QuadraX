import sqlite3
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from feature_extractor import extract_url_features, FEATURE_LABELS

app = FastAPI(title="SentinelGuard AI - Phishing & Fraud Detector")

# Load models and SHAP explainers
url_bundle = joblib.load("saved_models/url_detector.joblib")
url_model = url_bundle["model"]
url_features = url_bundle["features"]
url_explainer = joblib.load("saved_models/url_explainer.joblib")

txn_bundle = joblib.load("saved_models/txn_detector.joblib")
txn_model = txn_bundle["model"]
txn_features = txn_bundle["features"]
txn_explainer = joblib.load("saved_models/txn_explainer.joblib")

TXN_LABELS = {
    "amount_inr": "High transaction amount (₹)",
    "hour_of_day": "Unusual late-night transaction hour",
    "distance_from_home_km": "Far distance from usual home location",
    "is_foreign_merchant": "International / foreign merchant",
    "failed_pin_attempts": "Multiple failed PIN/OTP attempts",
    "device_changed": "Unrecognized or newly switched device"
}

# Initialize SQLite database for recent checks & user feedback
def init_db():
    conn = sqlite3.connect("checks_history.db")
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS scan_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scan_type TEXT,
            target TEXT,
            verdict TEXT,
            risk_score REAL,
            top_reasons TEXT,
            user_feedback TEXT DEFAULT 'Unverified',
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()

init_db()

class URLRequest(BaseModel):
    url: str

class TransactionRequest(BaseModel):
    amount_inr: float
    hour_of_day: int
    distance_from_home_km: float
    is_foreign_merchant: int
    failed_pin_attempts: int
    device_changed: int

class FeedbackRequest(BaseModel):
    log_id: int
    feedback: str  # e.g., "Confirmed Accurate" or "False Positive"

def get_top_shap_reasons(explainer, df_row, label_map, is_phishing_verdict):
    shap_vals = explainer.shap_values(df_row)
    if isinstance(shap_vals, list):
        vals = shap_vals[1][0]
    else:
        vals = shap_vals[0]

    contributions = list(zip(df_row.columns, vals, df_row.iloc[0].values))
    # Sort by impact direction matching the verdict
    contributions.sort(key=lambda x: x[1], reverse=is_phishing_verdict)

    reasons = []
    for feat, impact, raw_val in contributions[:3]:
        readable = label_map.get(feat, feat)
        direction = "increases risk" if impact > 0 else "reduces risk"
        reasons.append(f"{readable} (Value: {raw_val} → {direction})")
    return reasons

@app.get("/", response_class=HTMLResponse)
def serve_ui():
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/api/check-url")
def check_url(req: URLRequest):
    feats = extract_url_features(req.url)
    df_row = pd.DataFrame([feats])[url_features]

    prob = float(url_model.predict_proba(df_row)[0][1])
    is_suspicious = prob >= 0.5
    verdict = "PHISHING / SUSPICIOUS" if is_suspicious else "SAFE"
    reasons = get_top_shap_reasons(url_explainer, df_row, FEATURE_LABELS, is_suspicious)

    conn = sqlite3.connect("checks_history.db")
    c = conn.cursor()
    c.execute(
        "INSERT INTO scan_logs (scan_type, target, verdict, risk_score, top_reasons, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
        ("URL", req.url, verdict, round(prob * 100, 1), " | ".join(reasons), datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()

    return {
        "verdict": verdict,
        "risk_score": round(prob * 100, 1),
        "reasons": reasons,
        "extracted_features": feats
    }

@app.post("/api/check-transaction")
def check_transaction(req: TransactionRequest):
    data = req.model_dump()
    df_row = pd.DataFrame([data])[txn_features]

    prob = float(txn_model.predict_proba(df_row)[0][1])
    is_fraud = prob >= 0.5
    verdict = "FRAUDULENT PAYMENT" if is_fraud else "LEGITIMATE"
    reasons = get_top_shap_reasons(txn_explainer, df_row, TXN_LABELS, is_fraud)

    summary = f"₹{req.amount_inr:,.0f} at {req.hour_of_day}:00 hrs ({req.distance_from_home_km} km away)"
    conn = sqlite3.connect("checks_history.db")
    c = conn.cursor()
    c.execute(
        "INSERT INTO scan_logs (scan_type, target, verdict, risk_score, top_reasons, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
        ("TRANSACTION", summary, verdict, round(prob * 100, 1), " | ".join(reasons), datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()

    return {
        "verdict": verdict,
        "risk_score": round(prob * 100, 1),
        "reasons": reasons
    }

@app.get("/api/history")
def get_history():
    conn = sqlite3.connect("checks_history.db")
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    rows = c.execute("SELECT * FROM scan_logs ORDER BY id DESC LIMIT 15").fetchall()
    conn.close()
    return [dict(r) for r in rows]

@app.post("/api/feedback")
def submit_feedback(req: FeedbackRequest):
    conn = sqlite3.connect("checks_history.db")
    c = conn.cursor()
    c.execute("UPDATE scan_logs SET user_feedback = ? WHERE id = ?", (req.feedback, req.log_id))
    conn.commit()
    conn.close()
    return {"status": "updated"}