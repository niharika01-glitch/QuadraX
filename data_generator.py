import random
import pandas as pd
import numpy as np
from feature_extractor import extract_url_features

random.seed(42)
np.random.seed(42)

SAFE_DOMAINS = [
    "google.com", "github.com", "microsoft.com", "amazon.in", "icicibank.com",
    "hdfcbank.com", "wikipedia.org", "stackoverflow.com", "python.org", "irctc.co.in",
    "razorpay.com", "zerodha.com", "apple.com", "linkedin.com", "nytimes.com"
]

SAFE_PATHS = [
    "", "/about", "/products/item-102", "/docs/getting-started", "/news/tech",
    "/search?q=python+tutorial", "/blog/2026-updates", "/contact-us", "/pricing"
]

PHISH_BRANDS = ["hdfc", "icici", "sbi", "paytm", "amazon", "google", "apple", "upi-npci", "netflix"]
PHISH_WORDS = ["verify", "kyc-update", "secure-login", "account-suspended", "claim-refund", "urgent"]
PHISH_TLDS = [".xyz", ".top", ".tk", ".info", ".online", ".club", ".com"]

def generate_url_dataset(n_samples=3000):
    rows = []
    for i in range(n_samples):
        is_phishing = 1 if i % 2 == 0 else 0  # Balanced 50/50 for URL training

        if is_phishing == 0:
            domain = random.choice(SAFE_DOMAINS)
            sub = random.choice(["", "www.", "docs.", "support."])
            path = random.choice(SAFE_PATHS)
            url = f"https://{sub}{domain}{path}"
        else:
            pattern = random.randint(1, 4)
            brand = random.choice(PHISH_BRANDS)
            word = random.choice(PHISH_WORDS)
            tld = random.choice(PHISH_TLDS)

            if pattern == 1:
                # Subdomain spoofing + http
                url = f"http://{brand}-{word}.security-check{tld}/login?session={random.randint(10000,99999)}&id=user"
            elif pattern == 2:
                # IP address phishing
                ip = f"{random.randint(11,220)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"
                url = f"http://{ip}/{brand}/{word}/index.php?verify=true"
            elif pattern == 3:
                # '@' redirect trick
                url = f"https://www.{brand}.com@{word}-portal{tld}/update-kyc"
            else:
                # Deep hyphenated path
                url = f"http://www.{word}-{brand}-alert{tld}/auth/user/verify/account/{random.randint(1000,9999)}"

        feats = extract_url_features(url)
        feats["label"] = is_phishing
        rows.append(feats)

    df = pd.DataFrame(rows)
    df.to_csv("url_dataset.csv", index=False)
    print(f"[OK] Generated url_dataset.csv with {len(df)} samples.")

def generate_transaction_dataset(n_samples=5000):
    """Generates an imbalanced dataset (97% legitimate, 3% fraud) for stretch goal."""
    n_fraud = int(n_samples * 0.03)
    n_legit = n_samples - n_fraud

    # Legitimate transactions
    legit = pd.DataFrame({
        "amount_inr": np.random.exponential(scale=2500, size=n_legit).clip(50, 45000),
        "hour_of_day": np.random.choice(range(7, 23), size=n_legit),
        "distance_from_home_km": np.random.exponential(scale=12, size=n_legit).clip(0, 100),
        "is_foreign_merchant": np.random.binomial(1, 0.03, size=n_legit),
        "failed_pin_attempts": np.random.choice([0, 1], p=[0.96, 0.04], size=n_legit),
        "device_changed": np.random.binomial(1, 0.05, size=n_legit),
        "label": 0
    })

    # Fraudulent transactions
    fraud = pd.DataFrame({
        "amount_inr": np.random.uniform(18000, 150000, size=n_fraud),
        "hour_of_day": np.random.choice([0, 1, 2, 3, 4, 23], size=n_fraud),
        "distance_from_home_km": np.random.uniform(150, 3500, size=n_fraud),
        "is_foreign_merchant": np.random.binomial(1, 0.65, size=n_fraud),
        "failed_pin_attempts": np.random.choice([1, 2, 3, 4], size=n_fraud),
        "device_changed": np.random.binomial(1, 0.75, size=n_fraud),
        "label": 1
    })

    df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=42)
    df.to_csv("transaction_dataset.csv", index=False)
    print(f"[OK] Generated transaction_dataset.csv with {len(df)} samples (Fraud ratio: 3.0%).")

if __name__ == "__main__":
    generate_url_dataset()
    generate_transaction_dataset()