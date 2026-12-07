"""Train and evaluate the SMS spam detection pipeline."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "sms_spam.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "spam_pipeline.joblib"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    required = {"message", "label"}
    if not required.issubset(df.columns):
        raise ValueError("CSV must contain 'message' and 'label' columns.")
    df = df.dropna(subset=["message", "label"]).drop_duplicates()
    df["message"] = df["message"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df = df[df["label"].isin(["ham", "spam"])]
    if df["label"].nunique() != 2:
        raise ValueError("Dataset must contain both 'ham' and 'spam' labels.")

    X_train, X_test, y_train, y_test = train_test_split(
        df["message"], df["label"], test_size=0.20, random_state=42, stratify=df["label"]
    )
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=1)),
        ("classifier", MultinomialNB(alpha=0.5))
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_spam": float(precision_score(y_test, predictions, pos_label="spam", zero_division=0)),
        "recall_spam": float(recall_score(y_test, predictions, pos_label="spam", zero_division=0)),
        "f1_spam": float(f1_score(y_test, predictions, pos_label="spam", zero_division=0)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "dataset_samples": int(len(df)),
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
        "confusion_matrix_labels": ["ham", "spam"],
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=["ham", "spam"]).tolist()
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    with open(MODEL_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    print("\n=== SMS SPAM DETECTION: EVALUATION ===")
    print(f"Dataset: {metrics['dataset_samples']} messages")
    print(f"Train: {metrics['train_samples']} | Test: {metrics['test_samples']}")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision_spam']:.4f}")
    print(f"Recall   : {metrics['recall_spam']:.4f}")
    print(f"F1-score : {metrics['f1_spam']:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {MODEL_DIR / 'evaluation_metrics.json'}")

if __name__ == "__main__":
    main()
