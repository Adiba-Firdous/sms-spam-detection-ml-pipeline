"""Predict whether a new SMS message is spam or ham."""
from pathlib import Path
import argparse
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "spam_pipeline.joblib"

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run: python src/train.py")
    return joblib.load(MODEL_PATH)

def classify_message(message, model=None):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please provide a non-empty message.")
    model = model or load_model()
    prediction = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]
    classes = list(model.classes_)
    confidence = float(probabilities[classes.index(prediction)])
    return prediction, confidence

def main():
    parser = argparse.ArgumentParser(description="Classify an SMS message as spam or ham.")
    parser.add_argument("message", nargs="?", help="Message text to classify")
    args = parser.parse_args()
    model = load_model()
    message = args.message if args.message is not None else input("Enter message: ")
    label, confidence = classify_message(message, model)
    print(f"\nPrediction: {label.upper()}")
    print(f"Model confidence: {confidence:.2%}")
    print("Note: This is a machine-learning prediction, not a guarantee.")

if __name__ == "__main__":
    main()
