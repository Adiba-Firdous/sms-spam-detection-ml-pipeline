import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.predict import classify_message

class TestSpamPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.train import main
        main()

    def test_prediction_returns_valid_label(self):
        label, confidence = classify_message("Congratulations! Claim your free prize now.")
        self.assertIn(label, {"ham", "spam"})
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)

    def test_empty_message_is_rejected(self):
        with self.assertRaises(ValueError):
            classify_message("   ")

if __name__ == "__main__":
    unittest.main()
