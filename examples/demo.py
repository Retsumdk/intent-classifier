"""Run a handful of real messages through the classifier.

    python examples/demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from classifier import Classifier, explain  # noqa: E402

MESSAGES = [
    "Hi, is anyone there?",
    "I was charged twice this month, please refund me",
    "I want to cancel my subscription",
    "My order hasn't arrived and the tracking number does nothing",
    "Every upload fails with a 500 error",
    "I can't log in, the reset email never arrives",
    "Could you send the invoice for March?",
    "What does the enterprise plan cost for 50 seats?",
    "This is the worst support I have ever dealt with",
    "Thanks, it works perfectly now",
    "Do you have any openings for a backend engineer?",
    "What's the weather like in Brooklyn?",
]

clf = Classifier()
print(f"{'decision':<10} {'label':<17} {'score':>5}  message")
print("-" * 96)
for message in MESSAGES:
    result = clf.classify(message)
    top = result.candidates[0]["score"] if result.candidates else 0.0
    print(f"{result.decision:<10} {result.label:<17} {top:>5.2f}  {message}")

print()
print("Why the ambiguous one is ambiguous:")
print(explain(clf.classify("I was charged twice, so cancel my order and refund me")))
