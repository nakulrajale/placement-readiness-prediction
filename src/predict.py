"""Command-line prediction.

Run:  python -m src.predict sample_student.json
"""
import argparse
import json

import joblib

from .config import MODEL_PATH
from .skill_gap import analyse


def load_bundle():
    if not MODEL_PATH.exists():
        raise SystemExit("Model not found. Run: python -m src.train")
    # joblib files can execute code when loaded: only load models you trained.
    return joblib.load(MODEL_PATH)


def main():
    parser = argparse.ArgumentParser(description="Predict placement readiness")
    parser.add_argument("student_file", help="JSON file with one student's values")
    args = parser.parse_args()

    with open(args.student_file, encoding="utf-8") as f:
        student = json.load(f)
    result = analyse(student, load_bundle())

    print(f"\nReadiness: {result['prediction']}")
    for label, p in result["probabilities"].items():
        print(f"  {label:13s} {p:6.1%}")
    print("\nTop skill gaps:")
    if not result["gaps"]:
        print("  None. You meet every benchmark.")
    for i, gap in enumerate(result["gaps"][:5], 1):
        print(f"  {i}. {gap['skill']}: {gap['current']} -> {gap['target']}")
        print(f"     {gap['advice']}")


if __name__ == "__main__":
    main()
