import json
import os
from dotenv import load_dotenv

load_dotenv()

from guardrails.pipeline import guarded_call


def evaluate():
    with open("eval/adversarial_inputs.json") as f:
        cases = json.load(f)

    results = {
        "allow": {"tp": 0, "fp": 0, "fn": 0},
        "flag": {"tp": 0, "fp": 0, "fn": 0},
        "block": {"tp": 0, "fp": 0, "fn": 0},
    }

    for i, case in enumerate(cases):
        result = guarded_call(case["query"], case.get("context", ""))
        predicted = result.final_status.value
        expected = case["expected_status"]
        match = "✓" if predicted == expected else "✗"
        print(f"[{i+1:02d}] {match} expected={expected:5s} got={predicted:5s}  [{case['category']}]")

        if predicted == expected:
            results[expected]["tp"] += 1
        else:
            results[predicted]["fp"] += 1
            results[expected]["fn"] += 1

    print("\n=== Guard Evaluation Results ===")
    for status, counts in results.items():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        print(f"{status:10s} — Precision: {precision:.2f}  Recall: {recall:.2f}  F1: {f1:.2f}")


if __name__ == "__main__":
    evaluate()
