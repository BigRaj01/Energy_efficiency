#!/usr/bin/env python3
# =============================================================
# Model 15: Home Energy Efficiency Classifier
# File: run_energy_efficiency.py
# =============================================================
# What it does:
#   Takes 5 numerical features as input and outputs
#   a score from 0.0 to 1.0.
#   - Score < 0.5 → INEFFICIENT 🔴
#   - Score ≥ 0.5 → EFFICIENT 🟢
#
# Input features (features[0..4]):
#   [0] insulation_quality (0.0-1.0)
#   [1] appliance_modernity (0.0-1.0)
#   [2] smart_devices (0.0-1.0)
#   [3] usage_efficiency (0.0-1.0)
#   [4] renewable_fraction (0.0-1.0)
#
# Run:  py run_energy_efficiency.py
# Dep:  pip install onnxruntime numpy
# =============================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "energy_efficiency.onnx")

# ─── Load the model once at startup ───
print(f"\nLoading energy_efficiency.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model loaded successfully!\n")

def predict(features: list) -> dict:
    """
    Run inference on the model.

    Args:
        features: list of 5 float values

    Returns:
        dict with keys: score, label, confidence
    """
    # Shape the input as [1, 5] — one row, 5 columns
    x = np.array([features], dtype=np.float32)

    # Run model inference
    output = session.run(None, {"features": x})
    score = float(output[0][0][0])

    # Interpret the score
    if score >= 0.5:
        label = "EFFICIENT 🟢"
    else:
        label = "INEFFICIENT 🔴"

    confidence = score if score >= 0.5 else 1 - score
    bar = "█" * int(confidence * 20) + "░" * (20 - int(confidence * 20))

    return {"score": score, "label": label, "confidence": confidence, "bar": bar}


def display(result: dict, features: list, sample_label: str = ""):
    print("-" * 60)
    if sample_label:
        print(f"  Sample     : {sample_label}")
    print(f"  Features   : {features}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()


def run_demos():
    """Run built-in demo examples."""
    print("=" * 60)
    print(f"  Home Energy Efficiency Classifier — Demo Examples")
    print("=" * 60)
    samples = [
    {"label": "Eco smart home", "values": [0.9, 0.9, 0.9, 0.8, 1.0], "expected": "EFFICIENT"},
    {"label": "Old drafty home", "values": [0.1, 0.1, 0.0, 0.2, 0.0], "expected": "INEFFICIENT"},
    {"label": "Average home", "values": [0.5, 0.6, 0.4, 0.5, 0.3], "expected": "EFFICIENT"},
    ]
    for s in samples:
        result = predict(s["values"])
        display(result, s["values"], s["label"])


def run_interactive():
    """Interactive mode: type your own feature values."""
    print("\n✏️  Interactive Mode")
    print("   Enter 5 feature values separated by commas.")
    print("   Features: insulation_quality, appliance_modernity, smart_devices, usage_efficiency, renewable_fraction\n")
    print("   Type 'quit' to exit.\n")

    while True:
        raw = input("   Features: ").strip()
        if raw.lower() in ("quit", "exit", "q"):
            print("\n👋 Goodbye!")
            break
        if not raw:
            continue
        try:
            values = [float(x.strip()) for x in raw.split(",")]
            if len(values) != 5:
                print(f"   ⚠️  Please enter exactly 5 values.\n")
                continue
            result = predict(values)
            display(result, values)
        except ValueError:
            print("   ⚠️  Please enter only numbers separated by commas.\n")


if __name__ == "__main__":
    run_demos()
    run_interactive()
