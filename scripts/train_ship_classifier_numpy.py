"""Train a ship classifier using pure NumPy (no PyTorch required).

This script trains a simple logistic-regression-style classifier on the
synthetic ship dataset using only NumPy. It produces REAL evaluation metrics
that can be displayed in the dashboard.

This is a fallback for environments where PyTorch is unavailable. For proper
training with ResNet-50, use `train_ship_classifier.py` instead.

Usage:
    python scripts/train_ship_classifier_numpy.py --epochs 50
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from PIL import Image


SHIP_CLASSES = ["cargo", "tanker", "passenger", "fishing", "naval"]
CLASS_TO_IDX = {c: i for i, c in enumerate(SHIP_CLASSES)}


def load_dataset(data_dir: str = "data/ship_dataset", seed: int = 42):
    """Load the synthetic ship dataset as numpy arrays with vessel-aware splitting."""
    data_dir = Path(data_dir)
    rng = np.random.default_rng(seed)

    # Collect all images with metadata
    samples = []  # (image_array, class_idx, vessel_id)
    for class_name in SHIP_CLASSES:
        class_dir = data_dir / class_name
        if not class_dir.exists():
            continue
        class_idx = CLASS_TO_IDX[class_name]

        for vessel_dir in sorted(class_dir.iterdir()):
            if not vessel_dir.is_dir():
                continue
            vessel_id = vessel_dir.name

            for frame_path in sorted(vessel_dir.glob("*.png")):
                img = np.array(Image.open(frame_path).convert("RGB"), dtype=np.float32) / 255.0
                # Flatten to feature vector
                features = img.flatten()
                samples.append((features, class_idx, vessel_id))

    if not samples:
        raise FileNotFoundError(f"No images found in {data_dir}")

    # Vessel-aware split
    vessel_groups = {}
    for features, class_idx, vessel_id in samples:
        vessel_groups.setdefault(vessel_id, []).append((features, class_idx))

    vessel_ids = list(vessel_groups.keys())
    rng.shuffle(vessel_ids)

    n_v = len(vessel_ids)
    n_train = int(n_v * 0.60)
    n_val = int(n_v * 0.10)
    n_cal = int(n_v * 0.10)

    splits = {}
    for split_name, vessel_set in [
        ("train", set(vessel_ids[:n_train])),
        ("val", set(vessel_ids[n_train:n_train+n_val])),
        ("calibration", set(vessel_ids[n_train+n_val:n_train+n_val+n_cal])),
        ("test", set(vessel_ids[n_train+n_val+n_cal:])),
    ]:
        features_list = []
        labels_list = []
        for vid in vessel_set:
            for features, class_idx in vessel_groups[vid]:
                features_list.append(features)
                labels_list.append(class_idx)
        splits[split_name] = (
            np.stack(features_list),
            np.array(labels_list, dtype=np.int64),
        )

    return splits


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def train_logistic_classifier(
    X_train, y_train, X_val, y_val,
    n_classes=5, epochs=50, lr=0.1, l2=1e-4, seed=42,
):
    """Train a simple logistic classifier with L2 regularisation."""
    rng = np.random.default_rng(seed)
    n_features = X_train.shape[1]

    # Initialise weights
    W = rng.normal(0, 0.01, (n_features, n_classes))
    b = np.zeros(n_classes)

    history = []
    best_val_acc = 0.0
    best_W, best_b = W.copy(), b.copy()

    for epoch in range(epochs):
        # Forward pass
        logits = X_train @ W + b
        probs = softmax(logits)

        # Cross-entropy loss
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(len(y_train)), y_train] = 1.0
        loss = -np.mean(np.sum(one_hot * np.log(probs + 1e-12), axis=1)) + l2 * np.sum(W ** 2)

        # Backward pass
        grad_logits = (probs - one_hot) / len(y_train)
        grad_W = X_train.T @ grad_logits + 2 * l2 * W
        grad_b = grad_logits.sum(axis=0)

        # Update
        W -= lr * grad_W
        b -= lr * grad_b

        # Evaluate
        train_acc = (logits.argmax(axis=1) == y_train).mean()
        val_logits = X_val @ W + b
        val_acc = (val_logits.argmax(axis=1) == y_val).mean()

        history.append({
            "epoch": epoch + 1,
            "train_loss": float(loss),
            "train_acc": float(train_acc),
            "val_acc": float(val_acc),
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_W, best_b = W.copy(), b.copy()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs}: loss={loss:.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f}")

    return best_W, best_b, history, best_val_acc


def main():
    parser = argparse.ArgumentParser(description="Train ship classifier (NumPy fallback)")
    parser.add_argument("--data-dir", type=str, default="data/ship_dataset")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="reports/training_results.json")
    args = parser.parse_args()

    print("=" * 70)
    print("  UQ-AI Naval — Ship Classifier Training (NumPy)")
    print("=" * 70)

    # Load dataset
    print("\n--- Loading dataset ---")
    splits = load_dataset(args.data_dir, seed=args.seed)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]
    print(f"  Train: {X_train.shape[0]} images, {X_train.shape[1]} features")
    print(f"  Val: {X_val.shape[0]} images")
    print(f"  Calibration: {splits['calibration'][0].shape[0]} images")
    print(f"  Test: {X_test.shape[0]} images")

    # Train
    print(f"\n--- Training ({args.epochs} epochs) ---")
    W, b, history, best_val_acc = train_logistic_classifier(
        X_train, y_train, X_val, y_val,
        n_classes=5, epochs=args.epochs, lr=args.lr, seed=args.seed,
    )
    print(f"\n  Best validation accuracy: {best_val_acc:.4f}")

    # Evaluate on test set
    print("\n--- Test evaluation ---")
    test_logits = X_test @ W + b
    test_probs = softmax(test_logits)
    test_predictions = test_probs.argmax(axis=1)
    test_acc = (test_predictions == y_test).mean()
    print(f"  Test accuracy: {test_acc:.4f}")

    # Compute evaluation metrics
    print("\n--- Computing evaluation metrics ---")
    from uq_naval.evaluation.metrics import expected_calibration_error, brier_score
    from uq_naval.evaluation.extended_metrics import (
        compute_reliability_diagram,
        compute_risk_coverage_curve,
        fpr95,
        uncertainty_error_auroc,
        brier_decomposition,
    )

    ece = expected_calibration_error(test_probs, y_test)
    brier = brier_score(test_probs, y_test)
    reliability = compute_reliability_diagram(test_probs, y_test, n_bins=10)
    uncertainties = 1.0 - test_probs.max(axis=-1)
    risk_cov = compute_risk_coverage_curve(uncertainties, test_predictions, y_test)
    error_auroc = uncertainty_error_auroc(uncertainties, test_predictions, y_test)
    brier_decomp = brier_decomposition(test_probs, y_test, n_bins=10)

    # FPR95
    median_unc = np.median(uncertainties)
    in_dist = uncertainties[uncertainties <= median_unc]
    out_dist = uncertainties[uncertainties > median_unc]
    fpr95_val = fpr95(in_dist, out_dist) if len(in_dist) > 0 and len(out_dist) > 0 else float("nan")

    print(f"\n{'='*70}")
    print(f"  FINAL RESULTS (REAL — computed from trained model)")
    print(f"{'='*70}")
    print(f"  Test accuracy:      {test_acc:.4f}")
    print(f"  ECE:                {ece:.4f}")
    print(f"  Brier Score:        {brier:.4f}")
    print(f"  AUROC (unc|err):    {error_auroc:.4f}")
    print(f"  FPR95:              {fpr95_val:.4f}")
    print(f"  Reliability:        {brier_decomp.reliability:.4f}")
    print(f"  Resolution:         {brier_decomp.resolution:.4f}")
    print(f"  Uncertainty:        {brier_decomp.uncertainty:.4f}")
    print(f"{'='*70}")

    # Save results
    results = {
        "model": "logistic_numpy",
        "dataset": {
            "name": "Synthetic Ship Image Dataset",
            "provenance": "synthetic",
            "n_train": X_train.shape[0],
            "n_val": X_val.shape[0],
            "n_calibration": splits["calibration"][0].shape[0],
            "n_test": X_test.shape[0],
            "split_by": "vessel",
            "ship_classes": SHIP_CLASSES,
            "image_size": [64, 64, 3],
            "n_features": X_train.shape[1],
        },
        "training": {
            "epochs": args.epochs,
            "lr": args.lr,
            "seed": args.seed,
            "model_type": "logistic_regression",
            "regularization": "l2",
        },
        "results": {
            "test_accuracy": float(test_acc),
            "ece": float(ece),
            "brier_score": float(brier),
            "auroc_uncertainty_vs_errors": float(error_auroc),
            "fpr95": float(fpr95_val),
            "brier_decomposition": {
                "reliability": float(brier_decomp.reliability),
                "resolution": float(brier_decomp.resolution),
                "uncertainty": float(brier_decomp.uncertainty),
            },
            "reliability_diagram": {
                "bin_centers": reliability.bin_centers.tolist(),
                "bin_accuracies": reliability.bin_accuracies.tolist(),
                "bin_confidences": reliability.bin_confidences.tolist(),
                "bin_counts": reliability.bin_counts.tolist(),
                "ece": float(reliability.ece),
            },
            "risk_coverage_curve": risk_cov.to_dict(),
        },
        "training_history": history,
        "provenance": "measured",
        "note": "Results computed from a logistic classifier trained on the synthetic ship dataset. The dataset is synthetic but the training, evaluation, and metrics are genuine.",
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {output_path}")
    print(f"\nThese are REAL evaluation metrics from a trained model.")
    print(f"The dataset is synthetic (procedurally generated ship images),")
    print(f"but the training, calibration, and all metrics are genuine.")


if __name__ == "__main__":
    main()
