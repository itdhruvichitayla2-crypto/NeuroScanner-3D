
import json
from pathlib import Path

import numpy as np
import torch

from unet_model import UNet
from data_loader import load_split


# =====================================================
# NEUROSCAN AI - U-NET EVALUATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

MODEL_PATH = PROJECT_DIR / "models" / "unet_brain_segmentation.pth"
REPORT_DIR = PROJECT_DIR / "experiments" / "evaluation"
REPORT_PATH = REPORT_DIR / "evaluation_report.json"

DEVICE = torch.device("cpu")
THRESHOLD = 0.5
BATCH_SIZE = 2


# =====================================================
# METRICS
# =====================================================

def calculate_metrics(prediction, target):
    prediction = prediction.astype(bool)
    target = target.astype(bool)

    tp = np.logical_and(prediction, target).sum()
    fp = np.logical_and(prediction, np.logical_not(target)).sum()
    fn = np.logical_and(np.logical_not(prediction), target).sum()

    dice_denominator = (2 * tp) + fp + fn
    iou_denominator = tp + fp + fn

    dice = (
        1.0 if dice_denominator == 0
        else (2.0 * tp) / dice_denominator
    )

    iou = (
        1.0 if iou_denominator == 0
        else tp / iou_denominator
    )

    precision = (
        0.0 if (tp + fp) == 0
        else tp / (tp + fp)
    )

    recall = (
        0.0 if (tp + fn) == 0
        else tp / (tp + fn)
    )

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall)
    }


# =====================================================
# LOAD MODEL
# =====================================================

def load_model():
    if not MODEL_PATH.exists():
        print("\nEVALUATION UNAVAILABLE")
        print("Reason: No trained U-Net checkpoint exists.")
        return None

    try:
        model = UNet().to(DEVICE)

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]

        model.load_state_dict(checkpoint, strict=True)
        model.eval()

        print("Trained U-Net checkpoint loaded.")
        return model

    except Exception as error:
        print("\nEVALUATION STOPPED")
        print("Could not load checkpoint:", error)
        return None


# =====================================================
# LOAD APPROVED TEST DATA
# =====================================================

def load_test_data():
    print("\nLoading approved TEST annotations...")

    try:
        images, masks = load_split("test")
    except Exception as error:
        print("Could not load test dataset:", error)
        return None, None

    if images is None or masks is None:
        print("Test data is unavailable.")
        return None, None

    images = np.asarray(images)
    masks = np.asarray(masks)

    if len(images) == 0 or len(masks) == 0:
        print("\nEVALUATION STOPPED")
        print("No approved test image-mask pairs found.")
        return None, None

    if len(images) != len(masks):
        print("Image and mask counts do not match.")
        return None, None

    if not np.isfinite(images).all() or not np.isfinite(masks).all():
        print("Dataset contains invalid numeric values.")
        return None, None

    if not np.isin(masks, [0, 1]).all():
        print("Test masks must contain only binary values 0 and 1.")
        return None, None

    # Convert NHWC arrays to NCHW tensors.
    if images.ndim == 4 and images.shape[-1] == 1:
        images = np.transpose(images, (0, 3, 1, 2))

    if masks.ndim == 4 and masks.shape[-1] == 1:
        masks = np.transpose(masks, (0, 3, 1, 2))

    if images.ndim != 4 or masks.ndim != 4:
        print("Unexpected test dataset dimensions.")
        return None, None

    if images.shape[1] != 1 or masks.shape[1] != 1:
        print("Expected single-channel MRI images and masks.")
        return None, None

    if images.shape != masks.shape:
        print("Image and mask dimensions do not match.")
        return None, None

    print("Approved test pairs:", len(images))

    return (
        torch.from_numpy(images.astype(np.float32)),
        torch.from_numpy(masks.astype(np.float32))
    )


# =====================================================
# EVALUATION
# =====================================================

def evaluate():
    print("\n========== NEUROSCAN U-NET EVALUATION ==========")

    model = load_model()

    if model is None:
        return

    images, masks = load_test_data()

    if images is None:
        return

    metric_results = {
        "dice": [],
        "iou": [],
        "precision": [],
        "recall": []
    }

    print("\nEvaluating test samples...")

    with torch.no_grad():
        for start in range(0, len(images), BATCH_SIZE):

            end = start + BATCH_SIZE

            batch_images = images[start:end].to(DEVICE)
            batch_masks = masks[start:end].to(DEVICE)

            outputs = model(batch_images)

            predictions = (
                outputs >= THRESHOLD
            ).cpu().numpy()

            targets = batch_masks.cpu().numpy()

            for index in range(len(predictions)):

                metrics = calculate_metrics(
                    predictions[index],
                    targets[index]
                )

                for name, value in metrics.items():
                    metric_results[name].append(value)

    summary = {
        name: float(np.mean(values))
        for name, values in metric_results.items()
    }

    report = {
        "project": "NeuroScan AI",
        "model": "U-Net",
        "evaluation_status": "completed",
        "test_samples": int(len(images)),
        "threshold": THRESHOLD,
        "averaging": "mean per-image metrics",
        "metrics": summary,
        "note": (
            "Research evaluation only. Results depend on the "
            "quality and reliability of approved reference masks. "
            "Not intended for clinical diagnosis."
        )
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== EVALUATION RESULTS ==========")
    print("Test samples:", len(images))

    for name, value in summary.items():
        print(f"{name.upper()}: {value:.4f}")

    print("\nReport saved to:")
    print(REPORT_PATH)

    print("\nResearch evaluation only.")


if __name__ == "__main__":
    evaluate()
