
from pathlib import Path
import sys
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
SEGMENTATION_DIR = PROJECT_DIR / "segmentation"

sys.path.insert(0, str(SEGMENTATION_DIR))

from unet_model import UNet
from data_loader import load_split

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "unet_brain_segmentation.pth"
HISTORY_PATH = MODEL_DIR / "training_history.json"

DEVICE = torch.device("cpu")

EPOCHS = 20
BATCH_SIZE = 2
LEARNING_RATE = 0.001
RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


# --------------------------------------------------
# LOSS FUNCTION
# --------------------------------------------------

class DiceLoss(nn.Module):

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):

        predictions = predictions.reshape(-1)
        targets = targets.reshape(-1)

        intersection = (predictions * targets).sum()

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            predictions.sum() + targets.sum()
            + self.smooth
        )

        return 1.0 - dice


class CombinedLoss(nn.Module):

    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()

    def forward(self, predictions, targets):
        return (
            self.bce(predictions, targets)
            + self.dice(predictions, targets)
        )


# --------------------------------------------------
# DATA PREPARATION
# --------------------------------------------------

def prepare_data(split):

    images, masks = load_split(split)

    if len(images) == 0:
        return None

    if len(images) != len(masks):
        raise ValueError(
            f"{split}: image/mask count mismatch"
        )

    if not np.isfinite(images).all():
        raise ValueError(
            f"{split}: invalid image values"
        )

    if not np.isfinite(masks).all():
        raise ValueError(
            f"{split}: invalid mask values"
        )

    if not np.isin(masks, [0.0, 1.0]).all():
        raise ValueError(
            f"{split}: masks must contain only 0 and 1"
        )

    images = torch.from_numpy(images).permute(
        0, 3, 1, 2
    ).float()

    masks = torch.from_numpy(masks).permute(
        0, 3, 1, 2
    ).float()

    return TensorDataset(images, masks)


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(predictions, targets):

    predicted = predictions >= 0.5
    actual = targets >= 0.5

    intersection = (predicted & actual).sum().item()

    predicted_count = predicted.sum().item()
    actual_count = actual.sum().item()

    union = (
        predicted_count + actual_count - intersection
    )

    dice = (
        2.0 * intersection /
        (predicted_count + actual_count)
        if predicted_count + actual_count else 1.0
    )

    iou = (
        intersection / union
        if union else 1.0
    )

    return dice, iou


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    batches = 0

    with torch.no_grad():

        for images, masks in loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            predictions = model(images)

            loss = criterion(predictions, masks)

            dice, iou = calculate_metrics(
                predictions, masks
            )

            total_loss += loss.item()
            total_dice += dice
            total_iou += iou

            batches += 1

    return (
        total_loss / batches,
        total_dice / batches,
        total_iou / batches
    )


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

def train():

    print("\n========== NEUROSCAN U-NET TRAINING ==========")

    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)

    print("\nLoading approved training annotations...")

    train_dataset = prepare_data("train")
    val_dataset = prepare_data("validation")

    if train_dataset is None:
        print("\nTRAINING STOPPED")
        print("No approved training image-mask pairs.")
        print("No model checkpoint has been created.")
        return

    if val_dataset is None:
        print("\nTRAINING STOPPED")
        print("No approved validation image-mask pairs.")
        print("No model checkpoint has been created.")
        return

    if len(train_dataset) < 2:
        print("\nAt least two training pairs are required.")
        return

    if len(val_dataset) < 1:
        print("\nValidation data is required.")
        return

    print("Training pairs:", len(train_dataset))
    print("Validation pairs:", len(val_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = UNet().to(DEVICE)

    criterion = CombinedLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    history = []

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        batches = 0

        for images, masks in train_loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()

            predictions = model(images)

            loss = criterion(predictions, masks)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Non-finite training loss. Stopping."
                )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            batches += 1

        train_loss = running_loss / batches

        val_loss, val_dice, val_iou = evaluate(
            model, val_loader, criterion
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Dice: {val_dice:.4f} | "
            f"IoU: {val_iou:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_dice": val_dice,
            "validation_iou": val_iou
        })

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            # Save state_dict for compatibility
            # with the existing prediction script.
            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

    with open(HISTORY_PATH, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)

    print("\nTRAINING FINISHED")
    print("Best validation loss:", best_val_loss)
    print("Model checkpoint:", MODEL_PATH)
    print("Training history:", HISTORY_PATH)


# --------------------------------------------------
# ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    try:
        train()

    except Exception as error:

        print("\nTRAINING ERROR:", error)
        print("No valid training result should be reported.")
