
from pathlib import Path
import argparse

import cv2
import numpy as np
import torch

from unet_model import UNet

# =====================================================
# NEUROSCAN AI - U-NET INFERENCE
# Research / educational use only
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

DEVICE = torch.device("cpu")
IMAGE_SIZE = 128

MODEL_PATH = (
    PROJECT_DIR / "models" /
    "unet_brain_segmentation.pth"
)

OUTPUT_DIR = (
    PROJECT_DIR / "experiments" / "predictions"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_mri(image_path):

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"MRI image not found: {image_path}"
        )

    original = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if original is None:
        raise ValueError("Unable to read MRI image.")

    resized = cv2.resize(
        original,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    normalized = resized.astype(
        np.float32
    ) / 255.0

    tensor = torch.from_numpy(normalized)
    tensor = tensor.unsqueeze(0).unsqueeze(0)

    return original, tensor


def load_trained_model():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "No trained U-Net checkpoint exists."
        )

    model = UNet().to(DEVICE)

    try:

        state_dict = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(
            state_dict,
            strict=True
        )

    except Exception as error:

        raise RuntimeError(
            "Checkpoint is invalid or incompatible."
        ) from error

    model.eval()

    return model


def create_overlay(original, probability_map):

    binary_map = (
        probability_map >= 0.5
    ).astype(np.uint8)

    overlay = cv2.cvtColor(
        original,
        cv2.COLOR_GRAY2BGR
    )

    mask = np.zeros_like(overlay)

    mask[:, :, 2] = binary_map * 255

    return cv2.addWeighted(
        overlay,
        0.75,
        mask,
        0.25,
        0
    )


def run_inference(image_path):

    print(
        "\n========== NEUROSCAN U-NET INFERENCE =========="
    )

    model = load_trained_model()

    original, input_tensor = load_mri(image_path)

    with torch.inference_mode():

        output = model(
            input_tensor.to(DEVICE)
        )

    probability = output.squeeze().cpu().numpy()

    if probability.shape != (
        IMAGE_SIZE,
        IMAGE_SIZE
    ):
        raise RuntimeError(
            "Unexpected model output dimensions."
        )

    if not np.isfinite(probability).all():
        raise RuntimeError(
            "Invalid numerical model output."
        )

    probability = np.clip(
        probability,
        0.0,
        1.0
    )

    probability_map = cv2.resize(
        probability,
        (
            original.shape[1],
            original.shape[0]
        ),
        interpolation=cv2.INTER_LINEAR
    )

    probability_image = (
        probability_map * 255
    ).astype(np.uint8)

    overlay = create_overlay(
        original,
        probability_map
    )

    image_name = Path(image_path).stem

    probability_path = (
        OUTPUT_DIR /
        f"{image_name}_probability.png"
    )

    overlay_path = (
        OUTPUT_DIR /
        f"{image_name}_overlay.png"
    )

    if not cv2.imwrite(
        str(probability_path),
        probability_image
    ):
        raise RuntimeError(
            "Could not save probability map."
        )

    if not cv2.imwrite(
        str(overlay_path),
        overlay
    ):
        raise RuntimeError(
            "Could not save overlay."
        )

    print("Input:", image_path)
    print("Checkpoint:", MODEL_PATH)
    print("Checkpoint loaded successfully.")
    print("Probability map:", probability_path)
    print("Overlay:", overlay_path)

    print(
        "\nResearch output only. "
        "Clinical validity has not been established."
    )


def main():

    parser = argparse.ArgumentParser(
        description="NeuroScan U-Net inference"
    )

    parser.add_argument(
        "image",
        help="Path to MRI image"
    )

    args = parser.parse_args()

    try:

        run_inference(args.image)

    except Exception as error:

        print("\nINFERENCE UNAVAILABLE")
        print("Reason:", error)


if __name__ == "__main__":
    main()
