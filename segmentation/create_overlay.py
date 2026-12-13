
from pathlib import Path
import cv2
import numpy as np


IMAGE_PATH = Path(
    "segmentation/images/glioma/Tr-gl_1044.jpg"
)

MASK_PATH = Path(
    "segmentation/masks/glioma/Tr-gl_1044_mask.png"
)

OUTPUT_DIR = Path("experiments/overlays")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_overlay(image_path, mask_path):

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if mask is None:
        raise FileNotFoundError(
            f"Mask not found: {mask_path}"
        )

    if image.shape != mask.shape:
        raise ValueError(
            "Image and mask dimensions do not match."
        )

    image_color = cv2.cvtColor(
        image,
        cv2.COLOR_GRAY2BGR
    )

    mask_binary = (mask > 127).astype(np.uint8)

    colored_mask = np.zeros_like(image_color)

    # Red is used to display the supplied mask.
    colored_mask[:, :, 2] = mask_binary * 255

    overlay = cv2.addWeighted(
        image_color,
        0.75,
        colored_mask,
        0.50,
        0
    )

    return image_color, mask_binary * 255, overlay


def main():

    print("\n========== MRI OVERLAY GENERATOR ==========")

    original, mask, overlay = create_overlay(
        IMAGE_PATH,
        MASK_PATH
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "original.png"),
        original
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "mask.png"),
        mask
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "overlay.png"),
        overlay
    )

    print("Original MRI saved.")
    print("Mask saved.")
    print("Overlay saved.")

    print("Output directory:", OUTPUT_DIR)
    print("\nOverlay generation completed.")


if __name__ == "__main__":
    main()
