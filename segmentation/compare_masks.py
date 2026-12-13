
from pathlib import Path
import cv2
import numpy as np

BASE = Path(__file__).resolve().parent

IMAGE_DIR = BASE / "images" / "glioma"
MASK_DIR = BASE / "masks" / "glioma"

OUTPUT_DIR = BASE.parent / "experiments" / "mask_comparison"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "Tr-gl_1044",
    "Tr-gl_1187"
]

for name in FILES:

    image_path = IMAGE_DIR / f"{name}.jpg"
    mask_path = MASK_DIR / f"{name}_mask.png"

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        print("Missing image or mask:", name)
        continue

    if image.shape != mask.shape:
        print("Dimension mismatch:", name)
        continue

    binary = (mask > 127).astype(np.uint8) * 255

    original = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    mask_view = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    overlay = original.copy()
    overlay[binary > 0] = (0, 0, 255)

    overlay = cv2.addWeighted(original, 0.65, overlay, 0.35, 0)

    comparison = np.hstack([
        original,
        mask_view,
        overlay
    ])

    output_path = OUTPUT_DIR / f"{name}_comparison.png"

    cv2.imwrite(str(output_path), comparison)

    print("Saved:", output_path)

print("\nComparison completed.")
