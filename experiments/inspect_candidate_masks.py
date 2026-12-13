
import cv2
from pathlib import Path
import numpy as np

DATASET = Path("Code102") / "Code102" / "Training"
OUTPUT = Path("experiments") / "candidate_mask_preview.png"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}

tile_size = 256
label_height = 30
rows = []

for class_name in CLASSES:
    class_folder = DATASET / class_name

    images = sorted(
        p for p in class_folder.iterdir()
        if p.suffix.lower() in EXTENSIONS
    )

    if not images:
        print(f"No images found in: {class_folder}")
        continue

    image_path = images[0]
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read: {image_path}")
        continue

    image = cv2.resize(image, (tile_size, tile_size))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, threshold = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    original = image.copy()
    grayscale = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    candidate = cv2.cvtColor(threshold, cv2.COLOR_GRAY2BGR)

    panels = [
        ("Original", original),
        ("Grayscale", grayscale),
        ("Threshold experiment", candidate)
    ]

    labeled_panels = []

    for title, panel in panels:
        canvas = np.zeros(
            (tile_size + label_height, tile_size, 3),
            dtype=np.uint8
        )
        canvas[:label_height] = (35, 35, 35)
        cv2.putText(
            canvas, title, (8, 21),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (255, 255, 255), 1, cv2.LINE_AA
        )
        canvas[label_height:] = panel
        labeled_panels.append(canvas)

    row = cv2.hconcat(labeled_panels)
    rows.append(row)

    print(f"Processed: {class_name} - {image_path.name}")

if rows:
    preview = cv2.vconcat(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT), preview)
    print(f"\nPreview saved at: {OUTPUT.resolve()}")
else:
    print("No images were processed. Check the dataset folders.")

