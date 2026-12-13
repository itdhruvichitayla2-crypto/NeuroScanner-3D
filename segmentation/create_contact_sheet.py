
import cv2
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent
IMAGE_ROOT = BASE / "images"
OUTPUT = BASE / "mri_contact_sheet.jpg"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

THUMB_WIDTH = 180
THUMB_HEIGHT = 180
LABEL_HEIGHT = 45
COLUMNS = 5

tiles = []

for class_name in CLASSES:
    folder = IMAGE_ROOT / class_name

    images = sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    print(f"{class_name}: {len(images)} images")

    for image_path in images:
        image = cv2.imread(str(image_path))

        if image is None:
            continue

        image = cv2.resize(image, (THUMB_WIDTH, THUMB_HEIGHT))

        tile = np.zeros(
            (THUMB_HEIGHT + LABEL_HEIGHT, THUMB_WIDTH, 3),
            dtype=np.uint8
        )

        tile[:LABEL_HEIGHT] = (35, 35, 35)

        label = f"{class_name}: {image_path.name}"

        cv2.putText(
            tile,
            label[:25],
            (5, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        tile[LABEL_HEIGHT:] = image
        tiles.append(tile)

if not tiles:
    raise RuntimeError("No MRI images found.")

tile_height, tile_width = tiles[0].shape[:2]

rows = []

for start in range(0, len(tiles), COLUMNS):
    group = tiles[start:start + COLUMNS]

    while len(group) < COLUMNS:
        group.append(
            np.zeros((tile_height, tile_width, 3), dtype=np.uint8)
        )

    rows.append(cv2.hconcat(group))

sheet = cv2.vconcat(rows)

cv2.imwrite(str(OUTPUT), sheet)

print("\nContact sheet saved at:")
print(OUTPUT.resolve())
