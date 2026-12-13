
import os
import csv
import cv2
import numpy as np

IMAGE_ROOT = "segmentation/images"
MASK_ROOT = "segmentation/masks"
OUTPUT_FILE = "segmentation/annotation_status.csv"

classes = ["glioma", "meningioma", "notumor", "pituitary"]

rows = []

for category in classes:
    image_dir = os.path.join(IMAGE_ROOT, category)
    mask_dir = os.path.join(MASK_ROOT, category)

    if not os.path.exists(image_dir):
        continue

    os.makedirs(mask_dir, exist_ok=True)

    for filename in sorted(os.listdir(image_dir)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        image_path = os.path.join(image_dir, filename)
        stem = os.path.splitext(filename)[0]
        mask_path = os.path.join(mask_dir, stem + "_mask.png")

        image = cv2.imread(image_path)

        if image is None:
            status = "INVALID_IMAGE"
            dimensions = ""

        elif not os.path.exists(mask_path):
            status = "MISSING_MASK"
            dimensions = str(image.shape[:2])

        else:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            if mask is None:
                status = "INVALID_MASK"
            elif mask.shape != image.shape[:2]:
                status = "DIMENSION_MISMATCH"
            elif not set(np.unique(mask)).issubset({0, 255}):
                status = "INVALID_VALUES"
            else:
                status = "MASK_EXISTS"

            dimensions = str(image.shape[:2])

        rows.append([
            category,
            filename,
            status,
            dimensions
        ])

with open(OUTPUT_FILE, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["category", "image", "status", "dimensions"])
    writer.writerows(rows)

print("\n========== ANNOTATION STATUS ==========")

for status in [
    "MASK_EXISTS",
    "MISSING_MASK",
    "INVALID_IMAGE",
    "INVALID_MASK",
    "DIMENSION_MISMATCH",
    "INVALID_VALUES"
]:
    count = sum(row[2] == status for row in rows)
    print(f"{status}: {count}")

print("\nTotal images:", len(rows))
print("Report saved:", OUTPUT_FILE)
