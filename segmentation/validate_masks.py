
import cv2
import csv
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent

IMAGE_ROOT = BASE / "images"
MASK_ROOT = BASE / "approved_masks"
REPORT_PATH = BASE / "approved_validation_report.csv"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}

total = 0
valid = 0
missing = 0
errors = 0
warnings = 0

report = []

print("\n========== APPROVED MASK VALIDATION ==========\n")

for class_name in CLASSES:

    image_folder = IMAGE_ROOT / class_name
    mask_folder = MASK_ROOT / class_name

    if not image_folder.exists():
        print("MISSING IMAGE FOLDER:", image_folder)
        continue

    images = sorted([
        p for p in image_folder.iterdir()
        if p.suffix.lower() in EXTENSIONS
    ])

    print(f"\nCLASS: {class_name}")

    for image_path in images:

        total += 1

        mask_path = mask_folder / (
            image_path.stem + "_mask.png"
        )

        status = "VALID"
        white_pixels = 0
        note = ""

        if not mask_path.exists():

            status = "MISSING_MASK"
            missing += 1

        else:

            image = cv2.imread(str(image_path))
            mask = cv2.imread(
                str(mask_path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is None or mask is None:

                status = "READ_ERROR"
                errors += 1

            elif image.shape[:2] != mask.shape:

                status = "DIMENSION_ERROR"
                errors += 1

            elif not set(
                np.unique(mask).tolist()
            ).issubset({0, 255}):

                status = "PIXEL_VALUE_ERROR"
                errors += 1

            else:

                white_pixels = int(
                    np.count_nonzero(mask == 255)
                )

                if class_name == "notumor":

                    if white_pixels > 0:
                        note = "Review negative mask"
                        warnings += 1

                elif white_pixels == 0:

                    note = "Review empty mask"
                    warnings += 1

                valid += 1

        print(
            status,
            image_path.name,
            "| White pixels:",
            white_pixels,
            "|",
            note
        )

        report.append([
            class_name,
            image_path.name,
            mask_path.name,
            status,
            white_pixels,
            note
        ])

with open(
    REPORT_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Class",
        "Image",
        "Mask",
        "Status",
        "White_Pixels",
        "Note"
    ])

    writer.writerows(report)

print("\n========== SUMMARY ==========")
print("Total images:", total)
print("Valid image-mask pairs:", valid)
print("Missing masks:", missing)
print("Errors:", errors)
print("Warnings:", warnings)
print("Report saved:", REPORT_PATH)

print("\nIMPORTANT:")
print("Structural validity does not verify annotation correctness.")
