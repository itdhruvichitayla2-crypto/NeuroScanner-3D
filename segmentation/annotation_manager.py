
from pathlib import Path
import csv
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SEGMENTATION_DIR = PROJECT_ROOT / "segmentation"

IMAGE_ROOT = SEGMENTATION_DIR / "images"
EXPERIMENTAL_ROOT = SEGMENTATION_DIR / "masks"
APPROVED_ROOT = SEGMENTATION_DIR / "approved_masks"

REPORT_PATH = SEGMENTATION_DIR / "annotation_manager_report.csv"

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_images(folder):

    if not folder.is_dir():
        return []

    return sorted([
        path for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in EXTENSIONS
    ])


def inspect_mask(image_path, mask_path):

    if not mask_path.is_file():
        return "MISSING", "Mask file not found"

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        return "ERROR", "Could not read MRI image"

    if mask is None:
        return "ERROR", "Could not read mask"

    if image.shape != mask.shape:
        return "ERROR", "Image-mask dimension mismatch"

    unique_values = set(np.unique(mask).tolist())

    if not unique_values.issubset({0, 255}):
        return "ERROR", "Invalid mask pixel values"

    white_pixels = int(np.count_nonzero(mask))

    if white_pixels == 0:
        return "STRUCTURALLY_VALID", "Empty mask; requires reference review"

    return "STRUCTURALLY_VALID", "Requires reference review"


def main():

    print("\n========== NEUROSCAN ANNOTATION MANAGER ==========")

    report_rows = []

    total_images = 0
    total_experimental = 0
    total_approved = 0
    total_missing = 0
    total_errors = 0

    for class_name in CLASSES:

        print("\n----------------------------------------")
        print("CATEGORY:", class_name.upper())
        print("----------------------------------------")

        image_dir = IMAGE_ROOT / class_name
        experimental_dir = EXPERIMENTAL_ROOT / class_name
        approved_dir = APPROVED_ROOT / class_name

        images = get_images(image_dir)

        experimental_count = 0
        approved_count = 0
        missing_count = 0
        error_count = 0

        print("MRI images:", len(images))

        for image_path in images:

            stem = image_path.stem

            experimental_path = (
                experimental_dir / (stem + "_mask.png")
            )

            approved_path = (
                approved_dir / (stem + "_mask.png")
            )

            experimental_status, experimental_message = inspect_mask(
                image_path,
                experimental_path
            )

            approved_status, approved_message = inspect_mask(
                image_path,
                approved_path
            )

            if experimental_status != "MISSING":
                experimental_count += 1

            if approved_status == "STRUCTURALLY_VALID":
                approved_count += 1

            elif approved_status == "MISSING":
                missing_count += 1

            else:
                error_count += 1

            report_rows.append({
                "category": class_name,
                "image": image_path.name,
                "experimental_status": experimental_status,
                "experimental_message": experimental_message,
                "approved_status": approved_status,
                "approved_message": approved_message
            })

            print(
                image_path.name,
                "| Experimental:", experimental_status,
                "| Approved:", approved_status
            )

        total_images += len(images)
        total_experimental += experimental_count
        total_approved += approved_count
        total_missing += missing_count
        total_errors += error_count

        print("\nCATEGORY SUMMARY")
        print("Images:", len(images))
        print("Experimental masks:", experimental_count)
        print("Structurally valid approved masks:", approved_count)
        print("Missing approved masks:", missing_count)
        print("Approved mask errors:", error_count)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "category",
        "image",
        "experimental_status",
        "experimental_message",
        "approved_status",
        "approved_message"
    ]

    with open(
        REPORT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(report_rows)

    print("\n========== FINAL SUMMARY ==========")
    print("Total MRI images:", total_images)
    print("Experimental masks:", total_experimental)
    print("Structurally valid approved masks:", total_approved)
    print("Missing approved masks:", total_missing)
    print("Approved mask errors:", total_errors)

    print("\nReport saved:", REPORT_PATH)

    print("\nIMPORTANT:")
    print("Structural validity does not establish annotation accuracy.")
    print("Experimental masks are never counted as approved.")
    print("No masks were created, modified, or approved.")

    print("\nAnnotation manager completed.")


if __name__ == "__main__":
    main()
