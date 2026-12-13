
from pathlib import Path
import csv
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent

IMAGE_ROOT = BASE_DIR / "images"
INCOMING_ROOT = BASE_DIR / "incoming_masks"
REPORT_PATH = BASE_DIR / "annotation_validation_report.csv"

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def find_image(category, stem):
    folder = IMAGE_ROOT / category

    if not folder.exists():
        return None

    matches = [
        file for file in folder.iterdir()
        if file.is_file()
        and file.stem == stem
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if len(matches) != 1:
        return None

    return matches[0]


def validate_mask(image_path, mask_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        return "ERROR", "Could not read MRI image"

    if mask is None:
        return "ERROR", "Could not read mask image"

    if image.shape != mask.shape:
        return "ERROR", "Image and mask dimensions differ"

    values = set(np.unique(mask).tolist())

    if not values.issubset({0, 255}):
        return "ERROR", "Mask must contain only 0 and 255"

    foreground_pixels = int(np.count_nonzero(mask == 255))

    if foreground_pixels == 0:
        message = (
            "Structurally valid empty mask; "
            "reviewer must confirm background-only annotation"
        )
    else:
        message = (
            "Binary mask and dimensions passed technical checks; "
            "reviewer approval required"
        )

    return "STRUCTURALLY_VALID", message


def main():
    print("\n========== ANNOTATION VALIDATION ==========")

    results = []

    for category in CLASSES:
        folder = INCOMING_ROOT / category

        print(f"\n{category.upper()}")

        if not folder.exists():
            print("Incoming folder missing.")
            continue

        masks = sorted(folder.glob("*_mask.png"))

        print("Incoming masks:", len(masks))

        for mask_path in masks:
            image_stem = mask_path.stem[:-5]
            image_path = find_image(category, image_stem)

            if image_path is None:
                status = "ERROR"
                message = "Matching MRI image missing or ambiguous"
            else:
                status, message = validate_mask(
                    image_path,
                    mask_path
                )

            results.append({
                "category": category,
                "image": image_stem,
                "mask": mask_path.name,
                "validation_status": status,
                "review_status": "PENDING",
                "message": message
            })

            print(
                f"{mask_path.name}: {status} - {message}"
            )

    fields = [
        "category",
        "image",
        "mask",
        "validation_status",
        "review_status",
        "message"
    ]

    with open(
        REPORT_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    print("\nTotal incoming masks:", len(results))
    print("Validation report:", REPORT_PATH)
    print("\nNo masks were approved or moved.")
    print("Technical validation does not establish annotation accuracy.")
    print("Reviewer approval is still required.")


if __name__ == "__main__":
    main()
