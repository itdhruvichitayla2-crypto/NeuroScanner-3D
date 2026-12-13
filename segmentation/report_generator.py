
from pathlib import Path
import cv2
import json
import csv
from datetime import datetime

BASE = Path(__file__).resolve().parent

IMAGE_ROOT = BASE / "images"
EXPERIMENTAL_ROOT = BASE / "masks"
APPROVED_ROOT = BASE / "approved_masks"

OUTPUT_DIR = BASE.parent / "experiments" / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

TEST_FILES = [
    ("glioma", "Tr-gl_1044"),
    ("glioma", "Tr-gl_1187")
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def count_images(folder):
    if not folder.exists():
        return 0

    return sum(
        1 for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def generate_dataset_summary():

    summary = {
        "title": "NeuroScan AI Dataset Summary",
        "generated_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "model_status": "UNTRAINED",
        "dataset_source": "Code102 sample",
        "categories": {},
        "total_images": 0,
        "experimental_masks": 0,
        "approved_masks": 0,
        "missing_approved_masks": 0,
        "training_ready": False,
        "notice": (
            "Code102 provides classification labels, not "
            "segmentation ground-truth masks. Experimental "
            "annotations are excluded from training."
        )
    }

    csv_rows = []

    for category in CLASSES:

        image_folder = IMAGE_ROOT / category
        experimental_folder = EXPERIMENTAL_ROOT / category
        approved_folder = APPROVED_ROOT / category

        category_images = []

        if image_folder.exists():
            category_images = sorted(
                path for path in image_folder.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            )

        experimental_count = 0
        approved_count = 0
        missing_count = 0

        for image_path in category_images:

            stem = image_path.stem

            experimental_mask = (
                experimental_folder / f"{stem}_mask.png"
            )

            approved_mask = (
                approved_folder / f"{stem}_mask.png"
            )

            exp_exists = experimental_mask.is_file()
            approved_exists = approved_mask.is_file()

            if exp_exists:
                experimental_count += 1

            if approved_exists:
                approved_count += 1
            else:
                missing_count += 1

            csv_rows.append({
                "category": category,
                "image": image_path.name,
                "experimental_mask": (
                    "EXISTS" if exp_exists else "MISSING"
                ),
                "approved_mask": (
                    "EXISTS" if approved_exists else "MISSING"
                )
            })

        summary["categories"][category] = {
            "image_count": len(category_images),
            "experimental_masks": experimental_count,
            "approved_masks": approved_count,
            "missing_approved_masks": missing_count
        }

        summary["total_images"] += len(category_images)
        summary["experimental_masks"] += experimental_count
        summary["approved_masks"] += approved_count
        summary["missing_approved_masks"] += missing_count

    # Structural inventory only; does not certify annotation accuracy.
    summary["training_ready"] = False

    json_path = OUTPUT_DIR / "dataset_summary.json"
    text_path = OUTPUT_DIR / "dataset_summary.txt"
    csv_path = OUTPUT_DIR / "dataset_inventory.csv"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        fields = [
            "category",
            "image",
            "experimental_mask",
            "approved_mask"
        ]

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)

    with open(text_path, "w", encoding="utf-8") as file:

        file.write("NEUROSCAN AI - DATASET SUMMARY\n")
        file.write("=" * 42 + "\n\n")

        file.write(f"Generated: {summary['generated_at']}\n")
        file.write("Model status: UNTRAINED\n\n")

        file.write(f"Total images: {summary['total_images']}\n")
        file.write(
            f"Experimental masks: "
            f"{summary['experimental_masks']}\n"
        )
        file.write(
            f"Approved masks: {summary['approved_masks']}\n"
        )
        file.write(
            f"Missing approved masks: "
            f"{summary['missing_approved_masks']}\n"
        )

        file.write("\nCATEGORY DETAILS\n")
        file.write("-" * 42 + "\n")

        for category, details in summary["categories"].items():
            file.write(f"\n{category.upper()}\n")
            file.write(
                f"Images: {details['image_count']}\n"
            )
            file.write(
                f"Experimental masks: "
                f"{details['experimental_masks']}\n"
            )
            file.write(
                f"Approved masks: {details['approved_masks']}\n"
            )
            file.write(
                f"Missing approved masks: "
                f"{details['missing_approved_masks']}\n"
            )

        file.write("\nTRAINING READINESS\n")
        file.write("-" * 42 + "\n")
        file.write("Training ready: NO\n")
        file.write(summary["notice"] + "\n")

    print("\n========== DATASET SUMMARY ==========")
    print("Total images:", summary["total_images"])
    print("Experimental masks:", summary["experimental_masks"])
    print("Approved masks:", summary["approved_masks"])
    print("Missing approved masks:", summary["missing_approved_masks"])
    print("Training ready: NO")

    print("\nSaved:")
    print(json_path)
    print(text_path)
    print(csv_path)

    return summary


def generate_report(category, name):

    image_path = IMAGE_ROOT / category / f"{name}.jpg"
    mask_path = EXPERIMENTAL_ROOT / category / f"{name}_mask.png"

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        print("ERROR: Image or experimental mask missing:", name)
        return

    if image.shape != mask.shape:
        print("ERROR: Image and mask dimensions differ:", name)
        return

    binary_mask = (mask > 127).astype("uint8")

    total_pixels = int(binary_mask.size)
    segmented_pixels = int(binary_mask.sum())

    area_percentage = (
        segmented_pixels / total_pixels * 100
        if total_pixels else 0
    )

    region_count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary_mask,
            connectivity=8
        )
    )

    actual_regions = region_count - 1

    regions = []

    for i in range(1, region_count):
        regions.append({
            "region": i,
            "area_pixels": int(stats[i, cv2.CC_STAT_AREA]),
            "width_pixels": int(stats[i, cv2.CC_STAT_WIDTH]),
            "height_pixels": int(stats[i, cv2.CC_STAT_HEIGHT])
        })

    original = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    overlay = original.copy()

    overlay[binary_mask == 1] = (0, 0, 255)

    overlay = cv2.addWeighted(
        original, 0.65,
        overlay, 0.35,
        0
    )

    overlay_path = OUTPUT_DIR / f"{name}_report_overlay.png"
    cv2.imwrite(str(overlay_path), overlay)

    report = {
        "report_title": "NeuroScan AI Experimental Mask Report",
        "category": category,
        "image_name": name,
        "generated_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "status": "EXPERIMENTAL MASK ANALYSIS",
        "model_status": "UNTRAINED",
        "mask_source": "Experimental annotation",
        "image_dimensions": {
            "width": int(image.shape[1]),
            "height": int(image.shape[0])
        },
        "total_pixels": total_pixels,
        "segmented_pixels": segmented_pixels,
        "segmented_area_percentage": round(
            area_percentage, 2
        ),
        "connected_regions": actual_regions,
        "regions": regions,
        "overlay_file": str(overlay_path),
        "interpretation": (
            "Measurements describe the experimental mask only. "
            "They do not establish tumour boundaries, diagnosis, "
            "or validated model predictions."
        )
    }

    json_path = OUTPUT_DIR / f"{name}_report.json"
    text_path = OUTPUT_DIR / f"{name}_report.txt"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    with open(text_path, "w", encoding="utf-8") as file:

        file.write("NEUROSCAN AI - EXPERIMENTAL MASK REPORT\n")
        file.write("=" * 42 + "\n\n")

        file.write(f"Category: {category}\n")
        file.write(f"Image: {name}\n")
        file.write("Status: EXPERIMENTAL MASK ANALYSIS\n")
        file.write("Model: UNTRAINED\n\n")

        file.write(
            f"Image dimensions: {image.shape[1]} x "
            f"{image.shape[0]}\n"
        )

        file.write(f"Total pixels: {total_pixels}\n")
        file.write(f"Segmented pixels: {segmented_pixels}\n")
        file.write(
            f"Mask area: {area_percentage:.2f}%\n"
        )
        file.write(f"Connected regions: {actual_regions}\n\n")

        file.write("REGION DETAILS\n")
        file.write("-" * 30 + "\n")

        for region in regions:
            file.write(
                f"Region {region['region']}: "
                f"{region['area_pixels']} pixels, "
                f"{region['width_pixels']} x "
                f"{region['height_pixels']} pixels\n"
            )

        file.write("\nIMPORTANT NOTICE\n")
        file.write(report["interpretation"] + "\n")

    print("\nExperimental report generated:", name)
    print("Mask area:", round(area_percentage, 2), "%")
    print("Connected regions:", actual_regions)
    print("Text report:", text_path)
    print("JSON report:", json_path)
    print("Overlay:", overlay_path)


if __name__ == "__main__":

    print("\n========== NEUROSCAN AI REPORT GENERATOR ==========")

    generate_dataset_summary()

    print("\n========== EXPERIMENTAL MASK REPORTS ==========")

    for category, filename in TEST_FILES:
        generate_report(category, filename)

    print("\nReport generation completed.")
