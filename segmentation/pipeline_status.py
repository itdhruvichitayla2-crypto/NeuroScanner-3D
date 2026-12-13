
from pathlib import Path
import json

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

IMAGE_DIR = BASE_DIR / "images"
APPROVED_DIR = BASE_DIR / "approved_masks"
SPLIT_DIR = BASE_DIR / "splits"

MODEL_PATH = PROJECT_DIR / "models" / "unet_brain_segmentation.pth"

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

SPLITS = ["train", "validation", "test"]


def count_images(folder):
    if not folder.exists():
        return 0

    extensions = {".jpg", ".jpeg", ".png"}
    return sum(
        1 for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in extensions
    )


def count_approved_masks(folder):
    if not folder.exists():
        return 0

    return sum(
        1 for file in folder.iterdir()
        if file.is_file()
        and file.suffix.lower() == ".png"
        and file.stem.endswith("_mask")
    )


def main():
    print("\n========== NEUROSCAN PIPELINE STATUS ==========")

    total_images = 0
    total_approved_masks = 0

    print("\n1. DATASET INVENTORY")

    for category in CLASSES:
        image_count = count_images(IMAGE_DIR / category)
        mask_count = count_approved_masks(APPROVED_DIR / category)

        total_images += image_count
        total_approved_masks += mask_count

        print(f"\n{category.upper()}")
        print("Images:", image_count)
        print("Approved masks:", mask_count)

    print("\nTotal images:", total_images)
    print("Total approved masks:", total_approved_masks)

    print("\n2. DATA SPLITS")

    split_counts = {}

    for split in SPLITS:
        manifest = SPLIT_DIR / f"{split}.txt"

        if manifest.exists():
            entries = [
                line.strip()
                for line in manifest.read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
            ]
        else:
            entries = []

        split_counts[split] = len(entries)

        print(f"{split.capitalize()} entries:", len(entries))

    print("\n3. MODEL STATUS")

    checkpoint_exists = MODEL_PATH.is_file()

    print(
        "Checkpoint:",
        "AVAILABLE" if checkpoint_exists else "NOT AVAILABLE"
    )

    print("\n4. PIPELINE READINESS")

    training_ready = (
        split_counts["train"] > 0
        and split_counts["validation"] > 0
        and total_approved_masks > 0
    )

    evaluation_ready = (
        checkpoint_exists
        and split_counts["test"] > 0
    )

    prediction_ready = checkpoint_exists

    print("Training data ready:", training_ready)
    print("Evaluation ready:", evaluation_ready)
    print("Prediction ready:", prediction_ready)

    print("\n5. SCIENTIFIC VALIDATION")

    if total_approved_masks == 0:
        print("No approved segmentation masks found.")
        print("U-Net training cannot begin.")

    if not checkpoint_exists:
        print("No trained model checkpoint exists.")

    if total_images == 0:
        print("No MRI images found in segmentation/images.")

    print("\nIMPORTANT:")
    print("This checker does not approve annotations.")
    print("Classification labels are not segmentation masks.")
    print("Research use only; not for clinical diagnosis.")

    report = {
        "project": "NeuroScan AI",
        "total_images": total_images,
        "total_approved_masks": total_approved_masks,
        "split_counts": split_counts,
        "checkpoint_available": checkpoint_exists,
        "training_ready": training_ready,
        "evaluation_ready": evaluation_ready,
        "prediction_ready": prediction_ready
    }

    report_path = (
        PROJECT_DIR
        / "experiments"
        / "pipeline_status.json"
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nStatus report saved to:")
    print(report_path)


if __name__ == "__main__":
    main()
