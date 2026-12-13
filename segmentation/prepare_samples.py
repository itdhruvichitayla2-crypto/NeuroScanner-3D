
import random
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

SOURCE = BASE / "Code102" / "Code102" / "Training"
DESTINATION = BASE / "segmentation" / "images"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
SAMPLES_PER_CLASS = 10
EXTENSIONS = {".jpg", ".jpeg", ".png"}

random.seed(42)

print("\n========== NEUROSCAN SAMPLE PREPARATION ==========\n")

for class_name in CLASSES:

    source_folder = SOURCE / class_name
    destination_folder = DESTINATION / class_name

    if not source_folder.exists():
        print("SOURCE MISSING:", source_folder)
        continue

    destination_folder.mkdir(parents=True, exist_ok=True)

    images = sorted([
        p for p in source_folder.iterdir()
        if p.suffix.lower() in EXTENSIONS
    ])

    selected = random.sample(
        images,
        min(SAMPLES_PER_CLASS, len(images))
    )

    copied = 0
    skipped = 0

    for image_path in selected:

        destination = destination_folder / image_path.name

        if destination.exists():
            skipped += 1
            continue

        shutil.copy2(image_path, destination)
        copied += 1

    print(
        f"{class_name}: "
        f"Selected {len(selected)}, "
        f"Copied {copied}, "
        f"Already existed {skipped}"
    )

print("\nSample preparation complete.")
print("Existing images and masks were preserved.")
print("Original Code102 dataset was not modified.")
