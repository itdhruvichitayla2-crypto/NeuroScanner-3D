from pathlib import Path

BASE_DIR = Path("datasets/segmentation")

SPLITS = ["train", "validation", "test"]

total_images = 0
total_pairs = 0
missing_masks = 0

print("\n========== DATASET PAIR CHECK ==========\n")

for split in SPLITS:

    image_dir = BASE_DIR / split / "images"
    mask_dir = BASE_DIR / split / "masks"

    images = list(image_dir.glob("*.jpg"))

    print(f"\n{split.upper()}")

    for image_path in images:

        total_images += 1

        mask_name = image_path.stem + "_mask.png"
        mask_path = mask_dir / mask_name

        if mask_path.exists():
            total_pairs += 1
            print(f"PAIRED: {image_path.name}")
        else:
            missing_masks += 1
            print(f"MISSING: {image_path.name}")

print("\n========== SUMMARY ==========")
print("Total images:", total_images)
print("Valid pairs:", total_pairs)
print("Missing masks:", missing_masks)