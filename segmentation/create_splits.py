
from pathlib import Path
import argparse
import random
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent

IMAGE_ROOT = BASE_DIR / "images"
MASK_ROOT = BASE_DIR / "approved_masks"
SPLIT_ROOT = BASE_DIR / "splits"

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

SEED = 42

# Approximate proportions: 70% train, 15% validation, 15% test.
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15


def find_matching_image(category, stem):
    folder = IMAGE_ROOT / category

    if not folder.exists():
        return None

    matches = [
        path for path in folder.iterdir()
        if path.is_file()
        and path.stem == stem
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    if len(matches) != 1:
        return None

    return matches[0]


def validate_pair(image_path, mask_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        return False, "Image or mask could not be read"

    if image.shape != mask.shape:
        return False, "Image and mask dimensions differ"

    values = set(np.unique(mask).tolist())

    if not values.issubset({0, 255}):
        return False, "Mask is not binary (0/255)"

    # Empty masks are allowed structurally.
    # Their annotation correctness must already have been reviewed.

    return True, "Valid pair"


def collect_approved_pairs():
    pairs = []

    print("\nChecking approved annotations...")

    for category in CLASSES:
        mask_folder = MASK_ROOT / category

        if not mask_folder.exists():
            print(f"{category}: approved folder missing")
            continue

        category_pairs = []

        for mask_path in sorted(mask_folder.glob("*_mask.png")):
            image_stem = mask_path.stem[:-5]

            image_path = find_matching_image(
                category,
                image_stem
            )

            if image_path is None:
                print(
                    f"SKIPPED {category}/{mask_path.name}: "
                    "matching image missing or ambiguous"
                )
                continue

            valid, reason = validate_pair(image_path, mask_path)

            if not valid:
                print(
                    f"SKIPPED {category}/{mask_path.name}: {reason}"
                )
                continue

            relative_image = (
                Path(category) / image_path.name
            ).as_posix()

            category_pairs.append(relative_image)

        print(f"{category}: {len(category_pairs)} valid pairs")

        pairs.extend(
            (category, item) for item in category_pairs
        )

    return pairs


def split_category(items, rng):
    items = list(items)
    rng.shuffle(items)

    total = len(items)

    if total < 3:
        raise ValueError(
            f"Only {total} approved pairs found. "
            "At least 3 per category are required "
            "to place examples in all three splits."
        )

    train_count = max(1, int(total * TRAIN_RATIO))
    validation_count = max(
        1,
        int(total * VALIDATION_RATIO)
    )

    test_count = total - train_count - validation_count

    # Keep at least one test example.
    if test_count < 1:
        train_count -= 1
        test_count = 1

    train = items[:train_count]

    validation = items[
        train_count:train_count + validation_count
    ]

    test = items[
        train_count + validation_count:
    ]

    return train, validation, test


def write_manifest(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".tmp")

    temporary_path.write_text(
        "".join(entry + "\n" for entry in sorted(entries)),
        encoding="utf-8"
    )

    temporary_path.replace(path)


def main():
    parser = argparse.ArgumentParser(
        description="Create reproducible U-Net dataset splits."
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing split manifests."
    )

    args = parser.parse_args()

    print("\n========== NEUROSCAN DATASET SPLITTER ==========")

    existing_manifests = [
        SPLIT_ROOT / "train.txt",
        SPLIT_ROOT / "validation.txt",
        SPLIT_ROOT / "test.txt"
    ]

    if (
        not args.force
        and any(path.exists() and path.stat().st_size > 0
                for path in existing_manifests)
    ):
        print("\nExisting split manifests found.")
        print("Nothing was changed.")
        print("Use --force only if you intend to regenerate them.")
        return

    pairs = collect_approved_pairs()

    if not pairs:
        print("\nSPLIT GENERATION STOPPED")
        print("No valid approved image-mask pairs were found.")
        print("No split manifests were created or changed.")
        return

    by_category = {
        category: [] for category in CLASSES
    }

    for category, relative_image in pairs:
        by_category[category].append(relative_image)

    rng = random.Random(SEED)

    train_entries = []
    validation_entries = []
    test_entries = []

    try:
        for category in CLASSES:
            train, validation, test = split_category(
                by_category[category],
                rng
            )

            train_entries.extend(train)
            validation_entries.extend(validation)
            test_entries.extend(test)

    except ValueError as error:
        print("\nSPLIT GENERATION STOPPED")
        print(error)
        print("No split manifests were changed.")
        return

    all_entries = (
        train_entries + validation_entries + test_entries
    )

    if len(all_entries) != len(set(all_entries)):
        print("Duplicate image detected. Splits were not written.")
        return

    SPLIT_ROOT.mkdir(parents=True, exist_ok=True)

    write_manifest(
        SPLIT_ROOT / "train.txt",
        train_entries
    )

    write_manifest(
        SPLIT_ROOT / "validation.txt",
        validation_entries
    )

    write_manifest(
        SPLIT_ROOT / "test.txt",
        test_entries
    )

    print("\nSPLITS CREATED")
    print("Random seed:", SEED)
    print("Training:", len(train_entries))
    print("Validation:", len(validation_entries))
    print("Testing:", len(test_entries))
    print("Total:", len(all_entries))

    print("\nManifests saved in:")
    print(SPLIT_ROOT)

    print("\nNOTE:")
    print("Only approved_masks were used.")
    print("No incoming or experimental masks were included.")
    print("Small splits are for pipeline testing, not reliable")
    print("estimation of real-world model performance.")


if __name__ == "__main__":
    main()
