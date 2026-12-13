
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMAGE_ROOT = PROJECT_ROOT / "segmentation" / "images"
MASK_ROOT = PROJECT_ROOT / "segmentation" / "approved_masks"

# Split folders remain separate.
SPLIT_ROOT = PROJECT_ROOT / "segmentation" / "splits"

IMAGE_SIZE = 128
EXTENSIONS = {".jpg", ".jpeg", ".png"}
VALID_SPLITS = {"train", "validation", "test"}

CLASSES = {"glioma", "meningioma", "notumor", "pituitary"}


def empty_dataset():
    return (
        np.empty((0, IMAGE_SIZE, IMAGE_SIZE, 1), dtype=np.float32),
        np.empty((0, IMAGE_SIZE, IMAGE_SIZE, 1), dtype=np.float32)
    )


def load_split(split):

    if split not in VALID_SPLITS:
        raise ValueError("Invalid dataset split: " + str(split))

    split_file = SPLIT_ROOT / (split + ".txt")

    images = []
    masks = []

    print("\nChecking", split.upper(), "approved dataset")

    if not split_file.is_file():
        print("REJECTED: Split manifest does not exist:", split_file)
        print("No approved data will be loaded.")
        return empty_dataset()

    entries = [
        line.strip()
        for line in split_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    print("Manifest entries:", len(entries))

    seen = set()

    for relative_path in entries:

        relative = Path(relative_path)

        # Manifest entries must be class/image filename pairs.
        if (
            relative.is_absolute()
            or len(relative.parts) != 2
            or relative.parts[0].lower() not in CLASSES
            or relative.suffix.lower() not in EXTENSIONS
            or ".." in relative.parts
        ):
            print("REJECTED - Invalid manifest entry:", relative_path)
            continue

        class_name = relative.parts[0].lower()
        filename = relative.name

        if filename in seen:
            print("REJECTED - Duplicate filename:", filename)
            continue

        seen.add(filename)

        image_path = IMAGE_ROOT / class_name / filename
        mask_path = (
            MASK_ROOT / class_name /
            (Path(filename).stem + "_mask.png")
        )

        if not image_path.is_file():
            print("REJECTED - Missing image:", filename)
            continue

        if not mask_path.is_file():
            print("REJECTED - Missing approved mask:", filename)
            continue

        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            print("REJECTED - Image or mask read error:", filename)
            continue

        if image.shape != mask.shape:
            print("REJECTED - Dimension mismatch:", filename)
            continue

        unique_values = set(np.unique(mask).tolist())

        if not unique_values.issubset({0, 255}):
            print("REJECTED - Invalid mask values:", filename)
            continue

        image = cv2.resize(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA
        )

        mask = cv2.resize(
            mask,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        image = image.astype(np.float32) / 255.0
        mask = (mask == 255).astype(np.float32)

        images.append(image)
        masks.append(mask)

        print("ACCEPTED:", filename)

    if not images:
        print("No approved image-mask pairs found in", split)
        return empty_dataset()

    images = np.asarray(images, dtype=np.float32)[..., np.newaxis]
    masks = np.asarray(masks, dtype=np.float32)[..., np.newaxis]

    return images, masks


if __name__ == "__main__":

    print("\n========== NEUROSCAN U-NET DATA LOADER ==========")

    total = 0

    for split in ["train", "validation", "test"]:

        images, masks = load_split(split)

        print("\n", split.upper())
        print("Image shape:", images.shape)
        print("Mask shape:", masks.shape)

        if len(images):
            print("Image range:", float(images.min()), "to", float(images.max()))
            print("Mask values:", np.unique(masks))
            total += len(images)

    print("\n========== SUMMARY ==========")
    print("Total accepted pairs:", total)
    print("Data loader test completed.")
    print("Only manifest-listed approved masks are eligible.")
