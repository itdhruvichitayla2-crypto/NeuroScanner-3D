
import hashlib
from pathlib import Path
from PIL import Image

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

ROOT = Path("Code102") / "Code102"


def image_hash(path):
    """Create a hash of image pixels for duplicate checking."""
    with Image.open(path) as img:
        img = img.convert("L")
        return hashlib.md5(img.tobytes() + str(img.size).encode()).hexdigest()


def load_split():
    """
    Load training and testing images.
    Remove exact pixel duplicates from training,
    including copies already present in testing.
    """

    training_rows = []
    testing_rows = []
    seen = set()

    # Load testing images first to prevent train-test overlap.
    for label, class_name in enumerate(CLASSES):
        folder = ROOT / "Testing" / class_name

        for path in sorted(folder.glob("*.jpg")):
            key = image_hash(path)
            seen.add(key)
            testing_rows.append((str(path), label))

    # Load training images and remove duplicates.
    for label, class_name in enumerate(CLASSES):
        folder = ROOT / "Training" / class_name

        for path in sorted(folder.glob("*.jpg")):
            key = image_hash(path)

            if key in seen:
                continue

            seen.add(key)
            training_rows.append((str(path), label))

    print("Dataset loaded successfully!")
    print("Training images:", len(training_rows))
    print("Testing images:", len(testing_rows))

    return training_rows, testing_rows
