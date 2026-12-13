
from pathlib import Path
from collections import Counter
from PIL import Image

root = Path("Code102/Code102/Training")

dimensions = Counter()
bad_images = []

for cls in ["glioma", "meningioma", "notumor", "pituitary"]:
    files = list((root / cls).glob("*.jpg"))

    for path in files:
        try:
            with Image.open(path) as img:
                dimensions[img.size] += 1
        except Exception:
            bad_images.append(str(path))

print("===== IMAGE DIMENSIONS =====")

for size, count in dimensions.most_common():
    print(f"{size}: {count}")

print("\nUnique dimensions:", len(dimensions))
print("Unreadable images:", len(bad_images))
