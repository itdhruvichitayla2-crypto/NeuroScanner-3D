
from pathlib import Path
from collections import Counter
from PIL import Image
import matplotlib.pyplot as plt

ROOT = Path("Code102/Code102")
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

print("\n===== DATASET EXPLORATION =====")

for split in ["Training", "Testing"]:
    print(f"\n{split} DATASET")

    for cls in CLASSES:
        folder = ROOT / split / cls
        files = list(folder.glob("*.jpg"))

        print(f"{cls}: {len(files)} images")

# Inspect image dimensions
print("\n===== IMAGE DIMENSIONS =====")

dimensions = Counter()

for cls in CLASSES:
    files = list((ROOT / "Training" / cls).glob("*.jpg"))

    for path in files[:20]:
        with Image.open(path) as img:
            dimensions[img.size] += 1

print("Sample dimensions:", dimensions)

# Display sample MRI images
fig, axes = plt.subplots(1, 4, figsize=(14, 4))

for ax, cls in zip(axes, CLASSES):
    folder = ROOT / "Training" / cls
    sample = next(folder.glob("*.jpg"))

    with Image.open(sample) as img:
        ax.imshow(img.convert("RGB"))

    ax.set_title(cls)
    ax.axis("off")

plt.tight_layout()
plt.savefig("dataset_samples.png")
plt.show()

print("\nSample image saved as dataset_samples.png")
