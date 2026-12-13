from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import random

ROOT = Path("Code102/Code102/Training")

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

random.seed(42)

fig, axes = plt.subplots(4, 5, figsize=(16, 12))

for row, cls in enumerate(CLASSES):
    images = list((ROOT / cls).glob("*.jpg"))
    samples = random.sample(images, 5)

    for col, path in enumerate(samples):
        with Image.open(path) as img:
            axes[row, col].imshow(img.convert("RGB"))

        axes[row, col].axis("off")

    # Category label for each row
    axes[row, 0].text(
        -0.25, 0.5, cls,
        transform=axes[row, 0].transAxes,
        fontsize=12,
        fontweight="bold",
        rotation=90,
        va="center",
        ha="center"
    )

plt.suptitle("Code102 MRI Dataset Samples", fontsize=16)
plt.subplots_adjust(left=0.12, hspace=0.15, wspace=0.05)

plt.savefig("dataset_grid.png", dpi=150, bbox_inches="tight")
plt.show()