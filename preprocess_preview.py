
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import random
import numpy as np

ROOT = Path("Code102/Code102/Training")

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

random.seed(42)

fig, axes = plt.subplots(4, 3, figsize=(11, 12))

for row, cls in enumerate(CLASSES):
    folder = ROOT / cls
    images = list(folder.glob("*.jpg"))
    samples = random.sample(images, 1)

    path = samples[0]

    with Image.open(path) as img:
        original = img.convert("L")
        resized = original.resize((224, 224))

        # Convert pixel values to 0–1
        normalized = np.array(resized, dtype=np.float32) / 255.0

    axes[row, 0].imshow(original, cmap="gray")
    axes[row, 0].set_title("Original")

    axes[row, 1].imshow(resized, cmap="gray")
    axes[row, 1].set_title("Resized 224x224")

    axes[row, 2].imshow(normalized, cmap="gray", vmin=0, vmax=1)
    axes[row, 2].set_title("Normalized 0–1")

    for ax in axes[row]:
        ax.axis("off")

    axes[row, 0].set_ylabel(cls, fontsize=11)

plt.tight_layout()
plt.savefig("preprocessing_preview.png", dpi=150)
plt.show()

print("Preprocessing preview completed!")
print("Image size: 224 x 224")
print("Pixel range after normalization: 0 to 1")

