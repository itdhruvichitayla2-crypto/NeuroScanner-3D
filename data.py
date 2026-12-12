import hashlib
from pathlib import Path
import numpy as np
from PIL import Image

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

def key(path):
    g = np.array(Image.open(path).convert("L"))
    return hashlib.md5(g.tobytes() + str(g.shape).encode()).hexdigest()

def load_split(root="Code102"):
    """Testing stays as given. Training loses duplicates and copies of test images."""
    out, seen = {}, set()
    for split in ["Testing", "Training"]:
        rows = []
        for label, name in enumerate(CLASSES):
            for p in sorted(Path(root, split, name).glob("*.jpg")):
                if split == "Training":
                    k = key(p)
                    if k in seen:
                        continue
                else:
                    k = key(p)
                seen.add(k)
                rows.append((str(p), label))
        out[split] = rows
    return out["Training"], out["Testing"]
