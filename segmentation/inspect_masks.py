
from pathlib import Path
import cv2

# Locate the masks directory
BASE_DIR = Path(__file__).resolve().parent
MASK_DIR = BASE_DIR / "masks"

print("\n========== MASK REGION INSPECTION ==========\n")

# Search inside all class folders
mask_files = sorted(MASK_DIR.rglob("*_mask.png"))

print("Mask directory:", MASK_DIR)
print("Total masks found:", len(mask_files))

if not mask_files:
    print("\nNo mask files found.")
    print("Check the filenames and folder locations.")

for mask_path in mask_files:

    # Read mask
    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_GRAYSCALE
    )

    if mask is None:
        print("\nERROR: Could not read:", mask_path.name)
        continue

    # Convert mask into binary format
    binary = (mask > 0).astype("uint8")

    # Find connected components
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    # Ignore background component
    regions = count - 1

    # Calculate area of each region
    areas = [
        int(stats[i, cv2.CC_STAT_AREA])
        for i in range(1, count)
    ]

    # Display results
    print("\n-----------------------------------")
    print("MASK:", mask_path.name)
    print("CLASS:", mask_path.parent.name)
    print("DIMENSIONS:", mask.shape)
    print("WHITE PIXELS:", int(binary.sum()))
    print("SEPARATE REGIONS:", regions)

    if areas:
        print("LARGEST REGION:", max(areas))
        print("SMALLEST REGION:", min(areas))
    else:
        print("No white regions found.")

print("\n========== INSPECTION COMPLETED ==========\n")
