
import os
import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IMAGE_ROOT = os.path.join(BASE_DIR, "segmentation", "images")

# All masks saved by this tool are experimental.
# This tool never writes to approved_masks.
MASK_ROOT = os.path.join(BASE_DIR, "segmentation", "masks")

BRUSH_SIZE = 5
ZOOM = 1.0
MAX_UNDO = 20

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

category_index = 0
image_index = 0

drawing = False
erasing = False

mask = None
original = None
history = []
previous_point = None

current_image_path = None
current_mask_path = None
current_filename = None

WINDOW_NAME = "NeuroScan Annotation - EXPERIMENTAL"


def save_mask():

    if mask is None or current_mask_path is None:
        print("SAVE BLOCKED: No image loaded.")
        return

    white_pixels = int(np.count_nonzero(mask))

    if white_pixels == 0:
        print("SAVE BLOCKED: Empty experimental mask.")
        return

    os.makedirs(os.path.dirname(current_mask_path), exist_ok=True)

    success = cv2.imwrite(current_mask_path, mask)

    if success:
        print("\nEXPERIMENTAL MASK SAVED")
        print("File:", current_mask_path)
        print("White pixels:", white_pixels)
        print("Status: EXPERIMENTAL - NOT APPROVED FOR TRAINING")
    else:
        print("ERROR: Could not save mask.")


def load_image():

    global mask, original
    global current_image_path, current_mask_path, current_filename
    global history, previous_point, drawing, erasing

    category = CLASSES[category_index]
    folder = os.path.join(IMAGE_ROOT, category)

    if not os.path.isdir(folder):
        print("Missing folder:", folder)
        return False

    files = sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    if image_index >= len(files):
        return False

    filename = files[image_index]
    current_filename = filename

    current_image_path = os.path.join(folder, filename)

    stem = os.path.splitext(filename)[0]

    current_mask_path = os.path.join(
        MASK_ROOT,
        category,
        stem + "_mask.png"
    )

    original = cv2.imread(current_image_path)

    if original is None:
        print("Could not read:", current_image_path)
        return False

    height, width = original.shape[:2]

    if os.path.exists(current_mask_path):

        existing = cv2.imread(
            current_mask_path,
            cv2.IMREAD_GRAYSCALE
        )

        if existing is not None and existing.shape == (height, width):

            mask = np.where(
                existing > 127,
                255,
                0
            ).astype(np.uint8)

            print("Existing EXPERIMENTAL mask loaded.")

        else:

            mask = np.zeros((height, width), dtype=np.uint8)

            print("Existing mask invalid. Started with empty mask.")

    else:

        mask = np.zeros((height, width), dtype=np.uint8)

    history.clear()
    previous_point = None
    drawing = False
    erasing = False

    print("\n--------------------------------")
    print("ANNOTATION STATUS: EXPERIMENTAL")
    print("Category:", category)
    print("Image:", filename)
    print("Dimensions:", width, "x", height)
    print("--------------------------------")
    print("LMB: Draw")
    print("RMB: Erase")
    print("S: Save experimental mask")
    print("U: Undo")
    print("C: Clear")
    print("N: Next image")
    print("Q: Quit")
    print("Z/X: Zoom in/out")
    print("+/-: Brush size")
    print("--------------------------------")
    print("Experimental masks are not training labels.")

    return True


def save_history():

    if mask is None:
        return

    history.append(mask.copy())

    if len(history) > MAX_UNDO:
        history.pop(0)


def draw(event, x, y, flags, param):

    global drawing, erasing
    global mask, previous_point

    if mask is None:
        return

    height, width = mask.shape

    image_x = int(x / ZOOM)
    image_y = int(y / ZOOM)

    if not (0 <= image_x < width and 0 <= image_y < height):
        return

    point = (image_x, image_y)

    if event == cv2.EVENT_LBUTTONDOWN:

        save_history()

        drawing = True
        erasing = False
        previous_point = point

        cv2.circle(mask, point, BRUSH_SIZE, 255, -1)

    elif event == cv2.EVENT_RBUTTONDOWN:

        save_history()

        drawing = True
        erasing = True
        previous_point = point

        cv2.circle(mask, point, BRUSH_SIZE, 0, -1)

    elif event == cv2.EVENT_MOUSEMOVE and drawing:

        value = 0 if erasing else 255

        if previous_point is not None:

            cv2.line(
                mask,
                previous_point,
                point,
                value,
                thickness=BRUSH_SIZE * 2,
                lineType=cv2.LINE_8
            )

        cv2.circle(
            mask,
            point,
            BRUSH_SIZE,
            value,
            -1
        )

        previous_point = point

    elif event in (
        cv2.EVENT_LBUTTONUP,
        cv2.EVENT_RBUTTONUP
    ):

        drawing = False
        erasing = False
        previous_point = None


def create_overlay():

    overlay = original.copy()

    green = np.zeros_like(original)
    green[:] = (0, 255, 0)

    selected = mask > 0

    if np.any(selected):

        overlay[selected] = cv2.addWeighted(
            original[selected],
            0.5,
            green[selected],
            0.5,
            0
        )

    return overlay


def main():

    global category_index, image_index
    global mask, BRUSH_SIZE, ZOOM
    global history, drawing, erasing

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_AUTOSIZE
    )

    cv2.setMouseCallback(WINDOW_NAME, draw)

    print("\n========== NEUROSCAN ANNOTATION TOOL ==========")
    print("MODE: EXPERIMENTAL")
    print("Approved masks will never be modified by this tool.")

    while category_index < len(CLASSES):

        if not load_image():

            category_index += 1
            image_index = 0
            continue

        while True:

            height, width = original.shape[:2]

            overlay = create_overlay()

            display_width = max(1, int(width * ZOOM))
            display_height = max(1, int(height * ZOOM))

            display_image = cv2.resize(
                overlay,
                (display_width, display_height),
                interpolation=cv2.INTER_LINEAR
            )

            cv2.imshow(WINDOW_NAME, display_image)

            key = cv2.waitKey(20) & 0xFF

            if key == ord("s"):

                save_mask()

            elif key == ord("u"):

                if history:

                    mask = history.pop()
                    print("Last stroke undone.")

                else:

                    print("Nothing to undo.")

            elif key in (ord("+"), ord("=")):

                BRUSH_SIZE = min(50, BRUSH_SIZE + 2)
                print("Brush size:", BRUSH_SIZE)

            elif key == ord("-"):

                BRUSH_SIZE = max(1, BRUSH_SIZE - 2)
                print("Brush size:", BRUSH_SIZE)

            elif key == ord("z"):

                ZOOM = min(3.0, ZOOM + 0.25)
                print("Zoom:", ZOOM)

            elif key == ord("x"):

                ZOOM = max(0.5, ZOOM - 0.25)
                print("Zoom:", ZOOM)

            elif key == ord("c"):

                save_history()
                mask[:] = 0

                print("Current annotation cleared.")
                print("Empty masks cannot be saved.")

            elif key == ord("n"):

                image_index += 1
                break

            elif key == ord("q"):

                cv2.destroyAllWindows()
                print("Annotation tool closed.")
                return

    cv2.destroyAllWindows()

    print("\nAll available categories completed.")
    print("Experimental annotation session finished.")


if __name__ == "__main__":
    main()
