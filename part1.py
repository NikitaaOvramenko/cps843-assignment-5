from pathlib import Path

import cv2
import numpy as np

IMAGE_DIR = Path(__file__).parent / "images"
OUTPUT_DIR = Path(__file__).parent / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

# 8 × 8 squares have 7 × 7 INNER corners.
PATTERN_SIZE = (7, 7)
SQUARE_SIZE = 12.8  # Estimated millimetres

# Known 3D positions of the 49 corners on the flat board.
object_points = np.zeros((49, 3), dtype=np.float32)
object_points[:, :2] = (
    np.mgrid[0:7, 0:7].T.reshape(-1, 2) * SQUARE_SIZE
)

all_object_points = []
all_image_points = []
image_names = []
image_size = None

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    100,
    0.0001,
)

for number in range(1, 15):
    path = IMAGE_DIR / f"{number}.jpeg"
    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(f"Cannot load {path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    current_size = gray.shape[::-1]  # (width, height)

    if image_size is None:
        image_size = current_size
    elif current_size != image_size:
        raise ValueError("All photos must have the same dimensions.")

    found, corners = cv2.findChessboardCorners(gray, PATTERN_SIZE)

    if not found:
        print(f"{path.name}: corners NOT detected")
        continue

    # Refine the detected positions to subpixel precision.
    corners = cv2.cornerSubPix(
        gray, corners, (11, 11), (-1, -1), criteria
    )

    all_object_points.append(object_points.copy())
    all_image_points.append(corners)
    image_names.append(path.name)

    cv2.drawChessboardCorners(image, PATTERN_SIZE, corners, found)
    cv2.imwrite(str(OUTPUT_DIR / path.name), image)

    print(f"{path.name}: detected {len(corners)} corners")

print(f"\nSuccessfully processed {len(all_image_points)} images.")