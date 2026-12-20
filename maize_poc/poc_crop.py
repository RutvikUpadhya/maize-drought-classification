import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

INPUT_DIR = Path("samples")
OUTPUT_DIR = Path("poc_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Wipe old cluttered outputs automatically
for old in OUTPUT_DIR.glob("*"):
    old.unlink()

# (short_name, filename, (x1%, y1%, x2%, y2%) based on your clean boxes below the rod)
JOBS = [
    (
        "day5",
        "Trial001_3_y20m10d18_pic_2020-10-18T19_10_19_105Z_000962.jpg",
        (0.17, 0.17, 0.76, 0.94),
    ),
    (
        "day10",
        "Trial001_5_y20m10d23_pic_2020-10-23T10_10_19_069Z_000932.jpg",
        (0.21, 0.30, 0.78, 0.99),
    ),
]

def segment_ngb_maize(img_bgr):
    """Lighting-invariant NGB segmentation: HSV red-orange + NIR/Blue/Green ratio."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    b, g, r = cv2.split(img_bgr.astype(np.float32))  # r = NIR channel

    # 1. Include BOTH orange (0-28) and coral-red (165-179) plant hues
    h1 = cv2.inRange(hsv, np.array([0, 60, 45]), np.array([28, 255, 255]))
    h2 = cv2.inRange(hsv, np.array([165, 60, 45]), np.array([179, 255, 255]))
    hue_mask = cv2.bitwise_or(h1, h2)

    # 2. NGB vegetation score (invariant to shadows on the pink curtain)
    bndvi = (r - b) / (r + b + 1e-5)
    gndvi = (r - g) / (r + g + 1e-5)
    veg_score = 0.5 * bndvi + 0.5 * gndvi
    veg_mask = (veg_score > 0.25).astype(np.uint8) * 255

    mask = cv2.bitwise_and(hue_mask, veg_mask)

    # 3. Clean thin wires without chewing leaf tips
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    segmented = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)
    return mask, segmented

def keep_main_plant(crop_bgr, crop_mask):
    """Keep the main central plant; drop disconnected neighbor leaf tips."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(crop_mask)
    if num_labels <= 1:
        return crop_bgr
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    clean_mask = (labels == largest).astype(np.uint8) * 255
    return cv2.bitwise_and(crop_bgr, crop_bgr, mask=clean_mask)

for tag, fname, (rx1, ry1, rx2, ry2) in JOBS:
    img_path = INPUT_DIR / fname
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        print(f"Missing: {img_path}")
        continue

    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = int(rx1 * W), int(ry1 * H), int(rx2 * W), int(ry2 * H)

    mask, segmented = segment_ngb_maize(img_bgr)
    pct = 100.0 * np.count_nonzero(mask) / mask.size
    print(f"{tag}: segmented {pct:.1f}% plant pixels")

    annotated = img_bgr.copy()
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 210, 0), 5)

    crop_clean = keep_main_plant(img_bgr[y1:y2, x1:x2], mask[y1:y2, x1:x2])
    cv2.imwrite(str(OUTPUT_DIR / f"{tag}_crop.png"), crop_clean)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), dpi=220, facecolor="white")
    panels = [
        (cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), "1. Full-Plant NGB View\n(Chamber Vents + Adjacent Plants)"),
        (cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB), "2. OpenCV HSV + NGB Mask\n(Curtain, Vents & Wires Removed)"),
        (cv2.cvtColor(crop_clean, cv2.COLOR_BGR2RGB), "3. Target ROI: YEL + Stem\n(Input to ViT-B/16 & ResNet-50)"),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8, color="#071A31")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{tag}_slide.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close()

print("Done! Open poc_outputs -> only 4 short files.")