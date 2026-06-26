"""Step 2: extract vein centerlines from the forewing crop.

pipeline: drop colored labels -> grayscale -> binarize (veins dark) ->
clean -> skeletonize -> save binary + skeleton-overlay previews.
"""
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from skimage.morphology import skeletonize, remove_small_objects, binary_closing, disk
from skimage.measure import label

ROOT = Path(__file__).resolve().parent.parent
src = ROOT / "01_vectorize" / "forewing_crop.png"
outdir = ROOT / "01_vectorize"

rgb = np.asarray(Image.open(src).convert("RGB"))
H, W = rgb.shape[:2]
print(f"crop size: {W}x{H}")

# --- 1) drop colored labels (high-saturation pixels) -> treat as background ---
hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
sat = hsv[:, :, 1]
colored = sat > 70                      # red/green/blue/purple text & pointers
gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.uint8)
gray[colored] = 255                     # erase colored stuff to white

# --- 2) mask the dark body blob touching the LEFT edge ---
# binarize first (veins/body dark on light membrane)
dark = gray < 150
# remove the connected dark component(s) that touch the left border = body
lbl = label(dark, connectivity=2)
for comp_id in np.unique(lbl[:, :8]):   # components present in left 8px
    if comp_id != 0:
        # only kill big ones (body), keep thin veins that may reach the edge
        if (lbl == comp_id).sum() > 4000:
            gray[lbl == comp_id] = 255

# --- 3) final binarize with Otsu on the cleaned grayscale ---
blur = cv2.GaussianBlur(gray, (3, 3), 0)
_, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
binary = bw > 0                         # True = vein

# --- 4) clean: close small gaps, drop specks ---
binary = binary_closing(binary, disk(1))
binary = remove_small_objects(binary, min_size=40)

Image.fromarray((~binary * 255).astype(np.uint8)).save(outdir / "binary.png")

# --- 5) skeletonize -> 1px centerlines ---
skel = skeletonize(binary)
print(f"skeleton pixels: {int(skel.sum())}")
Image.fromarray((~skel * 255).astype(np.uint8)).save(outdir / "skeleton.png")

# --- 6) overlay skeleton (red) on faded original for visual check ---
faded = (rgb.astype(np.float32) * 0.45 + 255 * 0.55).astype(np.uint8)
faded[skel] = [255, 0, 0]
# thicken overlay 1px so it's visible when downscaled
skel_d = cv2.dilate(skel.astype(np.uint8), np.ones((2, 2), np.uint8))
faded[skel_d > 0] = [255, 0, 0]
Image.fromarray(faded).save(outdir / "skeleton_overlay.png")
print("saved: binary.png, skeleton.png, skeleton_overlay.png")
