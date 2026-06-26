"""Step 3 (v2): clean binary via a WING-REGION MASK, then skeletonize.

The vein network is thin and fragments under thresholding, so "largest
component" fails. Instead:
  - binarize veins (fragmented is fine)
  - dilate heavily so veins merge into one wing-shaped blob; keep its
    largest component and fill holes -> solid wing silhouette mask
  - keep only veins INSIDE that mask (drops text outside the membrane:
    nodus / pterostigma / R1-R4 / IR2 / IR3; leg/body already column-masked)
  - drop small isolated bits left inside (e.g. the "R+" label)
"""
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from scipy import ndimage as ndi
from skimage.morphology import skeletonize, remove_small_objects, closing, disk
from skimage.measure import label

ROOT = Path(__file__).resolve().parent.parent
src = ROOT / "01_vectorize" / "forewing_crop.png"
outdir = ROOT / "01_vectorize"

LEFT_MASK_X = 215
SAT_THR     = 70
DILATE_PX   = 11      # bridge gaps to form one wing blob
MIN_PIECE   = 60      # drop isolated specks/labels inside the wing

# black text labels + their pointer lines (x0, y0, x1, y1) in crop px.
# kept clear of real veins (pointer cuts stop above the leading edge / nodus).
TEXT_BOXES = [
    (1360,  45, 1730, 110),   # "pterostigma"
    (1470, 108, 1710, 212),   #   its (diagonal) pointer line, above leading edge
    ( 840, 190, 1000, 252),   # "nodus"
    ( 925, 252,  985, 330),   #   its pointer line
    (2010, 335, 2068, 392),   # "R1"
    (2010, 398, 2068, 448),   # "R2"
    (2010, 490, 2068, 540),   # "R3"
    (1465, 588, 1560, 638),   # "R4"
    (1920, 440, 1978, 472),   # "IR2"
    (1745, 502, 1802, 530),   # "IR3"
]

rgb = np.asarray(Image.open(src).convert("RGB"))
H, W = rgb.shape[:2]

hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.uint8)
gray[hsv[:, :, 1] > SAT_THR] = 255
gray[:, :LEFT_MASK_X] = 255
for x0, y0, x1, y1 in TEXT_BOXES:           # erase black text labels
    gray[y0:y1, x0:x1] = 255

blur = cv2.GaussianBlur(gray, (3, 3), 0)
# global Otsu catches strong veins; adaptive (local) catches faint distal veins
_, bw_otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
bw_adapt = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, blockSize=31, C=8)
veins = (bw_otsu > 0) | (bw_adapt > 0)
veins = closing(veins, disk(2))            # bridge skeleton gaps
veins = remove_small_objects(veins, min_size=40)

# --- wing silhouette mask ---
blob = cv2.dilate(veins.astype(np.uint8), disk(DILATE_PX).astype(np.uint8)) > 0
lbl = label(blob, connectivity=2)
sizes = np.bincount(lbl.ravel()); sizes[0] = 0
wing_mask = lbl == sizes.argmax()
wing_mask = ndi.binary_fill_holes(wing_mask)
print(f"wing mask area: {int(wing_mask.sum())} px ({100*wing_mask.mean():.1f}% of crop)")
Image.fromarray((wing_mask * 255).astype(np.uint8)).save(outdir / "wing_mask.png")

# --- keep veins inside wing, drop isolated specks (R+ etc.) ---
binary = veins & wing_mask
binary = remove_small_objects(binary, min_size=MIN_PIECE)
Image.fromarray((~binary * 255).astype(np.uint8)).save(outdir / "binary_clean.png")

skel = skeletonize(binary)
print(f"skeleton pixels: {int(skel.sum())}")
Image.fromarray((~skel * 255).astype(np.uint8)).save(outdir / "skeleton_clean.png")

faded = (rgb.astype(np.float32) * 0.4 + 255 * 0.6).astype(np.uint8)
skel_d = cv2.dilate(skel.astype(np.uint8), np.ones((2, 2), np.uint8))
faded[skel_d > 0] = [255, 0, 0]
Image.fromarray(faded).save(outdir / "skeleton_clean_overlay.png")
print("saved: wing_mask.png, binary_clean.png, skeleton_clean.png, skeleton_clean_overlay.png")
