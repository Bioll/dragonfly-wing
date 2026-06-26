"""Step 1: crop the forewing region from the reference photo for inspection."""
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
src = ROOT / "00_reference" / "wing_structure.png"
out = ROOT / "01_vectorize" / "forewing_crop.png"

img = Image.open(src).convert("RGB")
W, H = img.size
print(f"source size: {W}x{H}")

# forewing = upper wing. Fractional box, easy to tweak.
left, right = 0.06, 1.00
top, bottom = 0.02, 0.46
box = (int(left * W), int(top * H), int(right * W), int(bottom * H))
print(f"crop box (px): {box}")

crop = img.crop(box)
crop.save(out)
print(f"saved: {out}  size={crop.size}")
