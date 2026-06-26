"""Step 6: build a 3D mesh model (STL) from the vein network + membrane.

- px -> mm (same transform as the DXF export)
- grade veins by length: main / secondary / crossvein -> tube radius
- sweep a circular section along each vein polyline -> tubes
- membrane = wing silhouette (from wing_mask) extruded as a thin sheet
- concatenate everything -> forewing.stl  (+ 3D preview png)
"""
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import trimesh
from shapely.geometry import Polygon, Point
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection

ROOT = Path(__file__).resolve().parent.parent
net = np.load(ROOT / "02_curves" / "vein_network.npz", allow_pickle=True)
polylines = list(net["polylines"])
wing_mask = np.asarray(Image.open(ROOT / "01_vectorize" / "wing_mask.png").convert("L")) > 128

# ---- shared px->mm transform (match 05_export_dxf) ----
TARGET_LEN_MM = 47.0
allpts = np.vstack(polylines)
xmin, ymin = allpts.min(0); xmax, ymax = allpts.max(0)
scale = TARGET_LEN_MM / (xmax - xmin)
def to_mm(xy):
    return np.column_stack([(xy[:, 0] - xmin) * scale, (ymax - xy[:, 1]) * scale])

# ---- grade veins by spanwise (x) extent -> radius (mm) ----
# longitudinal/leading-edge veins run along the wing span (large x-extent) and
# are thick; crossveins are near-transverse (small x-extent) and thin.
R_MAIN, R_SEC, R_CROSS = 0.16, 0.09, 0.05
MEMBRANE_T = 0.04
def x_extent_mm(xy):
    m = to_mm(xy)
    return float(m[:, 0].max() - m[:, 0].min())
lens = np.array([x_extent_mm(p) for p in polylines])     # grading metric = x-extent
q_main, q_sec = np.percentile(lens, [90, 70])
def radius_of(L):
    return R_MAIN if L >= q_main else (R_SEC if L >= q_sec else R_CROSS)
print(f"x-extent mm: min{lens.min():.2f} med{np.median(lens):.2f} max{lens.max():.2f}")
print(f"grade thresholds: main>={q_main:.2f}  sec>={q_sec:.2f} mm")

# ---- sweep tubes ----
def circle(r):
    return Point(0, 0).buffer(r, resolution=2)   # octagon section
meshes, n_main, n_fail = [], 0, 0
for xy, L in zip(polylines, lens):
    r = radius_of(L)
    n_main += (r == R_MAIN)
    m = to_mm(xy)
    # dedup consecutive points
    keep = np.r_[True, np.any(np.abs(np.diff(m, axis=0)) > 1e-6, axis=1)]
    m = m[keep]
    if len(m) < 2:
        continue
    path = np.column_stack([m, np.zeros(len(m))])
    try:
        tube = trimesh.creation.sweep_polygon(circle(r), path)
        meshes.append(tube)
    except Exception:
        n_fail += 1
print(f"tubes: {len(meshes)} built ({n_main} main), {n_fail} failed")

# ---- membrane: wing silhouette (undo the 11px dilation) -> extruded sheet ----
kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))   # ~11px radius
eroded = cv2.erode(wing_mask.astype(np.uint8), kern)
cnts, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnt = max(cnts, key=cv2.contourArea).squeeze(1).astype(float)
cnt = cv2.approxPolyDP(cnt.astype(np.float32), 1.5, True).squeeze(1)
poly_mm = Polygon(to_mm(cnt)).buffer(0)
membrane = trimesh.creation.extrude_polygon(poly_mm, height=MEMBRANE_T)
membrane.apply_translation([0, 0, -MEMBRANE_T / 2])
meshes.append(membrane)
print(f"membrane area: {poly_mm.area:.1f} mm^2")

# ---- combine + export ----
model = trimesh.util.concatenate(meshes)
out_stl = ROOT / "03_cad" / "forewing.stl"
model.export(out_stl)
print(f"saved STL: {out_stl}  verts={len(model.vertices)} faces={len(model.faces)}")
print(f"bounds (mm): {np.round(model.bounds, 2).tolist()}")

# ---- 3D preview (centerlines colored by grade + membrane outline) ----
fig = plt.figure(figsize=(15, 6))
ax = fig.add_subplot(111, projection="3d")
segs, cols = [], []
cmap = {R_MAIN: "#b30000", R_SEC: "#e06a00", R_CROSS: "#3a7bd5"}
for xy, L in zip(polylines, lens):
    m = to_mm(xy)
    segs.extend([[(m[i, 0], m[i, 1], 0), (m[i+1, 0], m[i+1, 1], 0)]
                 for i in range(len(m)-1)])
    cols.extend([cmap[radius_of(L)]] * (len(m)-1))
ax.add_collection3d(Line3DCollection(segs, colors=cols, linewidths=0.7))
xo, yo = np.asarray(poly_mm.exterior.coords).T
ax.plot(xo, yo, 0, color="#444", lw=1.2)
ax.set_xlim(0, 48); ax.set_ylim(-2, 16); ax.set_zlim(-6, 6)
ax.set_box_aspect((48, 18, 12)); ax.view_init(elev=55, azim=-70)
ax.set_xlabel("mm"); ax.set_title("forewing 3D model — red=main, orange=secondary, blue=crossvein")
fig.savefig(ROOT / "03_cad" / "model_preview.png", dpi=120, bbox_inches="tight")
print("saved: model_preview.png")
