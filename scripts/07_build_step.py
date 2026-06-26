"""Step 7: build a STEP solid model (veins as swept tubes + membrane sheet).

Solids are collected into a COMPOUND (no boolean union) -> imports into
SolidWorks/CATIA as a multibody part. Same transform/grading as step 6.
"""
import time
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import cadquery as cq

ROOT = Path(__file__).resolve().parent.parent
net = np.load(ROOT / "02_curves" / "vein_network.npz", allow_pickle=True)
polylines = list(net["polylines"])
wing_mask = np.asarray(Image.open(ROOT / "01_vectorize" / "wing_mask.png").convert("L")) > 128

TARGET_LEN_MM = 47.0
R_MAIN, R_SEC, R_CROSS = 0.16, 0.09, 0.05
MEMBRANE_T = 0.04

allpts = np.vstack(polylines)
xmin, ymin = allpts.min(0); xmax, ymax = allpts.max(0)
scale = TARGET_LEN_MM / (xmax - xmin)
def to_mm(xy):
    return np.column_stack([(xy[:, 0] - xmin) * scale, (ymax - xy[:, 1]) * scale])

xext = np.array([np.ptp(to_mm(p)[:, 0]) for p in polylines])
q_main, q_sec = np.percentile(xext, [90, 70])
def radius_of(e):
    return R_MAIN if e >= q_main else (R_SEC if e >= q_sec else R_CROSS)

solids = []
t0 = time.time(); n_fail = 0
# build each vein as a chain of cylinders between consecutive points (robust,
# no sweep/Frenet instability). spheres at interior joints smooth the bends.
for xy, e in zip(polylines, xext):
    m = to_mm(xy)
    keep = np.r_[True, np.any(np.abs(np.diff(m, axis=0)) > 1e-4, axis=1)]
    m = m[keep]
    if len(m) < 2:
        continue
    r = radius_of(e)
    P = [cq.Vector(float(x), float(y), 0.0) for x, y in m]
    for a, b in zip(P[:-1], P[1:]):
        d = b.sub(a); L = d.Length
        if L < 1e-4:
            continue
        try:
            solids.append(cq.Solid.makeCylinder(r, L, a, d))
        except Exception:
            n_fail += 1
    for v in P[1:-1]:                                  # joint balls
        try:
            solids.append(cq.Solid.makeSphere(r, v))
        except Exception:
            pass
print(f"vein solids: {len(solids)}, {n_fail} failed, {time.time()-t0:.1f}s")

# membrane (eroded silhouette -> thin extrusion)
kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
eroded = cv2.erode(wing_mask.astype(np.uint8), kern)
cnts, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnt = max(cnts, key=cv2.contourArea).squeeze(1).astype(np.float32)
cnt = cv2.approxPolyDP(cnt, 1.5, True).squeeze(1)
mem = (cq.Workplane("XY")
       .polyline([(float(x), float(y)) for x, y in to_mm(cnt)]).close()
       .extrude(MEMBRANE_T).translate((0, 0, -MEMBRANE_T / 2)))
solids.extend(mem.solids().vals())
print(f"+ membrane -> {len(solids)} total solids")

compound = cq.Compound.makeCompound(solids)
out = ROOT / "03_cad" / "forewing.step"
cq.exporters.export(compound, str(out))
print(f"saved STEP: {out}  ({time.time()-t0:.1f}s total)")
