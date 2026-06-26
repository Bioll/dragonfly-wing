"""Step 10: 3D-PRINT-READY model (resin/SLA), scaled up + thickened + fused.

Real wing (47mm, 0.04mm membrane) is far too thin to print. Here we:
  - scale the forewing to PRINT_SPAN mm
  - thicken membrane & veins above the resin minimum feature size
  - build watertight primitives (tubes + extruded membrane) and fuse them
    (manifold boolean union -> single watertight solid; the membrane already
     ties every vein together, so the part is one connected piece)
-> 03_cad/forewing_print.stl
"""
from pathlib import Path
import numpy as np
import trimesh
from shapely.geometry import Polygon, Point

ROOT = Path(__file__).resolve().parent.parent
net = np.load(ROOT / "02_curves" / "vein_network.npz", allow_pickle=True)
polylines = list(net["polylines"])
outline = net["outline"]

# ---- print sizing (resin/SLA, ~150 mm span) ----
PRINT_SPAN = 150.0
R_MAIN, R_SEC, R_CROSS = 0.90, 0.60, 0.40      # vein radii mm (dia 1.8/1.2/0.8)
MEMBRANE_T = 0.60                               # sheet thickness mm

allpts = np.vstack(polylines)
xmin, ymin = allpts.min(0); xmax, ymax = allpts.max(0)
scale = PRINT_SPAN / (xmax - xmin)
def to_mm(xy):
    return np.column_stack([(xy[:, 0] - xmin) * scale, (ymax - xy[:, 1]) * scale])

# grade by spanwise extent -> radius
xext = np.array([np.ptp(to_mm(p)[:, 0]) for p in polylines])
q_main, q_sec = np.percentile(xext, [90, 70])
def radius_of(e):
    return R_MAIN if e >= q_main else (R_SEC if e >= q_sec else R_CROSS)

def circle(r):
    return Point(0, 0).buffer(r, resolution=3)

meshes = []
for xy, e in zip(polylines, xext):
    m = to_mm(xy)
    keep = np.r_[True, np.any(np.abs(np.diff(m, axis=0)) > 1e-5, axis=1)]
    m = m[keep]
    if len(m) < 2:
        continue
    path = np.column_stack([m, np.zeros(len(m))])
    try:
        meshes.append(trimesh.creation.sweep_polygon(circle(radius_of(e)), path))
    except Exception:
        pass
print(f"vein tubes: {len(meshes)}")

membrane = trimesh.creation.extrude_polygon(Polygon(to_mm(outline)).buffer(0),
                                            height=MEMBRANE_T)
membrane.apply_translation([0, 0, -MEMBRANE_T / 2])
meshes.append(membrane)

# ---- fuse into one watertight solid ----
print("fusing (manifold union)...")
try:
    model = trimesh.boolean.union(meshes)            # manifold3d engine
    fused = True
except Exception as ex:
    print("  union failed (%s) -> concatenate (slicer will union)" % type(ex).__name__)
    model = trimesh.util.concatenate(meshes); fused = False

out = ROOT / "03_cad" / "forewing_print.stl"
model.export(out)
print(f"saved: {out}")
print(f"  fused={fused}  watertight={model.is_watertight}")
print(f"  verts={len(model.vertices)} faces={len(model.faces)}")
print(f"  size mm = {np.round(model.extents, 1).tolist()}")
if model.is_watertight:
    print(f"  volume = {model.volume/1000:.1f} cm^3  (resin estimate)")
