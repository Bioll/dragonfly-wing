"""Step 5: export the vein polyline network to DXF (+ SVG preview) for CAD.

- flip Y (image y-down -> CAD y-up)
- scale pixels -> mm so the forewing length matches a real specimen
- write each segment as an LWPOLYLINE on layer VEINS
"""
from pathlib import Path
import numpy as np
import ezdxf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
net = np.load(ROOT / "02_curves" / "vein_network.npz", allow_pickle=True)
polylines = list(net["polylines"])

TARGET_LEN_MM = 47.0     # real Anax forewing length ~ 45-50 mm

# bounding box over all points (image px, y-down)
allpts = np.vstack(polylines)
xmin, ymin = allpts.min(0)
xmax, ymax = allpts.max(0)
span_x = xmax - xmin
scale = TARGET_LEN_MM / span_x
print(f"px bbox: x[{xmin:.0f},{xmax:.0f}] y[{ymin:.0f},{ymax:.0f}]  scale={scale:.4f} mm/px")

def to_mm(xy):
    X = (xy[:, 0] - xmin) * scale
    Y = (ymax - xy[:, 1]) * scale          # flip Y
    return np.column_stack([X, Y])

# --- DXF ---
doc = ezdxf.new("R2010")
doc.units = ezdxf.units.MM
msp = doc.modelspace()
doc.layers.add("VEINS", color=1)
for xy in polylines:
    msp.add_lwpolyline(to_mm(xy), dxfattribs={"layer": "VEINS"})
dxf_path = ROOT / "03_cad" / "forewing_veins.dxf"
doc.saveas(dxf_path)
print(f"saved DXF: {dxf_path}  ({len(polylines)} polylines)")

w_mm = span_x * scale
h_mm = (ymax - ymin) * scale
print(f"wing size: {w_mm:.1f} x {h_mm:.1f} mm")

# --- SVG-style preview in mm ---
fig, ax = plt.subplots(figsize=(16, 6))
for xy in polylines:
    m = to_mm(xy)
    ax.plot(m[:, 0], m[:, 1], "-", color="#111", lw=0.6)
ax.set_aspect("equal"); ax.grid(True, lw=0.3, alpha=0.4)
ax.set_xlabel("mm"); ax.set_ylabel("mm")
ax.set_title(f"forewing veins (mm)  |  {len(polylines)} polylines, "
             f"{w_mm:.0f}x{h_mm:.0f} mm")
fig.savefig(ROOT / "03_cad" / "dxf_preview.png", dpi=130, bbox_inches="tight")
print("saved: dxf_preview.png")
