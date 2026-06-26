"""Step 9: flapping-wing animation (GIF).

Animate a forewing pair (mirror across the body) about the wing root:
  - stroke (up/down flap)  : rotation about the chord (y) axis
  - pitch  (feathering)    : rotation about the span (x) axis, 90 deg out of phase
Renders membrane (filled) + vein centerlines per frame -> flap.gif
"""
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

ROOT = Path(__file__).resolve().parent.parent
net = np.load(ROOT / "02_curves" / "vein_network.npz", allow_pickle=True)
polylines = list(net["polylines"])
wing_mask = np.asarray(Image.open(ROOT / "01_vectorize" / "wing_mask.png").convert("L")) > 128

# ---- px -> mm, root at origin (span along +x, chord along y) ----
TARGET_LEN_MM = 47.0
allpts = np.vstack(polylines)
xmin, ymin = allpts.min(0); xmax, ymax = allpts.max(0)
scale = TARGET_LEN_MM / (xmax - xmin)
ymid = 0.5 * (ymin + ymax)
def to_mm(xy):
    return np.column_stack([(xy[:, 0] - xmin) * scale,      # x: 0 at root
                            (ymid - xy[:, 1]) * scale,       # y: chord, 0 centered
                            np.zeros(len(xy))])              # z: 0

veins3d = [to_mm(p) for p in polylines]

# membrane outline (eroded silhouette)
kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
eroded = cv2.erode(wing_mask.astype(np.uint8), kern)
cnts, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnt = max(cnts, key=cv2.contourArea).squeeze(1).astype(np.float32)
cnt = cv2.approxPolyDP(cnt, 1.5, True).squeeze(1)
membrane = to_mm(cnt)

# ---- kinematics ----
N_FRAMES   = 36
STROKE_AMP = np.radians(55)     # up/down flap (rigid, about chord axis at root)
PITCH_AMP  = np.radians(40)     # feathering (rigid pitch about span axis)
TWIST_AMP  = np.radians(22)     # PASSIVE spanwise twist: extra pitch at tip
SPAN_MM    = TARGET_LEN_MM

def deform(P, stroke, pitch_base, twist, mirror):
    """Non-rigid wing transform.
    1) per-point pitch about span(x): base + twist*(x/span)  -> spanwise twist
    2) rigid stroke about chord(y) at root
    3) optional body-plane mirror (opposite wing)
    """
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    s = np.clip(np.abs(x) / SPAN_MM, 0, 1)              # 0 root -> 1 tip
    a = pitch_base + twist * s                          # per-point pitch angle
    ca, sa = np.cos(a), np.sin(a)
    y1 = y * ca - z * sa
    z1 = y * sa + z * ca                                # pitch about x
    cs, ss = np.cos(stroke), np.sin(stroke)
    x2 = x * cs + z1 * ss
    z2 = -x * ss + z1 * cs                              # stroke about y
    out = np.column_stack([x2, y1, z2])
    if mirror:
        out[:, 0] *= -1.0
    return out

frames = []
for i in range(N_FRAMES):
    ph = 2 * np.pi * i / N_FRAMES
    stroke = STROKE_AMP * np.sin(ph)
    pitch  = PITCH_AMP * np.cos(ph)
    twist  = TWIST_AMP * np.sin(ph)                     # passive, lags stroke
    fig = plt.figure(figsize=(7.2, 6.0), dpi=110)
    ax = fig.add_subplot(111, projection="3d")
    for mirror in (False, True):                        # right + left wing
        mp = deform(membrane, stroke, pitch, twist, mirror)
        ax.add_collection3d(Poly3DCollection([mp], facecolors=(0.45, 0.7, 0.95, 0.30),
                                             edgecolors=(0.2, 0.35, 0.55, 0.5), lw=0.6))
        segs = []
        for v in veins3d:
            w = deform(v, stroke, pitch, twist, mirror)
            segs.extend([[w[j], w[j+1]] for j in range(len(w)-1)])
        ax.add_collection3d(Line3DCollection(segs, colors=(0.15, 0.15, 0.18), lw=0.5))
    # simple body along the chord (y) at the root
    ax.plot([0, 0], [-6, 9], [0, 0], color="#222", lw=6, solid_capstyle="round")
    ax.set_xlim(-50, 50); ax.set_ylim(-28, 28); ax.set_zlim(-40, 40)
    ax.set_box_aspect((100, 56, 80)); ax.view_init(elev=18, azim=-60)
    ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    frames.append(Image.fromarray(buf))
    plt.close(fig)
    print(f"frame {i+1}/{N_FRAMES}")

out = ROOT / "03_cad" / "flap.gif"
frames[0].save(out, save_all=True, append_images=frames[1:],
               duration=55, loop=0, optimize=True)
print(f"saved: {out}  ({N_FRAMES} frames)")
