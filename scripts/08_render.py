import numpy as np, trimesh, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
m = trimesh.load("03_cad/forewing.stl")
tris = m.vertices[m.faces]                      # (F,3,3)
n = m.face_normals
light = np.array([0.3, -0.4, 0.85]); light = light/np.linalg.norm(light)
shade = np.clip(n @ light, 0.15, 1.0)
base = np.array([0.78, 0.55, 0.28])             # amber
colors = base[None, :] * shade[:, None]
fig = plt.figure(figsize=(15, 5.5))
ax = fig.add_subplot(111, projection="3d")
pc = Poly3DCollection(tris, facecolors=np.clip(colors, 0, 1), linewidths=0)
ax.add_collection3d(pc)
ax.set_xlim(0, 48); ax.set_ylim(-3, 15); ax.set_zlim(-9, 9)
ax.set_box_aspect((48, 18, 18)); ax.view_init(elev=42, azim=-72)
ax.set_axis_off()
fig.savefig("03_cad/render.png", dpi=120, bbox_inches="tight")
print("render saved")
