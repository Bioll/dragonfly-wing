"""Step 4: skeleton raster -> vector polyline network.

- build a graph from the skeleton (nodes = junctions/endpoints, edges = vein
  segments with their pixel paths)
- prune short dangling spurs
- simplify each segment with Douglas-Peucker
- save a vector preview + the polyline network (npz) for DXF export
"""
from pathlib import Path
import numpy as np
from PIL import Image
import sknw
import networkx as nx
from shapely.geometry import LineString
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
skel_img = ROOT / "01_vectorize" / "skeleton_clean.png"
outdir = ROOT / "02_curves"
outdir.mkdir(exist_ok=True)

SPUR_LEN     = 14    # px: dangling segments shorter than this are pruned
SIMPLIFY     = 1.6   # px: Douglas-Peucker tolerance
MIN_COMP_LEN = 90    # px: drop whole graph components shorter than this
                     #     (isolated label remnants & pointer lines)

skel = np.asarray(Image.open(skel_img).convert("L")) < 128   # True = vein
graph = sknw.build_sknw(skel, multi=True)
print(f"raw graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

def edge_len(pts):
    d = np.diff(pts, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum())

# --- drop small disconnected components (label/pointer remnants) ---
comp_lens = []
drop_nodes = []
for comp in nx.connected_components(graph):
    sub = graph.subgraph(comp)
    L = sum(edge_len(d["pts"]) for *_ , d in sub.edges(keys=True, data=True))
    comp_lens.append(L)
    if L < MIN_COMP_LEN:
        drop_nodes.extend(comp)
comp_lens.sort(reverse=True)
print(f"components: {len(comp_lens)}, "
      f"top lengths: {[round(x) for x in comp_lens[:6]]}, "
      f"dropping {sum(1 for x in comp_lens if x < MIN_COMP_LEN)} small ones")
graph.remove_nodes_from(drop_nodes)

# --- prune short spurs (iterative) ---
for _ in range(6):
    deg = dict(graph.degree())
    to_drop = []
    for u, v, k, data in graph.edges(keys=True, data=True):
        if u == v:
            continue
        if (deg[u] == 1 or deg[v] == 1) and edge_len(data["pts"]) < SPUR_LEN:
            to_drop.append((u, v, k))
    if not to_drop:
        break
    graph.remove_edges_from(to_drop)
    graph.remove_nodes_from([n for n in graph.nodes if graph.degree(n) == 0])
print(f"after prune: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

# --- simplify each segment; collect polylines as (x, y) in image coords ---
polylines = []
total_len = 0.0
for u, v, data in graph.edges(data=True):
    pts = data["pts"]                       # (row=y, col=x)
    xy = np.column_stack([pts[:, 1], pts[:, 0]]).astype(float)
    if len(xy) >= 2:
        line = LineString(xy).simplify(SIMPLIFY, preserve_topology=False)
        xy = np.asarray(line.coords)
    if len(xy) >= 2:
        polylines.append(xy)
        total_len += edge_len(xy[:, ::-1])

print(f"polylines: {len(polylines)}, total length: {total_len:.0f} px")
vsum = sum(len(p) for p in polylines)
print(f"total vertices: {vsum}")

# --- save network (object array of (N,2) arrays) ---
np.savez(outdir / "vein_network.npz",
         polylines=np.array(polylines, dtype=object),
         img_h=skel.shape[0], img_w=skel.shape[1])

# --- vector preview (y flipped to normal orientation) ---
H = skel.shape[0]
fig, ax = plt.subplots(figsize=(16, 6))
for xy in polylines:
    ax.plot(xy[:, 0], H - xy[:, 1], "-", color="#111", lw=0.7)
ax.set_aspect("equal"); ax.axis("off")
ax.set_title(f"forewing vein network  |  {len(polylines)} segments, "
             f"{vsum} vertices")
fig.savefig(outdir / "vector_preview.png", dpi=130, bbox_inches="tight")
print("saved: vein_network.npz, vector_preview.png")
