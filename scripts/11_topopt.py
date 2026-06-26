"""Step 11: 2D structural topology optimization of the wing planform (SIMP).

Classic density-based SIMP (Andreassen et al. 2011, 88-line) adapted to:
  - design domain = the dragonfly forewing planform (outside = passive void)
  - boundary    = root (left edge) clamped
  - load        = distributed transverse load over the wing (aero/inertia proxy)
  - objective   = minimize compliance s.t. volume fraction
Result: optimal stiffener (vein-like) material layout -> 04_topopt/
"""
from pathlib import Path
import numpy as np
import cv2
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
outdir = ROOT / "04_topopt"; outdir.mkdir(exist_ok=True)
net = np.load(ROOT / "02_curves" / "vein_network.npz", allow_pickle=True)
outline = net["outline"]

# ---- parameters ----
nelx, nely = 260, 78
volfrac, penal, rmin = 0.40, 3.0, 2.4
E0, Emin, nu = 1.0, 1e-9, 0.3
MAXITER = 80

# ---- wing mask on the element grid (element e = elx*nely + ely) ----
xs, ys = outline[:, 0], outline[:, 1]
gx = (xs - xs.min()) / (xs.max() - xs.min()) * (nelx - 1)
gy = (ys - ys.min()) / (ys.max() - ys.min()) * (nely - 1)
m = np.zeros((nely, nelx), np.uint8)
cv2.fillPoly(m, [np.stack([gx, gy], 1).astype(np.int32)], 1)
active = (m.T.reshape(nelx * nely) > 0)          # column-major (x outer)
print(f"grid {nelx}x{nely}, active elements: {active.sum()}/{active.size}")

# ---- element stiffness (Q4, plane stress) ----
def lk():
    k = np.array([1/2-nu/6, 1/8+nu/8, -1/4-nu/12, -1/8+3*nu/8,
                  -1/4+nu/12, -1/8-nu/8, nu/6, 1/8-3*nu/8])
    return E0/(1-nu**2)*np.array([
        [k[0],k[1],k[2],k[3],k[4],k[5],k[6],k[7]],
        [k[1],k[0],k[7],k[6],k[5],k[4],k[3],k[2]],
        [k[2],k[7],k[0],k[5],k[6],k[3],k[4],k[1]],
        [k[3],k[6],k[5],k[0],k[7],k[2],k[1],k[4]],
        [k[4],k[5],k[6],k[7],k[0],k[1],k[2],k[3]],
        [k[5],k[4],k[3],k[2],k[1],k[0],k[7],k[6]],
        [k[6],k[3],k[4],k[1],k[2],k[7],k[0],k[5]],
        [k[7],k[2],k[1],k[4],k[3],k[6],k[5],k[0]]])
KE = lk()

ndof = 2*(nelx+1)*(nely+1)
edofMat = np.zeros((nelx*nely, 8), dtype=int)
for elx in range(nelx):
    for ely in range(nely):
        el = ely + elx*nely
        n1 = (nely+1)*elx + ely
        n2 = (nely+1)*(elx+1) + ely
        edofMat[el] = [2*n1, 2*n1+1, 2*n2, 2*n2+1, 2*n2+2, 2*n2+3, 2*n1+2, 2*n1+3]
iK = np.kron(edofMat, np.ones((8, 1))).flatten()
jK = np.kron(edofMat, np.ones((1, 8))).flatten()

# ---- density filter ----
nf = int(nelx*nely*((2*(np.ceil(rmin)-1)+1)**2))
iH = np.zeros(nf); jH = np.zeros(nf); sH = np.zeros(nf); cc = 0
for i in range(nelx):
    for j in range(nely):
        e1 = i*nely + j
        for k2 in range(max(i-int(np.ceil(rmin))+1, 0), min(i+int(np.ceil(rmin)), nelx)):
            for l2 in range(max(j-int(np.ceil(rmin))+1, 0), min(j+int(np.ceil(rmin)), nely)):
                e2 = k2*nely + l2
                iH[cc] = e1; jH[cc] = e2
                sH[cc] = max(0, rmin-np.sqrt((i-k2)**2+(j-l2)**2)); cc += 1
H = coo_matrix((sH, (iH, jH)), shape=(nelx*nely, nelx*nely)).tocsc()
Hs = np.asarray(H.sum(1)).flatten()

# ---- boundary: clamp root (left column nodes), load: distributed downward ----
fixed = np.array([2*j for j in range(nely+1)] + [2*j+1 for j in range(nely+1)])
free = np.setdiff1d(np.arange(ndof), fixed)
F = np.zeros(ndof)
# distributed transverse (-y) load on all nodes belonging to active elements
node_load = np.zeros((nelx+1)*(nely+1), dtype=bool)
for el in np.where(active)[0]:
    node_load[edofMat[el, 1::2]//2] = True
F[2*np.where(node_load)[0]+1] = -1.0
F /= max(1, node_load.sum())

# ---- SIMP optimization (OC) ----
x = np.where(active, volfrac, 0.0)
xPhys = x.copy()
for it in range(MAXITER):
    sK = (KE.flatten()[:, None] *
          (Emin + xPhys**penal*(E0-Emin))[None, :]).flatten(order='F')
    K = coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()
    K = K[free, :][:, free]
    U = np.zeros(ndof)
    U[free] = spsolve(K, F[free])
    ce = (np.dot(U[edofMat], KE) * U[edofMat]).sum(1)
    c = ((Emin + xPhys**penal*(E0-Emin)) * ce).sum()
    dc = (-penal * xPhys**(penal-1) * (E0-Emin)) * ce
    dv = np.ones(nelx*nely)
    dc = np.asarray(H*(dc/Hs))
    dv = np.asarray(H*(dv/Hs))
    # OC update on active elements only
    l1, l2, move = 0, 1e9, 0.2
    nact = active.sum()
    while (l2-l1)/(l1+l2+1e-12) > 1e-3:
        lmid = 0.5*(l1+l2)
        xnew = np.zeros_like(x)
        upd = np.maximum(0.0, np.minimum(1.0, np.minimum(x+move,
              x*np.sqrt(np.maximum(0, -dc/(dv*lmid+1e-12))))))
        xnew[active] = np.maximum(0.001, np.minimum(1.0,
              np.minimum(x[active]+move, upd[active])))
        xPhys = np.asarray(H*xnew/Hs).flatten()
        xPhys[~active] = 0.0
        if xPhys[active].sum() > volfrac*nact:
            l1 = lmid
        else:
            l2 = lmid
    change = np.max(np.abs(xnew-x)); x = xnew
    if it % 5 == 0 or it == MAXITER-1:
        print(f"it {it:3d}  compliance {c:9.3f}  vol {xPhys[active].mean():.3f}  change {change:.3f}")
    if change < 0.01:
        print("converged"); break

# ---- save ----
dens = xPhys.reshape(nelx, nely).T          # (nely, nelx)
np.save(outdir / "density.npy", dens)
fig, ax = plt.subplots(figsize=(15, 5))
ax.imshow(-dens, cmap="gray", origin="lower", interpolation="bilinear")
ax.set_title(f"topology optimization  |  vol={volfrac}  penal={penal}  "
             f"compliance={c:.1f}")
ax.axis("off")
fig.savefig(outdir / "topopt_result.png", dpi=130, bbox_inches="tight")
print(f"saved: 04_topopt/density.npy, topopt_result.png")
