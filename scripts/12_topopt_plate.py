"""Step 12: PLATE-BENDING topology optimization (physically correct for a wing).

The wing is a thin plate loaded out-of-plane (aero/inertia pressure). We use the
non-conforming ACM rectangular Kirchhoff plate element (4 nodes x 3 DOF: w, theta_x,
theta_y), SIMP on bending stiffness, pressure load, root clamped.
Result: optimal spar/rib (vein-like) layout for bending stiffness -> 04_topopt/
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

nelx, nely = 200, 60
volfrac, penal, rmin = 0.40, 3.0, 2.4
E0, Emin, nu = 1.0, 1e-9, 0.3
MAXITER = 70
dx = dy = 1.0

# ---- wing mask, element e = elx*nely + ely ----
xs, ys = outline[:, 0], outline[:, 1]
gx = (xs - xs.min()) / (xs.max() - xs.min()) * (nelx - 1)
gy = (ys - ys.min()) / (ys.max() - ys.min()) * (nely - 1)
m = np.zeros((nely, nelx), np.uint8)
cv2.fillPoly(m, [np.stack([gx, gy], 1).astype(np.int32)], 1)
active = (m.T.reshape(nelx * nely) > 0)
print(f"grid {nelx}x{nely}, active: {active.sum()}/{active.size}")

# ---- ACM plate element stiffness (numerical, basis -> curvature) ----
def Ke_plate(dx, dy, nu):
    nodes = [(0, 0), (dx, 0), (dx, dy), (0, dy)]
    b   = lambda x, y: np.array([1, x, y, x*x, x*y, y*y, x**3, x*x*y, x*y*y, y**3, x**3*y, x*y**3])
    bx  = lambda x, y: np.array([0, 1, 0, 2*x, y, 0, 3*x*x, 2*x*y, y*y, 0, 3*x*x*y, y**3])
    by  = lambda x, y: np.array([0, 0, 1, 0, x, 2*y, 0, x*x, 2*x*y, 3*y*y, x**3, 3*x*y*y])
    bxx = lambda x, y: np.array([0, 0, 0, 2, 0, 0, 6*x, 2*y, 0, 0, 6*x*y, 0])
    byy = lambda x, y: np.array([0, 0, 0, 0, 0, 2, 0, 0, 2*x, 6*y, 0, 6*x*y])
    bxy = lambda x, y: np.array([0, 0, 0, 0, 1, 0, 0, 2*x, 2*y, 0, 3*x*x, 3*y*y])
    A = np.zeros((12, 12))
    for i, (x, y) in enumerate(nodes):
        A[3*i+0] = b(x, y)
        A[3*i+1] = by(x, y)        # theta_x =  dw/dy
        A[3*i+2] = -bx(x, y)       # theta_y = -dw/dx
    C = np.linalg.inv(A)
    D = 1/(1-nu**2)*np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1-nu)/2]])
    gp = np.array([-np.sqrt(3/5), 0, np.sqrt(3/5)]); gw = np.array([5/9, 8/9, 5/9])
    Ke = np.zeros((12, 12))
    for a in range(3):
        for c in range(3):
            x = (gp[a]+1)/2*dx; y = (gp[c]+1)/2*dy
            w = gw[a]*gw[c]*(dx/2)*(dy/2)
            B = np.vstack([bxx(x, y), byy(x, y), 2*bxy(x, y)]) @ C
            Ke += w*(B.T @ D @ B)
    return Ke
KE = Ke_plate(dx, dy, nu)

# ---- connectivity (3 dof/node) ----
def nid(i, j):
    return i*(nely+1) + j
ndof = 3*(nelx+1)*(nely+1)
edofMat = np.zeros((nelx*nely, 12), dtype=int)
for elx in range(nelx):
    for ely in range(nely):
        e = elx*nely + ely
        ns = [nid(elx, ely), nid(elx+1, ely), nid(elx+1, ely+1), nid(elx, ely+1)]
        edofMat[e] = np.array([[3*n, 3*n+1, 3*n+2] for n in ns]).flatten()
iK = np.kron(edofMat, np.ones((12, 1))).flatten()
jK = np.kron(edofMat, np.ones((1, 12))).flatten()

# ---- density filter ----
rc = int(np.ceil(rmin))
nf = nelx*nely*(2*rc+1)**2
iH = np.zeros(nf); jH = np.zeros(nf); sH = np.zeros(nf); cc = 0
for i in range(nelx):
    for j in range(nely):
        e1 = i*nely + j
        for k in range(max(i-rc, 0), min(i+rc+1, nelx)):
            for l in range(max(j-rc, 0), min(j+rc+1, nely)):
                sH[cc] = max(0, rmin-np.hypot(i-k, j-l))
                iH[cc] = e1; jH[cc] = k*nely+l; cc += 1
H = coo_matrix((sH[:cc], (iH[:cc], jH[:cc])), shape=(nelx*nely, nelx*nely)).tocsc()
Hs = np.asarray(H.sum(1)).flatten()

# ---- BC: clamp root (elx=0 nodes), load: uniform pressure on active elements ----
fixed = np.array([d for j in range(nely+1) for d in (3*nid(0, j), 3*nid(0, j)+1, 3*nid(0, j)+2)])
free = np.setdiff1d(np.arange(ndof), fixed)
F = np.zeros(ndof)
for e in np.where(active)[0]:
    for n in edofMat[e, 0::3]:          # w dof of the 4 nodes
        F[n] += -1.0
F /= max(1, abs(F).sum())

# ---- SIMP / OC ----
x = np.where(active, volfrac, 0.0); xPhys = x.copy()
KEf = KE.flatten()
for it in range(MAXITER):
    sK = (KEf[:, None]*(Emin + xPhys**penal*(E0-Emin))[None, :]).flatten(order='F')
    K = coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()
    U = np.zeros(ndof)
    U[free] = spsolve(K[free, :][:, free], F[free])
    ce = (np.dot(U[edofMat], KE)*U[edofMat]).sum(1)
    c = ((Emin + xPhys**penal*(E0-Emin))*ce).sum()
    dc = np.asarray(H*((-penal*xPhys**(penal-1)*(E0-Emin)*ce)/Hs)).flatten()
    dv = np.asarray(H*(np.ones(nelx*nely)/Hs)).flatten()
    l1, l2, move, nact = 0.0, 1e9, 0.2, active.sum()
    while (l2-l1)/(l1+l2+1e-12) > 1e-3:
        lmid = 0.5*(l1+l2)
        xnew = x.copy()
        cand = x*np.sqrt(np.maximum(0, -dc/(dv*lmid+1e-12)))
        xnew[active] = np.maximum(0.001, np.minimum(1.0,
                       np.minimum(x[active]+move, cand[active])))
        xPhys = np.asarray(H*xnew/Hs).flatten(); xPhys[~active] = 0.0
        if xPhys[active].sum() > volfrac*nact:
            l1 = lmid
        else:
            l2 = lmid
    change = np.max(np.abs(xnew-x)); x = xnew
    if it % 5 == 0 or it == MAXITER-1:
        print(f"it {it:3d}  compliance {c:10.4f}  vol {xPhys[active].mean():.3f}  change {change:.3f}")
    if change < 0.01:
        print("converged"); break

dens = xPhys.reshape(nelx, nely).T
np.save(outdir / "density_plate.npy", dens)
fig, ax = plt.subplots(figsize=(15, 5))
ax.imshow(-dens, cmap="gray", origin="lower", interpolation="bilinear")
ax.set_title(f"PLATE-bending topology opt  |  vol={volfrac} penal={penal}  c={c:.2f}")
ax.axis("off")
fig.savefig(outdir / "topopt_plate_result.png", dpi=130, bbox_inches="tight")
print("saved: 04_topopt/density_plate.npy, topopt_plate_result.png")
