"""Scenario C (two thin ribbons, 5% each, opposite signs). One-stage vs two-stage SCAD scalar-on-function regression, one seed per call:  python run_sof_seeds.py SEED
One-stage: SCAD fit.  Two-stage: refit on the SCAD support with the roughness penalty only.
Both come from the same stage-1 fit, on the same data, grid and CV folds.
Tuning rules for (gamma, lambda), applied to each estimator: cv, cv1se (sparsest within 1 SE of the CV minimum), bic,
bic_lam (gamma by CV, then lambda by BIC at that gamma); oracle = smallest ISE on the grid.
Support metrics are area-weighted.  The full grid is saved too, so other rules can be tried without refitting."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, igl, scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import dijkstra

PATH = "/work/msanim/sof_2stage/fpca_4k.npz"
SEED = int(sys.argv[1])
OUT = Path(f"/work/msanim/sof_scenC/sof_seed{SEED}.csv")
GRID = Path(f"/work/msanim/sof_scenC/grid/sof_grid_seed{SEED}.csv")
N, KAPPA, TAU, SNR = 200, 0.1, 100.0, 4.0
GAMMAS = [30, 100, 300, 550, 1000, 1800, 3000, 10000]
LAMBDAS = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8]
A_SCAD, MAXIT, TOL, FOLDS = 3.7, 100, 1e-6, 5

# ---------- mesh, FEM matrices, true beta, data generator ----------
fpca = np.load(PATH, allow_pickle=True)["arr_0"].item()
verts, tris = np.asarray(fpca["coordinates"], float), np.asarray(fpca["faces"], np.int64)
cortex = np.any(np.asarray(fpca["eigen_funcs"])[:, :10] != 0, axis=1)
p, c_idx = len(verts), np.flatnonzero(cortex)
K = -igl.cotmatrix(verts, tris).tocsr()
M = igl.massmatrix(verts, tris, igl.MASSMATRIX_TYPE_FULL).tocsr()
w = igl.massmatrix(verts, tris, igl.MASSMATRIX_TYPE_VORONOI).diagonal()

LENGTH, AREA = 15, 0.05         # ribbon length (in mean edge lengths) and cortical-area fraction of each ribbon
E = igl.edges(tris)
E = E[cortex[E].all(1)]                                        # cortex edges only
L = np.linalg.norm(verts[E[:, 0]] - verts[E[:, 1]], axis=1)
h = L.mean()
G = sp.coo_matrix((L, (E[:, 0], E[:, 1])), shape=(p, p)).tocsr()


def ribbon(a):
    """Thin band along a shortest path from vertex a, covering AREA of the cortex; linear (tent) profile across it."""
    da, pred = dijkstra(G, directed=False, indices=a, return_predecessors=True)
    path = [c_idx[np.argmin(np.abs(da[c_idx] - LENGTH * h))]]
    while path[-1] != a:
        path.append(pred[path[-1]])
    d = dijkstra(G, directed=False, indices=path, min_only=True)
    o = c_idx[np.argsort(d[c_idx])]
    wid = d[o][np.searchsorted(np.cumsum(w[o]) / w[c_idx].sum(), AREA)]
    return np.where(cortex, np.maximum(1 - d / wid, 0.0), 0.0), d, wid


r1, d1, w1 = ribbon(np.random.default_rng(1).permutation(c_idx)[0])
r2, _, w2 = ribbon(c_idx[np.argmax(np.where(np.isfinite(d1[c_idx]), d1[c_idx], -1))])   # farthest from ribbon 1
assert not ((r1 > 0) & (r2 > 0)).any(), "ribbons overlap"
beta = r1 - r2                                                 # scenario C: one positive, one negative ribbon
beta /= np.sqrt(beta @ (M @ beta))
print(f"scenario C: half-widths {w1 / h:.1f} and {w2 / h:.1f} edges, "
      f"areas {w[r1 > 0].sum() / w[c_idx].sum():.3f} + {w[r2 > 0].sum() / w[c_idx].sum():.3f}")
gp = splu((KAPPA**2 * M[c_idx][:, c_idx] + K[c_idx][:, c_idx]).tocsc())


def gen(seed):
    rng = np.random.default_rng(seed)
    xi = np.sqrt(w[c_idx])[:, None] * rng.standard_normal((len(c_idx), N))
    X = np.zeros((N, p))
    X[:, c_idx] = gp.solve(xi).T / TAU
    signal = X @ (M @ beta)
    return X, 1.0 + signal + np.sqrt(signal.var() / SNR) * rng.standard_normal(N)


# ---------- fit: one-stage SCAD and its refit ----------
area = igl.doublearea(verts, tris) / 2
rows, cols = np.repeat(tris, 3, axis=1).ravel(), np.tile(tris, 3).ravel()
local = (np.ones((3, 3)) + np.eye(3)).ravel() / 12           # element mass matrix / |tau|


def rms_tri(c):
    ct = c[tris]
    return np.sqrt((ct.sum(1) ** 2 + (ct ** 2).sum(1)) / 12)


def scad_deriv(r, lam):
    return lam * ((r <= lam) + np.maximum(A_SCAD * lam - r, 0) / ((A_SCAD - 1) * lam) * (r > lam))


def solve(Z, yc, A, act):
    """c = (Z'Z/n + A)^-1 Z'y/n on the active vertices (Woodbury), zero elsewhere. Also returns tr(hat matrix)."""
    Za, m = Z[:, act], len(yc)
    B = splu(A[act][:, act].tocsc()).solve(Za.T)
    H = np.linalg.solve(m * np.eye(m) + Za @ B, np.column_stack([yc, Za @ B]))
    c = np.zeros(p)
    c[act] = B @ H[:, 0]
    return c, np.trace(H[:, 1:])


def fit(Xtr, ytr, g, lam_frac):
    """Returns {"one": (beta0, c), "two": (beta0, c)} and df (roughness-only smoother on the support)."""
    xbar, ybar = Xtr.mean(0), ytr.mean()
    Z, yc = np.asarray((Xtr - xbar) @ M), ytr - ybar
    gamma = g * (Z ** 2).sum() / len(ytr) / K[c_idx][:, c_idx].diagonal().sum()
    act = c_idx
    c, df = solve(Z, yc, gamma * K, act)                      # smooth fit (lambda = 0)
    c2 = c
    lam = lam_frac * rms_tri(c).max()
    if lam > 0:
        for _ in range(MAXIT):                                # stage 1: SCAD by LQA
            r = rms_tri(c)
            zero = r < 1e-3 * lam                             # triangles shrunk to zero
            off = np.zeros(p, bool); off[tris[zero]] = True
            act = act[~off[act]]
            if len(act) == 0:
                c, c2, df = np.zeros(p), np.zeros(p), 0.0; break
            q = np.where(zero, 0.0, 0.5 * scad_deriv(r, lam) / np.maximum(r, 1e-300)) * area
            S = sp.csr_matrix((np.outer(q, local).ravel(), (rows, cols)), shape=(p, p))
            c_new, _ = solve(Z, yc, gamma * K + S, act)
            done = np.abs(c_new - c).max() < TOL * np.abs(c).max()
            c = c_new
            if done:
                break
        if len(act):
            c2, df = solve(Z, yc, gamma * K, act)             # stage 2: refit on the support, no SCAD
    return {"one": (ybar - xbar @ (M @ c), c), "two": (ybar - xbar @ (M @ c2), c2)}, df + 1


# ---------- grid: full-data fit (BIC, truth metrics) and 5-fold CV, for both estimators ----------
X, y = gen(SEED)
n = len(y)
folds = np.array_split(np.random.default_rng(SEED).permutation(n), FOLDS)
wc, t = np.where(cortex, w, 0.0), beta != 0                   # area weights on the cortex, true support
res = {"one": [], "two": []}
for g in GAMMAS:
    for lf in LAMBDAS:
        full, df = fit(X, y, g, lf)
        sq = {s: np.empty(n) for s in res}
        for va in folds:
            tr = np.setdiff1d(np.arange(n), va)
            fk, _ = fit(X[tr], y[tr], g, lf)
            for s in res:
                sq[s][va] = (y[va] - fk[s][0] - X[va] @ (M @ fk[s][1])) ** 2
        for s in res:
            b0, c = full[s]
            est, err = c != 0, c - beta
            res[s].append(dict(
                gamma=g, lam=lf, cv=sq[s].mean(), se=sq[s].std(ddof=1) / np.sqrt(n),
                bic=n * np.log(np.mean((y - b0 - X @ (M @ c)) ** 2)) + np.log(n) * df,
                nonzero=wc[est].sum() / wc.sum(), ise=err @ (M @ err),
                sens=wc[est & t].sum() / wc[t].sum(), spec=wc[~est & ~t].sum() / wc[~t].sum(),
                dice=2 * wc[est & t].sum() / (wc[est].sum() + wc[t].sum())))

# ---------- tuning rules ----------
out = []
for s, name in [("one", "One-stage"), ("two", "Two-stage")]:
    cv = min(res[s], key=lambda r: r["cv"])
    picks = {"cv": cv,
             "cv1se": min([r for r in res[s] if r["cv"] <= cv["cv"] + cv["se"]], key=lambda r: (r["nonzero"], r["cv"])),
             "bic": min(res[s], key=lambda r: r["bic"]),
             "bic_lam": min([r for r in res[s] if r["gamma"] == cv["gamma"]], key=lambda r: r["bic"]),
             "oracle": min(res[s], key=lambda r: r["ise"])}
    for rule, r in picks.items():
        out.append(dict(seed=SEED, stage=name, rule=rule,
                        **{k: r[k] for k in ["gamma", "lam", "nonzero", "ise", "sens", "spec", "dice"]}))
df_out = pd.DataFrame(out)
df_out.to_csv(OUT, index=False)
GRID.parent.mkdir(exist_ok=True)
pd.concat([pd.DataFrame(res[s]).assign(seed=SEED, stage=name) for s, name in [("one", "One-stage"), ("two", "Two-stage")]]
          ).to_csv(GRID, index=False)
print(f"true support (area) {wc[t].sum() / wc.sum():.3f}")
print(df_out.round(3).to_string(index=False))
print(f"Saved: {OUT}")
