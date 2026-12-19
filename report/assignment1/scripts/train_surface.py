import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.cm as cm
data = pd.read_csv(sys.argv[1], header=None).values.T
d = [8, 7, 6, 4, 3]
T = sum(di * data[:, 2 + i] for i, di in enumerate(d)) / sum(d)
X = data[:, 0:2]
idx = np.random.default_rng(7).permutation(13600)
xtr, ytr = X[idx[:2000]], T[idx[:2000]]
xte, yte = X[idx[2000:3000]], T[idx[2000:3000]]
print("train var", ytr.var(), "test var", yte.var(), "range", T.min(), T.max())
fig, ax = plt.subplots(figsize=(4.6, 4.2), subplot_kw={"projection": "3d"})
ax.plot_trisurf(xtr[:, 0], xtr[:, 1], ytr, cmap=cm.viridis, vmin=T.min(), vmax=T.max())
ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.set_zlabel("$T_{new}$")
ax.set_title("Training set (2000 points)")
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=200, bbox_inches="tight")
