"""Figures for report sections 2.2 and 2.3.

Usage: python make_figures_2.py <folder with the Assignment 2 notebooks> <output folder>
The toy ARD example and the SOMs are recomputed by running the code of the notebooks (same seeds)
and checked against the numbers printed there. The Diabetes and Ionosphere results are the
numbers printed in the notebooks.
"""
import contextlib, io, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

src, out = sys.argv[1:3]
MM = 1 / 25.4


def run(notebook, cells):
    """Run some code cells of a notebook without showing their plots or output."""
    nb = json.load(open(f"{src}/{notebook}.ipynb"))["cells"]
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for i in cells:
            code = "".join(nb[i]["source"]).replace("import openml\n", "")
            exec(code, ns)
    plt.close("all")
    return ns


ard = run("ARD", [1, 4, 6])
S = run("som", [1, 2, 4, 5, 6, 8, 9, 18, 19, 23, 24, 25, 31, 32])
nb = json.load(open(f"{src}/som.ipynb"))["cells"]
cell = lambda i: exec("".join(nb[i]["source"]), S)
S["X_petal"] = S["X_iris"][:, 2:]
cell(43)
for i in (49, 50):
    cell(i)
final = dict(size=9, neighborhood="triangle", sigma=1, standardize=False, learning_rate=0.5, n_iter=500)
pred, som_final = S["fit_and_classify"](S["X_sub"], S["y_sub"], S["X_test"], seed=0, **final)

# checks against the printed results
w, ols, tru = ard["ard_toy"].coef_, ard["ols_toy"].coef_, ard["w_true"]
print("ARD zeros", (w == 0).sum(), "(71)  w mse", ((w - tru) ** 2).mean().round(4), ((ols - tru) ** 2).mean().round(4), "(.0002 .0816)")
irr = np.setdiff1d(np.arange(100), ard["relevant"])
print("largest irrelevant weight: ARD", abs(w[irr]).max().round(3), "OLS", abs(ols[irr]).max().round(3))
print("U-matrix QE", round(S["som_iris"].quantization_error(S["X_iris"]), 3), "(.252)", "row 5:", S["u_matrix"][5].round(2))
print("NMI", round(S["nmi_best"], 3), "(.880)", " final SOM test acc", (pred == S["y_test"]).mean().round(3), "(.967)")

plt.rcdefaults()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
                     "ytick.major.size": 2, "text.color": "#222222", "axes.labelcolor": "#222222",
                     "axes.titlesize": 7.5, "axes.titlepad": 3})
BLUE, ORANGE, AQUA, YELLOW, GREEN, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#008a17", "#6a4ce2"


def save(fig, name):
    fig.savefig(f"{out}/{name}.png", dpi=500)
    plt.close(fig)


# --- 2.2: epochs per optimizer ----------------------------------------------------------
def printed(notebook, i):
    rows = {}
    n = json.load(open(f"{src}/{notebook}.ipynb"))["cells"]
    for line in "".join(n[i]["outputs"][0]["data"]["text/plain"]).splitlines()[2:]:
        *name, a, b, c, d, e, f, g, h = line.split()
        rows[" ".join(name)] = [float(v) for v in (a, b, c, d, e, f, g, h)]
    return rows


epochs = [5, 10, 25, 50, 100, 200, 500, 1000]
style = {"adam (lr 0.001)": ("Adam", BLUE, "o-"), "lbfgs": ("L-BFGS", ORANGE, "s-"),
         "sgd (lr 0.001)": ("SGD, $\\eta$ = 0.001", "#b9a7f5", "^-"), "sgd (lr 0.01)": ("SGD, $\\eta$ = 0.01", "#8f77ea", "^-"),
         "sgd (lr 0.1)": ("SGD, $\\eta$ = 0.1", "#4a2fb8", "^-")}
fig, axes = plt.subplots(1, 2, figsize=(160 * MM, 38 * MM), layout="constrained")
for ax, i, lr, t, lo in [(axes[0], 41, .880, "Ionosphere", .55), (axes[1], 76, .756, "Diabetes", .49)]:
    for k, v in printed("classification", i).items():
        name, c, m = style[k]
        ax.plot(epochs, v, m, color=c, lw=1.1, ms=2.6, label=name)
    ax.axhline(lr, color="#666666", ls=":", lw=1, label="Logistic regression")
    ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(epochs, epochs)
    ax.set_title(t); ax.set_xlabel("Number of epochs (log scale)")
    ax.grid(color="#e6e6e6", lw=0.4); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Validation accuracy")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=6, frameon=False, fontsize=6.2, handlelength=1.8, columnspacing=1.2)
save(fig, "a2_epochs")

# --- 2.2: ARD against OLS on the toy example -----------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(88 * MM, 40 * MM), layout="constrained", sharex=True, sharey=True)
for ax, name, coef, c in [(axes[0], "ARD", w, BLUE), (axes[1], "OLS", ols, "#7d8790")]:
    ax.bar(range(100), coef, color=c, width=0.8)
    ax.scatter(ard["relevant"], tru[ard["relevant"]], color=ORANGE, s=9, zorder=3, lw=0, label="true weight (relevant inputs)")
    ax.axhline(0, color="#222222", lw=0.4); ax.set_ylabel(f"{name} weight")
    ax.grid(axis="y", color="#e6e6e6", lw=0.4); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
axes[1].set_xlabel("Input"); axes[0].legend(frameon=False, fontsize=6.2, loc="upper right", handletextpad=0.2)
axes[0].set_xlim(-1, 100)
save(fig, "a2_ard_toy")

# --- 2.2: ARD weights on Diabetes (printed numbers) ----------------------------------------
names = ["Glucose", "BMI", "Pregnancies", "DiabetesPedigree", "SkinThickness", "BloodPressure", "Insulin", "Age"]
a = [.197, .088, .082, .055, 0, 0, 0, 0]; o = [.194, .096, .076, .058, -.004, -.010, .001, .020]
fig, ax = plt.subplots(figsize=(68 * MM, 35 * MM), layout="constrained")
y = np.arange(8)
ax.barh(y - .19, a, .36, color=BLUE, label="ARD"); ax.barh(y + .19, o, .36, color="#7d8790", label="OLS")
ax.set_yticks(y, names); ax.invert_yaxis(); ax.axvline(0, color="#222222", lw=0.4)
ax.set_xlabel("Weight (standardized inputs)"); ax.legend(frameon=False, loc="lower right", fontsize=6.5)
ax.grid(axis="x", color="#e6e6e6", lw=0.4); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
save(fig, "a2_ard_diab")


# --- 2.3: two moons ---------------------------------------------------------------------------
def grid(ax, W, title):
    X = S["X_moons"]
    ax.scatter(*X.T, s=2, color="#84b9f3", lw=0)
    ax.plot(W[:, :, 0], W[:, :, 1], color="#333333", lw=0.45); ax.plot(W[:, :, 0].T, W[:, :, 1].T, color="#333333", lw=0.45)
    ax.scatter(W[:, :, 0], W[:, :, 1], s=5, color=ORANGE, zorder=3, lw=0)
    ax.set_title(title, fontsize=6.8); ax.set_xticks([]); ax.set_yticks([])


fig, axes = plt.subplots(1, 6, figsize=(160 * MM, 29 * MM), layout="constrained", sharex=True, sharey=True)
MiniSom, order = S["MiniSom"], S["order"]
m = MiniSom(6, 6, 2, sigma=2, learning_rate=0.5, random_seed=0)
panels = {0: (0, "before training"), 50: (1, "after 50 samples"), 1000: (2, "after 1000"), 5000: (3, "after 5000")}
for t in range(5001):
    if t in panels:
        grid(axes[panels[t][0]], m.get_weights().copy(), panels[t][1])
    if t < 5000:
        x = S["X_moons"][order[t]]
        m.update(x, m.winner(x), t, 5000)
print("moons QE", round(m.quantization_error(S["X_moons"]), 3), "(.099)")
for ax, s in [(axes[4], 0.3), (axes[5], 4)]:
    q = MiniSom(6, 6, 2, sigma=s, learning_rate=0.5, random_seed=0)
    q.train_random(S["X_moons"], 5000)
    grid(ax, q.get_weights(), f"$\\sigma$ = {s}, after 5000")
save(fig, "a2_moons")

# --- 2.3: Iris (U-matrix, clusters, classifier) ---------------------------------------------------
cls = [BLUE, GREEN, ORANGE]
X, yi = S["X_iris"], S["y_iris"]


def samples(ax, model, X, y):
    rng = np.random.default_rng(0)
    p = np.array([model.winner(x) for x in X]); p = p + rng.uniform(-0.3, 0.3, size=p.shape)
    for i, n in enumerate(S["class_names"]):
        r, c = p[y == i].T
        ax.scatter(c, r, s=9, color=cls[i], edgecolor="white", lw=0.4, label=n)


fig = plt.figure(figsize=(160 * MM, 39 * MM), layout="constrained")
gs = fig.add_gridspec(2, 4, width_ratios=[1.17, 0.9, 1.05, 1])
axes = [fig.add_subplot(gs[:, k]) for k in (0, 2, 3)]
for row, (col, name) in enumerate([(0, "Sepal length (cm)"), (1, "Sepal width (cm)")]):
    ax = fig.add_subplot(gs[row, 1])
    bins = np.histogram_bin_edges(X[:, col], "auto")
    for i in range(3):
        ax.hist(X[yi == i, col], bins, histtype="stepfilled", color=cls[i], alpha=0.25)
        ax.hist(X[yi == i, col], bins, histtype="step", color=cls[i], lw=0.9)
    ax.set_xlabel(name, labelpad=1.5); ax.set_yticks([0, 10, 20]); ax.set_ylim(0, 21); ax.set_ylabel("Flowers", labelpad=2)
    ax.spines[["top", "right"]].set_visible(False)
    if row == 0:
        ax.set_title("(b) Sepal sizes")
im = axes[0].imshow(S["u_matrix"], cmap="Greys", vmin=0, vmax=1.15)
samples(axes[0], S["som_iris"], X, yi); axes[0].set_title("(a) U-matrix and samples")
cb = fig.colorbar(im, ax=axes[0], shrink=0.8, pad=0.02, boundaries=np.linspace(.1, 1, 200), ticks=[.2, .4, .6, .8, 1]); cb.outline.set_linewidth(0.4)
P, c = S["X_petal"], S["clusters_best"]
cluster_class = np.array([np.bincount(yi[c == k]).argmax() for k in range(3)])
for k in range(3):
    for i in range(3):
        q = (c == k) & (yi == i)
        axes[1].scatter(*P[q].T, s=9, color=cls[i], marker="o" if cluster_class[k] == i else "X", lw=0 if cluster_class[k] == i else .3,
                        edgecolor="black", zorder=2 if cluster_class[k] == i else 3)
W = S["som_best"].get_weights().reshape(-1, 2)
axes[1].scatter(*W.T, marker="*", s=70, color="black", edgecolor="white", lw=.5, zorder=4)
axes[1].set_xlabel("Petal length (cm)"); axes[1].set_ylabel("Petal width (cm)"); axes[1].set_title("(c) 1 × 3 SOM clusters")
axes[1].grid(color="#e6e6e6", lw=0.4); axes[1].set_axisbelow(True)
wrong = (cluster_class[c] != yi).sum(); print("flowers in the wrong cluster", wrong, "(5)")
nc = np.full((9, 9), -1)
for pos, cnt in som_final.labels_map(S["X_sub"], S["y_sub"]).items():
    nc[pos] = cnt.most_common(1)[0][0]
axes[2].imshow(nc, cmap=ListedColormap(["white", *cls]), vmin=-1, vmax=2, alpha=0.35)
samples(axes[2], som_final, S["X_test"], S["y_test"]); axes[2].set_title("(d) SOM classifier")
for ax in (axes[0], axes[2]):
    ax.set_xticks([]); ax.set_yticks([])
h, l = axes[2].get_legend_handles_labels()
axes[1].legend(h, l, loc="upper left", frameon=False, fontsize=6.5, handletextpad=0.1, borderaxespad=0.2)
save(fig, "a2_iris")
print("used neurons, final SOM", (nc >= 0).sum(), "(26)")
