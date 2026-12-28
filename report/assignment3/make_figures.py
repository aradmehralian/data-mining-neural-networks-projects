"""Figures for report sections 3.1 and 3.2.

Usage: python make_figures.py <folder with the Assignment 3 notebooks> <output folder>
The PCA figure is recomputed with the code of pca.ipynb (same seed) and checked against the printed
numbers. The networks of ae_sae.ipynb are not retrained: the numbers are the printed ones, the
learning curves are read back from the pixels of the notebook's own plots (and checked against the
printed values), and the digits are cut out of the notebook's own images.
"""
import base64, io, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

src, out = sys.argv[1:3]
MM = 1 / 25.4
BLUE, ORANGE, AQUA, YELLOW, GREEN, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#008a17", "#6a4ce2"
GREY = "#777777"


def cells(name):
    return json.load(open(f"{src}/{name}.ipynb"))["cells"]


def image(nb, i):
    for o in nb[i]["outputs"]:
        if "image/png" in o.get("data", {}):
            return np.asarray(Image.open(io.BytesIO(base64.b64decode(o["data"]["image/png"]))).convert("RGB")).astype(float)


# ---------------------------------------------------------------- PCA, recomputed
P, pca = {}, cells("pca")
for i in (1, 4, 5, 7, 8, 9, 10, 15, 16, 17, 20, 24, 28):
    exec("".join(pca[i]["source"]), P)
cg, ci = P["curve_gauss"], P["curve_iris"]
print("Gauss rmse at 10, 25, 45:", cg["rmse"][[10, 25, 45]].round(3).tolist(), "(.835 .603 .230)")
print("components for 95%:", int((cg["explained variance"] >= 0.95).idxmax()))
ev = P["manual_pca"](P["X_gauss"], 50)[2]
print("sample eigenvalues Gauss: max %.2f min %.2f mean %.2f" % (ev.max(), ev.min(), ev.mean()), " theory at 25:", round(0.5**0.5, 3))
print("Iris", ci.round(3).values.tolist(), "eig", P["manual_pca"](P["X_iris"], 4)[2].round(3))
print("corr\n", np.corrcoef(P["X_iris"].T).round(2))

# ---------------------------------------------------------------- learning curves from the plots
def read_curves(img, box, x_epochs, y_decades, colors, epochs, last):
    """box = (left, right, top, bottom) pixels of the axes. Grid lines give the scales.

    Every curve is followed pixel by pixel from its last (printed) value back to the left."""
    l, r, t, b = box
    sub = img[t:b, l:r]
    grid = np.abs(sub - 204).max(axis=2) < 6  # '.8' grey grid lines
    rows = np.flatnonzero(grid.mean(axis=1) > 0.6)
    cols = np.flatnonzero(grid.mean(axis=0) > 0.5)
    centre = lambda a: [g.mean() for g in np.split(a, np.flatnonzero(np.diff(a) > 1) + 1)]
    gy, gx = centre(rows), centre(cols)
    assert len(gy) == len(y_decades) and len(gx) == len(x_epochs), (gy, gx)
    X, Y = np.polyfit(x_epochs, gx, 1), np.polyfit(gy, y_decades, 1)
    result = []
    for c, v in zip(colors, last):
        c = np.array(matplotlib.colors.to_rgb(c)) * 255
        y, slope = (np.log10(v) - Y[1]) / Y[0], 0.0
        px, py = [], []
        for col in range(int(np.polyval(X, epochs[-1])) - 1, int(np.ceil(np.polyval(X, epochs[0]))) - 1, -1):
            guess, n = y + slope, np.arange(sub.shape[0])
            d = np.abs(sub[:, col] - c).max(axis=1)
            w = np.clip(1 - d / 80, 0, None) * (np.abs(n - guess) < 5 + 1.5 * abs(slope))
            if w.sum() > 0.4:
                new = (w * n).sum() / w.sum()
                slope = 0.5 * slope + 0.5 * (new - y)
                y = new
            else:
                y = guess
            px.append(col)
            py.append(y)
        x = np.polyval(X, epochs)
        result.append(10 ** np.polyval(Y, np.interp(x, px[::-1], py[::-1])))
    return result

ae = cells("ae_sae")
dims = [8, 16, 32, 64, 128, 256, 512]
val = [.03909, .03168, .01349, .00477, .00178, .00093, .00072]
val_pca = [.03787, .02728, .01728, .00934, .00432, .00143, .00004]
assert all(f"{v:.5f}" in "".join(ae[27]["outputs"][0]["data"]["text/plain"]) for v in val + val_pca)
vir = [plt.cm.viridis(v)[:3] for v in np.linspace(0, 0.9, 7)]
ep = np.arange(1, 51)
curves = read_curves(image(ae, 28), (684, 1214, 33, 421), range(0, 51, 10), [-2, -3], vir, ep, val)
print("AE curves: epoch 20, 50 / printed 50")
for d, c, v in zip(dims, curves, val):
    print(f"  {d:4d} {c[0]:.5f} {c[19]:.5f} {c[-1]:.5f} {v:.5f}")
ep0 = np.arange(0, 51)
sae = read_curves(image(ae, 49), (84, 772, 33, 371), range(0, 51, 10), [-1, -2], ["steelblue", "darkgreen", "orange"], ep0, [.0036, .0035, .0053])
for c, v in zip(sae, [.2236, .0072, .2402]):  # the printed value before fine-tuning (the line is too steep there)
    c[0] = v
print("SAE curves at 0 1 5 10 20 50:")
for c in sae:
    print("  ", c[[0, 1, 5, 10, 20, 50]].round(4))

# ---------------------------------------------------------------- digits
def digits(i, n_rows):
    """The 28x28 digits (row, column) from an image grid of the notebook."""
    img = image(ae, i).mean(axis=2)
    dark = img < 254
    def runs(m, size):
        idx = np.flatnonzero(m)
        gs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        return [(g[0], g[-1] + 1) for g in gs if len(g) > size]
    xs = runs(dark[:, 145:].mean(axis=0) > 0.3, 50)
    xs = [(a + 145, b + 145) for a, b in xs]
    ys = runs(dark[:, -60:].mean(axis=1) > 0.5, 50)
    # the first column starts left of 145
    w = xs[1][1] - xs[1][0]
    xs[0] = (xs[0][1] - w, xs[0][1])
    assert len(xs) == 10 and len(ys) == n_rows, (xs, ys)
    grid = []
    for y0, y1 in ys:
        row = []
        for x0, x1 in xs:
            a = img[y0 + 2:y1 - 2, x0 + 2:x1 - 2]
            f = lambda n: ((np.arange(28) + 0.5) * n / 28).astype(int)
            row.append(a[np.ix_(f(a.shape[0]), f(a.shape[1]))])
        grid.append(row)
    return grid


plt.rcdefaults()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
                     "ytick.major.size": 2, "text.color": "#222222", "axes.labelcolor": "#222222",
                     "axes.titlesize": 7.5, "axes.titlepad": 3, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "legend.handlelength": 1.5,
                     "xtick.minor.size": 0, "ytick.minor.size": 1.2, "ytick.minor.width": 0.4})


def save(fig, name):
    fig.savefig(f"{out}/{name}.png", dpi=500)
    plt.close(fig)


# ---- figure 1: PCA
fig, ax = plt.subplots(1, 3, figsize=(160 * MM, 38 * MM), layout="constrained")
q = np.arange(51)
ax[0].plot(q, np.sqrt(1 - q / 50), color=GREY, lw=0.9, ls="--", label=r"$\sqrt{1-q/p}$")
ax[0].plot(q, cg["rmse"], color=BLUE, marker=".", ms=2.5, lw=1, label="Gaussian data")
ax[0].legend(loc="lower left", borderpad=0)
ax[0].set(title="(a) Gaussian random dataset", xlabel="Number of components $q$", ylabel="RMSE", ylim=(0, 1.08), xlim=(-1, 51))
ax[1].plot(range(5), ci["rmse"], color=BLUE, marker="o", ms=3, lw=1)
for k in range(1, 5):
    ax[1].annotate(f"{100 * ci['explained variance'][k]:.3g}%", (k, ci["rmse"][k]), xytext=(2, 4), textcoords="offset points", ha="left", fontsize=6.5)
ax[1].set(title="(b) Iris (labels: variance kept)", xlabel="Number of components $q$", ylabel="RMSE (cm)", ylim=(-0.02, 1.15), xlim=(-0.2, 4.7), xticks=range(5))
Z = P["Z_manual"]
if Z[0, 0] < 0:  # same sign as in the notebook
    Z = Z * [-1, 1]
for i, (c, m) in enumerate(zip([BLUE, GREEN, ORANGE], "os^")):
    k = P["y_iris"] == i
    ax[2].scatter(*Z[k].T, s=5, color=c, marker=m, lw=0, alpha=0.8, label=P["class_names"][i])
ax[2].legend(loc="lower left", borderpad=0, handletextpad=0.1, labelspacing=0.2, bbox_to_anchor=(-0.02, -0.02), fontsize=6.5)
ax[2].set_ylim(-1.75, 1.5)
ax[2].set(title="(c) Iris on two components", xlabel="PC1", ylabel="PC2")
save(fig, "a3_pca")

# ---- figure 2: size of the code and epochs
fig, ax = plt.subplots(1, 2, figsize=(98 * MM, 38 * MM), layout="constrained", sharey=False)
ax[0].plot(dims, val, color=BLUE, marker="o", ms=3, lw=1, label="Autoencoder")
ax[0].plot(dims, val_pca, color=ORANGE, marker="s", ms=2.8, lw=1, label="PCA")
ax[0].set_xscale("log", base=2)
ax[0].set_xticks(dims, labels=dims)
ax[0].legend(loc="lower left", borderpad=0)
ax[0].set(title="(a) Size of the code", xlabel="Neurons / components", ylabel="Validation MSE")
for d, c, col in zip(dims, curves, [plt.cm.viridis(v) for v in np.linspace(0, 0.85, 7)]):
    ax[1].plot(ep, c, color=col, lw=1)
    shift = {8: 1.5, 16: -1.5, 256: 1.5, 512: -1.5}.get(d, 0)
    ax[1].annotate(str(d), (51, c[-1]), xytext=(0, shift), textcoords="offset points", va="center", fontsize=6.5, color=col, annotation_clip=False)
ax[1].set(title="(b) Epochs, per code size", xlabel="Epoch", xlim=(0, 58), xticks=range(0, 51, 10), ylim=(4.5e-4, 0.08))
for a in ax:
    a.set_yscale("log")
save(fig, "a3_ae")

# ---- figure 3: reconstructions
g29, g38, g50 = digits(29, 5), digits(38, 4), digits(50, 6)
left = [("Original", g38[0]), ("8 neurons", g29[1]), ("64, as given", g38[1]), ("64, improved", g38[2]), ("256 neurons", g38[3])]
right = [("Given, before", g50[1]), ("Given, after", g50[2]), ("Reused, before", g50[3]), ("Reused, after", g50[4]), ("No pretraining", g50[5])]
use = [0, 1, 3, 4, 7, 8, 9]
fig = plt.figure(figsize=(160 * MM, 42 * MM))
for x0, block, title in [(0.128, left, "Autoencoder"), (0.647, right, "Stacked autoencoder")]:
    w, top, h = 0.353, 0.92, 0.915
    fig.text(x0 + w / 2, 0.935, title, ha="center", va="bottom", fontsize=7.5)
    for r, (name, row) in enumerate(block):
        y = top - (r + 1) * h / 5
        fig.text(x0 - 0.006, y + h / 10, name, ha="right", va="center", fontsize=7)
        for k, u in enumerate(use):
            a = fig.add_axes([x0 + k * w / 7, y, w / 7 * 0.97, h / 5 * 0.95])
            a.imshow(row[u], cmap="gray", vmin=0, vmax=255)
            a.axis("off")
save(fig, "a3_recon")

# ---- figure 4: fine-tuning
fig, ax = plt.subplots(figsize=(70 * MM, 42 * MM), layout="constrained")
for c, col, name, ls in zip(sae, [BLUE, GREEN, ORANGE], ["Given pretraining", "Reused decoders", "No pretraining"], ["-", "-", "-"]):
    ax.plot(ep0, c, color=col, lw=1.1, ls=ls, label=name)
ax.axhline(0.0674, color="#222222", lw=0.7, ls="--")
ax.text(50, 0.073, "always the average image", ha="right", va="bottom", fontsize=6.5)
ax.set_yscale("log")
ax.legend(loc="upper right", borderpad=0, bbox_to_anchor=(1, 0.70), labelspacing=0.25)
ax.set(xlabel="Epoch of the fine-tuning (0 = before)", ylabel="Validation MSE", xlim=(-1, 51))
save(fig, "a3_sae")
