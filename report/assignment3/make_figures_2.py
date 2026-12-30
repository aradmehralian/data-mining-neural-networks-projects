"""Figures for report sections 3.3 and 3.4.

Usage: python make_figures_2.py <folder with the Assignment 3 notebooks> <output folder>
Nothing is retrained: all numbers are read from the printed tables of cnn.ipynb and attention.ipynb,
and the CIFAR-10 images are cut out of the notebook's own plots.
"""
import base64, io, json, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

src, out = sys.argv[1:3]
MM = 1 / 25.4
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#008a17", "#777777"
cnn = json.load(open(f"{src}/cnn.ipynb"))["cells"]
att = json.load(open(f"{src}/attention.ipynb"))["cells"]


def text(cell):
    return "".join(cell["outputs"][0]["data"]["text/plain"])


def image(cell):
    for o in cell["outputs"]:
        if "image/png" in o.get("data", {}):
            return np.asarray(Image.open(io.BytesIO(base64.b64decode(o["data"]["image/png"]))).convert("RGB"))


# the printed table is split in two parts (std in the second part)
mean, std = {}, {}
part = 0
for line in text(cnn[45]).split("\n"):
    if "val std" in line:
        part = 1
    m = re.match(r"(.+?)\s{2,}([\d.]+)(?:\s+([\d.]+)\s+([\d.]+))?\s*$", line)
    if m and part == 0 and m[3]:
        mean[m[1]] = (int(m[2]), float(m[3]), float(m[4]))
    elif m and part == 1:
        std[m[1]] = float(m[2])
assert len(mean) == len(std) == 19, (len(mean), len(std))
print({k: (*mean[k], std[k]) for k in mean})

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
                     "ytick.major.size": 2, "text.color": "#222222", "axes.labelcolor": "#222222",
                     "axes.titlesize": 7.5, "axes.titlepad": 3, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "legend.handlelength": 1.5})


def save(fig, name):
    fig.savefig(f"{out}/{name}.png", dpi=500)
    plt.close(fig)


# ---- figure 1: all CNNs
GIVEN, BEST = "4 conv layers (given)", "Pooling + channels x 2 + ReLU + dropout"
left = [("No convolutions (MLP)",) * 2, ("1 conv layer",) * 2, ("2 conv layers",) * 2, ("3 conv layers",) * 2,
        (GIVEN,) * 2, ("Channels / 4", "Channels ÷ 4"), ("Channels / 2", "Channels ÷ 2"),
        ("Channels x 2", "Channels × 2"), ("Channels x 4", "Channels × 4"), ("Kernel size 5",) * 2, ("Kernel size 7",) * 2]
right = [(GIVEN,) * 2, ("No batch normalization",) * 2, ("ReLU between the FC layers", "ReLU between FC layers"), ("Dropout 0.5",) * 2,
         ("Max pooling",) * 2, ("Pooling + channels x 2", "Pooling, channels × 2"),
         ("Pooling + ReLU + dropout", "Pooling, ReLU, dropout"), ("Channels x 2 + ReLU + dropout", "Channels × 2, ReLU, dropout"),
         (BEST, "All four (best)")]
fig, ax = plt.subplots(1, 2, figsize=(160 * MM, 45 * MM), layout="constrained")
for a, rows, title in [(ax[0], left, "(a) Layers, channels and kernels"), (ax[1], right, "(b) Types of layers, combinations")]:
    g, s = mean[GIVEN][2], std[GIVEN]
    a.axvspan(g - s, g + s, color=ORANGE, alpha=0.12, lw=0)
    for y, (key, label) in enumerate(rows):
        c = {GIVEN: ORANGE, BEST: GREEN}.get(key, BLUE)
        a.errorbar(mean[key][2], y, xerr=std[key], fmt="o", ms=3, color=c, lw=1)
        n = mean[key][0]
        a.text(0.9965, y, f"{n / 1000:.0f}k", va="center", ha="right", fontsize=6.5, color=GREY)
    a.set_yticks(range(len(rows)), [l for _, l in rows])
    a.set_ylim(len(rows) - 0.4, -0.6)
    a.set_xlim(0.9705, 0.9966)
    a.set_xticks([0.975, 0.98, 0.985, 0.99])
    a.grid(axis="x", lw=0.3, color="#dddddd")
    a.set_axisbelow(True)
    a.set(title=title, xlabel="Validation accuracy")
save(fig, "a3_cnn")

# ---- figure 2: mistakes of ResNet-18
M = []
rows = text(cnn[64]).split("\n")
names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
found = {n: [] for n in names}
for line in rows:
    p = line.split()
    if p and p[0] in names and len(p) > 1 and p[1].isdigit():
        found[p[0]] += [int(v) for v in p[1:]]
M = np.array([found[n] for n in names])
assert M.shape == (10, 10) and (M.sum(axis=1) == 1000).all() and M.trace() == 9524


def tile(cell, i):
    """Image i (of 2 x 8) of a plot of the notebook, back to 32 x 32 pixels."""
    img = image(cell)
    r, c = divmod(i, 8)
    x0, y0 = 10 + c * 187.86, [47, 267][r]
    f = ((np.arange(32) + 0.5) * 170 / 32)
    return img[np.ix_((y0 + f).astype(int), (x0 + f).astype(int))]


show = [(71, 1, "cat", "dog", .93), (71, 8, "dog", "cat", .99), (71, 0, "truck", "car", .81), (71, 15, "ship", "car", .86),
        (71, 6, "horse", "deer", .49), (72, 3, "truck", "plane", 1.00), (71, 3, "horse", "bird", .99), (72, 11, "cat", "frog", 1.00)]
H = 48
fig = plt.figure(figsize=(160 * MM, H * MM))
ax = fig.add_axes([0.118, 0.205, 0.352, 0.715])
off = np.where(np.eye(10, dtype=bool), np.nan, M)
ax.imshow(off, cmap="Blues", vmin=0, vmax=70, aspect="auto")
for i in range(10):
    for j in range(10):
        if i != j and M[i, j]:
            ax.text(j, i, M[i, j], ha="center", va="center", fontsize=6, color="white" if M[i, j] > 40 else "#222222")
ax.set_xticks(range(10), ["plane", "car"] + names[2:], rotation=45, ha="right", rotation_mode="anchor", fontsize=6.5)
ax.set_yticks(range(10), [f"{n} ({1000 - M[i, i]})" for i, n in enumerate(names)], fontsize=6.5)
ax.tick_params(length=0, pad=1.5)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_title("(a) Mistakes: true (total) → predicted")
fig.text(0.745, 0.94, "(b) Failure cases: true → predicted (probability)", ha="center", va="bottom", fontsize=7.5)
w = 0.119
h = w * 160 / H
for k, (c, i, t, p, pr) in enumerate(show):
    r, col = divmod(k, 4)
    a = fig.add_axes([0.492 + col * 0.129, 0.48 - r * 0.465 + 0.01, w, h])
    a.imshow(tile(cnn[c], i), interpolation="nearest")
    a.axis("off")
    a.set_title(f"{t} → {p} ({pr:.2f})", fontsize=5.6, pad=1.5)
save(fig, "a3_resnet")

# ---- figure 3: ViT on small datasets
res = {}
name = None
for line in text(att[52]).split("\n"):
    m = re.match(r"(Small|Given)?\s*(1000|10000|50000)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
    if m:
        name = m[1] or name
        res[name, int(m[2])] = [float(v) for v in m.groups()[2:]]
assert len(res) == 6
print(res)
N = [1000, 10000, 50000]
fig, ax = plt.subplots(figsize=(64 * MM, 47 * MM), layout="constrained")
for name, c, m in [("Given", ORANGE, "o"), ("Small", BLUE, "s")]:
    ax.plot(N, [res[name, n][2] for n in N], color=c, ls="--", marker=m, ms=3, lw=1, label=f"{name}, training")
    ax.plot(N, [res[name, n][3] for n in N], color=c, marker=m, ms=3, lw=1, label=f"{name}, validation")
ax.set_xscale("log")
ax.set_xticks(N, ["1 000", "10 000", "50 000"])
ax.minorticks_off()
ax.legend(loc="lower right", borderpad=0, labelspacing=0.25, handlelength=2.6)
ax.set(xlabel="Training images (same number of updates)", ylabel="Accuracy", ylim=(0.835, 1.005))
save(fig, "a3_vit")

# ---- figure 4: attention of the class token (second row of the notebook plot)
img = image(att[57]).astype(int)
dark = (img < 245).any(axis=2)
def runs(v, size):
    g = np.split(np.flatnonzero(v), np.flatnonzero(np.diff(np.flatnonzero(v)) > 1) + 1)
    return [(a[0], a[-1] + 1) for a in g if len(a) > size]
ys = runs(dark[:, 100:].mean(axis=1) > 0.6, 60)
xs = runs(dark[ys[1][0]:ys[1][1]].mean(axis=0) > 0.6, 60)
assert len(ys) == 2 and len(xs) == 10, (ys, xs)
fig, ax = plt.subplots(1, 10, figsize=(160 * MM, 15.4 * MM))
fig.subplots_adjust(0, 0, 1, 1, wspace=0.05)
for a, (x0, x1) in zip(ax, xs):
    a.imshow(img[ys[1][0] + 2:ys[1][1] - 2, x0 + 2:x1 - 2].astype(np.uint8), interpolation="nearest")
    a.axis("off")
save(fig, "a3_attention")
