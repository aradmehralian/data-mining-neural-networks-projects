"""Figures for report section 2.1, made from the outputs of time_series.ipynb.

Usage: python make_figures.py <time_series.ipynb> <output folder>
- a2_data, a2_test: the notebook's own plots (pixels unchanged), cropped, with larger axis labels.
- a2_lags, a2_grid: redrawn from the numbers printed in the notebook.
"""
import base64, io, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from PIL import Image

nb = json.load(open(sys.argv[1]))["cells"]
out = sys.argv[2]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "text.color": "#222222",
                     "axes.labelcolor": "#222222", "axes.titlesize": 7.5})
BLUE, ORANGE = "#257de0", "#f47230"
MM = 1 / 25.4


def find(text):
    """The code cell that contains this text, so that added cells do not break the script."""
    cells = [i for i, c in enumerate(nb) if c["cell_type"] == "code" and text in "".join(c["source"])]
    assert len(cells) == 1, (text, cells)
    return cells[0]


def image(cell):
    cell = find(cell)
    data = [o["data"]["image/png"] for o in nb[cell]["outputs"] if "image/png" in o.get("data", {})][0]
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB"))


def backdrop(ax, img, x0, x1, y0, y1, xref, yref):
    """Show img[y0:y1, x0:x1]; xref/yref = two (pixel, value) pairs of the original axis ticks."""
    fx = lambda p: xref[0][1] + (p - xref[0][0]) * (xref[1][1] - xref[0][1]) / (xref[1][0] - xref[0][0])
    fy = lambda p: yref[0][1] + (p - yref[0][0]) * (yref[1][1] - yref[0][1]) / (yref[1][0] - yref[0][0])
    ax.imshow(img[y0:y1, x0:x1], extent=(fx(x0), fx(x1), fy(y1), fy(y0)), aspect="auto", interpolation="lanczos")


def save(fig, name):
    fig.savefig(f"{out}/{name}.png", dpi=500)
    plt.close(fig)


# --- data, 1840 onwards -------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(160 * MM, 29 * MM), layout="constrained")
backdrop(axes[0], image("Monthly Temperature in New York, "), 568, 1957, 34, 521, ((89, 1780), (1846.5, 2000)), ((60, 25), (512, -10)))
backdrop(axes[1], image("Monthly Temperature in Amsterdam, "), 712, 1957, 34, 521, ((139, 1760), (1858, 2000)), ((86, 20), (484, -5)))
for ax, t, v, s in [(axes[0], "New York", 1929.9, 1967.2), (axes[1], "Amsterdam", 1919.7, 1961.4)]:
    ax.set_title(t, pad=3); ax.set_ylabel("Temp. (°C)"); ax.set_xticks(range(1840, 2001, 40))
    for x, name in [((1840 + v) / 2, "training"), ((v + s) / 2, "validation"), ((s + 2013) / 2, "test")]:
        ax.text(x, 0.97, name, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))
save(fig, "a2_data")

# --- test forecasts, first five years -------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(86 * MM, 50 * MM), layout="constrained")
backdrop(axes[0], image("zoom_end_test_ny ="), 72, 1372, 375, 644, ((90, 1967), (1276, 1972)), ((411, 20), (616, -5)))
backdrop(axes[1], image("zoom_end_test_amsterdam ="), 72, 1372, 375, 644, ((267, 1962), (1217, 1966)), ((413, 15), (626, -5)))
axes[0].set_xticks(range(1967, 1973)); axes[1].set_xticks(range(1962, 1967))
for ax, t in zip(axes, ["New York", "Amsterdam"]):
    ax.set_title(t, pad=3); ax.set_ylabel("Temp. (°C)")
h = [plt.Line2D([], [], color=c, ls=l, lw=1.2) for c, l in
     [("black", "-"), ("tab:red", "-"), ("tab:blue", "-"), ("tab:green", "--")]]
fig.legend(h, ["Test data", "MLP, recursive", "MLP, one step ahead", "Climatology"],
           loc="outside lower center", ncol=4, frameon=False, fontsize=6, columnspacing=1, handlelength=1.6)
save(fig, "a2_test")


# --- lag sweep (coarse + fine), from the printed tables ---------------------------
def table(cell):
    cell = find(cell)
    rows = {}
    for line in "".join(nb[cell]["outputs"][0]["data"]["text/plain"]).splitlines()[2:]:
        lag, mean, std, median, *_ = line.split()
        rows[int(lag)] = (float(mean), float(std), float(median))
    return rows


fig, ax = plt.subplots(figsize=(84 * MM, 43 * MM), layout="constrained")
for name, cells, clim, c in [("New York", ("lag_results_ny = pd", "lag_results_fine_ny = pd"), 3.337, BLUE), ("Amsterdam", ("lag_results_amsterdam = pd", "lag_results_fine_amsterdam = pd"), 3.132, ORANGE)]:
    d = dict(sorted({**table(cells[0]), **table(cells[1])}.items()))
    x = list(d)
    ax.plot(x, [v[0] for v in d.values()], "o-", color=c, lw=1.2, ms=2.6, label=f"{name}, mean")
    ax.plot(x, [v[2] for v in d.values()], "--", color=c, lw=0.9, label=f"{name}, median")
    best = min(d, key=lambda k: d[k][0])
    ax.plot(best, d[best][0], "o", ms=6.5, mfc="none", mec=c, mew=1)
    print(name, "best lag", best, d[best])
ax.axhline(3.23, color="#777777", ls=":", lw=1)
ax.text(36, 2.95, "climatology (3.1–3.3)", fontsize=6, va="top", ha="right", color="#555555")
ax.set_yscale("log"); ax.set_ylim(1.7, 130)
ax.set_yticks([3, 10, 30, 100], ["3", "10", "30", "100"]); ax.minorticks_off()
ax.set_xticks([1, 6, 12, 18, 24, 30, 36])
ax.set_xlabel("Number of lags (months)"); ax.set_ylabel("Validation MSE (log scale)")
ax.grid(color="#e6e6e6", lw=0.4); ax.spines[["top", "right"]].set_visible(False)
fig.legend(frameon=False, fontsize=6.3, loc="outside upper center", ncol=2)
save(fig, "a2_lags")

# --- grid search, values printed in the notebook heatmaps -----------------------------
layers = ["5", "10", "25", "50", "100", "25, 25", "50, 50"]
NY = """34.88 7.10 999 5.21 3.58 43.88 3.67 3.43 4.53
67.23 5.26 999 5.33 3.68 28.90 3.54 3.59 4.07
29.10 3.83 999 8.13 3.73 85.42 3.55 3.58 3.74
4.64 3.62 999 8.78 3.62 71.78 3.59 3.36 3.59
38.33 3.97 9.12 13.35 3.84 12.95 3.62 3.36 3.63
3.62 3.59 15.74 6.17 4.23 4.51 3.42 3.41 6.21
8.48 4.16 11.76 12.43 3.60 3.60 3.75 3.37 5.92"""
AMS = """5.63 4.04 16.23 6.50 4.60 10.31 3.64 5.09 4.06
9.81 5.21 13.51 5.70 3.83 4.28 3.35 3.34 3.81
9.47 3.70 9.29 10.02 5.74 4.46 3.37 3.42 3.99
4.45 3.68 6.10 7.64 3.70 3.88 3.27 3.45 4.12
16.36 4.13 9.58 17.15 9.52 3.61 3.53 3.40 4.18
4.39 3.80 10.50 6.74 3.76 4.89 3.64 3.34 8.30
5.72 4.22 11.61 31.06 6.02 4.55 3.69 3.28 9.91"""
cmap = LinearSegmentedColormap.from_list("b", ["#f2f8ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
norm = LogNorm(3.2, 100)
fig, axes = plt.subplots(1, 2, figsize=(160 * MM, 38 * MM), layout="constrained", sharey=True)
for ax, txt, t in zip(axes, (NY, AMS), ("New York (24 lags)", "Amsterdam (19 lags)")):
    m = np.array([[float(v) for v in r.split()] for r in txt.splitlines()])
    ax.imshow(np.minimum(m, 100), cmap=cmap, norm=norm, aspect="auto")
    best = m.min()
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, ">100" if v > 100 else f"{v:.2f}", ha="center", va="center", fontsize=6,
                color="white" if v > 13 else "#222222", fontweight="bold" if v == best else "normal")
    ax.set_xticks(range(9), ["Adam", "L-BFGS", "SGD"] * 3, fontsize=5.6)
    ax.set_yticks(range(7), layers); ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, 9), minor=True); ax.set_yticks(np.arange(-.5, 7), minor=True)
    ax.grid(which="minor", color="white", lw=0.8); ax.tick_params(which="minor", length=0)
    for k in (2.5, 5.5):
        ax.axvline(k, color="white", lw=2.5)
    for k, a in enumerate(["ReLU", "tanh", "logistic"]):
        ax.text(3 * k + 1, -0.62, a, ha="center", va="bottom", fontsize=6.5)
    ax.set_title(t, pad=11); ax.spines[:].set_visible(False)
axes[0].set_ylabel("Hidden layers")
save(fig, "a2_grid")
