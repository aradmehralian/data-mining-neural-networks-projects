import sys, shutil
from PIL import Image, ImageDraw, ImageFont
src, out = sys.argv[1], sys.argv[2]
I = lambda n: Image.open(f"{src}/{n}").convert("RGB")
def hcat(ims, pad=10):
    h = max(i.height for i in ims)
    canvas = Image.new("RGB", (sum(i.width for i in ims) + pad*(len(ims)-1), h), "white")
    x = 0
    for i in ims:
        canvas.paste(i, (x, (h - i.height)//2)); x += i.width + pad
    return canvas
def vcat(ims, pad=6):
    w = max(i.width for i in ims)
    canvas = Image.new("RGB", (w, sum(i.height for i in ims) + pad*(len(ims)-1)), "white")
    y = 0
    for i in ims:
        canvas.paste(i, ((w - i.width)//2, y)); y += i.height + pad
    return canvas
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
except OSError:
    font = ImageFont.load_default()
def title(im, text):
    bar = Image.new("RGB", (im.width, 34), "white")
    d = ImageDraw.Draw(bar); w = d.textlength(text, font=font)
    d.text(((im.width - w)/2, 5), text, fill="black", font=font)
    return vcat([bar, im], pad=0)
# single copies for 1.1
for n, o in [("cell034_0.png","a1_fit.png"),("cell012_0.png","a1_lr0p2.png"),("cell015_0.png","a1_lr0p02.png"),
             ("cell018_0.png","a1_lr0p002.png"),("cell021_0.png","a1_lr0p8.png"),("cell032_0.png","a1_2l_bs25.png"),
             ("cell037_0.png","a1_2l_bs50.png"),("cell052_0.png","a1_noise.png")]:
    shutil.copy(f"{src}/{n}", f"{out}/{o}")
# Experiment A: epoch and time columns (drop the suptitle and the middle column)
a = I("cell066_0.png"); W, H = a.size
a = a.crop((0, 30, W, H))
c1 = a.crop((0, 0, 632, a.height)); c3 = a.crop((1208, 0, W, a.height))
hcat([c1, c3]).save(f"{out}/a1_expA.png")
b = I("cell070_0.png"); b.crop((0, 30, b.width, b.height)).save(f"{out}/a1_expB.png")
# network size: true-MSE row of each size, with legend from the first
ims = [I(f"cell073_{k}.png") for k in range(3)]
names = ["5 neurons/layer (51 params)", "50 neurons/layer (2 751 params)", "300 neurons/layer (91 501 params)"]
bottoms = [title(im.crop((0, 450, im.width, im.height)), t) for im, t in zip(ims, names)]
legend = ims[0].crop((158, 46, 572, 110))
vcat([legend, hcat(bottoms)]).save(f"{out}/a1_size.png")
# personal regression: test true / prediction / squared error
shutil.copy(f"{src}/cell110_0.png", f"{out}/a1_test_surface.png")
shutil.copy(f"{src}/train_surface.png", f"{out}/a1_train_surface.png")
