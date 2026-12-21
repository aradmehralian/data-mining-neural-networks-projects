import sys
from PIL import Image
src, out = sys.argv[1], sys.argv[2]
ims = [Image.open(f"{src}/cell073_{k}.png").convert("RGB").crop((0, 0, 590, 452)) for k in range(3)]
pad = 10
c = Image.new("RGB", (sum(i.width for i in ims) + pad * 2, 452), "white")
x = 0
for i in ims:
    c.paste(i, (x, 0)); x += i.width + pad
c.save(out)
